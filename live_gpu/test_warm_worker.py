import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warm_worker

class WarmExitTests(unittest.TestCase):
    def test_restart_probe_is_disabled_for_ordinary_jobs(self):
        with patch.object(warm_worker.subprocess,'run') as command:
            self.assertFalse(warm_worker.prepare_restart_probe('config.json',{}))
        command.assert_not_called()

    def test_restart_probe_deadline_cannot_be_unbounded_or_expired(self):
        with patch.object(warm_worker.time,'time',return_value=100):
            for value in (99,1601,'tomorrow',True):
                with self.assertRaises(ValueError):
                    warm_worker.prepare_restart_probe('config.json',{'restart_probe':{'deadline_epoch':value}})

    def test_probe_resume_settings_are_bounded_and_host_restricted(self):
        with patch.object(warm_worker.time,'time',return_value=100):
            for value in (0,9,True):
                with self.assertRaises(ValueError):
                    warm_worker.prepare_restart_probe('config.json',{'restart_probe':{'deadline_epoch':1000,'resume_minutes':value}})
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'cfg.json';path.write_text(json.dumps({'command_url':'https://private.s3.us-west-2.amazonaws.com/old'}))
                with self.assertRaises(ValueError):
                    warm_worker.prepare_restart_probe(path,{'restart_probe':{'deadline_epoch':1000,
                        'resume_command_url':'https://other.invalid/command','resume_report_url':'https://other.invalid/report'}})

    def test_restart_probe_boot_hook_and_second_boot_timeout(self):
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            marker=Path(folder)/'marker';hook=Path(folder)/'hook';cfg=Path(folder)/'config.json'
            real_path=Path
            def mapped(value):
                if str(value)=='/opt/sonitranslate-worker/restart-probe-started':return marker
                if str(value)=='/var/lib/cloud/scripts/per-boot/sonitranslate-restart-probe':return hook
                return real_path(value)
            with patch.object(warm_worker,'Path',side_effect=mapped),patch.object(warm_worker.time,'time',return_value=100),patch.object(warm_worker.subprocess,'run') as command:
                self.assertTrue(warm_worker.prepare_restart_probe(cfg,{'restart_probe':{'deadline_epoch':1000}}))
                self.assertEqual(command.call_args.args[0],['/usr/sbin/shutdown','-h','+15'])
                self.assertTrue(warm_worker.prepare_restart_probe(cfg,{'restart_probe':{'deadline_epoch':1000}}))
                self.assertEqual(command.call_args.args[0],['/usr/sbin/shutdown','-h','+3'])
            subprocess.run(['bash','-n',str(hook)],check=True)
            self.assertIn('1000 - $(date +%s)',hook.read_text())

    def test_idle_exit_bypasses_cached_runtime_destructors_after_reporting(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg=Path(folder)/'config.json';cfg.write_text(json.dumps({'command_url':'https://example.invalid/command','pool_report_url':'https://example.invalid/report'}))
            response=Mock();response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False);response.read.return_value=b'{}'
            calls=[]
            def send(value, **kwargs):
                if hasattr(value,'data'):calls.append(('report',json.loads(value.data)['status']))
                return response
            def shutdown(*args,**kwargs):calls.append(('shutdown',))
            def exit_now(code):calls.append(('exit',code));raise SystemExit(code)
            with patch.object(warm_worker.time,'monotonic',side_effect=[0,0,65,65]),patch.object(warm_worker.urllib.request,'urlopen',side_effect=send),patch.object(warm_worker.subprocess,'run',side_effect=shutdown),patch.object(warm_worker.os,'_exit',side_effect=exit_now):
                with self.assertRaises(SystemExit):warm_worker.run(cfg)
            self.assertEqual(calls,[('report','stopped'),('shutdown',),('exit',0)])

    def test_upload_hold_survives_idle_timeout_then_expires(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg=Path(folder)/'config.json';cfg.write_text(json.dumps({'command_url':'https://example.invalid/command','pool_report_url':'https://example.invalid/report'}))
            response=Mock();response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False)
            response.read.return_value=b'{"upload_hold_until":330}'
            with patch.object(warm_worker.time,'monotonic',side_effect=[0,0,82,82,334,334]),patch.object(warm_worker.time,'time',side_effect=[82,82,334,334]),patch.object(warm_worker.time,'sleep') as sleep,patch.object(warm_worker.urllib.request,'urlopen',return_value=response),patch.object(warm_worker.subprocess,'run'),patch.object(warm_worker.os,'_exit',side_effect=SystemExit):
                with self.assertRaises(SystemExit):warm_worker.run(cfg)
            sleep.assert_called_once_with(3)
