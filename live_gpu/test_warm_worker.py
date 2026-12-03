import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warm_worker

class WarmExitTests(unittest.TestCase):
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
