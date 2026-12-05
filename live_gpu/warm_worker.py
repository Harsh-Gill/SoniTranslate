"""One bounded, outbound-only process executes signed jobs serially."""
import json
import os
import subprocess
from pathlib import Path
import shutil
import sys
import time
import urllib.request
from worker import main


def prepare_restart_probe(path, job):
    """Operator-only experiment; ordinary broker jobs never carry this field.

    A fixed absolute deadline bounds BOTH boots. No keys or arbitrary shell
    commands enter the boot hook. The ordinary 25-minute reaper still applies.
    """
    probe = job.get('restart_probe')
    if not isinstance(probe, dict):
        return False
    import math
    import shlex
    deadline = probe.get('deadline_epoch')
    if type(deadline) not in (int, float) or not time.time() < deadline <= time.time()+25*60:
        raise ValueError('Invalid restart-probe deadline')
    resume_minutes=probe.get('resume_minutes',3)
    if type(resume_minutes) is not int or not 1<=resume_minutes<=8:
        raise ValueError('Invalid restart-probe resume limit')
    resume_command=probe.get('resume_command_url')
    resume_report=probe.get('resume_report_url')
    if resume_command or resume_report:
        from urllib.parse import urlsplit
        wrapper=json.loads(Path(path).read_text())
        host=urlsplit(wrapper['command_url']).hostname
        if not all(isinstance(url,str) and urlsplit(url).scheme=='https' and urlsplit(url).hostname==host
                   for url in (resume_command,resume_report)):
            raise ValueError('Probe URLs must stay on the same private S3 host')
        wrapper.update(command_url=resume_command,pool_report_url=resume_report,lab_deadline_epoch=deadline)
        Path(path).write_text(json.dumps(wrapper));Path(path).chmod(0o600)
    marker = Path('/opt/sonitranslate-worker/restart-probe-started')
    minutes = min(resume_minutes if marker.exists() else 17, max(1, math.ceil((deadline-time.time())/60)))
    hook = Path('/var/lib/cloud/scripts/per-boot/sonitranslate-restart-probe')
    hook.parent.mkdir(parents=True, exist_ok=True)
    script = "#!/bin/bash\nset -eu\n"
    script += f"remaining=$(( ({int(deadline)} - $(date +%s)) / 60 ))\n"
    script += 'if [ "$remaining" -le 0 ]; then /usr/sbin/shutdown -h now; exit 0; fi\n'
    script += f'if [ "$remaining" -gt {resume_minutes} ]; then remaining={resume_minutes}; fi\n/usr/sbin/shutdown -h +"$remaining"\n'
    script += 'export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 SONITRANSLATE_WARM_WORKER=1\n'
    script += f'cd {shlex.quote(str(Path(path).resolve().parent))}\n'
    script += 'export LD_LIBRARY_PATH="$('+shlex.quote(sys.executable)+' -c \'import glob,sys; print(":".join(glob.glob(sys.prefix+"/lib/python*/site-packages/nvidia/*/lib")+glob.glob(sys.prefix+"/lib/python*/site-packages/torch/lib")))\'):${LD_LIBRARY_PATH:-}"\n'
    script += 'exec '+shlex.quote(sys.executable)+' -u '+shlex.quote(str(Path(__file__).resolve()))+' '+shlex.quote(str(Path(path).resolve()))+' >>/var/log/sonitranslate-restart-probe.log 2>&1\n'
    hook.write_text(script)
    hook.chmod(0o700)
    marker.touch(mode=0o600)
    subprocess.run(['/usr/sbin/shutdown','-h',f'+{minutes}'], check=True)
    return True


def run(path):
    cfg=json.loads(Path(path).read_text());deadline=time.monotonic()+23*60
    if cfg.get('lab_deadline_epoch'):
        deadline=min(deadline,time.monotonic()+max(0,cfg['lab_deadline_epoch']-time.time()))
    if cfg.get('persistent'):
        deadline=min(deadline,time.monotonic()+max(0,cfg['deadline_epoch']-time.time()))
    last=None;idle_since=time.monotonic()
    def publish(status):
        body=json.dumps({'status':status,'token':last,'epoch':time.time(),
                         'activation':cfg.get('activation')}).encode()
        with urllib.request.urlopen(urllib.request.Request(cfg['pool_report_url'],data=body,method='PUT'),timeout=30) as r:r.read()
    while time.monotonic()<deadline:
        with urllib.request.urlopen(cfg['command_url'],timeout=30) as response:job=json.load(response)
        token=job.get('token')
        if job.get('lab_idle_only') and cfg.get('lab_deadline_epoch'):
            last=token;publish('idle');time.sleep(3);continue
        if token and token!=last:
            restart_probe=prepare_restart_probe(path,job)
            last=token;publish('busy');work=Path('/tmp/sonitranslate-task')
            shutil.rmtree(work,ignore_errors=True)
            task=Path('/opt/sonitranslate-worker/task.json');task.write_text(json.dumps(job));task.chmod(0o600)
            try:main(task)
            except BaseException:publish('failed');raise
            finally:task.unlink(missing_ok=True);shutil.rmtree(work,ignore_errors=True)
            if restart_probe:
                publish('paused')
                subprocess.run(['/usr/sbin/shutdown','-h','now'],check=False)
                os._exit(0)
            idle_since=time.monotonic();publish('idle')
        elif time.monotonic()-idle_since>=60 and time.time()>=job.get('upload_hold_until',0):break
        else:publish('idle' if last else 'starting')
        time.sleep(3)
    publish('stopped')
    # Cached CUDA runtimes may retain native threads at interpreter exit.
    # All artifact/report PUTs have completed; terminate without those destructors.
    subprocess.run(['/usr/sbin/shutdown','-h','now'], check=False)
    os._exit(0)

if __name__=='__main__':run(sys.argv[1])
