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


def run(path):
    cfg=json.loads(Path(path).read_text());deadline=time.monotonic()+23*60
    last=None;idle_since=time.monotonic()
    def publish(status):
        body=json.dumps({'status':status,'token':last,'epoch':time.time()}).encode()
        with urllib.request.urlopen(urllib.request.Request(cfg['pool_report_url'],data=body,method='PUT'),timeout=30) as r:r.read()
    while time.monotonic()<deadline:
        with urllib.request.urlopen(cfg['command_url'],timeout=30) as response:job=json.load(response)
        token=job.get('token')
        if token and token!=last:
            last=token;publish('busy');work=Path('/tmp/sonitranslate-task')
            shutil.rmtree(work,ignore_errors=True)
            task=Path('/opt/sonitranslate-worker/task.json');task.write_text(json.dumps(job));task.chmod(0o600)
            try:main(task)
            except BaseException:publish('failed');raise
            finally:task.unlink(missing_ok=True);shutil.rmtree(work,ignore_errors=True)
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
