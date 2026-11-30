"""Bounded FFmpeg execution with timestamp-based progress."""
import subprocess
import tempfile
import selectors
import time

def run_encoder(cmd: list[str], timeout: int, progress=None, duration=None) -> tuple[bool, str]:
    if not progress or not duration:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return (r.returncode == 0, (r.stderr or "")[-2000:])
        except Exception as e:
            return (False, str(e))
    # FFmpeg reports encoded timestamps; drain stderr to disk to avoid pipe deadlocks.
    command=[cmd[0], '-progress', 'pipe:1', '-nostats', *cmd[1:]]
    with tempfile.TemporaryFile(mode='w+b') as errors:
        process=subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        selector=selectors.DefaultSelector();selector.register(process.stdout,selectors.EVENT_READ)
        deadline=time.monotonic()+timeout;buffer=b'';last=-1
        try:
            while selector.get_map():
                if time.monotonic()>deadline:
                    raise subprocess.TimeoutExpired(command,timeout)
                for key,_ in selector.select(timeout=1):
                    block=__import__('os').read(key.fileobj.fileno(),4096)
                    if not block:
                        selector.unregister(key.fileobj);continue
                    buffer+=block
                    while b'\n' in buffer:
                        line,buffer=buffer.split(b'\n',1)
                        if line.startswith(b'out_time_us='):
                            try:percent=max(0,min(99,int(float(line.split(b'=',1)[1])/1e6/duration*100)))
                            except ValueError:continue
                            if percent>last:
                                progress(f'Compressing source media · {percent}% encoded');last=percent
            code=process.wait(timeout=max(1,deadline-time.monotonic()))
            errors.seek(0);return code==0,errors.read().decode(errors='replace')[-2000:]
        except Exception as error:
            process.kill();process.wait();return False,str(error)
        finally:
            selector.close();process.stdout.close()

