"""
Production media optimisation profiles (MarinePals handoff).

Two profiles:
  - Audio  → libmp3lame 64k mono .mp3
  - Video  → libx264 veryslow CRF 28 high@4.1 yuv420p + AAC 64k mono + faststart

Both include the "original-if-smaller" safety guard: if the optimised file
ends up larger than the source, we keep a copy of the source instead so the
user never gets a worse deliverable.

For video, we also probe the resulting audio stream length against the
container duration and warn if they drift by more than 0.2 s.
"""

from job_metrics import phase as _metric_phase
import json
import shutil
import subprocess
import tempfile
import selectors
import time
from pathlib import Path


VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"}
AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma"}


def _run(cmd: list[str], timeout: int, progress=None, duration=None) -> tuple[bool, str]:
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


def get_format_duration_sec(path: str | Path) -> float | None:
    """Container/format duration via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None
        return float(json.loads(r.stdout)["format"]["duration"])
    except Exception:
        return None


def get_stream_duration_sec(path: str | Path, stream: str = "v:0") -> float | None:
    """Duration of a specific stream (e.g. 'v:0' or 'a:0')."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", stream,
        "-show_entries", "stream=duration",
        "-of", "json", str(path),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None
        streams = json.loads(r.stdout).get("streams", [])
        if not streams:
            return None
        dur = streams[0].get("duration")
        return float(dur) if dur else None
    except Exception:
        return None


def optimise_audio_to_mp3(input_path: Path, output_path: Path, progress=None) -> tuple[bool, str]:
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-ac", "1",
        "-c:a", "libmp3lame", "-b:a", "64k",
        str(output_path),
    ]
    return _run(cmd, timeout=900, progress=progress, duration=get_format_duration_sec(input_path))


def optimise_video_h264(input_path: Path, output_path: Path, profile="fast", progress=None) -> tuple[bool, str]:
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-dn",
        "-c:v", "libx264", "-preset", "veryslow", "-crf", "28",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-x264-params", "ref=6:bframes=8:aq-mode=3:psy-rd=1.0,0.15",
        "-c:a", "aac", "-b:a", "64k", "-ac", "1",
        "-movflags", "+faststart",
        str(output_path),
    ]
    if profile == "fast":
        start = cmd.index("-preset")
        cmd[start + 1] = "veryfast"
        cmd[cmd.index("-crf") + 1] = "26"
        start = cmd.index("-x264-params")
        del cmd[start:start + 2]
        cmd[1:1] = ["-threads", "2"]
    duration = get_format_duration_sec(input_path)
    if duration is not None:
        cmd[-1:-1] = ["-t", f"{duration:.6f}"]
    # Big videos at veryslow can take a while; give ffmpeg up to 2 hours.
    return _run(cmd, timeout=7200, progress=progress, duration=duration)


@_metric_phase('media_optimisation')
def optimise_media(
    input_path: str | Path,
    output_path: str | Path,
    duration_drift_threshold_sec: float = 0.2,
    profile: str = "fast",
    progress=None,
) -> dict:
    """
    Optimise a single media file. Picks audio or video profile by extension.

    Output extension is normalised: audio → .mp3, video → .mp4.

    Returns a result dict:
      ok, kind, output_path, source_size, output_size, savings_pct,
      source_duration, output_duration, duration_diff_sec,
      kept_original (True if optimised was bigger and we kept source),
      av_sync_ok (video only — whether audio stream duration matches video),
      reason (only on failure).
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    ext = input_path.suffix.lower()

    if profile not in ("fast", "smallest"):
        raise ValueError("Unsupported compression profile")
    gpu_result = None
    if not input_path.exists():
        return {"ok": False, "reason": f"Input not found: {input_path}"}

    if ext in VIDEO_EXTS:
        kind = "video"
        output_path = output_path.with_suffix(".mp4")
        if profile == "fast":
            from gpu_client import compress as gpu_compress
            duration = get_format_duration_sec(input_path)
            if duration is None:
                return {"ok": False, "reason": "Could not read video duration"}
            with tempfile.TemporaryDirectory(prefix="sonitranslate_gpu_video_") as temp:
                gpu_result = gpu_compress(input_path, temp, round(duration * 1000), progress)
                if gpu_result:
                    shutil.copy2(Path(temp) / "video.mp4", output_path)
        if gpu_result:
            ok, err = True, ""
        else:
            ok, err = optimise_video_h264(input_path, output_path, profile, progress)
    elif ext in AUDIO_EXTS:
        kind = "audio"
        output_path = output_path.with_suffix(".mp3")
        ok, err = optimise_audio_to_mp3(input_path, output_path, progress)
    else:
        return {"ok": False, "reason": f"Unsupported extension: {ext}"}

    if not ok or not output_path.exists() or output_path.stat().st_size == 0:
        # Clean up any zero-byte file the failed encode may have left behind
        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                pass
        return {"ok": False, "kind": kind, "reason": f"ffmpeg failed: {err[-400:]}"}

    if progress:progress("Compression: validating file size & duration…")
    src_size = input_path.stat().st_size
    out_size = output_path.stat().st_size
    src_dur = get_format_duration_sec(input_path)
    out_dur = get_format_duration_sec(output_path)
    kept_original = False

    # Safety: never deliver something larger than the source.
    if out_size >= src_size:
        # Copy source over the optimised file, but keep the normalised
        # extension so downstream code knows what to expect.  For audio we
        # may end up with e.g. wav-data in a .mp3 wrapper; safer to use the
        # source extension when we fall back.
        fallback_path = output_path.with_suffix(input_path.suffix.lower())
        shutil.copy2(input_path, fallback_path)
        if fallback_path != output_path:
            try:
                output_path.unlink()
            except OSError:
                pass
        output_path = fallback_path
        out_size = output_path.stat().st_size
        out_dur = get_format_duration_sec(output_path)
        kept_original = True

    duration_diff = None
    if src_dur is not None and out_dur is not None:
        duration_diff = round(out_dur - src_dur, 3)

    # AV-sync check (video only): compare audio stream length to format
    # duration in the optimised file. Large drift means we lost or extended
    # audio during the re-encode — operator should investigate.
    av_sync_ok = None
    if kind == "video" and not kept_original:
        a_dur = get_stream_duration_sec(output_path, "a:0")
        v_dur = get_stream_duration_sec(output_path, "v:0") or out_dur
        if a_dur is not None and v_dur is not None:
            av_sync_ok = abs(a_dur - v_dur) <= duration_drift_threshold_sec

    return {
        "ok": True,
        "compute_backend": "gpu" if gpu_result else "cpu",
        "gpu_lease": gpu_result.get("lease") if gpu_result else None,
        "profile": "h264_nvenc p5 CQ26" if gpu_result else profile,
        "kind": kind,
        "output_path": str(output_path),
        "source_size": src_size,
        "output_size": out_size,
        "savings_pct": round(100 * (src_size - out_size) / src_size, 1) if src_size else 0,
        "source_duration": src_dur,
        "output_duration": out_dur,
        "duration_diff_sec": duration_diff,
        "kept_original": kept_original,
        "av_sync_ok": av_sync_ok,
    }


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in (VIDEO_EXTS | AUDIO_EXTS)
