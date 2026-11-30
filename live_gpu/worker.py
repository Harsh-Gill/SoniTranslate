"""Outbound-only, short-lived worker using the same deployed preprocessing functions."""
import json
import concurrent.futures
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request


def main(config_path):
    os.umask(0o077)
    cfg = json.loads(Path(config_path).read_text())
    root = Path("/tmp/sonitranslate-task")
    root.mkdir(exist_ok=True)
    report = {"status": "running", "stage": "starting", "started_epoch": time.time(), "metrics": {}}

    def put(url, body):
        with urllib.request.urlopen(urllib.request.Request(url, data=body, method="PUT"), timeout=180) as response:
            response.read()

    def publish(stage):
        report.update(stage=stage, updated_epoch=time.time())
        put(cfg["report_url"], json.dumps(report).encode())

    def measured(name, action):
        publish(name)
        start = time.perf_counter()
        value = action()
        report["metrics"][name] = time.perf_counter() - start
        publish(name + "_finished")
        return value

    try:
        report["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
        publish("gpu_ready")
        # Read immutable CUDA libraries while apt/pip run. This overlaps lazy EBS
        # snapshot reads with setup instead of paying them serially at import.
        prefetch_pool = None
        prefetch_futures = []
        if cfg["task"] == "preprocess" and "translate_audio" not in sys.modules:
            import glob
            paths = set()
            for pattern in ("torch/lib/*.so*", "nvidia/*/lib/*.so*"):
                paths.update(Path(p).resolve() for p in glob.glob(
                    str(Path(sys.prefix) / "lib/python*/site-packages" / pattern)))
            def warm_library(path):
                remaining = 16 * 1024 * 1024
                with path.open("rb") as stream:
                    while remaining > 0:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
            prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
            prefetch_futures = [prefetch_pool.submit(warm_library, p) for p in paths if p.is_file()]
        if shutil.which("ffmpeg") is None:
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "--no-install-recommends", "-y", "-qq", "ffmpeg"], check=True)
        source = root / ("input.mp4" if cfg["task"] == "compress" else "input.wav")
        def download():
            with urllib.request.urlopen(cfg["input_url"], timeout=180) as response, source.open("wb") as out:
                shutil.copyfileobj(response, out)
        measured("input_download", download)
        if cfg["task"] == "compress":
            output = root / "video.mp4"
            duration = str(cfg["duration_ms"] / 1000)
            from encoder_progress import run_encoder
            preset,cq=("p7","28") if cfg.get("compression_profile","smallest")=="smallest" else ("p5","26")
            last_publish=[0.0]
            def encode_progress(message):
                percent=int(re.search(r"(\d+)% encoded",message)[1])
                if time.monotonic()-last_publish[0]>=3 or percent==99:
                    report["compression_percent"]=percent
                    publish("nvenc_encode");last_publish[0]=time.monotonic()
            def encode():
                ok,error=run_encoder([
                    "ffmpeg", "-v", "error", "-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                    "-c:v", "h264_nvenc", "-preset", preset, "-rc", "vbr", "-cq", cq, "-b:v", "0",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-ac", "1",
                    "-t", duration, "-movflags", "+faststart", str(output)],
                    timeout=20*60,progress=encode_progress,duration=float(duration))
                if not ok:raise RuntimeError("NVENC GPU encoding failed: "+error[-400:])
            measured("nvenc_encode",encode)
            put(cfg["video_url"], output.read_bytes())
            report["artifacts"] = ["video.mp4"]
            report["encoder"] = f"h264_nvenc {preset} VBR CQ{cq}"
        else:
            installer = lambda: subprocess.run([
                sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "--upgrade-strategy", "only-if-needed", "whisperx==3.8.2", "transformers==4.57.6",
                "demucs==4.0.1", "edge-tts==7.3.1", "faster-whisper==1.2.1", "pyannote.audio==4.0.4",
                "torch==2.8.0", "torchaudio==2.8.0", "nest-asyncio", "deep-translator",
                "soundfile", "pydub", "numpy", "tqdm", "requests"], check=True)
            if Path("/opt/sonitranslate-preinstalled.json").exists():
                report["preinstalled"] = True
                report["metrics"]["dependencies"] = 0.0
            else:
                measured("dependencies", installer)
            if prefetch_pool is not None:
                wait_started = time.perf_counter()
                concurrent.futures.wait(prefetch_futures, timeout=0)
                report["metrics"]["prefetch_wait"] = time.perf_counter() - wait_started
                report["prefetch"] = {"libraries": len(prefetch_futures),
                    "completed": sum(f.done() and f.exception() is None for f in prefetch_futures),
                    "overlapped_with_setup": True, "max_bytes_per_library": 16 * 1024 * 1024}
                prefetch_pool.shutdown(wait=False)
            def load_runtime():
                import torch
                torch.set_num_threads(4)
                assert torch.cuda.is_available(), "CUDA not available"
                from translate_audio import transcribe, separate_vocals
                return transcribe, separate_vocals
            transcribe, separate_vocals = measured("runtime_imports", load_runtime)
            from importlib.metadata import version
            report["software_versions"] = {name: version(name) for name in
                ("torch", "torchaudio", "whisperx", "faster-whisper", "pyannote.audio", "transformers", "demucs")}
            artifacts = []
            if cfg["transcribe"]:
                result = measured("transcription", lambda: transcribe(
                    str(source), source_lang=cfg["source_lang"], model_name=cfg["model"], device="cuda"))
                put(cfg["transcript_url"], json.dumps(result, default=lambda value: value.item()).encode())
                artifacts.append("transcript.json")
            if cfg["separate"]:
                bg = measured("voice_separation", lambda: separate_vocals(str(source), str(root), device="cuda"))
                if Path(bg).resolve() == source.resolve():
                    raise RuntimeError("GPU vocal separation returned the original audio")
                put(cfg["background_url"], Path(bg).read_bytes())
                artifacts.append("background.wav")
            report["artifacts"] = artifacts
            report["model"] = cfg["model"]
            import translate_audio as runtime
            report["model_cache"] = {name: getattr(runtime, name).cache_info()._asdict()
                for name in ("_warm_whisper", "_warm_align", "_warm_demucs")}
        report.update(status="complete", elapsed_seconds=time.time() - report["started_epoch"])
        publish("complete")
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__,
                      error_message=re.sub(r"https?://\S+", "[URL]", str(error))[:800])
        try:
            publish("failed")
        finally:
            raise


if __name__ == "__main__":
    main(sys.argv[1])
