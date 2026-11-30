"""Private, invoke-only AWS broker client. Never silently falls back from GPU to CPU."""
import json
import os
from pathlib import Path
import time
import uuid

import requests

from job_metrics import emit


class GpuUnavailable(RuntimeError):
    pass


def configuration():
    path = Path(os.environ.get("SONITRANSLATE_GPU_CONFIG", "/etc/sonitranslate/gpu.json"))
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    return value if value.get("enabled") else None


class GpuClient:
    def __init__(self, config, progress=None, invoke=None, sleep=time.sleep, clock=time.monotonic):
        self.config, self.progress = config, progress or (lambda message: None)
        self.sleep, self.clock = sleep, clock
        if invoke is None:
            import boto3
            from botocore.config import Config
            client = boto3.client("lambda", region_name=config["region"],
                aws_access_key_id=config["aws_access_key_id"],
                aws_secret_access_key=config["aws_secret_access_key"],
                config=Config(connect_timeout=10, read_timeout=70, retries={"max_attempts": 3, "mode": "standard"}))
            invoke = client.invoke
        self.invoke = invoke

    def call(self, op, token, **fields):
        for attempt in range(6):
            try:
                response = self.invoke(FunctionName=self.config["function"], InvocationType="RequestResponse",
                    Payload=json.dumps({"op": op, "token": token, **fields}).encode())
                body = json.loads(response["Payload"].read())
                if response.get("FunctionError"):
                    if body.get("errorMessage") == "Monthly GPU budget exhausted":
                        raise GpuUnavailable("Monthly GPU rental budget reached")
                    raise GpuUnavailable("GPU control plane rejected operation (" + str(body.get("errorType", "error")) + ")")
                return body
            except Exception as error:
                code = getattr(error, "response", {}).get("Error", {}).get("Code")
                if code != "TooManyRequestsException" or attempt == 5:
                    raise
                self.sleep(1 + attempt)

    def close(self, token):
        for _ in range(60):
            result = self.call("close", token)
            if result["terminated"] or result.get("compute_stopped") or result.get("warm_released"):
                emit("gpu_cleanup", **result)
                return result
            self.sleep(2)
        raise GpuUnavailable("GPU termination has not been confirmed; expiry guard remains active")

    def run(self, source, folder, options):
        source, folder = Path(source), Path(folder)
        token = uuid.uuid4().hex
        start = self.clock()
        result = None
        prepared = False
        emit("gpu_requested", task=options["task"], input_bytes=source.stat().st_size)
        try:
            self.progress("Uploading source to private GPU storage...")
            info = self.call("prepare", token, options=options)
            prepared = True
            with source.open("rb") as stream:
                response = requests.put(info["upload_url"], data=stream, timeout=(15, 300))
            response.raise_for_status()
            emit("gpu_input_uploaded", elapsed_seconds=self.clock() - start, bytes=source.stat().st_size)
            deadline = start + 40 * 60
            while self.clock() < deadline:
                launched = self.call("launch", token)
                if launched["status"] == "launched":
                    break
                self.progress("Waiting for the GPU processing slot...")
                self.sleep(5)
            else:
                raise GpuUnavailable("GPU queue deadline exceeded")
            emit("gpu_launch_accepted", elapsed_seconds=self.clock() - start, instance_id=launched.get("instance_id"), warm_reused=launched.get("warm_reused", False))
            self.progress("Starting temporary GPU worker...")
            last = None
            last_percent = None
            while self.clock() < deadline:
                result = self.call("poll", token)
                stage = result.get("stage", "booting")
                if stage != last:
                    labels = {"booting": "Starting temporary GPU worker...", "gpu_ready": "GPU is ready...",
                              "dependencies": "Preparing GPU software...", "input_download": "Loading source on GPU...",
                              "transcription": "Transcribing speech on GPU...", "voice_separation": "Separating vocals on GPU...",
                              "nvenc_encode": "Compressing video on GPU..."}
                    self.progress(labels.get(stage, "Processing on GPU..."))
                    emit("gpu_stage", stage=stage, elapsed_seconds=self.clock() - start)
                    last = stage
                percent=result.get("compression_percent")
                if options["task"]=="compress" and isinstance(percent,(int,float)) and percent!=last_percent:
                    self.progress(f"Compressing source media on GPU · {max(0,min(99,int(percent)))}% encoded")
                    last_percent=percent
                if result.get("status") == "failed":
                    raise GpuUnavailable("GPU worker failed (" + result.get("error_type", "unknown error") + ")")
                if result.get("status") == "complete":
                    if not result.get("gpu"):
                        raise GpuUnavailable("Worker did not report a GPU device")
                    artifacts = result.get("result_urls", {})
                    expected = ({"video.mp4"} if options["task"] == "compress" else
                                ({"transcript.json"} if options["transcribe"] else set()) |
                                ({"background.wav"} if options["separate"] else set()))
                    if set(artifacts) != expected:
                        raise GpuUnavailable("GPU result artifacts do not match the request")
                    for name, url in artifacts.items():
                        target = folder / name
                        temporary = target.with_suffix(target.suffix + ".download")
                        total = 0
                        try:
                            with requests.get(url, stream=True, timeout=(15, 300)) as download:
                                download.raise_for_status()
                                with temporary.open("wb") as out:
                                    for chunk in download.iter_content(1024 * 1024):
                                        total += len(chunk)
                                        if total > 2 * 1024 ** 3:
                                            raise GpuUnavailable("GPU result exceeds the result size limit")
                                        out.write(chunk)
                            if not total:
                                raise GpuUnavailable("GPU returned an empty artifact")
                            temporary.replace(target)
                        finally:
                            temporary.unlink(missing_ok=True)
                    emit("gpu_worker_complete", gpu=result["gpu"], task=options["task"], encoder=result.get("encoder"), metrics=result.get("metrics", {}),
                         preinstalled=result.get("preinstalled", False), model_cache=result.get("model_cache", {}),
                         elapsed_seconds=self.clock() - start)
                    break
                if result.get("instance_state") == "terminated":
                    raise GpuUnavailable("GPU worker terminated before publishing results")
                self.sleep(5)
            else:
                raise GpuUnavailable("GPU processing deadline exceeded")
        finally:
            if prepared:
                self.progress("Releasing temporary GPU worker...")
                cleanup = self.close(token)
                if result is not None:
                    result["lease"] = cleanup
        if result is None or result.get("status") != "complete":
            raise GpuUnavailable("GPU processing did not complete")
        result["adapter_elapsed_seconds"] = self.clock() - start
        return result


def preprocess(audio, folder, model, source_lang, transcribe, separate, duration_ms, progress=None):
    config = configuration()
    if not (transcribe or separate):
        return None
    if config is None:
        raise GpuUnavailable("GPU preprocessing is required; CPU fallback is disabled")
    return GpuClient(config, progress).run(audio, folder, {"task": "preprocess", "model": model,
        "source_lang": source_lang, "transcribe": transcribe, "separate": separate, "duration_ms": duration_ms})


def compress(source, folder, duration_ms, progress=None, profile="smallest"):
    config = configuration()
    if config is None:
        raise GpuUnavailable("GPU compression is required; CPU fallback is disabled")
    if profile not in ("smallest", "fast"):
        raise ValueError("Unsupported GPU compression profile")
    return GpuClient(config, progress).run(source, folder, {"task": "compress", "model": "base",
        "source_lang": None, "transcribe": False, "separate": False, "duration_ms": duration_ms,
        "compression_profile": profile})


def synthesize_speech(text, voice, rate="+0%"):
    """Retry a missing Edge response in the private CPU relay, preserving voice."""
    import base64
    config = configuration()
    if not config or not config.get("tts_function"):
        return None
    config = dict(config, function=config["tts_function"])
    start = time.monotonic()
    try:
        result = GpuClient(config).call("speech", uuid.uuid4().hex,
            text=text, voice=voice, rate=rate)
        if result.get("error_type"):
            error = GpuUnavailable("Speech relay failed (" + result["error_type"] + ")")
            error.provider_error_type = result["error_type"]
            raise error
        if result.get("voice") != voice:
            raise GpuUnavailable("Speech relay returned an unexpected voice")
        data = base64.b64decode(result["audio_base64"], validate=True)
        if not 100 <= len(data) <= 3 * 1024 * 1024:
            raise GpuUnavailable("Speech relay returned an invalid audio size")
        emit("speech_relay", voice=voice, audio_bytes=len(data), outcome="returned",
             elapsed_seconds=time.monotonic()-start)
        return data
    except Exception as error:
        emit("speech_relay", voice=voice, outcome="raised", error_type=type(error).__name__,
             provider_error_type=getattr(error, "provider_error_type", None),
             elapsed_seconds=time.monotonic()-start)
        raise
