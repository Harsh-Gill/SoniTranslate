# Live production application

This directory captures the deployed FastAPI application as the source of truth for the GPU integration. The older repository-root scripts remain the legacy prototype; do not overwrite production with them.

Runtime baseline: Python 3.12, WhisperX 3.8.2, Torch/Torchaudio 2.8.0, Faster Whisper 1.2.1, Transformers 4.57.6, Pyannote Audio 4.0.4 and Edge TTS 7.3.1. Preserve the existing production environment and external secrets. `requirements-gpu.txt` adds the broker SDK only.

The protected credential handling, release/rollback procedure and cloud scope are in `../live_gpu/README.md`. The integration is deployed. On 2026-11-28 the finite GPU acceptance checklist reached **5/5**: actual CUDA and NVENC, 44 delivered translated audio/SRT pairs across two full courses including targeted recovery, exact decoded duration, hard tempo cap, ordinary authenticated downloads, and confirmed rental cleanup. See `../live_gpu/BENCHMARKS_2026-11-28.md` for the measured scope and limitations.

GPU transcription and vocal separation are enabled. Fast video compression defaults to CPU veryfast/CRF26 after full cold NVENC benchmarks produced much larger files and worse latency for the shorter course. Optional NVENC requires `gpu_compression: true` in the private GPU configuration. Smallest remains CPU veryslow/CRF28.

Speech generation preserves the selected gender. Missing native responses can retry in a private stateless CPU Lambda. Sinhala uses explicit Sri Lankan locale/script instructions and Gemini 3.1 Flash-Lite; obvious wrong-script responses are rejected before speech generation. Bengali/Sinhala bounded chunk recovery retains all words and numbers. The observed wrong-language Sinhala response was never delivered as successful narration.

Focused evidence comprises 47 tests across broker/client/relay/script behavior, actual audio rendering and duration/cap checks, speech reliability, and production-runtime authentication/CSRF/session/download checks. The unchanged JavaScript syntax and staged 22-language startup checks passed. Passing tests were reused; only failures and changed paths were retested.

Run focused tests using the existing production-compatible environment:

```
PYTHONPATH=live_site python -m unittest discover -s live_gpu -p 'test_*.py' -v
PYTHONPATH=live_site python -m unittest discover -s live_site/tests -p 'test_*.py' -v
node --check live_site/webapp/static/app.js
```

Security tests need httpx as a test-only dependency. Credentials, job databases, uploads, outputs, model caches, private QA evidence and generated media are not included here.
