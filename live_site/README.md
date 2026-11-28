# Prepared production application

This directory captures the deployed FastAPI application as the source of truth for the GPU integration. The older repository-root scripts remain the legacy prototype; do not overwrite production with them.

Runtime baseline: Python 3.12, WhisperX 3.8.2, Torch/Torchaudio 2.8.0, Faster Whisper 1.2.1, Transformers 4.57.6, Pyannote Audio 4.0.4 and Edge TTS 7.3.1. Preserve the existing production environment and external secrets. `requirements-gpu.txt` adds the broker SDK only.

The proposed cloud permission scope, protected credential handling, release/rollback procedure and actual-GPU acceptance checks are in `../live_gpu/README.md`. GPU activation and new speed measurements remain pending explicit cloud-setup approval.

Checks performed before that approval: GPU broker/client lifecycle tests; actual short-audio rendering, exact PCM duration and speed-cap tests; bounded speech/missing-audio and Russian word-preserving retry tests; production-runtime authentication/CSRF/session/download checks; staged production import reporting 22 languages; JavaScript syntax check. Real CUDA/NVENC and full-course GPU results must still be verified after provisioning.

Run focused tests using the existing production-compatible environment:

```
PYTHONPATH=live_site python -m unittest discover -s live_gpu -p 'test_*.py' -v
PYTHONPATH=live_site python -m unittest discover -s live_site/tests -p 'test_*.py' -v
node --check live_site/webapp/static/app.js
```

Security tests need httpx as a test-only dependency. Credentials, job databases, uploads, outputs, model caches, private QA evidence and generated media are not included here.
