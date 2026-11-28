# Live application upgrade proposal

This is a reviewed integration plan, not a production deployment. The optional cloud runner does not replace the existing web app.

## Verified baseline and correction

The deployed app was inspected read-only on 28 November 2026. It already has six language workers, six LLM slots, twelve global speech slots, three speech slots per language and a 1.5x fitting limit. It preprocesses each source once. A previous sequential-app description used a stale local checkout; it is not a valid production comparison.

The current host has two CPU cores and about 8 GB RAM. Its 19 targets exclude the newly requested Bengali, Sinhala and Polish. Translation jobs offer MP3/WAV/OGG. Video compression is a separate optimise-only workflow using H.264 veryslow CRF28. Audio optimisation targets 64 kbps mono MP3; the translation postprocess currently runs it when MP3 is selected and background volume is positive.

The default Gemini translation model is 2.5 Flash-Lite, with 3.1 Flash-Lite used for selected languages, corrections or fallback. Evaluate the configured aliases against current provider availability before rollout; do not replace a production model just because an experimental runner used a different model.

## Backend integration

1. Capture the actual deployed backend and UI as the source of truth in a scoped branch. Exclude service keys, credentials, SQLite databases, uploads, outputs and raw private evidence. Preserve authentication, CSRF, file validation and job ownership.
2. Capture native Gemini `usageMetadata` or OpenAI-compatible `usage` before parsing model output. Record actual model, cached tokens, thinking tokens, charged retries and stage timing. Price from a versioned model-rate registry; distinguish an estimate from a posted invoice. The optional runner now implements the metadata capture, including cache and malformed-response regression checks.
3. Introduce a preprocessing adapter behind a feature flag. The GPU handles source transcription/separation once; language workers reuse the source result. Maintain the existing CPU path and keep mixed speakers, source-language detection and supplied-SRT workflows compatible. The tested English-only worker is not a drop-in replacement for those capabilities.
4. Keep API/TTS work on bounded CPU workers. Do not blindly increase concurrency on the two-core host: separate encoder capacity from network requests, measure memory and record per-stage timing. Use a durable job queue if separating web and processing services.
5. Compress a source video once, then mux each language audio track. Offer a Fast video preset based on the exercised veryfast/CRF26 profile; keep veryslow/CRF28 as the Smallest-files option. Preserve the original-if-smaller guard and A/V duration checks.
6. Add Bengali, Sinhala and Polish to both language metadata and verified voice mappings. Retain the deployed Vietnamese voice recovery rather than importing a macOS-only fallback into Linux.

If processing moves to AWS, use private object storage and account-scoped credentials, not a public ad-hoc relay. Persist service secrets only through a separately reviewed secret-management configuration. The temporary relay used in the batch was explicitly approved and deleted; its creation is not an implicit standing production setup.

## Simpler user interface

Use three primary navigation items: Translate, Jobs and Compress only.

The Translate view has three steps: files, target languages and download bundle. Show a selected-language count, an Edit languages disclosure and an All 22 shortcut. English remains the original. Support multiple files without repeating all settings.

Move source language, voice, optional English SRT attachment, speaker count, background music and compression profile into Advanced. Show speaker count only for matched-speaker mode. Keep model identifiers and service credentials in administrator settings. User-facing quality/speed choices should explain their effect rather than exposing implementation flags.

The Jobs view shows current stage, elapsed time, completed/total languages, recoverable errors, cost provenance and Retry failed only. Do not display a precise ETA until stage history supports it. A single Download action offers video bundles, a compact audio/SRT bundle and individual files, with actual file sizes.

The Compress-only view exposes Fast and Smallest-files profiles. Its result shows original/output size, savings and duration verification. Do not imply that an audio-only translation export also produced a compressed video.

## Finite rollout checklist

- Source snapshot, reversible backup, deployed-source hash guard and idle-job guard.
- Usage accounting tests, no credential/prompt leakage into billing records, and preserved authorization checks.
- Focused adapter smoke tests for English source, supplied SRT and existing voice modes; exercise the three added target mappings without rerunning unrelated completed checks.
- Verify exact decoded MP3 duration, the hard tempo cap and MP4 stream duration for produced formats.
- Test upload, job progress, failed-only retry, downloads and the two compression profiles in the new UI.
- Deploy behind the flag, check ordinary login/jobs/download routes, accept or roll back. Do not interrupt queued or processing translations.

The latest two-course experiment already supplies 44 validated language-pair artifacts. Reuse that evidence for the runner; it does not by itself prove that the live UI/worker integration has been deployed or accepted.

## Live GPU implementation

The implementation under `../live_site/` and `../live_gpu/` is deployed and its five GPU acceptance checks passed on 2026-11-28. Actual full-source CUDA/NVENC runs, 44 delivered translated pairs with targeted recovery, public authenticated downloads, duration/cap checks and terminated rentals are recorded in `../live_gpu/BENCHMARKS_2026-11-28.md`.

GPU preprocessing is on demand; CPU Fast is the default video compression profile based on measured size/latency. The public large-video upload HTTP 413 remains a separate limitation. UI redesign and a dedicated failed-only-retry button above remain proposals; manual target selection and the existing supplied-SRT path were used for recovery.
