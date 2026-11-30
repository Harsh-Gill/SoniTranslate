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

## Translation interface restored — 30 November 2026 (Hong Kong)

The user deferred the content workspace. The original translation/compression interface and routes from commit `5466daa` are restored. Content routes, frontend and startup registration are removed. Existing content tables are retained, untouched and inactive, so this UI rollback does not delete saved material. Existing translation jobs, uploads, downloads and private settings are preserved.

The latest finite GPU rental system remains deployed: preinstalled workers, warm reuse, automatic shutdown, the $20 monthly compute estimate guard and the native-shutdown accounting fallback. The completed-compression download guard remains deployed. No paid pipeline rerun is needed for this interface-only restoration; prior full-course evidence is unchanged. Closure checks: JavaScript syntax, isolated authentication/download security tests, an idle-window source deployment and authenticated live UI/API checks.

Restoration acceptance: 5/5 security tests and JavaScript syntax passed; the live original interface, 22 languages, existing job listing, authenticated attachment download and removed content route (404) passed. The deployed broker matched source byte-for-byte, warm reuse and the $20 guard remained enabled, and the live app GPU configuration remained enabled. Existing job counts were preserved across restart.

## Combined upload and compact jobs table — 30 November 2026 (Hong Kong)

The ordinary form now submits one **Translate & compress** job: all 22 target languages, existing male/base/Gemini/MP3/vocal-removal UI defaults and Smallest file source compression. One upload is reused for both tasks. The delivered archive contains translated audio/SRT plus the compressed source media; this does not create 22 dubbed MP4 copies. The collapsed Advanced settings retain language, voice, transcription, output, compression and translation-only/compression-only overrides. `/api/jobs` defaults omitted target languages to `all`, workflow to `both`, and compression profile to `smallest`; `/api/optimise` also defaults to `smallest`. Existing records retain their original modes/profiles.

Combined jobs retain their translation GPU metrics. After translation, CPU compression runs with the selected profile before the job is marked complete. The encoder writes into a private temporary subdirectory and publishes the completed source atomically, so incomplete MP4s are not downloadable. Partial outcomes retain available deliverables and report partial/failed status rather than claiming both steps succeeded. Existing finite GPU rental/warm-reuse/accounting configuration is unchanged.

Jobs use a compact, searchable and status-filtered table with ten records per page, ZIP/direct downloads and expandable language file lists. Pagination resets safely when the current last page disappears. Naive server timestamps are interpreted as UTC before local display. Long filenames are clamped; narrow views hide the creation-date column. Submitted jobs run on the server; the obsolete close-tab warning was removed.

Acceptance: JavaScript syntax and diff checks passed; five isolated security tests passed, including new assertions for default combined uploads, all configured languages, smallest profile, atomic publication, temporary cleanup and partial failure retention. Browser checks confirmed all 22 selections, default combined/smallest options, collapsed Advanced, table rendering, search, next/previous pages and per-language downloads. Existing job counts were preserved during the idle-window deployment. Pipeline components reuse the prior full-course acceptance; no additional paid full-course benchmark was performed for this UI/orchestration release. Private screenshots and deployment backups remain outside Git.

Table readability follow-up, 30 November: added Expand table / Close expanded table (Escape also closes), with all five columns fitted to the available expanded width. Column headings are File name, Operation, Status and progress, Submitted, and Downloads & actions. Headers stay visible inside the scrollable table. Filenames/progress are no longer clamped. Every job has expandable details with full filename, timestamp, job ID, complete progress, language outcomes and available download links. Browser checks confirmed expansion, full details and all visible headings in the fitted view; JavaScript syntax and diff checks passed. Only static files were deployed, with backups and no service restart.

## Multiple-video upload and visible operation choices — 30 November 2026

Translate and Compress are now separate visible checkboxes, both selected initially. Users can select/drop up to 20 videos in one batch; each gets a separate ordinary job with the same captured settings. Chunk uploads run one file at a time with batch/file progress. Accepted videos are removed from the selection; a failure leaves the unsubmitted remainder selected for retry. After an ambiguous network failure, inspect the jobs table before retrying. Custom SRTs require one selected video so a transcript cannot accidentally be applied to unrelated courses; the transcript can be removed in Advanced. Keep the page open while uploads run; accepted server jobs do not depend on the tab staying open.

A two-worker job executor replaces unbounded per-job threads. Admission is capped at 20 queued/processing jobs across the app, including existing jobs; the shared six-language pool, one-rental GPU broker, warm reuse, shutdown limits and monthly guard remain unchanged. The queue is process-local: existing startup recovery marks interrupted queued/processing records failed after a restart; this release does not promise restart-resumable jobs.

Acceptance: five isolated security tests passed, including multiple independent admissions, executor submission and rejection at the 20-job limit, plus existing auth/download/combined-job assertions. JavaScript syntax, Python compilation and diff checks passed. Actual UI chooser advertised multiple selection; two one-second synthetic videos selected together both completed through CPU Smallest compression with separate download rows and matching duration. Both operation checkboxes were restored checked after verification. No paid GPU translation rerun was needed. Existing job count was preserved across the idle-window source deployment. Private screenshots and fixtures remain outside Git.

## Subtitle readability correction — 30 November 2026

The November fast-batch delivery exposed a segmentation defect: its 20-second grouping condition stopped merges but never split one oversized ASR result. The retained Part 2 transcript had 12 raw segments (11 over 20 seconds), a maximum 35.46-second raw segment, and unchanged grouped boundaries. Translation/TTS exported those chunks as whole captions. Earlier lifeboat files had naturally shorter chunks; neither path enforced readable captions. The later live pipeline's 36 chunks improved granularity but still allowed long cues.

`subtitle_layout.py` now splits translated text into bounded captions before speech generation, independently of the ASR/translation chunk size. It preserves text/numbers/punctuation, wraps conservatively to 42 Unicode code points per line and at most two lines, and plans windows no longer than six seconds. Each target caption is synthesized separately; existing assembly follows actual speech end and retains the 1.5x hard tempo cap. Bounded narration over seven seconds is rejected. Final caption text/time validation runs before publishing audio and again on atomic SRT export. Invalid or overlapping captions fail instead of silently delivering paragraphs. Source SRTs also receive bounded layout; internal timing for these source subdivisions is text-weighted, not a new forced alignment.

Historical SRT-only resegmentation has estimated internal timings. It must not be presented as word-aligned repair of an existing audio track. Existing downloads are unchanged by this release; repair/reprocessing is separate. The preview uses the screenshot's exact 72 Hindi words with newly synthesized Hindi narration, so its eight caption timings follow actual generated clips. The 28.661-second sample's longest caption was 4.307 seconds, maximum two lines/42 code points, with complete text preservation. Matching video frames and a playable sample are kept privately outside Git.

Validation: four layout tests cover single overlong chunks, Hindi/CJK/Burmese/Sinhala text preservation, numbers, overlap/time/line rejection and atomic SRT output. Five audio tests cover existing sample-exact output, speech positions, tempo cap and the new seven-second guard. An offline historical layout check passed on 46 SRT files (621 input cues to 4,966 bounded cues); that check validates formatting/text retention, not precise timing against old speech. The live source-only deployment preserved GPU settings and used an idle window with rollback backups. No fresh 22-language full-course benchmark is claimed.
