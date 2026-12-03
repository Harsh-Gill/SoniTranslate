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

Thai recovery, 30 November: job 81eec19713cf failed because an estimated short-caption slot required 1.57x tempo after correction. The measured speech allocator now redistributes caption slots only within their original narration group, preserving wording, two-line/seven-second bounds and the 1.5x hard cap. Targeted Thai recovery reused its private retained ASR/background artifacts; no GPU was rented. All 19 selected languages are now complete, Thai audio decodes to exactly 267,200ms, its 69 cues validate (maximum 5.453s), and hashes of the other outputs were unchanged. Maximum recorded recovery tempo was 1.432x. Public Thai SRT and rebuilt ZIP downloads passed. The live release also retries only failed recoverable languages once using shared preprocessing, displays safe per-language reasons, and records compression duration change. Five route/security tests (including retry isolation) and six subtitle-layout tests passed. Temporary private evidence is outside Git.

## Row-level failed-only retry and workflow stages — 30 November 2026

Each terminal failed/partial row now exposes Retry failed only. The authenticated/CSRF-protected endpoint atomically claims the row and rejects duplicate clicks/running rows; it queues only failed or missing translations and retries compression only if that step is incomplete. Successful language files and completed compressed media remain unchanged. Failed jobs retain private preprocessing artifacts for reuse; successful jobs clear them. Cached metadata older than seven days is not reused; a later retry can rerun preprocessing when it is unavailable. Cache files are private job data, excluded from Git. Deleting an inactive job also clears its cache; active job deletion is blocked.

Operation labels explicitly distinguish Translation only, Compression only and Translation + compression. Named stages show queued, transcription/vocal separation, translation/speech generation, failed-language retry, compression and final outcome. Compression completion/result is stored independently so a language retry retains its result. Historical compression rows are backfilled from existing results at migration.

Focused acceptance: five security/route tests include failed-only selection, completed-compression preservation and duplicate request rejection; one private-cache test verifies moved media reloads and cleanup does not remove the original upload. JavaScript syntax and Python compilation passed. Live browser checks confirmed Retry failed only on partial rows and explicit stages on five newly queued full-course runs. The separate five-video acceptance run uses the exact 19-language settings from job 81eec19713cf and will be reported with its final output validation; no benchmark completion is implied by this feature release.

## Measured segment regeneration and detailed progress — 30 November 2026

After initial natural-rate speech synthesis, measured clip durations drive up to three correction passes. Each pass rephrases only overlong captions, regenerates only the changed clips, remeasures them and reallocates timing within the original narration window. Success stops the loop immediately. Later passes ask for more timing headroom; the maritime prompt still requires every fact, warning, number and negation. Existing successful clips are preserved. The final 1.5x/seven-second checks remain the last guard when complete meaning cannot fit; speech is never truncated or silently sped beyond the limit. No exact speech duration is claimed before synthesis.

The row progress display separates translation from compression. Translation shows completed count, running language names with their current text/speech/regeneration/assembly stage, expandable completed/waiting names and explicit languages needing retry. The backend records languages when they actually enter the shared executor, rather than presenting queued tasks as running. Compression exposes FFmpeg's encoded timestamp as a percentage capped at 99 until publication/validation succeeds; validation remains visible as a separate message. Successful completion is 100%. Older in-flight jobs use their existing scheduling labels until the new worker release starts.

Focused checks: three regeneration tests exercise multi-pass measured recovery, preserving successful audio and bounded impossible fits. Two real FFmpeg tests check progress/validation and timeout cleanup. Five route/security tests cover progress persistence, actual running language lifecycle, existing failed-only recovery and duplicate claims. JavaScript syntax, Python compilation and whitespace checks pass. Full five-course baseline and post-deployment recovery acceptance are recorded separately; this source commit alone does not claim live deployment or benchmark completion.

## GPU-only video processing — 30 November 2026 (supersedes CPU compression above)

At the user's explicit request, heavy preprocessing and video compression now require the private GPU broker. Both compression presets use NVIDIA NVENC: default smallest uses H.264 p7 VBR CQ28; fast uses p5 VBR CQ26. The prior local libx264 encoder path is removed. A missing/failed GPU result fails the step with its available translations retained; there is no silent CPU fallback. These presets are different encoders from historical CPU files, so identical byte size is not promised. The existing original-if-smaller guard, duration checks, private atomic publication, $20 monthly GPU guard, finite rental lifetime and automatic termination remain.

GPU encoding timestamp progress is published by the worker and shown in the compression progress bar. The worker logs its actual GPU/encoder and task. Job coordination, uploads, speech API requests, audio mixing/encoding and packaging still require ordinary CPU work; "GPU-only" means the heavy transcription/separation and video encoder, not an impossible zero-CPU process. Source-only uploads with no preprocessing requested do not rent a GPU unnecessarily.

The five-video acceptance was interrupted to stop CPU compression as requested. Completed translations are preserved and only unfinished languages/compression are resumed under this release. Interrupted CPU time must be reported separately from resumed GPU processing. Focused acceptance: 18 GPU client/broker tests and three encoding-progress tests pass, including missing-GPU and invalid-profile rejection and proof that video cannot fall back to CPU. Full real GPU acceptance is recorded after recovery completes.


## Additional speech recovery and narrow progress layout — 30 November 2026

Last-attempt short-chunk speech recovery now applies to every language with at least four words, including Hindi. It retains every word and the chosen voice. Existing request timeouts, speech concurrency and GPU rental settings are unchanged. The user declined paid startup acceleration; it was never enabled and its proposed source/accounting changes were removed. The current per-rental setup, $20 monthly compute guard and finite warm reuse remain.

The expanded table retains readable column widths with horizontal scrolling instead of squeezing into narrow panels. Running languages are not simultaneously shown as needing retry; active remaining recovery is labelled Recovery pending. Completed/waiting language names are expandable, both scroll positions survive polling, and the banner counts jobs rather than calling compression jobs translations. Browser observation confirmed fixed widths of 280/160/360/130/160/155/200px in a 529px panel.

A measured timing fallback can also borrow nearby unused narration time before another rephrase: starts and ends stay within one second of the planned caption boundary, captions remain under seven seconds, no overlap is introduced and audio cannot pass the video end. This preserves complete wording for short translated phrases that cannot be shortened enough. If the bounded timeline is infeasible it returns the original plan and proceeds to measured regeneration/final guards. Six fitting tests cover multi-pass clip isolation, unchanged valid speech, bounded impossible fits, following/preceding spare time and dense timelines that must not drift. These arithmetic timing changes introduce no rental/initialization fee.

When a measured narration clip itself would exceed the seven-second caption bound even at 1.5x, the fitter first bisects its text at word/grapheme boundaries and regenerates only those new child clips (at most two subdivision passes). It preserves the full text and the original narration-group timing budget, then reallocates using the children's actual durations. This avoids asking AI to remove meaningful content merely because a character-based caption estimate was too coarse. A seventh fitting test exercises an eleven-second natural clip, checks unchanged text/valid bounded captions, and proves an already-valid neighbouring audio file is retained without an AI rephrase.

## Restart recovery and per-video source subtitles — 2 December 2026

A service restart at 06:31 UTC interrupted two running translations and four queued uploads. The old startup routine marked all six failed and left queued stages stale. Startup now preserves queued work and resumes interrupted jobs using completed-language/cache records. Retry includes every unfinished target, including languages not yet attempted; an outer worker exception becomes an actionable terminal state instead of an abandoned Future.

Public filenames, attachment headers and ZIP entries omit the matching internal job prefix and known historical benchmark labels, preserving user underscores and existing storage URLs. IDs remain in expanded details. Each selected video can attach/remove its own optional source SRT outside Advanced. Multiple SRTs auto-match only unique identical basenames; ambiguous/unmatched files require explicit per-video attachment. Compression-only ignores attached transcripts. Existing source-SRT transcription bypass is reused.

Focused acceptance: six route/security tests including restart queue recovery, completed-language preservation, independent per-video SRT persistence and clean filenames; JavaScript syntax and whitespace checks. Full translation performance evidence is unchanged; these checks do not claim provider infallibility.

Live acceptance: deployed with rollback copies after confirming zero active jobs. Authenticated checks passed for all seven existing compressed-file display and Content-Disposition names. The three reported interrupted jobs retain their original language settings and now show the restart reason with a failed stage. Browser checks selected two videos, auto-matched two SRTs supplied in reverse order, removed only one attachment and manually reattached it. No synthetic media was submitted and no paid translation rerun was launched for this interface/restart fix. Historical failed jobs remain available for explicit failed-only retry.

Forced-interruption regression: a real child process ran the production startup, SQLite job queue, media executor and translation scheduler with deterministic media/provider fixtures. It was killed with two active jobs and a third queued. A new process recovered all three, generated only unfinished languages and preserved existing Hindi audio, completed compression and uploaded sources byte for byte. This is an isolated process-crash regression, not a live GPU/provider interruption benchmark. Run `python -m unittest discover -s live_site/tests -p test_restart_recovery.py -v`.

## Seven-video live acceptance — 2 December 2026

Seven fresh uploads completed translation into all 22 languages and smallest GPU compression in 1h49m29s including uploads and queue time. Mean processing was 28m26s; mean initial queue wait was 39m31s. All 154 audio/SRT pairs and seven compressed videos passed duration, subtitle and decode checks. One Romanian initial attempt recovered automatically; 42 other completed files stayed byte-identical. No restart or OOM kill occurred, and GPU rentals shut down automatically. See [the measured scope and limitations](../live_gpu/SEVEN_VIDEO_LIVE_2026-12-02.md), including current storage capacity.

## Shared GPU stage queue — 2 December 2026

Uploads now enter one serial GPU-stage lane. Each video completes source preprocessing and atomic source compression together, then hands its cached source to the separate two-worker translation lane. The GPU immediately advances to the next uploaded video even while earlier translations/speech are running. This removes the dependency that held queued GPU work behind complete 22-language jobs and avoids renting again merely to compress the same source afterward. Source compression is independent of translated audio, so moving it earlier preserves the requested output.

Prepared sources, compression outcomes and the waiting-for-translation stage persist in SQLite/cache for startup recovery. Translation consumes the staged source and does not repeat completed compression or rent outside the GPU lane. Cached failed-language retries bypass the GPU; failed compression retries only compression, and preprocessing failure preserves any successful compression. Audio-only compression remains ordinary audio encoding; video compression/preprocessing keep mandatory GPU behavior.

The UI distinguishes GPU steps completed / waiting for translation. Overall processing time uses the first persisted start timestamp, and GPU queue timing is recorded as a separate metric stage. The broker's one-active-GPU limit, warm idle expiry, 25-minute hard rental lifetime, assignment cutoff and $20 monthly compute guard are unchanged. A long batch can roll onto another rental at its lifetime limit; this does not create a permanently running GPU.

Focused checks cover four real-executor scheduler cases, six security/route cases, and killed-process recovery with prepared jobs waiting for translation. Provider operations in these tests are deterministic fixtures. JavaScript syntax and Python compilation pass. Live acceptance is recorded after deployment; the older seven-course timing remains the baseline, not a measurement of this new scheduler.

Live stage-queue acceptance: two 25.821-second clips, all 22 languages each plus smallest GPU compression, completed in **13m53s including admission/uploads**. All four GPU tasks used one T4; the final three reused it warm. GPU preprocessing took 11m13s on the first cold task and 21s on the second warm task. Translation overlapped the next video's GPU stage by 45 seconds. One Vietnamese attempt recovered automatically. All 44 delivered audio/SRT pairs passed exact duration, readability and speed-cap checks; both compressed videos decoded within one frame of the source duration. Both authenticated 46-file ZIP downloads passed CRC/name checks. The GPU terminated automatically and its worker volume was deleted.

Validation also caught a 29 ms overhang in the first clip's English source SRT. Source exports now receive the actual video duration, clamp a crossing boundary without dropping text, and reject wholly out-of-range cues. A regression test covers the edge. The affected fixture's source SRT was corrected atomically, preserving text and all other 45 files byte for byte. Corrected outputs passed validation; no completed translation or GPU stage was regenerated. Eighteen focused tests pass (four scheduler, six security/route, one killed-process recovery, seven subtitle checks). There was one external status-monitor read timeout; origin health was 35 ms and jobs continued; final HTTP downloads passed.

Acceptance: **4/4** — serialized GPU handoff with parallel translation, selective failure/restart recovery, media/download validation, idle deployment and scoped GPU cleanup. These short clips prove queue/reuse behavior; the seven full-course batch has not been re-timed under the new scheduler. Long batches retain the existing rental lifetime rollover, one-active-GPU limit and $20 compute guard. Private clips, IDs, metrics and receipts stay outside Git.

3 December recovery release: fixed-gender narration now has bounded same-gender
voice recovery. Native voices are preferred; Hindi and Vietnamese can use the
explicitly language-capable Brian/Emma multilingual voices when their native
voice is unavailable. No cross-gender or ordinary English substitution is allowed.
Recovery records requested and actual voices in metrics. The speech client is
pinned to 7.4.2 for early-close retries and incomplete-audio detection.

GPU prepare now places a 330-second upload hold on an existing idle warm worker.
This covers the observed 82-second upload gap without launching a worker early.
The normal idle timeout, hard rental lifetime, one-GPU limit and monthly budget
remain in force. Abandoned uploads release their hold by expiry.
Focused acceptance: 25 broker/client/worker/speech tests pass, including fixed-male
Hindi fallback and idle-worker upload hold expiry. Live deployment and failed-only
course recovery are checked separately; a full new GPU benchmark is not implied.

Live acceptance, 3 December: production source hash matched the pushed recovery
source and the speech client is 7.4.2. Twelve applicable speech reliability checks
passed in the production runtime. One older isolated job-worker fixture remains
stale after the scheduler refactor (_process_job is absent from its extracted
namespace); it is excluded from that speech-check count, not reported as passing.
The 25 focused broker/client/worker/recovery checks also passed locally.

The previously partial RoRo course completed 17/17 after a Hindi-only retry in
150.77 seconds. Its decoded Hindi audio and original video both measured 443,600
ms; all 103 SRT cues passed bounded layout/timing validation. Thirty-four existing
media/subtitle outputs retained modification times preceding the retry. No GPU
request occurred in this retry. The native male voice recovered on this attempt,
so this is not a full-course test of the alternate voice. A separate real Hindi
sentence succeeded with Brian multilingual male in 4.4 seconds, and deterministic
coverage forces the fixed-male fallback. The other reported free-fall job was
already 16/16 complete and was not rerun.

The GPU broker code hash and new worker bundle were verified after deployment;
all environment settings except the worker bundle key were preserved, including
the $20 monthly guard. The upload-hold path has focused broker/worker tests but
has not yet been measured in a fresh live GPU rental. No new rental was launched
for this release acceptance. Existing hosting/API/storage costs are not zeroed by
that statement.

The [3 December live speed and integrity experiment](../live_gpu/LIVE_SPEED_INTEGRITY_2026-12-03.md)
completed two full 22-language courses through the public API. Both ZIPs and all
44 audio/SRT pairs passed technical validation. The report distinguishes the
25m51s production-load batch from 44-second warm GPU preprocessing, records shared
rental cleanup/cost, and leaves the isolated upload-pause control inconclusive.
