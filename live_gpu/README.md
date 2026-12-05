# On-demand GPU release

The application changes are under `live_site/`. The user explicitly approved the scoped AWS setup on 2026-11-28 after disclosure of persistent controller resources and the invoke-only service credential. Deployment and full-course hardware acceptance are tracked separately; source checks alone do not establish production readiness.

## Deployed AWS scope

Deploy in the already selected personal account and Oregon region:

- One private Lambda broker, with no Function URL or public API endpoint. Its reserved concurrency is one.
- One encrypted S3 bucket with public access blocked. Each job uses its own random prefix and signed object URLs. Finished jobs are deleted; abandoned job prefixes have a one-day lifecycle expiration rule.
- One execution role for that broker. It can launch only the selected AMI as `g4dn.xlarge`, tag the temporary resources, describe instances, terminate this service's tagged instances, use its own bucket and write its own logs. The source policy is in `deploy.py`.
- One service IAM user/access key whose AWS permissions are limited to invoking that exact broker and, when deployed, the private speech relay. Store it outside Git and in a restricted configuration file on the existing translation server. The site's personal/admin AWS credentials are never copied to the server.
- One outbound-only security group with no inbound rules or SSH key pair on GPU workers.
- A five-minute EventBridge expiry sweep. Workers also have a 25-minute local shutdown timer, terminate-on-shutdown, and delete-on-termination encrypted EBS volumes.

The broker allows one pending/running/stopped service rental at a time and a $20 monthly GPU rental estimate budget (UTC calendar months). It accepts no instance type, arbitrary command, inbound rule, IAM role or worker URL supplied by the site. The worker receives job-specific signed URLs and no IAM instance role or Gemini/Edge credentials. The broker recovers a missing lease record from resource tags before cleanup; it does not claim termination while an owned instance remains running.

AWS `shutting-down` workers no longer incur instance compute charges and do not block the next rental. Cleanup reports `termination_pending` separately from confirmed termination, retains the artifact prefix until confirmation or its one-day expiration, and continues forced expiry sweeps. See the [AWS lifecycle documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html).

The service access key is durable and must be protected and rotated/revoked by the operator. The GPU instance is temporary; the broker, role, service identity, bucket, security group, expiry rule and logs persist for future runs. Storage, logs, network and Lambda costs are separate from GPU compute. The configured compute-rate estimate is not an invoice.

## Application changes

- CUDA transcription uses the same WhisperX 3.8.2 functions, selected model and alignment logic as the CPU site. Demucs uses the same `htdemucs` separation function. Worker failures do not silently run expensive work back on CPU. Original-audio fallback is rejected for a requested GPU vocal-separation task.
- Existing supplied-SRT, source-language detection, mixed-speaker, WAV and OGG paths remain available. Diarization/gender handling remains in the site pipeline; API translation and Edge speech are not GPU inference.
- Fast video optimisation defaults to CPU veryfast/CRF26. Optional NVENC requires `gpu_compression: true` in private configuration. Cold full-source tests favored CPU Fast for file size and shorter-course latency; Smallest retains CPU veryslow/CRF28. NVENC CQ26 and x264 CRF26 are different quality controls.
- MP3 assembly avoids repeatedly copying the full timeline. Background mixing, duration enforcement and 64 kbps mono output use one final encode. The 1.5x cap and rejection of missing/silent narration remain.
- Bengali, Sinhala and Polish expand the live registry to 22 targets. Russian requests are serialized and have bounded word-preserving chunk recovery. Full-course Russian, Bengali and Sinhala outputs passed targeted recovery.
- The UI reports actual GPU preprocessing/compression after completion, rather than assuming that every phase uses GPU. Only safe compute/timing/cost fields are exposed through the authenticated job API.

## Provision after explicit approval

Use a Python environment with boto3. Verify the account identity first. The command requires the expected account, already-verified GPU AMI and subnet as arguments; no personal identifiers or credentials belong in source control.

```
python live_gpu/deploy.py --account EXPECTED_ACCOUNT --region us-west-2 \
  --subnet VERIFIED_SUBNET --ami VERIFIED_GPU_AMI --output /private/operator/gpu-release
```

Credential output inside the Git checkout is rejected. `host-gpu.json` must be transferred over the existing private administrative connection to `/etc/sonitranslate/gpu.json`, with root ownership, the service group and mode 0640. Use `umask 022` when installing non-secret runtime packages so the service user can read them. Install the GPU client dependency from `live_site/requirements-gpu.txt` into the existing service environment; preserve the existing ML package versions.

Before changing production source: verify no queued/processing jobs, record current source hashes, back up the intended source files and test the staged app against isolated data. Deploy only the reviewed `live_site` files. Preserve the existing secrets, database, media, service configuration and authentication. Restart in the idle window, verify login/languages/jobs/download routes, then run the full-course acceptance below. Restore the source backup and disable GPU configuration if the release fails.

## Finite acceptance — 5/5 accepted on 2026-11-28

1. Verify the invoke-only identity, encrypted/private staging, no worker ingress and cleanup/expiry configuration.
2. Exercise actual CUDA transcription/separation and NVENC. Record GPU name, cold start, dependency/model load, processing, transfers and confirmed termination; mocks are not GPU benchmarks.
3. Process both complete ship-to-ship originals through the updated site in all 22 targets. Retain failures and every charged provider request. Compare the unchanged preprocessing model/functions with the existing full-source CPU evidence. Label the updated full-pipeline result separately because rendering and target coverage also changed.
4. Validate delivered MP3 sample counts, SRT pairs, the hard 1.5x cap, compressed-video stream durations and ordinary authenticated downloads. Report estimates separately from posted billing.
5. Verify no rental remains active, remove temporary benchmark copies, commit/push the accepted source and report actual deployment status. Do not infer readiness from a successful Git push or mocked tests.

The browser now sends media in authenticated 8 MiB chunks, then submits the completed upload ID to translation or optimisation. This avoids the CDN per-request body limit while retaining the configured 1 GiB file cap. Chunk retries are idempotent, uploads are bound to the session, offsets and total sizes are checked, disk usage is bounded, and abandoned partials expire after 24 hours. A complete 314 MB course passed public upload, hash verification and completed compression; its video and audio streams both measured 490.240 seconds. Legacy clients sending one large multipart request must adopt the chunk protocol.

## Disable / revoke

Wait for or terminate the service's current rental, set the site's GPU configuration to disabled and restore the prior source if necessary. Revoke/delete the invoke-only service key through the owning AWS account. Keep the expiry mechanism available until all service instances are confirmed terminated. Remove the persistent broker resources only after checking their exact deployment manifest and retained job data; do not delete unrelated account resources.

## Speech recovery

The optional `deploy_tts.py` creates `sonitranslate-tts-relay-v1` with a separate Lambda execution role that has **no AWS permission policies**, no public endpoint and no logging permissions. It receives only translated text, an allowlisted voice and a bounded speech rate, and returns MP3 bytes in memory. It does not rent a GPU. The existing invoke-only service key is reused, with permission restricted to the two exact function ARNs. The GPU deploy script preserves that allowlist on subsequent releases.

The app first requests Edge speech normally. Missing audio or a timeout can retry through the relay using the same voice and text. Audio decoding and silence rejection still happen before a language is accepted. Russian male narration uses Brian Multilingual after full-text probes found native Dmitry unreliable. Bengali and Sinhala retain their native selected voices. Relay errors remain failures, never placeholder narration.

Provision with `python live_gpu/deploy_tts.py --account EXPECTED_ACCOUNT --output /private/operator/gpu-release`, then transfer the updated private configuration through the administrative connection. Package dependencies are built for Linux Python 3.12 in a temporary directory and are excluded from Git. Only the tested source is committed.

Measured results and the existing public-upload limitation are recorded in [the accepted benchmark report](BENCHMARKS_2026-11-28.md). All six test rentals terminated, with no service EBS volumes remaining. Temporary job data was removed; the private controller and optional speech relay remain for future requests.

## Preinstalled image, warm reuse and monthly guard

The full warmed-worker acceptance run is tracked separately from the earlier cold-pipeline acceptance above.

`build_image.py` uses a temporary CPU builder to install pinned software and public base-English transcription, English alignment and htdemucs model files. `image_setup.py` removes bootstrap URLs, cloud-init state and host identity before capture. No course audio, transcript, API key or AWS role is placed in the private AMI. The script stops the builder before capture and terminates it in cleanup. Other transcription sizes/languages may download their public models on first use. The AMI snapshot persists and has separate storage charges.

The private warm runner executes jobs serially in one process, caching one explicit-source transcription, alignment and separation model each. Each job still has isolated artifacts and signed URLs. A completed job releases its assignment, allowing a queued video to attach to the same instance. With no next job the worker exits after 60 seconds idle. The 25-minute shutdown guard and expiry sweep remain, and rentals older than 19 minutes receive no new assignments. This is finite on-demand reuse; no GPU is retained permanently. Spot is not enabled.

The broker reserves 30 minutes of compute cost (the 25-minute guard plus one expiry sweep) before launch. It rejects a new reservation if the current UTC month's conservative baseline plus reservations would exceed $20. AWS termination timestamps reconcile completed rental estimates. Earlier pre-budget rentals are seeded conservatively. This replaces the daily launch cap; do not delete ledger objects to bypass the budget. This is an application-level compute estimate guard, not an AWS account billing cap: API, hosting, EBS/snapshot, IP, transfer, Lambda and taxes are separate. AWS billing and shutdown timing can differ from estimates.

Use `benchmark_concurrent.py --base https://YOUR_SITE --chunk-upload ...` to exercise the public route with both full sources. `analyse_concurrent.py` reports whether both jobs actually shared an instance and whether the second assignment was warm. Job cost totals exclude the final idle interval; use AWS rental lifecycle timestamps for the whole rental estimate. Validation remains outside processing latency.

Acceptance on 29 November 2026 (Hong Kong): both full courses passed all 44 audio/SRT checks through the public chunk uploader, with one shared rental and all three model-cache hits on the second task. See [the warm-worker acceptance report](WARM_BENCHMARK_2026-11-29.md). First-use cold snapshot/runtime loading remains substantial; preinstalling dependencies does not eliminate that cost.

The warm runner reports its stopped state, initiates guest shutdown and exits without cached CUDA runtime destructors. The broker's scheduled expiry path also force-terminates an inactive pool that reports stopped, independently of guest Python cleanup. This fallback was exercised against the actual idle test rental. The hard lifetime guard remains active.

## Interface repeat-test observer

`benchmark_existing.py` monitors job IDs submitted through the browser, downloads completed archives, checks decoded durations, SRT structure/scripts, compression stream durations and source hashes, and records usage-priced estimates. It never submits or modifies a production job. Pass the session token and job metadata through stdin; keep all output outside the checkout.

Deployment note, 29 November 2026: the native-shutdown accounting fallback in source is tested but **not deployed**. Production can return a shutdown reason without a timestamp, leaving a full conservative reservation instead of reconciling it. The source fallback settles at the first observed nonbillable state, an upper-bound estimate. Automatic approval review rejected deploying broker changes during an interface-only benchmark request. Benchmark cost observations use independent shutdown bounds; the live $20 guard remains conservative. Deployment of this accounting-only change requires separate authorization.

Full interface repeat results, costs and the separately tested but undeployed partial-compression download guard are recorded in [the interface benchmark report](INTERFACE_BENCHMARKS_2026-11-29.md). Production behavior is unchanged by these source proposals.


Release update, 30 November 2026 (Hong Kong): the user explicitly authorized production deployment. The tested native-shutdown accounting fallback is now deployed and code-hash verified; existing Lambda configuration, concurrency, worker archive and $20 monthly guard were preserved. Reconciliation completed without launching a GPU. Historical rentals whose instance metadata is no longer returned retain their conservative reservation. The earlier approval restriction and undeployed status above describe the 29 November interface-only benchmark, not this release. The completed-compression download guard and shared Content Studio are also live; see `../live_site/README.md`.

30 November 2026 follow-up: the content workspace was deferred at the user's request and the original app interface restored. The GPU rental release, accounting fallback and completed-compression download guard remain live. No GPU infrastructure or cost settings were rolled back.

5 December speed lab: `warm_worker.prepare_restart_probe` is an operator-only,
disabled-by-default experiment hook. Ordinary signed job configurations do not
contain `restart_probe`. An operator can use a fixed absolute deadline of at most
25 minutes to compare a fresh snapshot boot and stopped-disk restart of the same
input. The per-boot hook has an independent shutdown timer capped at three minutes
on the second boot. The ordinary expiry reaper and budget reservation remain in
force. The experimental worker must be terminated and its temporary bundle
selection restored after the probe. This is not production persistent-worker
support. `live_site/batched_speech.py` is gated by `SONITRANSLATE_TTS_BATCH=1`,
which is off by default and has not been enabled in production. Its renderer
falls back to the existing per-cue retries/relay on ambiguous boundaries or
provider failures. Korean bypasses batching. Gender selection, regeneration,
the 1.5 cap, mixing and final-duration checks remain in the existing pipeline.

The [5 December experiments](SPEED_EXPERIMENTS_2026-12-05.md) compare fresh and
restarted disk performance on the same input, plus full-course 22-language
speech generation and final export validation. Production persistent-worker
lifecycle support is still a separate change; changing shutdown behavior alone
is insufficient for fresh signed commands and correct per-activation billing.

Two-course candidate harness: `lab_attach.py` is loopback-only and can start/
attach tasks only to one pre-existing, operator-owned, already-budgeted test
instance. It has no RunInstances path. Its job, command and report keys use a
private experiment prefix; production pool keys remain untouched. `lab_app.py`
runs the real FastAPI routes against isolated data and forwards only GPU broker
operations through the authenticated loopback SSH transport. Operator AWS
credentials remain on the operator machine. The experimental boot hook accepts
same-host private S3 resume URLs, at most eight resume minutes, and preserves an
absolute deadline across boots. These are test tools, not a production persistent
worker release.

## Persistent stopped-worker release — 5 December 2026

With `GPU_PERSISTENT_ENABLED=1`, one encrypted 40 GB gp3 root disk is retained
while GPU compute is off. The monthly $20 guard conservatively reserves $3.20
for that disk, leaving $16.80 for compute before existing usage. Each activation
has a fresh reservation, fresh signed URLs and a 25-minute OS/control-plane cap.
A one-minute expiry sweep reconciles completed idle shutdowns and stuck stops.
Unfinished work at hard expiry is terminated instead of parked as healthy.

A per-boot hook reads newly replaced user-data through IMDSv2; workers still have
no IAM role, inbound access, provider credentials or arbitrary user commands.
The previous activation is settled while stopped before StartInstances. Saved
restart intent handles ambiguous start responses without a second rental. Late
job cleanup cannot terminate another video's active task. Course files in the
task directory are removed before parking; model/software caches persist.

`SONITRANSLATE_TTS_BATCH=1` enables the tested batched speech implementation on
the application server, retaining same-voice per-cue recovery and all existing
subtitle, duration and 1.5x speech limits. No UI changes accompany this release.
Rollback: restore the backed-up broker/environment and speech source/drop-in;
terminate this service's retained worker before disabling its lifecycle sweep.
A successful source push alone does not establish live acceptance.
