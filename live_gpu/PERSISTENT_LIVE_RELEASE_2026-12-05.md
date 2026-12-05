# Persistent worker live release — 5 December 2026

The public production app now uses one retained, initialized T4 root disk,
stops compute while idle, and refreshes signed job configuration on restart.
The application also enables the previously tested batched speech path with
same-voice per-cue fallbacks. Existing UI, login, course data, voices, subtitle
layout checks, exact-duration exports and 1.5x speech cap are preserved.

## Release scope and guardrails

The existing private Lambda and outbound-only worker security model are retained.
Only service-tagged instance start/stop/attribute permissions were added. No IAM
role, inbound network access or provider credentials were added to workers.
The broker has reserved concurrency one and allows one service GPU at a time.
Each activation is budgeted before start, bounded by the local 25-minute timer
and one-minute reconciliation sweep. Course task files are removed before parking.

The $20 monthly estimate guard now includes a conservative $3.20 reserve for
one encrypted 40 GB gp3 disk. Compute reservations settle before the next
activation. This is a configured estimate guard, not an AWS invoice-level
account spending cap; hosting, provider APIs and incidental requests/transfers
remain separately billed. No daily rental-count limit was introduced.

Source and private rollback copies were preserved before deployment. The server
was idle at the source restart, and existing jobs/media/settings were preserved.
Only translate_audio.py, batched_speech.py and the speech batching service
environment were changed on the host; no frontend release was required.

## Observed failures and corrections

The initial cold full-course job passed. The first restart did not execute its
job: the new broker manually base64-encoded UserData.Value even though that
ModifyInstanceAttribute field is a blob and botocore encodes it. Actual AWS
user-data inspection proved double encoding. Passing raw script bytes fixed it;
the focused regression test now checks the raw SDK argument. The corrected
script was round-trip verified against AWS before the waiting job was recovered
on the same initialized disk with a new budgeted activation.

AWS clean guest shutdown also remained in stopping for several minutes. The
reconciler originally repeated force-stop each sweep. It now issues one forced
completion request for a confirmed clean stop, and retires an unresponsive
worker after a bounded eight-minute reconciliation wait. This avoids an
indefinitely blocked pool; replacing an unhealthy disk would require cold setup.

The first full-course restart therefore required operator recovery and is not
presented as a clean unattended benchmark. A subsequent short public compression
job tested the corrected ordinary broker restart path without intervention.
An initial smoke-test request used the wrong route; the app rejected it with
HTTP 400 before creating a job or starting compute. Correct compression-only
submission uses /api/optimise.

## Full public pipeline and focused restart results

Crew Part 1 (267.200s): fresh transcription, separation, all 22 translations,
male narration and smallest GPU compression completed in **1003.55s (16m44s)**
from upload start, including a 21.36s upload and cold model initialization.
GPU preprocessing wall time was 615.82s. GPU runtime imports were 132.23s,
transcription/model loading 302.93s and separation 44.01s.

Crew Part 2 (300.840s): the submitted job completed in **935.84s (15m36s)**,
including upload, the failed boot and recovery wait. Measured from the corrected
restart request to recorded completion it took approximately **475.36s (7m55s)**.
This latter interval excludes the initial upload and failed attempt; it must not
be advertised as a clean upload-to-completion result. Corrected-restart imports
were 7.61s, transcription 25.22s and separation 13.11s. Both full courses shared
one T4 instance, including stop/start transitions.

After parking, a ten-second course excerpt was uploaded through the public
compression-only route. The normal production broker restarted the same T4
without manual changes. Upload-to-completion was **42.76s**. Metrics confirmed
warm_reused=true and h264_nvenc p7 VBR CQ28; GPU task wall time was 36.59s.
The download decoded fully and matched source duration within 50ms. Its test row
and media were removed; both full courses remain available in the live app.

The two full-course ZIPs contain 44 MP3s, 46 SRTs including English and two MP4s.
Every ZIP CRC, clean filename and expected language-set check passed. All MP3s
fully decoded to precisely 267.200s or 300.840s. SRT timing/nonoverlap/video bounds,
maximum seven seconds, two lines and 42 characters, and applicable target-script
checks passed. Both compressed videos fully decoded and retained stream duration
within 50ms. Compression reduced source sizes by 7.07% and 15.25%.

Maximum speech acceleration: Part 1 **1.5000x**, Part 2 **1.4985x**. All 36
batched-speech fallbacks recovered (12/24); no language failed and no language
retry was needed. Uploaded source hashes matched both originals. Production
service remained active, with zero restarts and peak recorded memory 1.61 GB.

Focused source checks: 20 GPU/client/broker tests, nine persistent lifecycle
tests, six warm-worker tests and nine speech-batching tests passed. Production
acceptance additionally uses the actual public jobs, downloads and EC2 states;
these tests alone do not establish speed or availability for arbitrary inputs.

## Final acceptance

Acceptance **4/4**: scoped live release and budget guard, both full public course
exports, corrected unattended restart, final automatic parking/accounting.
The final instance state is **stopped**, active token is clear and no GPU compute
is running. One encrypted 40 GB root disk is intentionally retained for later
jobs. Both deployed broker files match the checked source byte-for-byte.

Recorded GPU estimate across all four activations, including cold initialization,
the failed boot, recovery and final smoke test: **$0.340616**.
Gemini usage estimate: **$0.0526578** (all recorded requests priced), combined
**$0.393273**. These are conservative lifecycle/token
estimates, not posted billing. GPU accounting can include part of the stop delay
when AWS omits a transition timestamp. Existing hosting, retained image storage
and small temporary storage/transfer/request charges are excluded. The $3.20
disk allowance is reserved monthly, not an additional $3.20 charge per run.

Both completed full-course rows/downloads are retained on the live app. The short
smoke-test row was removed. Private source hashes, media validation and cloud
records remain in the operator release directory outside Git. Raw logs, signed
URLs, credentials, course media and generated ZIPs are excluded from commits.

Release source sequence: 12a0a34 (persistent lifecycle), cca1da1 (bounded stop
reconciliation), 089f3ae (SDK user-data encoding fix). The final full-course
recovery plus ordinary no-intervention restart test validate the corrected
release. AWS stop transitions can still take several minutes; requests arriving
during stopping can wait. This is a measured remaining limitation, not a promise
of fixed startup or full-course latency.
