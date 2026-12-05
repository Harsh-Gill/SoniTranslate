# Full two-course candidate benchmark — 5 December 2026

Acceptance: both confirmed Crew courses completed fresh translation to all 22
languages and smallest-profile GPU compression. Both downloaded archives passed
validation. No manual failed-only retry was required. This is a private candidate
backend test, not a production deployment or a public-browser UI acceptance test.

## Timing and configuration

Crew Part 1: Communication and Teamwork, 267.200 seconds, 170,600,904 source bytes.
Crew Part 2: Speaking Up and Understanding Differences, 300.840 seconds,
191,918,237 source bytes. Concurrent chunked uploads took 51.97s and 58.15s.
The uploaded SHA256 hashes matched the local originals.

The actual FastAPI routes ran in an isolated service on the live application
server, accessed through an authenticated SSH loopback tunnel. Fresh isolated
job data was used: no transcript, translated text or processed-course cache was
seeded. Settings were both operations, all 22 targets, male voices, source auto,
base ASR, vocal separation enabled, original background volume 0.15, MP3 output,
Gemini translation, and smallest compression. Only the candidate enabled speech
batching. Production source, service settings and customer jobs were unchanged.

A single initialized T4 was stopped before the timed uploads. One restart request
served all four preprocessing/compression tasks. It accepted the first task
27.35s after restart request. Part 2 preprocessing overlapped Part 1 speech.
All GPU work finished before the 25-minute overall GPU experiment cap; the
worker was terminated when idle, while speech generation continued.

Part 1 upload start to recorded completion: **625.10s (10m25s)**.
Part 2 upload start to recorded completion: **829.71s (13m50s)**.
Polling observed both complete at **835.99s (13m56s)** from upload start.
Both archive downloads finished at **982.93s (16m23s)**. Validation is separate
from processing timing and completed after the second download.

The earlier Dec 3 paired benchmark recorded 1550.87s (25m51s) to last job
completion. The new recorded completion interval is about **46.5% shorter**.
This is directional evidence, not a controlled speed guarantee: the earlier
production run also served another real job, and provider/network conditions vary.

## Setup limitations

The first setup attempt failed before admitting videos because the lab coordinator
used a global S3 hostname while the normal broker used the regional hostname.
The restart helper rejected the mismatch. That test GPU was terminated. The
coordinator was corrected to use the regional endpoint and compare URL hosts
before launching. No customer job was affected.

The successful attempt needed **578.79s (9m39s)** for one-time initialization.
Initialization plus the confirmed stop took **981.50s (16m22s)** before the measured
uploads could begin. The guest powered off cleanly but EC2 remained stopping;
force-completion and subsequently skip-OS-shutdown were requested only for the
owned instance after console confirmation. This lifecycle delay is a remaining
production-design issue. Including the failed attempt, setup, downloads and
validation, today's experiment took about **39 minutes**. The 13m56s result
represents subsequent work beginning from an already-initialized stopped disk,
not a fresh rental from an empty machine.

## Integrity and reliability

Both jobs completed 22/22 languages. Each ZIP contains 46 files: 22 MP3s,
23 SRTs including English, and one compressed video. ZIP CRC, clean unique
filenames and exact expected language sets passed. All 44 MP3s fully decoded
and matched source duration at decoded-sample precision: 267.200s or 300.840s.
All 46 SRTs passed positive/nonoverlapping timing, video bounds, maximum seven
seconds, two lines and 42 characters per line, plus applicable script checks.
Both MP4s fully decoded and retained audio/video stream durations within 50ms.

Maximum recorded speech acceleration: Part 1 **1.5000x**, Part 2 **1.4986x**.
There were 46 safe batched-speech fallbacks (27 Part 1, 19 Part 2), all recovered
through the original per-cue path. Zero failed languages or manual job retries.
This validates these inputs; it does not prove every future provider call succeeds.

Compression reduced Part 1 by **7.07%**, Part 2 by **15.25%**. These source files
were already compressed; smallest profile does not promise a fixed reduction.
Final archives: 204,752,627 bytes and 214,583,114 bytes.

Candidate service: zero restarts; peak recorded memory 1,712,717,824 bytes.
Production service was active at final verification. No energy measurement was made.

## Cost and cleanup

Gemini token-usage estimate: Part 1 **$0.0226556**, Part 2 **$0.0297796**,
total **$0.0524352**. All 118 provider requests had recorded usable usage and
known model rates, including fitting/rephrasing calls. Rates reuse the checked
benchmark price map: Gemini 2.5 Flash Lite $0.10/$0.40 per million input/output
tokens; Gemini 3.1 Flash Lite $0.25/$1.50. This is usage-based estimation, not
an invoice reconciliation. No paid Microsoft TTS API was used.

Budget ledger GPU totals: failed setup **$0.0544487**, successful setup plus paired
run **$0.2068060**, total **$0.2612547**. The latter conservatively counts elapsed
time across the stopped interval; it is an upper-bound estimate rather than
exact per-activation billing. Combined Gemini plus GPU: **$0.3136899**, excluding
existing hosting and small temporary storage/transfer/request charges. The
measured restarted activation alone lasted about 381s (roughly $0.056 at the
configured $0.526/hour), not a separately reconciled AWS bill.

Both owned instances reached terminated; no volumes bearing either owned GPUJob
tag remained. Forty owned private job/pool objects and the unused experimental
worker bundle were deleted. Original production worker selection was verified.
The isolated service/data and dedicated SSH tunnel were removed. Both validated
archives and private metadata remain locally for the operator; credentials,
transcripts, raw evidence and course media are excluded from this repository.

The preceding restart/batching focused checks are reused; this documentation-only
batch adds no runtime change. The candidate harness source was pushed as 0e03e1d.
Production persistent-worker lifecycle/accounting and batching rollout remain
separate work; this report does not claim they are live.
