# Live speed and technical integrity — 3 December 2026

Acceptance **4/4**: live admission, shared GPU lifecycle, output integrity and
timing/cost reporting. The separate upload-pause control remains inconclusive.

Two full courses (267.200s and 300.840s) were concurrently uploaded through the
public authenticated 8 MiB chunk API. Settings matched defaults: both operations,
22 targets, male, auto-detect source, base ASR, vocal separation, background 0.15,
Gemini, MP3, smallest GPU compression. No processing settings/source changed.
This was an API experiment, not a new browser-click test. A third real job joined
during the run; these are production-load observations, not isolated guarantees.

## Timing

Both finished in **25m50.87s including uploads**, 21:25:42–21:51:33 Hong Kong.
Part 1: upload 27.33s, queue below 1s, processing 18m56.93s, upload-to-done
19m24.06s. GPU lane 13m54.87s, translation/speech/assembly 5m02.21s.
Part 2: upload 47.39s, queue 13m34.75s, processing 11m28.87s, upload-to-done
25m50.87s. GPU lane 2m24.02s, translation/speech/assembly 9m04.93s.
Shared language-pool contention is included.

Cold GPU preprocessing: **735.54s**; warm: **44.22s**. Cold imports 162.93s,
transcription/model loading/alignment 367.35s, separation 50.31s. Warm imports
below 1ms, transcription 7.71s, separation 11.59s. Different sources prevent
claiming a precise same-input speedup ratio. Compression adapters: 96.15s and
95.67s, including actual NVENC encoding 43.03s and 46.57s.

All four test GPU tasks used one T4; the last three reused it. Part 1 speech
overlapped Part 2 GPU work. AWS reported cold disk initialization 5%, then 11%,
during startup/model loading: evidence of a contributor, not its exact time share.
A three-second speech-stage CPU sample used 0.65 of two cores, not a peak metric.

## Technical integrity

- 44/44 MP3s fully decoded; maximum video-duration error **0.000 ms**.
- 46/46 SRTs including English: positive ordered/video-bounded times, ≤7s,
  ≤2 lines and ≤42 characters/line. Target-script heuristics passed.
- Exact 22-language audio/SRT sets, clean unique names, ZIP CRC passed;
  both archives contain 46 files.
- Both compressed videos fully decoded; audio/video durations match originals.
  File-size reductions: 7.072% and 15.254%.
- Both uploaded-source SHA-256 hashes match local originals.
- Maximum speech speed 1.4983, below hard cap 1.5.
- Zero failed language attempts, manual retries or alternate-voice recoveries.
  This does not test alternate voices under full-course load.
- Zero restarts/OOM events; service peak memory 2.13 GiB.
- Shared rental automatically terminated; temporary root volume verified gone.

These checks establish technical integrity, not expert linguistic accuracy or
immunity to future provider failures.

An 80-second prepared-upload pause was attempted after the four ordinary tasks.
A real job took the worker during that interval. The control safely yielded,
closed its prepared job and launched no GPU. The isolated idle-hold outcome is
**inconclusive**; focused broker/worker tests remain the hold-expiry evidence.

## Cost and capacity

Gemini token estimate **$0.051713** plus conservative settled upper estimate
**$0.177177** for the entire shared GPU rental = **$0.228890**. GPU accounting
includes another live job, so this overattributes compute to our test pair.
Not an invoice total: existing hosting, retained image/storage, minor Lambda/S3/
public-IP charges and taxes are excluded. No request was unpriced.

Per-million text-token rates: 2.5 Flash-Lite input $0.10, output $0.40, cached
input $0.01; 3.1 Flash-Lite input $0.25, output including thinking $1.50, cached
input $0.025. Reported thinking tokens were included. Source:
[Gemini pricing](https://aistudio.google.com/docs/pricing).
GPU used configured $0.526/hour; existing $20 monthly guard unchanged.

Purged only 4.27 GB of disposable pip download cache. Installed packages, uploads
and prior outputs were preserved. Final free disk ≈5.8 GiB; retention still needs
a storage policy.

## Next experiments

1. Reduce cold model/library reads: sequential prefetch or versioned runtime/model
   bundles on initialized storage. No paid disk-initialization option was enabled.
2. Measure direct speech-request latency/retries, then trial larger narration
   requests with separately segmented captions. Preserve gender, exact duration
   and 1.5 cap. More GPU does not accelerate the external speech API.
3. Automate delivered-file manifests/checksums/validation before completion;
   move retained media to object storage while preserving download access.

This run did **not** meet a 5–10 minute end-to-end target. New optimizations need
measured validation before that latency can be promised. Private raw media,
metrics, account identifiers and session state remain outside Git.
