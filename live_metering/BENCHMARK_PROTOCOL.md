# Full-course production benchmark protocol

## Finite closure

Run three complete source videos, each through all nineteen currently deployed translation targets, then through stock video optimisation. Compare a full-video Fast encode on the same host. Preserve failures and actual usage, validate delivered media timing, retain a private metadata report, and remove temporary staging copies after delivery. Do not substitute excerpts or multiply one-language timing by the language count.

The targets are ar, bg, zh, fr, de, el, hi, id, ja, ko, my, pt, ro, ru, es, sw, tl, th and vi. English is the source. Bengali, Sinhala and Polish are not currently exposed by the deployed site.

## Workloads and isolation

Use complete course originals of different durations and video complexity. Record source byte length, SHA-256 and ffprobe duration. The translation profile uses English source, Whisper base, fixed male voice, one speaker, vocal separation, background volume 0.15, Gemini and MP3 output. No source SRT is supplied: source preprocessing is part of the measurement. Preserve the live 1.5× speed cap.

Submit through the authenticated public HTTPS API where possible. Record upload failures before job creation. If an existing administrative staging connection is used for large files, label that run as an internal processing benchmark; do not present it as a successful public upload. Keep authentication and edge protections unchanged. A datacenter-to-site upload time does not predict a home connection's speed.

Run one benchmark compute workload at a time, waiting for other site jobs to finish. Local-source transfers may overlap compute, but do not overlap heavy benchmark encodes. Retain ordinary live-site traffic limitations in the result. Check source availability and byte-identical checksums before processing.

## Separate measurements

Record staging, API submission, exact worker elapsed time, observed completion, ZIP download and validation separately. Six language workers overlap: summed language/stage durations are not wall time. Record first-attempt completed and failed targets. If a retry is performed, report its added time and cost separately instead of replacing the original failure.

Stock video compression uses the deployed H.264 veryslow CRF28 tuning and AAC 64 kbps mono. The isolated Fast comparison uses H.264 veryfast CRF26, two encoder threads and AAC 64 kbps mono. These differ in tuning and CRF; a smaller output is not proof of equal perceptual quality, and this comparison does not deploy a new profile.

Decode delivered MP3s to PCM and compare sample duration against the source duration. Probe video and audio stream durations independently. Report nonzero differences even within the application's 200 ms tolerance. Check ZIP integrity and tempo factors. Timing and structural checks do not certify every translation's meaning.

Price actual per-request model/token usage, including successful retries and correction calls, at published provider rates. Subtract cached input from uncached input, and never add reasoning tokens twice when they are included in completion tokens. Missing usage or unknown model prices remain unknown. Keep posted invoices, reconstructed token cost, existing hosting and temporary rental cost distinct.

Private evidence, source videos, outputs, transcripts, credentials, runtime state and raw QA logs stay outside Git. Version the metering source, focused tests and reproducible protocol only.
