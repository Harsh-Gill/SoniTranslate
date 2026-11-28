# Accepted live GPU release — 28 November 2026

Acceptance counter: **5/5** for the scoped on-demand GPU integration. The production site uses temporary T4 rentals for shared transcription/vocal separation, Gemini text translation, Edge speech and the improved CPU audio renderer. GPU workers terminate after processing; no always-running GPU is retained.

## Full-source evidence

Two complete ship-to-ship courses were processed: Part 1 is 490.240 seconds and Part 2 is 392.560 seconds. All 22 requested translated targets were delivered for each. English was the source, not a translated target.

Part 1's first all-target run took 959.458 seconds and delivered 19/22. Russian and Bengali were recovered in a targeted run; Sinhala required a further corrected-model/script check using the already-verified full-course instrumental and English SRT. Successful tracks were retained. This is not presented as a clean first-pass 22-language latency measurement.

Part 2 completed all 22 targets in **910.833 seconds (15 minutes 10.8 seconds)** including cold GPU setup. The earlier CPU run took 1,011.435 seconds and delivered 18/19 targets. Target count and audio assembly changed, so this full-pipeline comparison is not a GPU-only A/B test.

The same WhisperX base and htdemucs functions and ML versions were used, with hardware-appropriate CPU int8 versus CUDA float16 ASR. GPU transcription includes download/load and alignment. Part 1 vocal separation measured 39.012 seconds initially, then 32.569 seconds in recovery, against 478.755 seconds on CPU. Part 2 measured 19.672 seconds against 427.014 seconds on CPU. Raw GPU separation was about 12–22 times faster; cold initialization absorbed much of that advantage.

Full-library prefetch reduced import time but inflated setup I/O. The final bounded prefetch reads at most 16 MiB per library, uses eight readers and imposes no wait. The same full Part 1 GPU worker measured 379.963 seconds after boot, versus 471.824 seconds before prefetch. Single-run cold timings can vary; warm inference is not reported as full-job latency.

## Compression decision

Both full NVENC tests passed duration checks, but CPU Fast remains the production default:

- Part 1 NVENC: 54.737 seconds encoding; 266.990 seconds complete cold job; 314,101,625 bytes became 273,577,133 bytes, a 12.9% reduction. Previously measured CPU Fast was 299.584 seconds and 122,180,726 bytes.
- Part 2 NVENC: 24.815 seconds encoding; 248.174 seconds complete cold job; 119,460,576 bytes became 119,011,235 bytes, a 0.4% reduction.
- The final deployed CPU Fast route on full Part 2 took **110.098 seconds**, produced **48,732,250 bytes**, and reduced size **59.2%** with zero measured A/V duration difference.

CPU Fast uses x264 veryfast/CRF26 and AAC 64 kbps mono. Optional GPU compression uses NVENC p5/VBR CQ26; these quality controls are not equivalent. Smallest retains x264 veryslow/CRF28. Set `gpu_compression: true` in the private configuration only when explicitly choosing NVENC; GPU ML preprocessing does not depend on that setting.

## Quality and delivery

All **44 decoded MP3 durations** match their original video exactly. All 44 translated SRT sets passed pairing, source-cue count, ordering and video-bound checks. All applicable non-Latin script checks passed. The maximum logged tempo was **1.411901×**, below the hard 1.5× cap. Three full compression outputs had zero measured A/V duration difference.

A failed Sinhala attempt contained Ethiopic/Amharic text rather than Sinhala. The production translator now requests Sinhala/Sri Lanka explicitly, uses Gemini 3.1 Flash-Lite for that target and rejects obvious wrong-script responses before speech synthesis. Tests include an intentionally wrong-script response being retried. Latin technical terms, numbers and isolated unit symbols are retained. Script checks do not claim full semantic or linguistic certification.

Russian male narration uses Brian Multilingual after native Dmitry full-text failures. Missing native speech can use a private CPU relay with the same text/voice/rate. Bengali and Sinhala retain their native voices. Missing or silent narration remains a failure; no placeholder audio is accepted.

The two final audio/SRT archives contain 22 MP3s and 22 translated SRTs each, with CRC checks passed. Delivery MP3 is 64 kbps mono at 24 kHz. Ordinary authenticated public-site ZIP downloads were verified. Source videos, private logs and account/session data are excluded from Git.

## Cost estimate and cleanup

Logged Gemini usage at published paid rates totals **$0.08329445** across these processing/recovery jobs. Their observed GPU lease estimate totals **$0.31349673**. An earlier failed setup rental adds an estimated **$0.05435333**, giving **$0.45114451 for Gemini plus GPU compute** including recovery and that failed rental.

This is not a posted invoice. Existing hosting, EBS, IPv4, transfer, Lambda/controller/storage charges, credits and taxes are excluded. The AWS Pricing API confirmed Oregon g4dn.xlarge at $0.526/hour. Gemini rates used were Flash-Lite 2.5 input/output/cached $0.10/$0.40/$0.01 and Flash-Lite 3.1 $0.25/$1.50/$0.025 per million tokens. OpenAI-compatible completion usage already includes reasoning; it was not double-counted. All logged provider requests had known model/usage pricing.

All **six GPU rentals terminated**, with **zero service EBS volumes remaining**. Cleanup removed 1.48 GB of private cloud job objects, 1.28 GB of private server benchmark media, 1.26 GB of failed upload copies and 153 MB of duplicate local download archives. Normal app uploads/outputs, original videos, the final downloads and rollback backups were preserved. The private broker, no-permission speech relay and restricted invoke credential remain for future jobs.

## Reproduction and remaining limit

Use complete source files and the authenticated production upload workflow. Select all 22 targets, English source, male voice, Whisper base, vocal removal, original background volume 0.15, MP3 and Gemini. Record job start/finish, the safe per-job metrics JSONL, actual model/token usage, GPU stages and confirmed release. Validate decoded PCM duration, SRT pairs and the 1.5× cap. Compare compression profiles with their exact settings and include cold startup in end-to-end timing.

The public large-video upload previously returned **HTTP 413**. Full original videos were reused through the authenticated deployed API after private administrative staging. A full-length cached audio/SRT recovery upload succeeded through public HTTPS, but that does not establish large browser video uploads. That existing upload-path limitation remains separate from this accepted GPU scope.
