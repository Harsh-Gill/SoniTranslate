# Five-video GPU reliability acceptance — 30 November 2026

Accepted: 3/3 requirements. Five full source videos (1,919.080 seconds total), the same 19-language settings as the reported failed row, 95 translated MP3/SRT pairs, five source-English SRTs and five GPU-compressed videos. This validates recovery and output correctness, not a claim that external providers never fail.

## Verified behavior

- Every translated MP3 decoded to the exact source duration; all 95 translated SRTs and five English SRTs passed the bounded layout/timing checks. Maximum measured tempo was 1.5x. All five public ZIPs passed CRC checks.
- All five compressed containers and their audio/video streams matched the source duration exactly to ffprobe precision. Outputs were smaller, with 23.80% aggregate size reduction. Actual worker reports identify NVIDIA T4 and h264_nvenc p7 CQ28 for video encoding. No local CPU video fallback remains.
- The real retry on the Davit course requested only Greek, Burmese and Tagalog. It completed in 195.903 seconds, blocked a duplicate request, kept every previously successful output hash unchanged, skipped completed compression, made no new GPU request and cleared its retry cache. Arabic and Hindi also recovered in the five-course run.
- Completed language files were retained across the GPU switch: 56 pairs were verified byte-for-byte unchanged.
- The live display separates operation, named stage, running language/stage, completed/waiting/recovery lists, compression encoded percentage and downloads. Readable column widths and scroll/open-list preservation prevent automatic polling from collapsing the view.

## Course results

| Course | Source seconds | Final languages | GPU encode seconds | Size reduced | Resume to final completion |
|---|---:|---:|---:|---:|---:|
| 1 | 267.200 | 19/19 | 32.95 | 4.81% | 2m44.6s |
| 2 | 490.240 | 19/19 | 72.29 | 30.96% | 4m35.4s |
| 3 | 392.560 | 19/19 | 26.46 | 19.84% | 5m27.1s |
| 4 | 468.240 | 19/19 | 56.30 | 22.19% | 50m36.3s |
| 5 | 300.840 | 19/19 | 43.64 | 12.09% | 35m38.6s |

Timing interpretation: the original batch was interrupted at the user’s request to stop CPU compression, then resumed on GPU while preserving 56 completed pairs. Courses 1–3 resumed compression/Arabic recovery; courses 4–5 performed their full translations after queueing. Resume-to-completion includes shared queues, automatic retries, and the final recovery deployment. These are not clean five-video GPU-only end-to-end speed benchmarks, and no 5–10 minute claim is made. Cold model loading and serial provider recovery were significant delays. GPU encode-only time is 26–72 seconds; boot/upload/queue time is additional.

## Cost and cleanup

Gemini estimate from recorded token usage: $0.1994. Conservative GPU compute estimate from five settled rental reservations: $0.4876. Subtotal: $0.6871; this is not an invoice and excludes Lambda, object/volume/image storage, network and existing hosting.

All five benchmark rentals were stopped/terminated, with zero active benchmark instances and zero remaining benchmark volumes. The $20 monthly compute guard is unchanged. Paid volume/startup initialization was never enabled. No always-on GPU was introduced. Temporary duplicate validation ZIPs were removed; canonical uploads/downloads remain.

Peak sampled host memory across the run was 2.94 GiB. Automatic service restart counter remained zero; planned source deployments are separate.

## Recovery implementation and validation

Measured speech first receives bounded caption subdivision when needed and nearby spare-time fitting (at most one second of boundary movement). Remaining overruns receive up to three measured rephrase/regeneration passes that replace only affected clips. Final hard tempo, subtitle and video-length guards remain. Last-attempt short-chunk speech recovery preserves every word and voice across all languages. Failed-only row retry reuses preprocessing and retains completed media.

Focused checks passed: seven fitting tests, six real audio assembly/duration tests, six subtitle tests, five security/route tests, one generalized speech-recovery test, three encoding-progress/no-fallback tests, eighteen GPU control tests, and the existing retry-cache check. Automated checks do not replace human linguistic/safety review.

Source release: `34299af` on `main`, plus final report/UI disclosure-state follow-up. Live source hashes matched the tested checkout. Private provider/session data, raw logs, recordings and generated media are excluded from Git.
