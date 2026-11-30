# Untried live run — 30 November 2026

Source: Collision When Overtaking, 267.776 seconds, 640×360, 4,901,954 bytes. Selected randomly from maritime files absent from the 300-row live job history. Uploaded through production chunk-upload/job endpoints, not reused from an existing server upload. The upload SHA-256 matched the original. Job `d47a688ac638` used source release `6f428ee` without implementation/configuration changes during the test.

## Outcome

The initial run was **partial: 20/22 languages**, after its own automatic retries. Greek and Romanian failed speech generation (provider `GpuUnavailable`/missing audio) after three clip attempts on both their initial and automatic language retries. These were not speed-cap failures. Arabic rephrased/regenerated seven overlong segments and completed normally.

One public failed-only row retry recovered Greek and Romanian: final **22/22**. All 20 successful language pairs and the retained video stayed byte-for-byte unchanged. Compression did not rerun, no new GPU was requested, and a duplicate retry was rejected (409). This is a recovered success, not a first-pass reliability pass.

## Timing

| Measurement | Time |
|---|---:|
| Upload to initial partial result (server completion) | 21m 50.2s |
| Client observed initial result (5-second polling) | 21m 55.3s |
| Additional failed-only retry processing | 3m 18.3s |
| Manual inspection / retry-start pause | 1m 46.3s |
| Upload start to all 22 outputs ready | 26m 54.8s |

GPU preprocessing adapter: 599.08s including cold startup/upload/control. Translation/speech/automatic recovery and other orchestration: approximately 528.49s. GPU compression adapter: 154.89s; actual NVENC encode: 31.60s. Upload/initial submission was approximately 27.7s. The initial run includes the failed automatic retries. The retry processing time excludes the manual pause. There were no other jobs created in the run window.

## Output validation

All 22 MP3s decoded to exactly **267,776ms**. All 22 translated SRTs plus English passed timing/non-overlap/two-line/42-character checks. Longest translated cue: **6.733s**. Maximum measured tempo: **1.498637×** (limit 1.5×). Public ZIP CRC passed. No human linguistic/safety review is implied.

The GPU worker reported Tesla T4 and `h264_nvenc p7 VBR CQ28`. Its encoded file was larger than the already compressed original, so the original-if-smaller guard retained the original (0% size reduction). Original video/audio streams are 267.7675s / 267.776s; the 8.5ms difference is already present in the source and passed the 50ms stream check. No video CPU fallback occurred.

## Estimated incremental cost, including failures and retry

| Component | USD |
|---|---:|
| GPU compute, two settled rentals | $0.139253 |
| Gemini, recorded tokens including retries | $0.025023 |
| Lambda controller and speech relay, CloudWatch duration/requests | $0.002686 |
| Temporary EBS volume storage | $0.001177 |
| Public IPv4 | $0.001324 |
| S3/network/logging and minor unmetered overhead allowance | $0.010000 |
| **Estimated total** | **$0.179463 ≈ $0.18** |

This is a conservative paid-rate estimate, not an invoice. Free-tier/credits may lower it; existing hosting and retained image/snapshot storage are excluded. Gemini usage: 49,203 input and 34,423 output tokens; no unpriced requests. Lambda metrics covered an isolated window (149 controller and 162 speech-relay invocations). Rates verified against AWS Price List: T4 $0.526/hour, Lambda $0.0000166667/GB-second and $0.0000002/request, gp3 $0.08/GiB-month, IPv4 $0.005/hour. [Gemini pricing](https://aistudio.google.com/docs/pricing) supports the text-model token rates used. [AWS on-demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/) and [Lambda pricing](https://aws.amazon.com/lambda/pricing/) describe the billing model.

Both exact benchmark instances are terminated; zero associated volumes remain. The $20 monthly compute guard is unchanged, and paid volume/startup acceleration remains disabled. Read-only cleanup verification was used; a proposed global reaper invocation was rejected by automatic approval review and was removed without executing it.

[Download completed ZIP](https://aichatbot.marinepals.com/api/jobs/d47a688ac638/download-all)
