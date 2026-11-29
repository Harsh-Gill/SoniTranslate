# Full interface repeat benchmarks — 29 November 2026 (Hong Kong)

Five full jobs were submitted with the live browser interface. Translation used all 22 target languages, base transcription, male speech, vocal removal, MP3 and Gemini. Compression used the Fast profile. No production code, rental settings or limits were changed during these tests.

| Full job | Processing | Click to completion, including upload | Result |
| --- | --- | --- | --- |
| Part 1, cold translation | 14m39s | 15m28s | 22 audio/SRT pairs |
| Part 1, paired translation | 16m41s | 17m36s | 22 audio/SRT pairs |
| Part 2, paired translation | 15m57s | 16m30s | 22 audio/SRT pairs |
| Part 1, compression | 6m27s | 7m18s | 314,101,625 to 122,197,609 bytes; 61.1% smaller |
| Part 2, compression | 3m32s | 3m53s | 119,460,576 to 48,732,250 bytes; 59.2% smaller |

The paired batch took 17m40.425s from its first click to its last completion. Both translations shared one T4 rental. The second assignment had all three model-cache hits: transcription plus separation took 22.91s, compared with 339.16s on the first assignment. Its 40.85s assignment phase excludes queue time. The overall pipeline remains much longer than GPU model execution. Compression ran on the existing CPU server, with overlapping jobs; these are workload observations, not an isolated CPU-versus-GPU comparison.

The complete test session spanned 43m58s from first click to last completion, including deliberate gaps between rounds. It is not a single-batch latency.

## Acceptance

All five jobs completed. All 66 decoded MP3 durations matched their sources, all 66 translated SRTs passed structure, script, cue ordering/count and timestamp bounds, and all three translation ZIPs passed CRC checks. Maximum observed speech tempo was 1.412x, below the 1.5x cap. Both compressed videos had video and audio durations matching their source: Part 1 490.240s, Part 2 392.560s. Uploaded hashes matched originals. These automated checks do not constitute a human linguistic review.

The interface retained progress across reload. Download All issued HTTP 200 and the server served the full 84,923,884-byte archive, matching the separately CRC-validated public archive. Browser automation did not confirm its local-file completion event; no local browser download is claimed.

Both test GPU rentals automatically terminated; a final AWS read confirmed zero remaining attached test GPU volumes. The application service had zero restarts. Sampled peak service memory was 3.13 GiB and sampled OOM kills were zero; sampling began after the first job started, so these are observations rather than an exhaustive crash proof.

## Incremental cost estimate in USD

- GPU compute: $0.1945–$0.2092, using observed shutdown bounds and $0.526/hour.
- Gemini: $0.111761, from recorded request usage and model-specific pricing.
- Lambda request/duration estimate: $0.001123, including normal expiry activity in the window.
- Temporary EBS: $0.002661; public IPv4: $0.002998; temporary S3 storage: about $0.000008.
- Transfer: $0–$0.020751, depending on the account-wide free allowance; includes result artifacts and relay base64 payload estimate.
- S3 requests: $0.005 allowance, estimated rather than individually metered.

**Estimated incremental total: $0.3130–$0.3535 (report as about $0.31–$0.36).** This is a list-price estimate, not an AWS invoice. It excludes existing DigitalOcean hosting, retained AMI/snapshot storage, taxes, monitoring queries and unmetered Lambda initialization overhead. Credits can reduce billed amounts. CPU compression adds no new rental/API charge but still uses paid hosting. No energy measurement was made.

Pricing: [Google model pricing](https://aistudio.google.com/docs/pricing), [AWS Lambda](https://aws.amazon.com/lambda/pricing/), [AWS S3](https://aws.amazon.com/s3/pricing/), plus AWS Price List API region/SKU records. Private raw usage, logs, identifiers, screenshots and media remain outside Git.

## Observed issues and undeployed proposals

1. Native guest shutdown can return an AWS reason without a timestamp. The live budget guard then retains its full conservative reservation. The tested source fallback uses first observed nonbillable time. Automatic approval review rejected production broker deployment and reap during this interface-only request. The source proposal is not deployed; independent shutdown observations underpin the estimates above.
2. A compression job exposed an unfinished MP4 while processing; ffprobe confirmed it lacked its final MP4 metadata. Completed outputs passed validation. The local proposal hides compression output links and returns HTTP 409 for direct/ZIP downloads until completion. Five security tests, including these route assertions, passed under isolated production-compatible Python 3.12. This proposal is not deployed.

Temporary S3 staging retains its configured one-day expiration. Canonical application outputs and original uploads are retained. No further benchmark jobs are required for this acceptance.
