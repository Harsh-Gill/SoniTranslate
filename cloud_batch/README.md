# Concurrent cloud batch runner

This optional runner prepares each English source once on an outbound-only T4, then translates languages concurrently using Gemini Flash and Edge speech. It does not change the legacy web application's settings or start a persistent GPU service.

The 22 targets are the existing 19 languages plus Bengali, Sinhala and Polish. English remains the source. Voice availability is checked before speech generation.

## Run

Install `requirements.txt` locally and install FFmpeg/FFprobe. Use an existing AWS profile with EC2/S3 permissions and G-instance quota. The launcher is validated for Oregon with a PyTorch 2.8 Ubuntu Deep Learning GPU AMI, a default-network subnet with outbound internet access, and a 40 GiB root disk. Obtain current AMI/network IDs from your account; none are embedded in this repository.

```sh
python cloud_batch/prepare.py runs/my-lowercase-unique-run /path/part1.mp4 /path/part2.mp4 --ami AMI_ID --vpc VPC_ID --subnet SUBNET_ID
python cloud_batch/preprocess.py runs/my-lowercase-unique-run
```

In separate terminals, run the translation and packaging consumers against that same run directory. They wait for preprocessing markers. Set `GEMINI_API_KEY` locally, or point `GEMINI_CONFIG_FILE` at a local Python file that assigns that key. Never commit that file or any run directory.

```sh
python cloud_batch/translate.py runs/my-lowercase-unique-run
python cloud_batch/package.py runs/my-lowercase-unique-run
```

The GPU worker receives only expiring object-scoped URLs, never AWS credentials or the Gemini key. Its security group has no inbound rules. A shutdown timer and local watchdog bound the rental; the controller verifies termination and removes the root disk, security group and private bucket. Keep the controller running through cleanup; inspect `results.json` rather than treating a successful translation as proof of cloud cleanup.

## Timing and acceptance

Speech is always requested at `+0%`. Actual decoded audio determines fit. Above the measured threshold, Gemini rephrases the translation and speech is regenerated. Pitch-preserving tempo adjustment never exceeds **1.5×**. Unresolved timing or numeric constraints fail that language; there is no faster fallback, speech truncation or acceptance of a missing cue. Rephrasing prompts preserve all facts, warnings, conditions and numbers, but native-speaker semantic review is still separate from technical acceptance.

Source audio is demuxed to AAC without an additional encode. FFmpeg decodes arrays before faster-whisper to avoid a PyAV `metadata_errors` API incompatibility. GPU background stems use compact AAC transfers. Faster-whisper `small.en` and Demucs are loaded once and reused across sources. There are no CPU reference or repeated benchmark passes.

Each source is compressed once with H.264 veryfast/CRF26, retaining its original video stream if the encode is larger. Language tracks reuse that video. Packaging produces MP4, 96 kbps MP3 and SRT in a ZIP per source. MP3 is checked against the exact source sample count; MP4 audio/video durations must be within 45 ms, approximately one AAC frame. Loose MP4 and speech caches are removed after archive CRC verification.

The Bengali default is Bengali (Bangladesh). Vietnamese may use the locally installed macOS Linh voice if both Edge voices fail, recorded in the run events. API and speech limits are bounded across all languages. Setup, transfer, GPU preprocessing, translation, rephrasing, synthesis and packaging timings are recorded separately; a sum of stage timings is not a measured end-to-end result.

Run directories contain private transcripts, expiring signed URLs and media. They are deliverables/runtime state and must not be committed.

Gemini requests must originate from a provider-supported location. A regional API rejection stops language processing and retains GPU outputs for reuse; it does not trigger a different provider or an unapproved credential relay. This batch has not yet been accepted end-to-end while its Gemini region issue remains unresolved.
