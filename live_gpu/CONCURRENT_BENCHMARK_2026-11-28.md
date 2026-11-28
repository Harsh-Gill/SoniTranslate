# Two full videos, 22 languages each — 2026-11-28

Acceptance: 2/2 completed, 44/44 decoded MP3 durations exact, 44/44 subtitle cue counts, bounds, order and target scripts passed; both ZIP CRCs passed. Maximum tempo 1.411901×, below hard 1.5×. These checks do not substitute for human semantic translation review.

The unchanged deployed API processed 14.7133 source minutes. Both jobs were submitted together. Actual last completion: 1,208.944 seconds (20m09s); polling observed terminal states at 1,213.410 seconds (20m13s). Validation was outside this interval. Part 1 completed in 785.917 seconds (13m06s); Part 2 in 1,207.813 seconds including 482.242 seconds waiting for the GPU slot. Authenticated loopback reused byte-verified original uploads; public large-upload HTTP 413 remains unresolved.

One billable T4 slot, separate cold rental per video. Observed overlap of Part 1 language generation with Part 2 GPU phase: 289.345 seconds. This is not a warm shared-worker benchmark or controlled sequential-versus-parallel comparison. No video-compression benchmark was included.

Estimated Gemini usage: $0.07328835; GPU: $0.13869776; combined: $0.21198611. Usage-priced estimates, not invoices; exclude fixed hosting, EBS, IPv4, transfers, Lambda, taxes and credits. All recorded Gemini requests were priced. Part 1 GPU $0.070478 / Gemini $0.043040; Part 2 GPU $0.068220 / Gemini $0.030248.

Resource sampler started about six minutes into the batch: 166 five-second samples, peak service memory 1,748,115,456 bytes (1.63 GiB), minimum available host memory 6,840,229,888 bytes (6.37 GiB), mean sampled CPU 25.66% of two cores. Zero sampled OOM kills, zero service restarts, same main PID. This shows headroom for this run, not a statistical crash-rate guarantee. Total energy and GPU power were not measured.

Next optimizations, not deployed: preinstall packages/models in a private image; keep one loaded worker for a finite batch and terminate afterward; persist checkpoints before considering Spot. Dependencies plus imports cost about 119–126 seconds per rental, with other cold-start overhead also present. Faster GPU hardware alone cannot remove provider speech latency and software setup.

Read-only Spot quote in selected Oregon AZ at 2026-11-28 12:00 UTC: $0.2572/hour versus $0.526/hour On-Demand (~51.1% lower compute rate). Rates change and interruptions require recovery; no Spot setting was changed. At the same rental duration this would reduce GPU estimate from about $0.139 to $0.068, before interruption overhead. Sources: https://aws.amazon.com/ec2/spot/pricing/ and https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html

Reproduce with benchmark_concurrent.py, resume an interrupted monitor with --resume, then run analyse_concurrent.py against the result directory with --application-root pointing to the deployed source. Private raw metadata, account state, media, transcript text and credentials stay outside Git.
