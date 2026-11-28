# Preinstalled shared GPU acceptance — 29 November 2026 (Hong Kong)

Acceptance: 4/4. Public upload/compression, preinstalled shared-worker execution, full 44-output validation and rental-budget/lifecycle checks are accepted. Source pushes and deployment are separate from these checks.

## Public upload and compression

The browser now uploads media in authenticated 8 MiB requests and submits a completed upload ID. The 1 GiB total file limit remains. Both complete original courses were submitted through the public deployed URL for this benchmark, rather than copied into private API requests. A separate complete 314,101,625-byte course passed public upload and SHA-256 verification, then CPU Fast compression: 122,197,609 bytes (61.1% smaller), 282.198 seconds encoding / 290.843 seconds observed upload-to-completion. Video and audio streams both measured exactly 490.240 seconds. Legacy single-request multipart clients can still exceed the CDN limit and should adopt the chunk protocol. Refresh an already-open page to load the new uploader.

## Full batch result

Two courses totaling 14.7133 source minutes, 22 translated languages each (English excluded): both completed, no language failures. Actual submission-to-last-completion: 1,010.657 seconds (16m51s); polling observed completion at 1,012.497 seconds (16m53s). The previous two-cold-rental run was observed at 20m13s: about 3m21s less in this run (~16.6%). This is an observed comparison, not a controlled performance guarantee; GPU ordering and external provider timing differ. The one-time private-image snapshot took about 40 minutes and is excluded from recurring processing latency. Initial file-upload times and validation are recorded separately in private run metadata.

Both archive CRCs passed. All 44 decoded MP3 sample counts matched the corresponding full source duration. All 44 SRTs passed cue count, order, bounds and target-script checks. Maximum speech tempo was 1.411901×, below the hard 1.5× cap. These checks do not establish human semantic translation quality.

## Warm reuse and remaining startup cost

One physical On-Demand T4 rental processed both sources serially. Software installation time was zero on both tasks. The second, longer course (490.240 seconds) reused the loaded transcription, alignment and separation models: each cache recorded one hit after its initial miss. Its transcription took 9.805 seconds, separation 18.593 seconds (28.398 seconds combined); its assigned GPU phase including transfers/control took 51.084 seconds. This excludes its earlier queue wait.

The first task still had a substantial cold phase: 116.032 seconds runtime imports, 280.880 seconds transcription/model initialization, and 39.840 seconds separation; its assigned GPU phase was 551.744 seconds. EBS mean read latency sampled at roughly 13–47 ms and low worker CPU use are consistent with cold snapshot initialization contributing to the delay. This is not a GPU-power measurement or proof that every second was storage wait. AWS documents increased I/O latency while snapshot-backed volumes initialize: https://docs.aws.amazon.com/ebs/latest/userguide/initalize-volume.html . Paid provisioned initialization and Fast Snapshot Restore were not enabled. Spot was not enabled.

## Resource and lifecycle evidence

Sampled service peak memory: 1,860,009,984 bytes (1.73 GiB). Minimum available host memory: 7,004,614,656 bytes (6.52 GiB). Mean sampled CPU: 20.82% of two cores, 203 samples beginning about six seconds after the first submission. Zero sampled OOM kills, zero automatic restarts, unchanged main process during the full test. Total energy was not measured, and one successful run does not establish crash probability.

The warm process reported stopped after its idle window, but the VM remained running. This real failure was retained in the measured cost. The runner now initiates shutdown and exits without cached CUDA destructors; a focused idle-exit test passed. The private broker expiry path now independently force-terminates an inactive stopped pool; that exact path terminated the actual idle rental. The 25-minute local guard and five-minute sweep remain. No extra GPU rental was launched for the cleanup retest.

## Cost and budget

Full observed rental compute time until AWS entered shutting-down: 844 seconds. At the configured $0.526/hour, GPU compute estimate: $0.12331778. Gemini usage estimate: $0.06837480. Combined estimate: $0.19169258. This includes the observed idle-cleanup delay. Per-job GPU phase estimates sum to $0.08807977 and exclude idle time, so they are not used as the whole-rental total. Estimates are not invoices; exclude image-builder CPU, fixed hosting, EBS/snapshots, IP, transfer, Lambda, taxes and credits.

The old daily launch limit was removed. The live controller uses a $20 monthly GPU rental estimate guard on UTC calendar months, reserving 30 minutes before a launch and reconciling from AWS lifecycle timestamps. Earlier rentals have a conservative baseline. Warm attachments share the existing reservation. This is not an AWS account-wide billing cap; other charges are separate. The private preinstalled AMI and its encrypted snapshot persist; temporary builder/worker instances, disks and job staging are cleaned up.

Focused checks: 17 GPU client/broker tests, one native-runtime-safe idle-exit test, three chunk-store tests and five authentication/security tests. The security checks ran against staged source and isolated data in the server's Python 3.12 runtime; no test dependencies were installed into production. Full-course hardware acceptance supplies the CUDA/cache evidence. Private metadata, credentials, media and transcripts are excluded from Git.
