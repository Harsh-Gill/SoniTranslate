# Seven-video live GPU batch — 2 December 2026

Seven original videos were selected together and freshly uploaded through the live interface. Current defaults were preserved: translation and compression, all 22 targets, male voice, automatic source-language detection, base ASR, Gemini, MP3/SRT, existing vocal-removal/background settings, and smallest GPU compression. Source durations ranged from 4m27s to 7m29s, totaling 43.364 minutes.

## Measured result

- Seven of seven jobs completed, delivering 154 translated audio/SRT pairs and seven compressed videos.
- Batch wall time, first upload action to last job completion: **1h 49m 29s**.
- Upload/admission period: **4m 50s**.
- Mean processing time: **28m 26s**, excluding initial job-worker queue wait; observed range 19m13s–33m53s.
- Mean initial queue wait: **39m 31s**. Two job workers, six shared language workers and one GPU slot were used.
- Mean stages: preprocessing including GPU-slot waits 9m 35s; translation/speech/audio assembly 15m 04s; compression including rental/slot waits 3m 47s.

One initial Romanian language attempt exceeded the timing-fit guard. Automatic failed-language recovery succeeded; all 42 files from the other 21 completed language pairs remained byte-for-byte unchanged. Thus 153/154 initial attempts succeeded and 154/154 outputs were delivered after automatic recovery. No manual retry or whole-job rerun was needed. The hard speed cap was preserved.

## Finite acceptance — 4/4

1. Restart regression: an actual child process was killed with two active jobs and one queued, then a new process recovered all three. Completed Hindi audio, completed compression and source uploads remained intact. This uses deterministic provider/media fixtures, not a deliberate live production interruption.
2. Live batch: seven independent fresh uploads completed all requested operations and targets; no jobs were lost. No production restart or OOM kill occurred. Service peak memory was 3.96 GiB.
3. Delivered media: all 154 audio tracks decoded to exactly the source duration at 24 kHz. All target SRTs passed the seven-second, two-line, 42-character and non-overlap limits. All seven compressed videos fully decoded with zero source-duration change. Source hashes matched all seven originals. Maximum applied tempo factor was 1.5. Authenticated audio, SRT and compressed-video download routes passed for every job with clean original filenames. A complete 46-file ZIP was downloaded through the ordinary route; all CRCs and clean entry names passed. The temporary validation download was removed afterward.
4. Timing/resource evidence: exact job timestamps, safe worker metrics, source hashes, file checks and recovery comparisons were retained privately. No private recordings, raw transcripts, account/session state, credentials or generated media are committed. A concise timing report and download links are provided in the local canvas.

The source was verified byte-for-byte against deployed pipeline and web files (tested source `9cfa8df`). Focused checks comprise six security/route tests and the killed-process restart regression, plus JavaScript syntax. Earlier valid pipeline tests were reused.

Completed media validation ran once at low CPU priority, starting while the final video used remote GPU preprocessing. This is an observed production batch, not an isolated single-video latency or CPU-versus-GPU comparison. Later videos include substantial initial queue waits. The previous seven-video compression-only server batch was 13m15s and excluded translation, the first upload and local packaging.

The server remained 93.8% full, with 5.05 GB available. Existing user files were not removed. This is a concrete capacity limit for ongoing use, even though this batch completed successfully. Provider/timing recovery is bounded; this acceptance does not guarantee every future external request succeeds on its first attempt.

GPU cleanup: five distinct temporary T4 rentals served this batch; none remained active. EC2 explicitly showed the three newer instances terminated. The two older terminated records had aged out of EC2 listings and had already-settled broker reservations from nonbillable AWS states. All five reservations were settled. No global cleanup action or unrelated resource mutation was used.

Only a static display-name correction was published while the batch ran. It did not restart the service, alter pipeline code or change processing settings.
