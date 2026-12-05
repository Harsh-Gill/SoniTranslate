# Speed experiments — 5 December 2026

The main design issue is repeatedly discarding initialized runtime/model storage.
The first experiment establishes a substantially faster restart path without
keeping GPU compute running. The second reduces speech-request overhead while
retaining the existing final fitting and integrity guards.

## Same-input GPU restart experiment

After explicit approval, one budget-reserved T4 was used under a fixed 25-minute
overall deadline. The experimental worker bundle selection was restored to the
production selection immediately after launch and independently verified. The
normal $20 compute guard was preserved. Only the owned test instance was stopped,
restarted and terminated; no live worker was targeted.

The same 267.200-second input, model, separation setting, root disk, instance ID
and T4 class were used for both passes. Input upload was complete before either
timed boot. The second pass cleared RAM/VRAM by stopping the instance; it was not
merely another task in an already-running process.

Fresh launch request to complete preprocessing: **648.63s (10m49s)**.
Restart request to complete preprocessing: **69.38s (1m09s)**.
Reduction: **89.30%**. This is preprocessing, not full translation/compression.

Fresh-pass imports took 138.27s, transcription/model-loading/alignment 351.87s,
and vocal separation 46.85s. Restart imports took 7.11s, transcription/alignment
23.90s, and separation 11.54s. GPU ready was reported about 22s after restart.

Both passes produced identical transcript text and 477 word records. Maximum
word start/end difference was 0.000s. Both separated backgrounds fully decoded
and measured exactly 267.200 seconds.

The guest OS powered off cleanly, but EC2 remained in stopping for over five
minutes. After verifying completed artifacts and ownership, a force-completion
of that stop was used. Production design must explicitly reconcile stuck stops;
this result is not evidence that guest-only shutdown always completes promptly.
The test GPU was then terminated and its temporary root disk removed.

## Speech batching and safe fallback

Experimental `SONITRANSLATE_TTS_BATCH=1` uses up to eight cues in one request,
retaining the selected voice and natural rate. Provider word metadata must
account for every normalized source character and land on each cue boundary.
The resulting audio is split into individual cue files; subtitles remain short.
Missing/ambiguous metadata or provider errors use the original individual-cue
retry/relay implementation. After a failure, further batching is disabled for
that language invocation. Korean bypasses batching because the sample exposed
provider words spanning cue boundaries.

The full translated course text was tested in all 22 male target voices on one
local environment, with six language workers and twelve global requests in both
modes. No translation/GPU requests were part of this TTS component comparison.

Individual generation: **228.92s (3m49s)**, 22/22 languages, 1,509 decodable,
non-silent cue files. Batched generation: **141.34s (2m21s)**, also 22/22 and
1,509 files: **38.26% lower elapsed time** in this run.

There were 190 batch attempts; 13 fell back successfully to the original path:
12 boundary mismatches and one provider connection closure. Bengali, Sinhala
and Filipino used these dynamic fallbacks. No gender substitution was introduced.

Eight-cue samples did not consistently improve latency. Equal-concurrency
24-cue tests reduced 24 logical requests to three: first-pass gains ranged
19–49% across Hindi, Polish, Spanish and Chinese. Reversing test order also
favored batching, but latency varied substantially. Provider warming/caching
and jitter prevent treating the small samples as an end-to-end speed guarantee.

## Final export integrity

Using the batched cue files and the existing fitting, assembly, background mix
and export code, all 22 MP3/SRT outputs passed. Both candidate and baseline
cue sets fit under 1.5 after existing speech-window allocation/borrowing without
additional rephrasing on this already-translated test corpus.

Every final MP3 decoded to exactly **267,200 ms**. SRT timing, video boundaries,
seven-second duration and two-line/42-character checks passed. Maximum actual
speech acceleration was **1.4928**. Final assembly/mixing/export validation took
32.74s locally, separately from the TTS timing. This does not replace a fresh
full-site run using newly translated text under the production lifecycle.

Focused checks: nine boundary/render tests, five worker/probe tests, one broker
test proving normal job options cannot enable restart probes, and eleven
existing direct speech reliability tests passed. No frontend was changed.

## Cost and production design

The owned test remained within its approved reservation of $0.263. A conservative
elapsed-time compute bound including stopped/setup time was below $0.18 at the
configured $0.526/hour. No persistent test disk is intentionally retained.

AWS Price List returned standard Oregon gp3 storage at **$0.08/GB-month**:
retaining a 40 GB initialized disk would cost **$3.20/month**. Stopped instances
do not incur instance compute usage; storage remains billed. Sources:
[AWS stop/start billing](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_StopInstances.html),
[EBS pricing](https://aws.amazon.com/ebs/pricing/).

Before production persistent-worker support, implement a proper stopped/starting/
running/stopping lifecycle, fresh signed job configuration on restart, per-
activation budget accounting and hard-stop reconciliation. Reserve disk cost
inside the $20 monthly allowance. Clear course files before parking; retain
public software/models, not provider keys or private course data.

Production worker lifecycle and batching remain unchanged/off after this
experiment. The tested candidates require a combined live acceptance run before
promising a 5–10 minute end-to-end latency. Raw course media, transcripts,
account/session data and private experiment records are excluded from Git.
