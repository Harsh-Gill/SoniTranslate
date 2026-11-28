# Metadata-only metering for the deployed CPU site

This directory preserves the instrumentation deployed on 2026-11-28. The deployed web application has evolved separately from the older prototype at repository root; apply the patch to the matching production baseline, not blindly to the prototype.

`instrumentation.patch` adds timing, token usage and tempo events without changing providers, worker limits, speech fitting, compression settings or HTTP routes. `job_metrics.py` belongs beside the live `translate_audio.py`. Nested executor contexts retain job and language identifiers.

Recorded fields are job/language identifiers, stage names, elapsed time, exception type, provider hostname, requested/returned model, HTTP status and token counts. Prompts, transcripts, generated text, headers, API keys and full URLs are excluded. Logging is best effort and cannot change job outcomes. Files use mode 0600 inside a mode-0700 directory. Configure `SONITRANSLATE_METRICS_DIR`, or use `$SONITRANSLATE_DATA/metrics` (default `/var/lib/sonitranslate/metrics`). Retention must be managed by the operator.

The standalone optimisation worker is not wrapped in a job context in this revision: measure its submission/completion timestamps externally. Optimisation stages inside translation jobs inherit the translation job context. A job-returned event is not proof of success; use the application job status.

## Reproduce safely

1. Back up the current source and confirm no queued/processing jobs before a service restart.
2. Verify the three baseline hashes below. If different, inspect and adapt the patch instead of forcing it.
3. Copy `job_metrics.py` to the application root and run `patch --dry-run -p1 < instrumentation.patch` from that root; apply only after the dry run succeeds.
4. Run the focused tests, compile the changed source and import the staged application against isolated test data using the service's Python environment.
5. Deploy the checked files, restart while idle, verify the ordinary health route and roll back the backup if startup fails. Existing in-memory sessions are invalidated by restart.

Baseline SHA-256:

- `translate_audio.py`: `cef17ae3b5dfc8b3ee31dac1afdcd9ccba17fb0774c97a9b51ff40aaebaabf12`
- `webapp/main.py`: `f32035de27ea859f864aacdc6db9f047bd30a28fda776bc6f32aa0d256e3013c`
- `webapp/optimise.py`: `196cf7525fb1a7d01588ff38e31e0609b2421eac0b99523b84b39710cb9b7368`

Focused test command: `python -m unittest discover -s live_metering -p 'test_job_metrics.py' -v`.

The deployed site uses CPU processing with six language workers, six LLM slots, twelve global speech slots and three speech slots per language. AWS GPU rental is not connected. Full-file benchmarks must distinguish public upload time/failures, private staging, processing, download and isolated compression comparisons. Token-based cost is a reconstruction at published model rates, not an invoice; missing usage is unknown, not zero.
