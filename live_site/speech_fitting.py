"""Measured, bounded regeneration of only the narration that does not fit."""
from subtitle_layout import allocate_speech_windows


def regenerate_overlong(segments, audio_files, duration, rephrase, synthesize,
                        progress=lambda message: None, max_speed=1.5, max_rounds=3):
    segments = [dict(s) for s in segments]
    audio_files = list(audio_files)
    for attempt in range(max_rounds):
        durations = [duration(path) for path in audio_files]
        segments = allocate_speech_windows(segments, durations, max_speed=max_speed)
        overlong = [i for i, (s, seconds) in enumerate(zip(segments, durations))
                    if seconds > (s['end'] - s['start']) * max_speed + .001]
        if not overlong:
            return segments, audio_files
        progress(f'Rephrasing & regenerating {len(overlong)} overlong segments (pass {attempt + 1}/{max_rounds})')
        corrected = rephrase(segments, durations, attempt)
        changed = [i for i in overlong if corrected[i].get('text') != segments[i].get('text')]
        if changed:
            replacements = synthesize([corrected[i] for i in changed], attempt)
            if len(replacements) != len(changed):
                raise ValueError('Regenerated speech count does not match corrected segments')
            for i, path in zip(changed, replacements):
                segments[i] = corrected[i]
                audio_files[i] = path
    # Assembly retains its final hard-cap guard if meaning cannot be fitted.
    return allocate_speech_windows(segments, [duration(p) for p in audio_files],
                                   max_speed=max_speed), audio_files
