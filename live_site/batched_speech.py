"""Experimental speech batching. Not enabled in the production pipeline.

Split only when provider word metadata accounts for every source character and
lands exactly on every cue boundary. Callers must fall back on alignment errors.
"""
import html
import unicodedata


class BoundaryMismatch(ValueError):
    pass


def normalized(text):
    text = unicodedata.normalize('NFC', html.unescape(text))
    return ''.join(c for c in text if c.isalnum() or unicodedata.category(c).startswith('M'))


def cue_ranges(texts, boundaries, duration, padding=.06):
    """Return non-overlapping source-accounted ranges in seconds."""
    expected = [normalized(text) for text in texts]
    if not all(expected):
        raise BoundaryMismatch('Empty normalized cue')
    words = []
    for item in boundaries:
        text = normalized(item['text'])
        if text:
            start = item['offset'] / 10_000_000
            end = start + item['duration'] / 10_000_000
            if start < 0 or end <= start or end > duration + .08:
                raise BoundaryMismatch('Invalid word timing')
            if words and start < words[-1][1] - .001:
                raise BoundaryMismatch('Overlapping words')
            words.append((start, end, text))
    if ''.join(word[2] for word in words) != ''.join(expected):
        raise BoundaryMismatch('Provider text differs from source cues')
    ranges = []
    index = 0
    for cue in expected:
        start_index = index
        consumed = ''
        while len(consumed) < len(cue) and index < len(words):
            consumed += words[index][2]
            index += 1
        if consumed != cue:
            raise BoundaryMismatch('A provider word crosses a cue boundary')
        left = max(0, words[start_index][0] - padding,
                   (words[start_index - 1][1] + words[start_index][0]) / 2
                   if start_index else 0)
        right = min(duration, words[index - 1][1] + padding,
                    (words[index - 1][1] + words[index][0]) / 2
                    if index < len(words) else duration)
        if right <= left:
            raise BoundaryMismatch('Empty cue audio window')
        ranges.append((left, right))
    return ranges


async def request_batch(texts, voice, timeout=60):
    """One ordinary Edge request; no voice/gender/rate substitution."""
    import asyncio
    import edge_tts
    audio = bytearray()
    boundaries = []

    async def collect():
        async for item in edge_tts.Communicate(
            '\n'.join(texts), voice, rate='+0%', boundary='WordBoundary'
        ).stream():
            if item['type'] == 'audio':
                audio.extend(item['data'])
            elif item['type'] == 'WordBoundary':
                boundaries.append(item)
        if not audio:
            raise BoundaryMismatch('Provider returned no audio')
        return bytes(audio), boundaries
    return await asyncio.wait_for(collect(), timeout)


async def render_batches(segments, voice_map, audio_dir, individual, shared_limit,
                         language_limit, request=None, batch_size=8, emit=None):
    """Experimental initial TTS with exact-text alignment and original fallback.

    `individual` is the existing, bounded retry/relay implementation. All normal
    voice selection, fitting and output-duration checks remain with the caller.
    """
    import asyncio
    import io
    import time
    import uuid
    from pathlib import Path
    import numpy as np
    import soundfile as sf
    request = request or request_batch
    emit = emit or (lambda *a, **k: None)
    groups = []
    default_voice = next(iter(voice_map.values()))
    for index, segment in enumerate(segments):
        speaker = segment.get('speaker', 'SPEAKER_00')
        voice = voice_map.get(speaker, default_voice)
        text = segment.get('text', '').strip()
        key = (speaker, voice)
        if (not groups or groups[-1]['key'] != key or
                len(groups[-1]['indices']) >= batch_size or
                groups[-1]['bytes'] + len(text.encode('utf-8')) + 1 > 3000 or not text):
            groups.append({'key': key, 'indices': [], 'texts': [], 'bytes': 0})
        groups[-1]['indices'].append(index)
        groups[-1]['texts'].append(text)
        groups[-1]['bytes'] += len(text.encode('utf-8')) + 1
    disabled = False
    output = [None] * len(segments)

    async def original(group):
        paths = await asyncio.gather(*(individual(i, segments[i]) for i in group['indices']))
        for i, path in zip(group['indices'], paths):
            output[i] = path

    async def run(group):
        nonlocal disabled
        if disabled or len(group['indices']) == 1 or not all(group['texts']):
            return await original(group)
        staged = []
        started = time.monotonic()
        try:
            payload = None
            async with language_limit:
                if not disabled:
                    while not shared_limit.acquire(blocking=False):
                        await asyncio.sleep(.05)
                    try:
                        payload = await request(group['texts'], group['key'][1])
                    finally:
                        shared_limit.release()
            if payload is None:
                raise BoundaryMismatch('Batching was disabled by another group')
            audio, words = payload
            samples, sr = sf.read(io.BytesIO(audio))
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            ranges = cue_ranges(group['texts'], words, len(samples) / sr)
            for index, (left, right) in zip(group['indices'], ranges):
                clip = samples[round(left*sr):round(right*sr)]
                valid = np.where(np.abs(clip) > .001)[0]
                if not len(valid):
                    raise BoundaryMismatch('A batched cue contains no narration')
                pad = int(.05*sr)
                clip = clip[max(0, valid[0]-pad):valid[-1]+1+pad]
                target = Path(audio_dir) / f'{index:04d}.ogg'
                temporary = target.with_name(target.name+'.'+uuid.uuid4().hex+'.part')
                staged.append((index, temporary, target))
                sf.write(temporary, clip, sr, format='OGG', subtype='VORBIS')
            # Publish only after every cue in this group has been validated.
            for index, temporary, target in staged:
                temporary.replace(target)
                output[index] = str(target)
            emit('speech_batch', voice=group['key'][1], cues=len(staged), outcome='returned',
                 elapsed_seconds=time.monotonic()-started)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            disabled = True
            emit('speech_batch', voice=group['key'][1], cues=len(group['indices']), outcome='fallback',
                 error_type=type(error).__name__, elapsed_seconds=time.monotonic()-started)
            await original(group)
        finally:
            for index, temporary, target in staged:
                temporary.unlink(missing_ok=True)

    tasks = [asyncio.create_task(run(group)) for group in groups]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    if any(path is None for path in output):
        raise BoundaryMismatch('Missing batched cue output')
    return output
