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
