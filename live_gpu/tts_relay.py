"""Private stateless Edge speech relay. No AWS permissions, provider keys or logging."""
import asyncio
import base64
import json
from pathlib import Path
import re

VOICES = set(json.loads(Path(__file__).with_name('tts_voices.json').read_text()))


def validate(event):
    text, voice, rate = event.get('text'), event.get('voice'), event.get('rate', '+0%')
    if not isinstance(text, str) or not text.strip() or len(text) > 8000:
        raise ValueError('Invalid speech text length')
    if voice not in VOICES or not isinstance(rate, str) or not re.fullmatch(r'[+-]\d{1,2}%', rate):
        raise ValueError('Invalid speech voice or rate')
    if not -30 <= int(rate[:-1]) <= 30:
        raise ValueError('Speech rate outside allowed range')
    return text, voice, rate


async def speak(text, voice, rate):
    import edge_tts
    audio = bytearray()
    async for chunk in edge_tts.Communicate(text, voice, rate=rate, receive_timeout=35).stream():
        if chunk['type'] == 'audio':
            audio.extend(chunk['data'])
            if len(audio) > 3 * 1024 * 1024:
                raise ValueError('Speech result too large')
    if len(audio) < 100:
        raise ValueError('Empty speech result')
    return bytes(audio)


def handler(event, context):
    try:
        text, voice, rate = validate(event)
        audio = asyncio.run(asyncio.wait_for(speak(text, voice, rate), timeout=45))
        return {'audio_base64': base64.b64encode(audio).decode(), 'voice': voice}
    except Exception as error:
        return {'error_type': type(error).__name__}
