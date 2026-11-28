import base64
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('tts_relay',Path(__file__).with_name('tts_relay.py'))
relay=importlib.util.module_from_spec(spec);spec.loader.exec_module(relay)

class RelayTests(unittest.TestCase):
 def test_rejects_unknown_voices_oversize_text_and_excessive_rate(self):
  for row in [dict(text='hello',voice='untrusted'),dict(text='x'*8001,voice='ru-RU-DmitryNeural'),dict(text='hello',voice='ru-RU-DmitryNeural',rate='+50%')]:
   self.assertEqual(relay.handler(row,None),{'error_type':'ValueError'})
 def test_returns_same_voice_audio_without_text_in_response(self):
  async def speech(text,voice,rate):return b'actual audio bytes'
  with patch.object(relay,'speak',speech):result=relay.handler(dict(text='private content',voice='ru-RU-DmitryNeural'),None)
  self.assertEqual(base64.b64decode(result['audio_base64']),b'actual audio bytes')
  self.assertEqual(result['voice'],'ru-RU-DmitryNeural');self.assertNotIn('private content',str(result))
 def test_provider_failure_reports_only_exception_type(self):
  async def speech(*args):raise RuntimeError('private text and URL')
  with patch.object(relay,'speak',speech):self.assertEqual(relay.handler(dict(text='private content',voice='ru-RU-DmitryNeural'),None),{'error_type':'RuntimeError'})
