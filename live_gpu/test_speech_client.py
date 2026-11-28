import base64
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live_site'))
import gpu_client
class SpeechClientTests(unittest.TestCase):
 def test_unconfigured_relay_preserves_existing_path(self):
  with patch.object(gpu_client,'configuration',return_value=None):self.assertIsNone(gpu_client.synthesize_speech('text','voice'))
 def test_keeps_voice_and_returns_audio_without_renting_gpu(self):
  client=Mock();client.call.return_value={'voice':'bn-BD-PradeepNeural','audio_base64':base64.b64encode(b'a'*200).decode()}
  with patch.object(gpu_client,'configuration',return_value={'function':'broker','tts_function':'relay'}),patch.object(gpu_client,'GpuClient',return_value=client) as factory:
   self.assertEqual(gpu_client.synthesize_speech('private text','bn-BD-PradeepNeural'),b'a'*200)
  self.assertEqual(factory.call_args[0][0]['function'],'relay');self.assertEqual(client.call.call_args[0][0],'speech');client.run.assert_not_called()
 def test_wrong_voice_and_empty_audio_are_rejected(self):
  for response in [{'voice':'other','audio_base64':''},{'voice':'same','audio_base64':''},{'error_type':'NoAudioReceived'}]:
   client=Mock();client.call.return_value=response
   with patch.object(gpu_client,'configuration',return_value={'tts_function':'relay'}),patch.object(gpu_client,'GpuClient',return_value=client):
    with self.assertRaises(gpu_client.GpuUnavailable):gpu_client.synthesize_speech('private text','same')
