import ast
import asyncio
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock,patch

class NoAudioReceived(Exception):pass
class FallbackTests(unittest.TestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup);self.output=str(Path(self.folder.name)/'speech.mp3')
  tree=ast.parse((Path(__file__).resolve().parents[1]/'live_site/translate_audio.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='_generate_tts_segment')
  self.semaphore=threading.BoundedSemaphore(1)
  class Stream:
   async def save(inner,path):raise NoAudioReceived('private failure')
  self.ns={'asyncio':asyncio,'Path':Path,'_SPEECH_LIMIT':self.semaphore,'_SPEECH_TIMEOUT_SECONDS':1,'edge_tts':types.SimpleNamespace(Communicate=lambda *a,**k:Stream(),exceptions=types.SimpleNamespace(NoAudioReceived=NoAudioReceived))}
  exec(compile(ast.Module(body=[node],type_ignores=[]),'<speech-fallback>','exec'),self.ns)
 def run_speech(self,helper):
  module=types.ModuleType('gpu_client');module.synthesize_speech=helper
  with patch.dict(sys.modules,{'gpu_client':module}):asyncio.run(self.ns['_generate_tts_segment']('Every word 2','si-LK-SameeraNeural',self.output,rate='+0%'))
 def test_missing_native_audio_uses_same_content_voice_and_rate(self):
  helper=Mock(return_value=b'valid-provider-bytes');self.run_speech(helper);helper.assert_called_once_with('Every word 2','si-LK-SameeraNeural','+0%');self.assertEqual(Path(self.output).read_bytes(),b'valid-provider-bytes');self.assertTrue(self.semaphore.acquire(blocking=False))
 def test_disabled_relay_raises_original_failure(self):
  with self.assertRaises(NoAudioReceived):self.run_speech(Mock(return_value=None))
  self.assertFalse(Path(self.output).exists());self.assertTrue(self.semaphore.acquire(blocking=False))
 def test_relay_failure_never_creates_placeholder_audio(self):
  with self.assertRaises(RuntimeError):self.run_speech(Mock(side_effect=RuntimeError('relay failed')))
  self.assertFalse(Path(self.output).exists());self.assertTrue(self.semaphore.acquire(blocking=False))
