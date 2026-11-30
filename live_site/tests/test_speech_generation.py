"""Exercise real async scheduling/fallback logic without provider or heavy ML imports."""
import ast,asyncio,os,tempfile,types,unittest
from pathlib import Path
from unittest.mock import Mock,patch,AsyncMock
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def generator(helper):
    tree=ast.parse((ROOT/'translate_audio.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='generate_tts');node.decorator_list=[]
    sf=types.SimpleNamespace(read=lambda path:(np.full(100,.1),1000),write=Mock())
    namespace=dict(asyncio=asyncio,os=os,Path=Path,np=np,sf=sf,_generate_tts_segment=helper,_estimate_tts_rate=lambda *a:'+0%')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'speech_generation','exec'),namespace)
    return namespace['generate_tts']

class SpeechGenerationTests(unittest.TestCase):
    def test_hindi_final_attempt_splits_and_preserves_every_word_and_voice(self):
        text='एक दो तीन चार पांच छह';calls=[]
        async def speech(text,voice,path,rate):
            calls.append((text,voice,rate))
            if len(calls)<=2:raise RuntimeError('provider returned no audio')
        with tempfile.TemporaryDirectory() as folder,patch.object(asyncio,'sleep',new=AsyncMock()):
            result=generator(speech)([dict(start=0,end=3,text=text)],'hi',folder,voice='hi-IN-MadhurNeural',natural_rate=True)
        self.assertEqual(' '.join(c[0] for c in calls[2:]),text)
        self.assertTrue(all(c[1:] == ('hi-IN-MadhurNeural','+0%') for c in calls))
        self.assertEqual(len(result),1)
