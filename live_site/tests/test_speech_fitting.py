import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from speech_fitting import regenerate_overlong

class SpeechFittingTests(unittest.TestCase):
    def test_remeasures_multiple_regenerations_and_keeps_successful_clip(self):
        cues=[dict(start=0,end=1,text='long safety phrase'),dict(start=2,end=3,text='already fits')]
        lengths={'long':2.4,'good':.8,'new0':1.8,'new1':1.3};requests=[];messages=[]
        def rephrase(cues,durations,attempt):
            return [dict(cues[0],text='shorter '+str(attempt)),dict(cues[1])]
        def synthesize(cues,attempt):
            requests.append([s['text'] for s in cues]);return ['new'+str(attempt)]
        result,files=regenerate_overlong(cues,['long','good'],lengths.__getitem__,rephrase,synthesize,messages.append)
        self.assertEqual(files,['new1','good']);self.assertEqual(len(requests),2)
        self.assertTrue(all(len(request)==1 for request in requests));self.assertEqual(result[1],cues[1])
        self.assertEqual(len(messages),2)
    def test_no_api_or_speech_call_when_every_clip_fits(self):
        def forbidden(*args):raise AssertionError('Should not regenerate valid speech')
        cues=[dict(start=0,end=1,text='fits')]
        result,files=regenerate_overlong(cues,['good'],lambda path:1.2,forbidden,forbidden)
        self.assertEqual(result,cues);self.assertEqual(files,['good'])
    def test_impossible_phrase_is_bounded_and_not_truncated(self):
        calls=[];cues=[dict(start=0,end=1,text='retain complete safety meaning')]
        def rephrase(rows,durations,attempt):calls.append(attempt);return rows
        result,files=regenerate_overlong(cues,['long'],lambda path:3,rephrase,lambda *args:self.fail('unchanged text must not synthesize'))
        self.assertEqual(calls,[0,1,2]);self.assertEqual(result,cues);self.assertEqual(files,['long'])
