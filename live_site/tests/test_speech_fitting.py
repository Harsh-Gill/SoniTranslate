import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from speech_fitting import regenerate_overlong,borrow_neighbouring_time

class SpeechFittingTests(unittest.TestCase):
    def test_remeasures_multiple_regenerations_and_keeps_successful_clip(self):
        cues=[dict(start=0,end=1,text='long safety phrase'),dict(start=1.05,end=2.05,text='already fits')]
        lengths={'long':2.4,'good':.8,'new0':1.8,'new1':1.3};requests=[];messages=[]
        def rephrase(cues,durations,attempt):
            return [dict(cues[0],text='shorter '+str(attempt)),dict(cues[1])]
        def synthesize(cues,attempt):
            requests.append([s['text'] for s in cues]);return ['new'+str(attempt)]
        from unittest.mock import patch
        with patch('speech_fitting.borrow_neighbouring_time',side_effect=lambda cues,*args:cues):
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

    def test_borrows_neighbour_slack_without_rephrasing_or_speed_violation(self):
        cues=[dict(start=0,end=1,text='keep all safety facts'),dict(start=1.05,end=4,text='short next phrase')]
        result=borrow_neighbouring_time(cues,[1.91,1.0],4)
        self.assertEqual([c['text'] for c in result],[c['text'] for c in cues])
        self.assertGreater(result[0]['end'],1.91/1.5)
        self.assertLessEqual(abs(result[1]['start']-cues[1]['start']),1)
        self.assertLessEqual(result[0]['end']+.05,result[1]['start']+.000001)
        self.assertLessEqual(result[-1]['end'],4)
    def test_last_caption_can_use_previous_slack_without_extending_video(self):
        cues=[dict(start=0,end=3,text='previous'),dict(start=3.05,end=4,text='full final instruction')]
        result=borrow_neighbouring_time(cues,[1,1.91],4)
        self.assertLess(result[1]['start'],3.05);self.assertLessEqual(result[-1]['end'],4)
        self.assertGreaterEqual(result[-1]['end']-result[-1]['start'],1.91/1.5)
    def test_dense_timeline_cannot_drift_or_exceed_caption_limit(self):
        cues=[dict(start=0,end=1,text='a'),dict(start=1.05,end=2,text='b')]
        self.assertEqual(borrow_neighbouring_time(cues,[3,3],2),cues)
        self.assertEqual(borrow_neighbouring_time(cues,[12,1],20),cues)

    def test_measured_long_clip_is_resegmented_without_rephrasing_or_replacing_good_audio(self):
        from subtitle_layout import validate,compact
        text='Ensure every crew member understands all safety procedures.'
        cues=[dict(start=0,end=6.95,text=text,caption_group=0,caption_window_start=0,caption_window_end=10),dict(start=10.05,end=12,text='Already fits',caption_group=1,caption_window_start=10.05,caption_window_end=12)]
        durations={'long':11,'good':.8,'split-a':5.5,'split-b':5.5};calls=[]
        def synthesize(rows,attempt):calls.append(rows);return ['split-a','split-b']
        def forbidden(*args):self.fail('Text should not need AI rephrasing')
        result,files=regenerate_overlong(cues,['long','good'],durations.__getitem__,forbidden,synthesize,video_seconds=12)
        self.assertEqual(files,['split-a','split-b','good']);self.assertEqual(len(calls),1)
        self.assertEqual(compact(''.join(row['text'] for row in result)),compact(text+'Already fits'))
        validate(result)
