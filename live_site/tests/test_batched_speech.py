import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('batched', Path(__file__).parents[1]/'batched_speech.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def word(text, start, seconds=.2):
    return dict(text=text, offset=round(start*10_000_000), duration=round(seconds*10_000_000))


class BatchBoundaryTests(unittest.TestCase):
    def test_exact_words_split_without_overlap(self):
        ranges = module.cue_ranges(['Safety first.', 'Wear PPE.'], [
            word('Safety', .1), word('first', .4), word('Wear', .8), word('PPE', 1.1)], 1.5)
        self.assertEqual(len(ranges), 2)
        self.assertLessEqual(ranges[0][1], ranges[1][0])

    def test_missing_or_repeated_words_are_rejected(self):
        for words in ([word('Safety', .1)], [word('Safety', .1), word('Safety', .4)]):
            with self.assertRaises(module.BoundaryMismatch):
                module.cue_ranges(['Safety first'], words, 2)

    def test_padding_cannot_overlap_across_short_pauses(self):
        ranges = module.cue_ranges(['A', 'B'], [word('A', .1), word('B', .35)], 1)
        self.assertLessEqual(ranges[0][1], ranges[1][0])

    def test_word_crossing_caption_boundary_is_rejected(self):
        with self.assertRaises(module.BoundaryMismatch):
            module.cue_ranges(['安全', '第一'], [word('安全第一', .1)], 1)

    def test_indic_combining_marks_and_numbers_are_preserved(self):
        ranges = module.cue_ranges(['सुरक्षा 123', 'पहले'], [word('सुरक्षा', .1), word('123', .4), word('पहले', .8)], 2)
        self.assertEqual(len(ranges), 2)
        with self.assertRaises(module.BoundaryMismatch):
            module.cue_ranges(['सुरक्षा'], [word('सरक्षा', .1)], 1)

    def test_invalid_or_overlapping_time_is_rejected(self):
        for words in ([word('A', -.1)], [word('A', .9)], [word('A', .1), word('B', .2)]):
            with self.assertRaises(module.BoundaryMismatch):
                module.cue_ranges(['A B' if len(words)==2 else 'A'], words, 1)


class BatchRenderTests(unittest.IsolatedAsyncioTestCase):
    async def test_ambiguous_metadata_uses_original_cues_with_same_voice(self):
        import tempfile, asyncio, threading, io
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as directory:
            audio=io.BytesIO();sf.write(audio,.2*np.sin(np.arange(8000)*.1),8000,format='WAV')
            calls=[]
            async def request(texts,voice):
                calls.append(('batch',voice))
                return audio.getvalue(),[word('Wrong',.1)]
            async def original(i,segment):
                calls.append(('original',i));return f'original-{i}.ogg'
            segments=[{'text':'Safety'},{'text':'first'}]
            paths=await module.render_batches(segments,{'SPEAKER_00':'male-voice'},directory,
                original,threading.BoundedSemaphore(1),asyncio.Semaphore(1),request=request)
            self.assertEqual(paths,['original-0.ogg','original-1.ogg'])
            self.assertEqual(calls,[('batch','male-voice'),('original',0),('original',1)])
            self.assertEqual(list(Path(directory).iterdir()),[])

    async def test_valid_batch_outputs_decodable_ordered_clips(self):
        import tempfile, asyncio, threading, io
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as directory:
            audio=io.BytesIO();sf.write(audio,.2*np.sin(np.arange(8000)*.1),8000,format='WAV')
            async def request(texts,voice):return audio.getvalue(),[word('Safety',.1),word('first',.5)]
            async def original(i,segment):self.fail('Unexpected individual fallback')
            shared=threading.BoundedSemaphore(1)
            paths=await module.render_batches([{'text':'Safety'},{'text':'first'}],
                {'SPEAKER_00':'male-voice'},directory,original,shared,asyncio.Semaphore(1),request=request)
            self.assertEqual(len(paths),2)
            self.assertTrue(all(sf.info(p).frames>0 for p in paths))
            self.assertTrue(shared.acquire(blocking=False))
            self.assertFalse(list(Path(directory).glob('*.part')))

    async def test_failed_fallback_raises_without_placeholder_audio(self):
        import tempfile, asyncio, threading
        with tempfile.TemporaryDirectory() as directory:
            async def request(texts,voice):raise ConnectionError('provider failure')
            async def original(i,segment):raise RuntimeError('individual also failed')
            with self.assertRaisesRegex(RuntimeError,'individual also failed'):
                await module.render_batches([{'text':'A'},{'text':'B'}],{'SPEAKER_00':'male'},
                    directory,original,threading.BoundedSemaphore(1),asyncio.Semaphore(1),request=request)
            self.assertEqual(list(Path(directory).iterdir()),[])
