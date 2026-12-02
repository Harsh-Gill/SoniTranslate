import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from subtitle_layout import split_captions,validate,compact,write_srt,allocate_speech_windows
class SubtitleTests(unittest.TestCase):
    def test_oversized_single_asr_segment_is_split(self):
        source=[dict(start=73.53,end=108.99,text=('Ensure all crew understand cargo hazards and safety procedures. '*10).strip())]
        result=split_captions(source)
        self.assertGreater(len(result),1);self.assertEqual(result[0]['start'],73.53);self.assertEqual(result[-1]['end'],108.99)
        self.assertEqual(compact(''.join(c['text'] for c in result)),compact(source[0]['text']));validate(result)
        self.assertLessEqual(max(c['end']-c['start'] for c in result),6.001)
    def test_scripts_numbers_and_punctuation_preserved(self):
        for text in ['जहाज के सभी कर्मियों को 2026 में सुरक्षा प्रक्रियाओं की जानकारी दी जानी चाहिए। '*8,'船員は安全手順を確認してください。'*20,'မြန်မာဘာသာ '*30,'සිංහල භාෂාව '*30,'The inspection is due every 2 years; retain 15.5 tonnes. '*10]:
            with self.subTest(text=text[:12]):
                result=split_captions([dict(start=0,end=37,text=text)])
                self.assertEqual(compact(text),compact(''.join(c['text'] for c in result)));validate(result)
    def test_rejects_overlap_and_oversized_export(self):
        for cues in [[dict(start=0,end=8,text='long')],[dict(start=0,end=2,text='a'),dict(start=1,end=3,text='b')],[dict(start=0,end=1,text='a'*43)]]:
            with self.assertRaises(ValueError):validate(cues)
    def test_measured_speech_borrows_only_within_parent_window(self):
        captions=[dict(start=0,end=1,text='Thai phrase',caption_group=0,caption_window_start=0,caption_window_end=4),dict(start=1,end=4,text='Short phrase',caption_group=0,caption_window_start=0,caption_window_end=4)]
        result=allocate_speech_windows(captions,[1.57,1.0])
        self.assertGreater(result[0]['end']-result[0]['start'],1.57/1.5)
        self.assertLessEqual(result[-1]['end'],4)
        validate(result)
        self.assertEqual([c['text'] for c in result],[c['text'] for c in captions])
    def test_impossible_speech_still_requires_rephrase(self):
        captions=[dict(start=0,end=1,text='Must retain safety detail',caption_group=0,caption_window_start=0,caption_window_end=1)]
        self.assertEqual(allocate_speech_windows(captions,[3]),captions)

    def test_source_srt_clamps_asr_edge_without_dropping_text(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'translate_audio.py').read_text())
        fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='export_srt')
        fn.decorator_list=[]
        namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'source-export','exec'),namespace)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'source.srt'
            namespace['export_srt']([dict(start=22.405,end=25.85,text='Keep this complete final safety instruction.')],str(path),duration_ms=25821)
            self.assertIn('00:00:25,821',path.read_text())
            self.assertIn('safety instruction.',' '.join(path.read_text().split()))
            with self.assertRaisesRegex(ValueError,'outside the video'):
                namespace['export_srt']([dict(start=26,end=27,text='Do not silently drop this')],str(path),duration_ms=25821)

    def test_atomic_srt_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'test.srt';cues=split_captions([dict(start=1,end=5,text='A short caption.')]);write_srt(cues,p)
            self.assertIn('00:00:01,000 --> 00:00:05,000',p.read_text());self.assertFalse((p.parent/'.test.srt.tmp').exists())
