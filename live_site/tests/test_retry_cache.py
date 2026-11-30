import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'webapp'))
from retry_cache import save_preprocessed,load_preprocessed,clear_preprocessed
class RetryCacheTests(unittest.TestCase):
    def test_moved_media_reloads_and_original_upload_is_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);work=root/'work';work.mkdir();(work/'audio.wav').write_bytes(b'audio');(work/'bg.wav').write_bytes(b'background');original=root/'original.mp4';original.write_bytes(b'original')
            cached=save_preprocessed(root,'a'*12,dict(work_dir=str(work),audio_wav=str(work/'audio.wav'),bg_audio=str(work/'bg.wav'),input_file=str(original),segments=[dict(start=0,end=1,text='Safety')]))
            self.assertFalse(work.exists());self.assertEqual(Path(cached['bg_audio']).read_bytes(),b'background')
            self.assertEqual(load_preprocessed(root,'a'*12),cached)
            clear_preprocessed(root,'a'*12);self.assertIsNone(load_preprocessed(root,'a'*12));self.assertEqual(original.read_bytes(),b'original')
