import sys,unittest,tempfile,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'webapp'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from optimise import optimise_media,_run
from unittest.mock import patch
import gpu_client

class OptimiseProgressTests(unittest.TestCase):
    def test_real_encoder_reports_percentage_and_validates_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.wav'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','sine=frequency=440:duration=2','-y',str(source)],check=True)
            messages=[];result=optimise_media(source,root/'encoded.mp3',progress=messages.append)
            self.assertTrue(result['ok']);self.assertTrue(any('% encoded' in message for message in messages))
            self.assertEqual(messages[-1],'Compression: validating file size & duration…')
            self.assertTrue(Path(result['output_path']).exists())
    def test_video_never_falls_back_when_gpu_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source.mp4';source.write_bytes(b'fixture')
            with patch('optimise.get_format_duration_sec',return_value=1),patch.object(gpu_client,'compress',return_value=None):
                with self.assertRaisesRegex(gpu_client.GpuUnavailable,'CPU fallback is disabled'):
                    optimise_media(source,Path(directory)/'output.mp4',profile='smallest')
    def test_timeout_kills_encoder_in_progress_mode(self):
        messages=[]
        ok,error=_run(['ffmpeg','-v','error','-re','-f','lavfi','-i','sine=duration=10','-f','null','-'],timeout=.1,progress=messages.append,duration=10)
        self.assertFalse(ok);self.assertIn('timed out',error)
