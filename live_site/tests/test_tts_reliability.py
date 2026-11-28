from __future__ import annotations
"""Regressions for missing narration being counted as a successful export."""
import ast
import asyncio
import os
import tempfile
import shutil
import sys
import types
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from pydub import AudioSegment


def load_speech_functions():
    source = Path(__file__).resolve().parents[1]/'translate_audio.py'
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {'generate_tts', '_estimate_tts_rate'}]
    for function in functions: function.decorator_list=[]
    namespace = {'asyncio': asyncio, 'os': os, 'Path': Path, 'np': np,
                 'sf': sf, 'AudioSegment': AudioSegment, 'time': Mock(),
                 'tqdm': lambda values, **kwargs: values}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


class SpeechReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.functions = load_speech_functions()
        self.segment = {'text': 'Test speech', 'start': 0, 'end': 1}
        original_sleep = asyncio.sleep
        async def no_delay(seconds):
            await original_sleep(0)
        sleep_patch = patch.object(asyncio, 'sleep', no_delay)
        sleep_patch.start()
        self.addCleanup(sleep_patch.stop)

    def generate(self):
        return self.functions['generate_tts'](
            [self.segment], 'hi', self.folder.name, voice='hi-IN-MadhurNeural')

    def test_provider_failure_raises_instead_of_creating_silence(self):
        calls = []
        async def fail(text, voice, path, rate):
            calls.append(path)
            Path(path).write_bytes(b'partial')
            raise PermissionError('403 provider details that must stay out of user errors')
        self.functions['_generate_tts_segment'] = fail
        with self.assertRaisesRegex(RuntimeError, 'hi segment 1 after 3 attempts') as error:
            self.generate()
        self.assertNotIn('provider details', str(error.exception))
        self.assertEqual(len(calls), 3)
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_silent_provider_audio_is_rejected(self):
        async def silence(text, voice, path, rate):
            sf.write(path, np.zeros(1600), 16000, format='WAV')
        self.functions['_generate_tts_segment'] = silence
        with self.assertRaisesRegex(RuntimeError, 'ValueError'):
            self.generate()
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_transient_failure_recovers_with_decodable_audio(self):
        calls = []
        async def recover(text, voice, path, rate):
            calls.append(path)
            if len(calls) == 1:
                raise ConnectionError('transient')
            samples = 0.2 * np.sin(np.arange(1600) * .1)
            sf.write(path, samples, 16000, format='WAV')
        self.functions['_generate_tts_segment'] = recover
        paths = self.generate()
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(paths), 1)
        data, sample_rate = sf.read(paths[0])
        self.assertGreater(np.max(np.abs(data)), .01)
        self.assertEqual(sample_rate, 16000)

    def test_empty_subtitle_segment_retains_intentional_pause(self):
        self.segment['text'] = ''
        self.functions['_generate_tts_segment'] = Mock(side_effect=AssertionError('Unexpected speech call'))
        paths = self.generate()
        self.assertEqual(len(paths), 1)
        self.functions['_generate_tts_segment'].assert_not_called()

    def test_rate_rejection_retries_at_natural_speed(self):
        rates = []
        self.segment['text'] = 'long speech ' * 10
        async def generate(text, voice, path, rate):
            rates.append(rate)
            if rate != '+0%':
                raise ValueError('Provider rejected accelerated speech')
            sf.write(path, np.ones(1600)*.2, 16000, format='WAV')
        self.functions['_generate_tts_segment'] = generate
        self.assertEqual(len(self.generate()), 1)
        self.assertEqual(rates, ['+30%', '+0%'])

    def test_sinhala_chunk_recovery_preserves_every_word_number_and_voice(self):
        text = 'කපාටය 2 විවෘත කිරීමට පෙර එන්ජිම නවත්වන්න.'
        self.segment['text'] = text
        requests = []
        async def generate(content, voice, path, rate):
            requests.append((content, voice, rate))
            if content == text:
                raise RuntimeError('Missing native and relay speech')
            sf.write(path, np.ones(1600)*.2, 16000, format='WAV')
        self.functions['_generate_tts_segment'] = generate
        paths = self.functions['generate_tts']([self.segment], 'si', self.folder.name,
            voice='si-LK-SameeraNeural', natural_rate=True)
        recovered = [row for row in requests if row[0] != text]
        self.assertEqual(' '.join(row[0] for row in recovered), text)
        self.assertTrue(all(row[1:] == ('si-LK-SameeraNeural', '+0%') for row in recovered))
        self.assertGreater(sf.info(paths[0]).frames, 0)

    def test_vietnamese_chunk_retry_preserves_every_word(self):
        text = 'Không mở van 2 trước khi dừng máy.'
        self.segment['text'] = text
        requests = []
        async def generate(content, voice, path, rate):
            requests.append((content, voice))
            if content == text:
                raise ValueError('No audio for the full sentence')
            sf.write(path, np.ones(1600)*.2, 16000, format='WAV')
        self.functions['_generate_tts_segment'] = generate
        paths = self.functions['generate_tts'](
            [self.segment], 'vi', self.folder.name, voice='vi-VN-NamMinhNeural')
        self.assertEqual(len(paths),1)
        self.assertEqual([request[0] for request in requests[:2]],[text,text])
        self.assertEqual(' '.join(request[0] for request in requests[2:]),text)
        self.assertTrue(all(request[1]=='vi-VN-NamMinhNeural' for request in requests))

    def test_parallel_speech_is_bounded_and_preserves_order(self):
        active = 0
        peak_active = 0
        completed = []
        async def generate(text, voice, path, rate):
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            for _ in range(4 - int(text)):
                await asyncio.sleep(0)
            sf.write(path, np.ones(1600) * (int(text) + 1) / 10, 16000, format='WAV')
            completed.append(int(text))
            active -= 1
        self.functions['_generate_tts_segment'] = generate
        segments = [dict(self.segment, text=str(index)) for index in range(4)]
        paths = self.functions['generate_tts'](segments, 'hi', self.folder.name, voice='test')
        self.assertEqual(peak_active, 3)
        self.assertNotEqual(completed, list(range(4)))
        self.assertEqual([Path(path).name for path in paths], ['0000.ogg','0001.ogg','0002.ogg','0003.ogg'])

    def test_russian_requests_are_serial_and_preserve_all_cues(self):
        active = 0
        peak = 0
        async def generate(text, voice, path, rate):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            sf.write(path, np.ones(1600)*.2, 16000, format='WAV')
            active -= 1
        self.functions['_generate_tts_segment'] = generate
        segments = [dict(self.segment, text='Проверка ' + str(i)) for i in range(4)]
        paths = self.functions['generate_tts'](segments, 'ru', self.folder.name, voice='ru-RU-DmitryNeural')
        self.assertEqual(peak, 1)
        self.assertEqual(len(paths), 4)

    def test_russian_chunk_recovery_preserves_words_numbers_and_voice(self):
        text = 'Не открывайте клапан 2 до остановки насоса.'
        self.segment['text'] = text
        requests = []
        async def generate(content, voice, path, rate):
            requests.append((content, voice))
            if content == text:
                raise ValueError('No full-sentence audio')
            sf.write(path, np.ones(1600)*.2, 16000, format='WAV')
        self.functions['_generate_tts_segment'] = generate
        paths = self.functions['generate_tts']([self.segment], 'ru', self.folder.name, voice='ru-RU-DmitryNeural')
        self.assertEqual(len(paths), 1)
        self.assertEqual(' '.join(row[0] for row in requests[2:]), text)
        self.assertTrue(all(row[1]=='ru-RU-DmitryNeural' for row in requests))

    def test_parallel_failure_cancels_remaining_requests(self):
        cancelled = []
        async def generate(text, voice, path, rate):
            if text == 'bad':
                raise ConnectionError('failed')
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(text)
        self.functions['_generate_tts_segment'] = generate
        segments = [dict(self.segment, text=text) for text in ['bad','waiting1','waiting2']]
        with self.assertRaises(RuntimeError):
            self.functions['generate_tts'](segments, 'hi', self.folder.name, voice='test')
        self.assertCountEqual(cancelled, ['waiting1','waiting2'])

    def test_job_worker_marks_missing_narration_failed(self):
        source = Path(__file__).resolve().parents[1]/'webapp/main.py'
        tree = ast.parse(source.read_text())
        worker = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == 'process_job')
        worker.decorator_list=[]
        folder = Path(self.folder.name)
        outputs = folder / 'outputs'
        outputs.mkdir()
        work = folder / 'work'
        work.mkdir()
        updates = []
        preprocessing_options = []
        job = dict(id='test', filename='source.mp4', target_langs='hi', voice_mode='male',
                   whisper_model='base', remove_vocals=1, original_volume=0,
                   output_format='mp3', max_speakers=1, hf_token=None, source_lang=None)
        async def fail(text, voice, path, rate):
            raise PermissionError('403')
        self.functions['_generate_tts_segment'] = fail
        def translate(preprocessed, **kwargs):
            return self.functions['generate_tts'](
                preprocessed['segments'], kwargs['target_lang'], str(folder / 'tts'),
                voice=kwargs['voice'])
        def preprocess(**kwargs):
            preprocessing_options.append(kwargs)
            return {'segments':[self.segment], 'work_dir':str(work)}
        namespace = dict(
            Path=Path, datetime=datetime, shutil=shutil, gpu_configuration=lambda:None,
            _metric_submit=lambda pool,fn,*args:pool.submit(fn,*args),
            LANGUAGE_POOL=ThreadPoolExecutor(max_workers=4),wait=wait,FIRST_COMPLETED=FIRST_COMPLETED,
            get_job=lambda job_id: job,
            update_job=lambda job_id, **fields: updates.append(fields),
            SECURITY=types.SimpleNamespace(config={}), UPLOAD_DIR=folder, OUTPUT_DIR=outputs,
            LANGUAGE_NAMES={'hi':'Hindi'}, DEFAULT_VOICES={'hi':'hi-IN-MadhurNeural'},
            FEMALE_VOICES={}, translate_from_preprocessed=translate,
            preprocess_audio=preprocess,
        )
        module = types.ModuleType('translate_audio')
        module.export_srt = Mock()
        exec(compile(ast.Module(body=[worker], type_ignores=[]), str(source), 'exec'), namespace)
        with patch.dict(sys.modules, {'translate_audio': module}):
            namespace['process_job']('test')
        self.assertEqual(updates[-1]['status'], 'failed')
        self.assertTrue(any(update.get('failed_langs') == 'hi' for update in updates))
        self.assertFalse(any(update.get('completed_langs') for update in updates))
        self.assertFalse(preprocessing_options[0]['detect_genders'])
        self.assertFalse(preprocessing_options[0]['remove_vocals'])

    def test_fixed_voice_can_skip_pitch_analysis_without_changing_default(self):
        source = Path(__file__).resolve().parents[1]/'translate_audio.py'
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'preprocess_audio')
        function.decorator_list=[]
        input_file = Path(self.folder.name)/'input.wav'
        input_file.touch()
        detector = Mock(return_value={'SPEAKER_00':'Male'})
        namespace = dict(Path=Path,tempfile=tempfile,os=os,
            get_media_duration_ms=lambda path:1000,extract_audio=Mock(),
            parse_srt=lambda path:[self.segment],
            diarize=lambda path,result,**kwargs:result,detect_speaker_genders=detector)
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
        for options, expected in [({'detect_genders':False},{}), ({},{'SPEAKER_00':'Male'})]:
            result = namespace['preprocess_audio'](str(input_file),srt_file='test.srt',**options)
            self.assertEqual(result['speaker_genders'],expected)
            shutil.rmtree(result['work_dir'])
        detector.assert_called_once()


if __name__ == '__main__':
    unittest.main()
