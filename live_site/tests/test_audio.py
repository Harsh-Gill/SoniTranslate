from __future__ import annotations
import ast
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
from pydub import AudioSegment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_audio import export_mixed_mp3


def assembly_functions():
    names = {"assemble_audio", "_trim_quiet_tail", "_speed_up_audio", "run_cmd"}
    tree = ast.parse((ROOT / "translate_audio.py").read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    namespace = dict(os=os, np=np, sf=sf, Path=Path, math=math, tempfile=tempfile, subprocess=subprocess,
                     shlex=shlex, AudioSegment=AudioSegment, tqdm=lambda value, **kwargs: value)
    exec(compile(ast.Module(body=functions, type_ignores=[]), "assembly", "exec"), namespace)
    return namespace


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.functions = assembly_functions()

    def tone(self, name, seconds):
        path = self.root / name
        samples = .15 * np.sin(2 * np.pi * 440 * np.arange(round(seconds * 24000)) / 24000)
        sf.write(path, samples, 24000)
        return path

    def test_sparse_timeline_preserves_full_duration_and_speech_positions(self):
        clip = self.tone("cue.wav", .4)
        output = self.root / "timeline.wav"
        segments = [dict(text="first", start=.2, end=.7), dict(text="second", start=1.2, end=1.7)]
        self.functions["assemble_audio"](segments, [str(clip), str(clip)], str(output), fit_max_speed=1.5, input_duration_ms=2400)
        data, rate = sf.read(output)
        self.assertEqual(len(data), 2400 * rate // 1000)
        self.assertLess(np.max(np.abs(data[:int(.19 * rate)])), 1e-5)
        self.assertGreater(np.max(np.abs(data[int(.25 * rate):int(.5 * rate)])), .1)
        self.assertLess(np.max(np.abs(data[int(.8 * rate):int(1.1 * rate)])), 1e-5)

    def test_measured_resegmentation_assembles_with_cap_and_exact_video_length(self):
        from speech_fitting import regenerate_overlong
        from subtitle_layout import validate,compact
        original=self.tone('long.wav',11);good=self.tone('good.wav',.8)
        children=[self.tone('child-a.wav',5.5),self.tone('child-b.wav',5.5)]
        text='Every crew member must understand all safety procedures.'
        cues=[dict(start=0,end=6.95,text=text,caption_group=0,caption_window_start=0,caption_window_end=10,caption_bounded=True),dict(start=10.05,end=12,text='Safe neighbour',caption_group=1,caption_window_start=10.05,caption_window_end=12,caption_bounded=True)]
        def forbidden(*args):self.fail('No meaning should need to be rephrased')
        plan,files=regenerate_overlong(cues,[str(original),str(good)],lambda path:sf.info(path).duration,forbidden,lambda cues,attempt:[str(p) for p in children],video_seconds=12)
        output=self.root/'regenerated.wav'
        self.functions['assemble_audio'](plan,files,str(output),fit_max_speed=1.5,input_duration_ms=12000)
        self.assertEqual(round(sf.info(output).duration*1000),12000)
        self.assertEqual(compact(''.join(c['text'] for c in plan)),compact(text+'Safe neighbour'));validate(plan)

    def test_caption_over_seven_seconds_is_rejected(self):
        clip=self.tone('caption.wav',7.2)
        with self.assertRaisesRegex(RuntimeError,'seven seconds'):
            self.functions['assemble_audio']([dict(text='caption',start=0,end=8,caption_bounded=True)],[str(clip)],str(self.root/'bad.wav'),fit_max_speed=1.5,input_duration_ms=9000)

    def test_overrun_above_hard_cap_is_rejected(self):
        clip = self.tone("long.wav", 2)
        with self.assertRaisesRegex(RuntimeError, "above maximum permitted speed"):
            self.functions["assemble_audio"]([dict(text="full meaning", start=0, end=1)], [str(clip)],
                str(self.root / "out.wav"), fit_max_speed=1.5, input_duration_ms=1000)

    def test_allowed_tempo_adjustment_still_fits_exact_timeline(self):
        clip = self.tone("cue.wav", 1.2)
        output = self.root / "timeline.wav"
        segments = [dict(text="full meaning", start=0, end=1)]
        self.functions["assemble_audio"](segments, [str(clip)], str(output), fit_max_speed=1.5, input_duration_ms=2000)
        self.assertEqual(sf.info(output).frames, 88200)
        self.assertLessEqual(segments[0]["end"], 1.04)

    def test_single_encode_mp3_is_audible_mono_and_sample_exact(self):
        background = self.tone("background.wav", 2.4)
        narration = self.tone("narration.wav", 2.4)
        output = self.root / "mixed.mp3"
        export_mixed_mp3(background, narration, output, 2400, .15)
        decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-ac", "1", "-ar", "24000", "-f", "s16le", "-"])
        self.assertEqual(len(decoded) // 2, 57600)
        self.assertGreater(np.max(np.abs(np.frombuffer(decoded, dtype=np.int16))), 1000)
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=channels,bit_rate", "-of", "json", str(output)]))
        self.assertEqual(info["streams"][0]["channels"], 1)
        self.assertEqual(info["streams"][0]["bit_rate"], "64000")
        self.assertFalse(list(self.root.glob("*.rendering.mp3")))


if __name__ == "__main__":
    unittest.main()
