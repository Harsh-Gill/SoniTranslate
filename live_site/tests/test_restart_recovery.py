"""Kill a real worker process and recover its SQLite queue in a new process.

Provider/media operations are deterministic fixtures: no paid services or GPU.
The production startup, job executor, translation scheduling and retry paths run.
"""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

CHILD = r'''
import importlib.util,json,os,sys,threading,time,types
from pathlib import Path
root=Path(sys.argv[1]);mode=sys.argv[2];base=Path(sys.argv[3])
os.environ['SONITRANSLATE_DATA']=str(root)
os.environ['SONITRANSLATE_SECRETS']=str(root/'secrets.json')
sys.path.insert(0,str(base/'webapp'))
sys.path.insert(0,str(base))
def prep(**kw):
    folder=root/('prep-'+Path(kw['input_file']).stem);folder.mkdir(exist_ok=True)
    return {'work_dir':str(folder),'segments':[],'compute_backend':'gpu'}
def translate(data,**kw):
    output=Path(kw['output_file']);lang=kw['target_lang']
    if mode=='interrupt':
        (root/('blocked-'+output.parent.name)).write_text(lang)
        while True:time.sleep(.05)
    with open(root/'calls.jsonl','a') as log:log.write(json.dumps([output.parent.name,lang])+'\n')
    output.write_bytes(b'completed-audio')
    output.with_suffix('.srt').write_text('completed-subtitles')
def export(segments,path,**kwargs):Path(path).write_text('source-subtitles')
for name,fields in [('translate_audio',dict(preprocess_audio=prep,translate_from_preprocessed=translate,export_srt=export)),('batch_translate',dict(ALL_LANGUAGES=['hi','fr','de'],DEFAULT_VOICES={},FEMALE_VOICES={})),('optimise',dict(optimise_media=lambda *a,**k: (_ for _ in ()).throw(AssertionError('Completed compression must not run again')),VIDEO_EXTS={'.mp4'},AUDIO_EXTS={'.mp3'}))]:
    module=types.ModuleType(name);module.__dict__.update(fields);sys.modules[name]=module
spec=importlib.util.spec_from_file_location('recovery_main',base/'webapp/main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
if mode=='seed':
    m.init_db()
    with m.get_db() as db:
        for jid in ['aaaaaaaaaaaa','bbbbbbbbbbbb','cccccccccccc']:
            db.execute("INSERT INTO jobs (id,filename,target_langs,status,created_at,job_type,completed_langs,retrying,compression_status) VALUES (?,?,?,?,?,?,?,?,?)",(jid,jid+'_course.mp4','hi,fr' if jid[0]=='a' else 'de','queued',jid,'combined' if jid[0]=='a' else 'translate','hi' if jid[0]=='a' else '',1 if jid[0]=='a' else 0,'completed' if jid[0]=='a' else 'not_requested'))
            (m.UPLOAD_DIR/(jid+'_course.mp4')).write_bytes(b'original-video')
    folder=m.OUTPUT_DIR/'aaaaaaaaaaaa';folder.mkdir();(folder/'aaaaaaaaaaaa_course__hi.mp3').write_bytes(b'keep-completed-hindi');(folder/'course_compressed.mp4').write_bytes(b'keep-completed-compression')
else:
    m.startup()
    m.GPU_POOL.shutdown(wait=True)
    m.JOB_POOL.shutdown(wait=True)
    m.LANGUAGE_POOL.shutdown(wait=True)
'''

class RestartRecoveryTests(unittest.TestCase):
    def test_killed_process_preserves_queue_and_completed_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            salt=bytes.fromhex('ab'*16)
            (root/'secrets.json').write_text(json.dumps({'username':'test','password_salt':salt.hex(),'password_hash':hashlib.scrypt(b'fixture',salt=salt,n=16384,r=8,p=1).hex()}))
            base=Path(__file__).resolve().parents[1]
            def command(mode):return [sys.executable,'-c',CHILD,str(root),mode,str(base)]
            subprocess.run(command('seed'),check=True,capture_output=True,timeout=15)
            child=subprocess.Popen(command('interrupt'),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                deadline=time.monotonic()+15
                while len(list(root.glob('blocked-*')))<2 and time.monotonic()<deadline:
                    self.assertIsNone(child.poll(),'Fixture worker exited before interruption')
                    time.sleep(.05)
                self.assertEqual(len(list(root.glob('blocked-*'))),2)
                db=sqlite3.connect(root/'sonitranslate.db')
                while time.monotonic()<deadline:
                    stage=db.execute("SELECT stage FROM jobs WHERE id='cccccccccccc'").fetchone()[0]
                    if stage=='ready_for_translation':break
                    time.sleep(.02)
                self.assertEqual(stage,'ready_for_translation')
                db.close()
            finally:
                child.kill();child.wait(timeout=5)
            resumed=subprocess.run(command('recover'),capture_output=True,text=True,timeout=20)
            self.assertEqual(resumed.returncode,0,resumed.stderr+resumed.stdout)
            db=sqlite3.connect(root/'sonitranslate.db')
            self.assertEqual(db.execute("SELECT count(*) FROM jobs WHERE status='completed'").fetchone()[0],3)
            self.assertEqual(db.execute("SELECT completed_langs FROM jobs WHERE id='aaaaaaaaaaaa'").fetchone()[0],'hi,fr')
            db.close()
            calls=[json.loads(line) for line in (root/'calls.jsonl').read_text().splitlines()]
            self.assertCountEqual(calls,[['aaaaaaaaaaaa','fr'],['bbbbbbbbbbbb','de'],['cccccccccccc','de']])
            self.assertEqual((root/'outputs/aaaaaaaaaaaa/aaaaaaaaaaaa_course__hi.mp3').read_bytes(),b'keep-completed-hindi')
            self.assertEqual((root/'outputs/aaaaaaaaaaaa/course_compressed.mp4').read_bytes(),b'keep-completed-compression')
            self.assertTrue(all(p.read_bytes()==b'original-video' for p in (root/'uploads').glob('*')))

if __name__=='__main__':unittest.main()
