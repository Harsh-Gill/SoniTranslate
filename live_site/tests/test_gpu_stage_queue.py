"""Exercise the real two-lane scheduler with deterministic provider/media fixtures."""
import hashlib,importlib.util,json,os,sys,tempfile,threading,time,types,unittest
from pathlib import Path
from unittest.mock import Mock,patch
BASE=Path(__file__).resolve().parents[1]

class StageQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        salt=bytes.fromhex('ab'*16);secrets=self.root/'secrets.json'
        secrets.write_text(json.dumps({'username':'test','password_salt':salt.hex(),'password_hash':hashlib.scrypt(b'fixture',salt=salt,n=16384,r=8,p=1).hex()}))
        self.environment=patch.dict(os.environ,{'SONITRANSLATE_DATA':str(self.root),'SONITRANSLATE_SECRETS':str(secrets)});self.environment.start()
        sys.path.insert(0,str(BASE/'webapp'));sys.path.insert(0,str(BASE))
        self.lock=threading.Lock();self.events=[];self.inside=0;self.peak=0;self.translations=[]
        self.allow=threading.Event();self.allow.set();self.started={};self.fail_preparation=None;self.fail_compression=None
        def prepare(**options):
            jid=Path(options['input_file']).name.split('_')[0]
            with self.gpu_step('prepare',jid):
                if jid==self.fail_preparation:raise RuntimeError('Fixture preprocessing failure')
                directory=self.root/('prep-'+jid);directory.mkdir();audio=directory/'source.wav';audio.write_bytes(b'cached-source')
                return {'work_dir':str(directory),'audio_wav':str(audio),'segments':[dict(start=0,end=1,text='Safety')],'compute_backend':'gpu'}
        def encode(source,target,**options):
            jid=Path(source).name.split('_')[0]
            with self.gpu_step('compress',jid):
                if jid==self.fail_compression:return {'ok':False,'reason':'Fixture compression failure'}
                path=Path(target).with_suffix('.mp4');path.write_bytes(b'encoded-source')
                return {'ok':True,'output_path':str(path),'compute_backend':'gpu','savings_pct':50,'duration_diff_sec':0}
        def translate(data,**options):
            output=Path(options['output_file']);jid=output.parent.name
            self.started.setdefault(jid,threading.Event()).set()
            if not self.allow.wait(5):raise RuntimeError('Fixture was not released')
            self.assertTrue(Path(data['audio_wav']).exists())
            self.translations.append((jid,options['target_lang']));output.write_bytes(b'finished-audio');output.with_suffix('.srt').write_text('finished-subtitles')
        for name,fields in [('translate_audio',dict(preprocess_audio=prepare,translate_from_preprocessed=translate,export_srt=lambda segments,path,**kwargs:Path(path).write_text('source subtitles'))),('batch_translate',dict(ALL_LANGUAGES=['hi','fr'],DEFAULT_VOICES={},FEMALE_VOICES={})),('optimise',dict(optimise_media=encode,VIDEO_EXTS={'.mp4'},AUDIO_EXTS={'.mp3'}))]:
            module=types.ModuleType(name);module.__dict__.update(fields);sys.modules[name]=module
        spec=importlib.util.spec_from_file_location('stage_queue_main',BASE/'webapp/main.py');self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m);self.m.init_db()
    def tearDown(self):
        self.allow.set();self.m.GPU_POOL.shutdown(wait=True);self.m.JOB_POOL.shutdown(wait=True);self.m.LANGUAGE_POOL.shutdown(wait=True);self.environment.stop();self.tmp.cleanup()
    def gpu_step(self,phase,jid):
        from contextlib import contextmanager
        @contextmanager
        def work():
            with self.lock:self.inside+=1;self.peak=max(self.peak,self.inside);self.events.append((phase,jid))
            try:time.sleep(.01);yield
            finally:
                with self.lock:self.inside-=1
        return work()
    def create(self,index):
        jid=f'{index:012x}';filename=jid+'_course.mp4';(self.m.UPLOAD_DIR/filename).write_bytes(b'original')
        with self.m.get_db() as db:db.execute("INSERT INTO jobs (id,filename,target_langs,job_type,status,created_at,compression_status) VALUES (?,?,?,?,?,?,?)",(jid,filename,'hi','combined','queued',str(index),'queued'))
        return jid
    def finish(self,future):
        cpu=future.result(timeout=5)
        if cpu is not None:cpu.result(timeout=5)
    def test_gpu_stages_run_ahead_while_two_translation_workers_are_busy(self):
        self.allow.clear();ids=[self.create(i) for i in range(1,4)];futures=[self.m.enqueue_job(jid) for jid in ids]
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            third=self.m.get_job(ids[2])
            if third['stage']=='ready_for_translation' and len(self.started)==2:break
            time.sleep(.01)
        self.assertEqual(third['stage'],'ready_for_translation');self.assertEqual(third['compression_status'],'completed');self.assertEqual(len(self.started),2)
        self.assertEqual(self.events,[(phase,jid) for jid in ids for phase in ['prepare','compress']]);self.assertEqual(self.peak,1)
        self.allow.set()
        for future in futures:self.finish(future)
        self.assertTrue(all(self.m.get_job(jid)['status']=='completed' for jid in ids));self.assertEqual(len(self.translations),3)
        self.assertEqual(len(self.events),6,'CPU handoff must not repeat GPU work')
    def test_failed_compression_retries_only_compression_on_gpu_lane(self):
        jid=self.create(1);self.fail_compression=jid;self.finish(self.m.enqueue_job(jid))
        self.assertEqual(self.m.get_job(jid)['status'],'partial');self.assertEqual(self.events,[('prepare',jid),('compress',jid)])
        audio=next((self.m.OUTPUT_DIR/jid).glob('*.mp3'));before=audio.read_bytes()
        self.fail_compression=None;self.m.update_job(jid,status='queued',retrying=1);self.finish(self.m.enqueue_job(jid,True))
        self.assertEqual(self.m.get_job(jid)['status'],'completed');self.assertEqual(self.events,[('prepare',jid),('compress',jid),('compress',jid)]);self.assertEqual(audio.read_bytes(),before);self.assertEqual(len(self.translations),1)
    def test_preprocessing_failure_preserves_compression_and_does_not_block_next_video(self):
        first=self.create(1);second=self.create(2);self.fail_preparation=first
        futures=[self.m.enqueue_job(jid) for jid in [first,second]]
        for future in futures:self.finish(future)
        self.assertEqual(self.m.get_job(first)['status'],'partial');self.assertEqual(self.m.get_job(first)['compression_status'],'completed');self.assertEqual(self.m.get_job(second)['status'],'completed')
        old=(self.m.OUTPUT_DIR/first/'course_compressed.mp4').read_bytes()
        self.fail_preparation=None;self.m.update_job(first,status='queued',retrying=1);self.finish(self.m.enqueue_job(first,True))
        self.assertEqual(self.m.get_job(first)['status'],'completed');self.assertEqual(self.events.count(('compress',first)),1);self.assertEqual((self.m.OUTPUT_DIR/first/'course_compressed.mp4').read_bytes(),old)
    def test_cached_failed_language_retry_bypasses_gpu_queue(self):
        jid=self.create(1);self.m.prepare_source(self.m.get_job(jid));self.m.update_job(jid,status='partial',target_langs='hi,fr',completed_langs='hi',failed_langs='fr',compression_status='completed')
        with patch.object(self.m,'GPU_POOL',Mock()) as gpu,patch.object(self.m,'JOB_POOL',Mock()) as cpu:
            self.m.enqueue_job(jid,True);gpu.submit.assert_not_called();cpu.submit.assert_called_once_with(self.m.process_job,jid,True)

if __name__=='__main__':unittest.main()
