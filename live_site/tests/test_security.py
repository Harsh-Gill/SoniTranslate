import importlib.util
import sys
import tempfile
import types
import unittest
import json
import hashlib
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'webapp'))
from security import SessionSecurity, public_job
from starlette.testclient import TestClient

class SecurityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = self.root / 'secrets.json'
        salt = bytes.fromhex('ab' * 16)
        self.config.write_text(json.dumps({'username':'testuser','password_salt':salt.hex(),'password_hash':hashlib.scrypt(b'Test-password-only!',salt=salt,n=16384,r=8,p=1).hex()}))
        self.now = [100.0]
        self.sec = SessionSecurity(self.config, clock=lambda:self.now[0])
    def tearDown(self): self.tmp.cleanup()
    def test_password(self):
        self.assertTrue(self.sec.check_password('testuser','Test-password-only!'))
        self.assertFalse(self.sec.check_password('testuser','wrong'))
        self.assertFalse(self.sec.check_password('wrong','Test-password-only!'))
    def test_sessions_expire_and_revoke(self):
        token='a'*64; self.sec.create_session(token)
        self.assertNotIn(token,self.sec.sessions)
        self.assertTrue(self.sec.valid_session(token)); self.now[0]+=1801
        self.assertFalse(self.sec.valid_session(token))
        self.sec.create_session(token); self.sec.remove_session(token)
        self.assertFalse(self.sec.valid_session(token))
    def test_rate_limit(self):
        request=types.SimpleNamespace(client=types.SimpleNamespace(host='1.2.3.4'))
        for _ in range(5):self.sec.check_login_rate(request)
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as exc:self.sec.check_login_rate(request)
        self.assertEqual(exc.exception.status_code,429)
        self.now[0]+=901;self.sec.check_login_rate(request)
    def test_no_secrets_in_job(self):
        result=public_job({'id':'a'*12,'hf_token':'secret','openrouter_api_key':'secret','error':'secret','progress':'ok'})
        self.assertNotIn('secret',json.dumps(result))
        self.assertNotIn('hf_token',result)
        result=public_job({'id':'a'*12,'error':'private upstream body','language_errors':json.dumps({'th':'timing_overrun','bad':'secret','x<script>':'speech_unavailable'})})
        self.assertIn('Thai:',result['error']);self.assertIn('1.5×',result['error'])
        self.assertNotIn('secret',json.dumps(result));self.assertNotIn('upstream',json.dumps(result));self.assertNotIn('script',json.dumps(result))
    def test_download_names_preserve_user_underscores(self):
        from security import deliverable_name
        job = 'abcdef123456'
        self.assertEqual(deliverable_name(job+'_Backlog compression 20261202 - crew_part_1__hi.srt',job), 'crew_part_1__hi.srt')
        self.assertEqual(deliverable_name('crew_part_1.mp4',job),'crew_part_1.mp4')
        self.assertEqual(deliverable_name('abc_course.mp4',job),'abc_course.mp4')
        self.assertEqual(public_job({'id':job,'filename':job+'_crew_part_1.mp4'})['filename'],'crew_part_1.mp4')

    def test_routes(self):
        os.environ['SONITRANSLATE_SECRETS']=str(self.config)
        for name, values in [('translate_audio', {'preprocess_audio':lambda:None,'translate_from_preprocessed':lambda:None}),('batch_translate',{'ALL_LANGUAGES':['hi'],'DEFAULT_VOICES':{},'FEMALE_VOICES':{}}),('optimise',{'optimise_media':lambda:None,'VIDEO_EXTS':{'.mp4'},'AUDIO_EXTS':{'.mp3'}})]:
            mod=types.ModuleType(name);mod.__dict__.update(values);sys.modules[name]=mod
        spec=importlib.util.spec_from_file_location('tested_main',BASE/'webapp/main.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        m.DB_PATH=self.root/'jobs.db';m.OUTPUT_DIR=self.root/'outputs';m.OUTPUT_DIR.mkdir();m.init_db()
        # Restart recovery preserves queued work and completed-language records.
        from unittest.mock import Mock, patch
        with m.get_db() as db:
            for jid,status in [('queued-check','queued'),('active-check','processing')]:
                db.execute("INSERT INTO jobs (id,filename,target_langs,status,created_at,completed_langs) VALUES (?,?,?,?,?,?)",(jid,'fixture.mp4','hi,fr',status,'2026-12-02','hi'))
        m.init_db()
        with patch.object(m,'GPU_POOL',Mock()) as queue:
            m.resume_pending_jobs()
            self.assertEqual(queue.submit.call_count,2)
            self.assertIn(((m.stage_job,'active-check',True),),[(call.args,) for call in queue.submit.call_args_list])
        with m.get_db() as db:
            row=dict(db.execute("SELECT * FROM jobs WHERE id='active-check'").fetchone())
            self.assertEqual((row['status'],row['stage'],row['completed_langs']),('queued','queued','hi'))
            db.execute("DELETE FROM jobs")
        jobid='a'*12;out=m.OUTPUT_DIR/jobid;out.mkdir();(out/'audio.mp3').write_bytes(b'test')
        actual_get_job=m.get_job
        m.get_job=lambda j:{'id':jobid,'filename':'file.mp4','hf_token':'hidden','openrouter_api_key':'hidden'} if j==jobid else actual_get_job(j)
        c=TestClient(m.app,base_url='https://aichatbot.marinepals.com')
        self.assertEqual(c.get(f'/outputs/{jobid}/audio.mp3').status_code,401)
        self.assertEqual(c.get('/api/jobs').status_code,401)
        self.assertEqual(c.post('/api/uploads',json={'filename':'test.mp4','size':10},headers={'Origin':'https://aichatbot.marinepals.com'}).status_code,401)
        self.assertEqual(c.post('/login',data={'username':'testuser','password':'Test-password-only!'},headers={'Origin':'https://evil.example'}).status_code,403)
        r=c.post('/login',data={'username':'testuser','password':'Test-password-only!'},headers={'Origin':'https://aichatbot.marinepals.com'},follow_redirects=False)
        self.assertEqual(r.status_code,303)
        self.assertIn('Secure',r.headers['set-cookie']);self.assertIn('HttpOnly',r.headers['set-cookie']);self.assertIn('SameSite=strict',r.headers['set-cookie'])
        # The ordinary form defaults to one combined job and all configured languages.
        from unittest.mock import Mock, patch
        m.UPLOAD_DIR=self.root/'uploads';m.UPLOAD_DIR.mkdir()
        with patch.object(m,'GPU_POOL',Mock()):
            created=c.post('/api/jobs',files={'file':('fixture.mp4',b'fixture','video/mp4')},headers={'Origin':'https://aichatbot.marinepals.com'})
        self.assertEqual(created.status_code,200)
        with m.get_db() as db:
            row=dict(db.execute('SELECT * FROM jobs WHERE id=?',(created.json()['job_id'],)).fetchone())
        self.assertEqual(row['job_type'],'combined')
        self.assertEqual(row['target_langs'],'hi')
        self.assertEqual(row['compression_profile'],'smallest')
        # Multiple uploads create separate queued jobs without starting extra workers.
        with patch.object(m,'GPU_POOL',Mock()) as queue:
            for index in range(2):
                reply=c.post('/api/jobs',files={'file':(f'course-{index}.mp4',b'fixture','video/mp4')},headers={'Origin':'https://aichatbot.marinepals.com'})
                self.assertEqual(reply.status_code,200)
            self.assertEqual(queue.submit.call_count,2)
        # Each video stores only its own supplied source SRT.
        with patch.object(m,'GPU_POOL',Mock()):
            for index in range(2):
                cue=f'1\n00:00:00,000 --> 00:00:01,000\nTranscript {index}\n'.encode()
                reply=c.post('/api/jobs',files={'file':(f'paired-{index}.mp4',b'fixture','video/mp4'),'srt_file':(f'paired-{index}.srt',cue,'text/plain')},headers={'Origin':'https://aichatbot.marinepals.com'})
                self.assertEqual(reply.status_code,200)
                with m.get_db() as db: paired=dict(db.execute('SELECT * FROM jobs WHERE id=?',(reply.json()['job_id'],)).fetchone())
                self.assertEqual((m.UPLOAD_DIR/paired['srt_filename']).read_bytes(),cue)
        with m.get_db() as db: db.execute("DELETE FROM jobs WHERE filename LIKE '%paired-%'")
        with m.get_db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM jobs WHERE status='queued'").fetchone()[0],3)
            for index in range(17):
                db.execute("INSERT INTO jobs (id,filename,target_langs,status,created_at) VALUES (?,?,?,?,?)",(f'queue{index}','fixture.mp4','hi','queued','2026-11-30T00:00:00'))
        blocked=c.post('/api/jobs',files={'file':('overflow.mp4',b'fixture','video/mp4')},headers={'Origin':'https://aichatbot.marinepals.com'})
        self.assertEqual(blocked.status_code,429)

        r=c.get('/api/jobs/'+jobid);self.assertEqual(r.status_code,200);self.assertNotIn('hidden',r.text)
        r=c.get(f'/outputs/{jobid}/audio.mp3');self.assertEqual(r.status_code,200);self.assertEqual(r.content,b'test');self.assertIn('attachment',r.headers['content-disposition'])
        self.assertEqual(c.get(f'/outputs/{jobid}/%2e%2e%2fmain.py').status_code,404)
        self.assertEqual(c.get('/openapi.json').status_code,404)
        m.update_job(created.json()['job_id'],progress='Compressing source media · 37% encoded')
        with m.get_db() as db:self.assertEqual(db.execute('SELECT compression_progress FROM jobs WHERE id=?',(created.json()['job_id'],)).fetchone()[0],37)
        m.update_job(created.json()['job_id'],compression_status='completed')
        with m.get_db() as db:self.assertEqual(db.execute('SELECT compression_progress FROM jobs WHERE id=?',(created.json()['job_id'],)).fetchone()[0],100)

        in_progress={'id':jobid,'filename':'file.mp4','job_type':'optimise','status':'processing'}
        m.get_job=lambda j:in_progress if j==jobid else None
        self.assertEqual(c.get('/api/jobs/'+jobid).json()['output_files'],[])
        self.assertEqual(c.get(f'/outputs/{jobid}/audio.mp3').status_code,409)
        self.assertEqual(c.get('/api/jobs/'+jobid+'/download-all').status_code,409)
        in_progress['status']='completed'
        self.assertEqual(c.get(f'/outputs/{jobid}/audio.mp3').status_code,200)
        self.assertEqual(c.get('/api/jobs/'+jobid+'/download-all').status_code,200)
        self.assertEqual(c.delete('/api/jobs/'+jobid).status_code,403)
        self.assertEqual(c.get('/',headers={'host':'evil.example'}).status_code,400)
        self.assertEqual(c.get('/').headers['cache-control'],'no-store')
        self.assertEqual(c.post('/api/optimise',content=b'x',headers={'Origin':'https://aichatbot.marinepals.com','Content-Length':str(2*1024**3)}).status_code,413)
        import asyncio
        async def oversized():
            from starlette.datastructures import UploadFile
            import io
            p=self.root/'too-large.mp4'
            with self.assertRaises(Exception): await m.SECURITY.save_upload(UploadFile(io.BytesIO(b'12345')),p,limit=3)
            self.assertFalse(p.exists())
        asyncio.run(oversized())
        # Combined jobs publish the compressed source only after the encoder returns.
        from unittest.mock import patch
        combined={'id':jobid,'filename':jobid+'_source.mp4','job_type':'combined','completed_langs':'hi','compression_profile':'smallest'}
        m.get_job=lambda j:combined
        def update(j, **values): combined.update(values)
        m.update_job=update
        def encode(source, target, profile, progress):
            self.assertEqual(profile,'smallest')
            self.assertEqual(combined['status'],'processing')
            self.assertFalse((out/'source_compressed.mp4').exists())
            target=target.with_suffix('.mp4');target.write_bytes(b'encoded')
            return {'ok':True,'output_path':str(target),'savings_pct':60}
        with patch.object(m,'process_translation_job',return_value='completed'), patch.object(m,'optimise_media',side_effect=encode):
            m.process_job.__wrapped__(jobid)
        self.assertEqual(combined['status'],'completed')
        self.assertEqual((out/'source_compressed.mp4').read_bytes(),b'encoded')
        self.assertFalse(any(p.name.startswith('.compression-') for p in out.iterdir()))
        combined['compression_status']='failed'
        with patch.object(m,'process_translation_job',return_value='completed'), patch.object(m,'optimise_media',return_value={'ok':False,'reason':'test failure'}):
            m.process_job.__wrapped__(jobid)
        self.assertEqual(combined['status'],'partial')
        self.assertTrue((out/'audio.mp3').exists())
        (out/'source_compressed.mp4').unlink()
        combined['completed_langs']=''
        with patch.object(m,'process_translation_job',return_value='failed'), patch.object(m,'optimise_media',side_effect=encode):
            m.process_job.__wrapped__(jobid)
        self.assertEqual(combined['status'],'partial')

        # Retry only the failed language once, reusing the original preprocessing.
        retry_job=dict(id=jobid,filename='source.mp4',job_type='translate',target_langs='th,hi',voice_mode='male',whisper_model='base',remove_vocals=0,original_volume=0,output_format='mp3',source_lang='en',max_speakers=1,hf_token=None)
        calls={'th':0,'hi':0}
        def translate(preprocessed, **options):
            lang=options['target_lang'];calls[lang]+=1
            self.assertIn(lang,json.loads(retry_job['running_languages']))
            options['progress_callback']('Generating speech')
            self.assertEqual(json.loads(retry_job['running_languages'])[lang],'Generating speech')
            if lang=='th' and calls[lang]==1:raise RuntimeError('Narration needs 1.57x speed, above maximum permitted speed 1.5x')
        preprocessing=Mock(return_value=dict(segments=[dict(start=0,end=1,text='Safety')],work_dir=str(self.root/'work')))
        with patch.object(m,'get_job',return_value=retry_job),patch.object(m,'update_job',side_effect=lambda j,**values:retry_job.update(values)),patch.object(m,'preprocess_audio',preprocessing),patch.object(m,'translate_from_preprocessed',side_effect=translate),patch.object(m,'gpu_configuration',return_value=None),patch.object(sys.modules['translate_audio'],'export_srt',lambda *args,**kwargs:None,create=True):
            self.assertEqual(m.process_translation_job(jobid),'completed')
        self.assertEqual(calls,{'th':2,'hi':1})
        self.assertEqual(json.loads(retry_job['running_languages']),{})
        self.assertEqual(preprocessing.call_count,1)
        self.assertEqual(retry_job['failed_langs'],'')
        self.assertEqual(json.loads(retry_job['language_errors']),{})
        # Public row retry claims only missing languages and rejects duplicate clicks.
        with m.get_db() as db:
            db.execute("UPDATE jobs SET status='completed'")
            db.execute("UPDATE jobs SET status='partial',target_langs='hi,th',completed_langs='hi',failed_langs='th',job_type='combined',compression_status='completed',compression_summary='Source compressed · 50% smaller' WHERE id=?",(created.json()['job_id'],))
        route_id=created.json()['job_id']
        with patch.object(m,'GPU_POOL',Mock()) as queue, patch.object(m,'get_job',side_effect=actual_get_job), patch.object(m,'update_job',side_effect=lambda *a,**k:None):
            response=c.post('/api/jobs/'+route_id+'/retry',headers={'Origin':'https://aichatbot.marinepals.com'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json()['retry_languages'],['th'])
            self.assertFalse(response.json()['retry_compression'])
            self.assertEqual(c.post('/api/jobs/'+route_id+'/retry',headers={'Origin':'https://aichatbot.marinepals.com'}).status_code,409)
            queue.submit.assert_called_once_with(m.stage_job,route_id,True)
        preserved=dict(retry_job,job_type='combined',compression_status='completed',compression_summary='Source compressed · 50% smaller')
        with patch.object(m,'get_job',return_value=preserved),patch.object(m,'update_job',side_effect=lambda j,**v:preserved.update(v)),patch.object(m,'process_translation_job',return_value='completed') as translate,patch.object(m,'optimise_media') as encode:
            m.process_job.__wrapped__(jobid,True)
            translate.assert_called_once_with(jobid,True)
            encode.assert_not_called()
        self.assertEqual(preserved['status'],'completed')
        m.LANGUAGE_POOL.shutdown(wait=True)


if __name__=='__main__': unittest.main()
