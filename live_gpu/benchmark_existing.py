"""Observe UI-submitted jobs; never submit, restart or modify a production job.
Read session token and UI records from stdin. Persist metadata only outside Git.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import requests


def epoch(value):
    return dt.datetime.fromisoformat(value).replace(tzinfo=dt.timezone.utc).timestamp()


def main(args):
    sys.path.insert(0,str(Path(args.application_root)))
    from language_validation import target_script_valid
    sys.path.insert(0,str(Path(__file__).parent))
    from analyse_concurrent import cues,RATES
    payload=json.loads(sys.stdin.readline());jobs=payload['jobs'];root=Path(args.output).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Private benchmark data must be outside the source checkout')
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    session=requests.Session();session.headers.update({'Origin':args.base,'Referer':args.base+'/','Cookie':'session_token='+payload['session_token']})
    state={'mode':'UI-submitted jobs; observer performs reads/downloads only','jobs':jobs,'events':[]}
    def save(event,**fields):
        state['events'].append({'event':event,'epoch':time.time(),**fields});temp=root/'status.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(root/'status.json');print(json.dumps(state['events'][-1]),flush=True)
    markers={};deadline=time.time()+2*3600
    while time.time()<deadline:
        terminal=True
        for job in jobs:
            if job.get('status') in ('completed','failed','partial'):continue
            for attempt in range(5):
                try:
                    r=session.get(args.base+'/api/jobs/'+job['job_id'],timeout=45);r.raise_for_status();break
                except requests.RequestException:
                    if attempt==4:raise
                    time.sleep(2)
            job.update(r.json());mark=(job['status'],job.get('progress'),job.get('completed_langs'),job.get('failed_langs'))
            if markers.get(job['job_id'])!=mark:save('progress',job_id=job['job_id'],status=mark[0],progress=mark[1],completed_langs=mark[2],failed_langs=mark[3]);markers[job['job_id']]=mark
            if job['status'] not in ('completed','failed','partial'):terminal=False
        if terminal:break
        time.sleep(5)
    else:raise TimeoutError('UI benchmark deadline exceeded')
    save('processing_finished')
    for job in jobs:
        folder=root/job['job_id'];folder.mkdir(mode=0o700,exist_ok=True)
        original=Path(job['original_path']);uploaded=Path('/var/lib/sonitranslate/uploads')/job['filename']
        def digest(path):
            with path.open('rb') as stream:
                return hashlib.file_digest(stream,'sha256').hexdigest()
        job['uploaded_sha256_matches_original']=digest(original)==digest(uploaded)
        probe=lambda p:json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration,size:stream=codec_type,duration','-of','json',str(p)]))
        info=probe(original);job['source_duration_ms']=round(float(info['format']['duration'])*1000);job['source_bytes']=int(info['format']['size'])
        job['ui_upload_to_job_created_seconds']=epoch(job['created_at'])-job['click_epoch'];job['ui_click_to_finished_seconds']=epoch(job['finished_at'])-job['click_epoch'];job['processing_seconds']=epoch(job['finished_at'])-epoch(job['started_at'])
        metrics_file=Path('/var/lib/sonitranslate/metrics')/(job['job_id']+'.jsonl');events=[json.loads(l) for l in metrics_file.read_text().splitlines()] if metrics_file.exists() else []
        (folder/'metrics.json').write_text(json.dumps(events,indent=2));job['gemini_estimate_usd']=0;job['unpriced_requests']=[]
        for e in events:
            if e['event']!='provider_request':continue
            model=e.get('returned_model') or e.get('requested_model');u=e.get('usage') or {}
            if model not in RATES or not e.get('usage_available'):job['unpriced_requests'].append({'model':model,'status':e.get('http_status')});continue
            inp,out,cached=RATES[model];p=u.get('prompt_tokens',0);c=u.get('cached_tokens',0);job['gemini_estimate_usd']+=((p-c)*inp+u.get('completion_tokens',0)*out+c*cached)/1e6
        job['gpu_events']=[e for e in events if e['event'] in ('gpu_launch_accepted','gpu_worker_complete','gpu_cleanup')]
        job['max_tempo']=max([e['factor'] for e in events if e['event']=='tempo_adjustment'] or [1.0])
        if job.get('job_type')=='optimise':
            assert len(job['output_files'])==1;name=job['output_files'][0]['name'];media=Path('/var/lib/sonitranslate/outputs')/job['job_id']/name;result=probe(media)
            durations={x['codec_type']:float(x['duration']) for x in result['streams'] if x.get('duration')}
            job['media_durations_seconds']=durations;job['output_bytes']=int(result['format']['size']);job['savings_pct']=100*(1-job['output_bytes']/job['source_bytes'])
            job['media_duration_pass']=all(abs(v-job['source_duration_ms']/1000)<=.05 for v in durations.values()) and {'audio','video'}<=set(durations)
            job['validated']=job['status']=='completed' and job['media_duration_pass']
        else:
            r=session.get(args.base+'/api/jobs/'+job['job_id']+'/download-all',stream=True,timeout=(30,600));r.raise_for_status();archive=folder/'outputs.zip'
            with archive.open('wb') as f:
                for block in r.iter_content(1024*1024):f.write(block)
            audio=[];subs=[]
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None;job['zip_crc_pass']=True
                source=[n for n in z.namelist() if n.endswith('__en.srt')];assert len(source)==1;count=len(cues(z.read(source[0]).decode('utf-8-sig')))
                for lang in job['target_langs'].split(','):
                    names=[n for n in z.namelist() if n.endswith('__'+lang+'.mp3')];assert len(names)==1;name=names[0];assert Path(name).name==name;path=folder/name;path.write_bytes(z.read(name));pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-ac','1','-ar','24000','-f','s16le','-']);ms=len(pcm)/2/24000*1000;path.unlink();audio.append({'language':lang,'duration_ms':ms,'exact':abs(ms-job['source_duration_ms'])<.03})
                    names=[n for n in z.namelist() if n.endswith('__'+lang+'.srt')];assert len(names)==1;rows=cues(z.read(names[0]).decode('utf-8-sig'));ok=len(rows)==count and all(0<=a<b<=job['source_duration_ms'] and target_script_valid(t,lang) for a,b,t in rows) and all(rows[i][0]<=rows[i+1][0] for i in range(len(rows)-1));subs.append({'language':lang,'cues':len(rows),'passed':ok})
            job['audio_validation']=audio;job['subtitle_validation']=subs
            job['validated']=job['status']=='completed' and len(audio)==22 and all(v['exact'] for v in audio) and all(v['passed'] for v in subs) and job['max_tempo']<=1.5
        job['validated']=job['validated'] and job['uploaded_sha256_matches_original'] and not job['unpriced_requests'];save('job_validated',job_id=job['job_id'],passed=job['validated'])
    state['accepted']=all(j['validated'] for j in jobs);save('validation_finished',accepted=state['accepted'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='https://aichatbot.marinepals.com');p.add_argument('--application-root',default='/root/SoniTranslate');p.add_argument('--output',required=True);main(p.parse_args())
