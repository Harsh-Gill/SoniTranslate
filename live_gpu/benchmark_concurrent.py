"""Two complete courses submitted together through the authenticated live API.
Session token is read from stdin, never saved or printed. Media and raw QA stay
outside the checkout. The benchmark does not modify production configuration.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

import requests

LANGUAGES = ['ar','bg','zh','fr','de','el','hi','id','ja','ko','my','pt','ro','ru','es','sw','tl','th','vi','bn','si','pl']


def main(args):
    os.umask(0o077)
    output = Path(args.output).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Benchmark output must be outside the source checkout')
    output.mkdir(parents=True, exist_ok=args.resume, mode=0o700)
    token = json.loads(sys.stdin.readline())['session_token']
    session = requests.Session()
    session.headers.update({'Origin': args.origin, 'Referer': args.origin+'/',
        'Host': args.origin.split('://',1)[1], 'Cookie':'session_token='+token})
    state = {'started_epoch':time.time(),'mode':'two full videos submitted together',
        'languages':LANGUAGES,'gpu_slot_limit':1,'jobs':[],'events':[],
        'submission_path':'Authenticated deployed API after private source staging; not a large browser-upload test'}

    if args.chunk_upload:
        state['submission_path']='Public deployed URL with authenticated 8 MiB chunks and final job submission'
    if args.resume:
        state=json.loads((output/'status.json').read_text())

    def event(name, **fields):
        row = {'event':name,'epoch':time.time(),**fields}
        state['events'].append(row)
        temp=output/'status.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(output/'status.json')
        print(json.dumps(row),flush=True)

    def get(path):
        for attempt in range(5):
            try:
                response=session.get(args.base+path,timeout=45);response.raise_for_status();return response.json()
            except requests.RequestException as error:
                if attempt==4:raise
                event('monitor_retry',error_type=type(error).__name__,attempt=attempt+1)
                time.sleep(min(10,2**attempt))

    if not args.resume:
        assert not [j for j in get('/api/jobs?limit=100')['jobs'] if j['status'] in ('queued','processing')], 'Site is already busy'
    assert len(get('/api/languages'))==22, 'Unexpected target registry'
    for part, value in enumerate(args.videos,1):
        if any(j['part']==part for j in state['jobs']):continue
        video=Path(value)
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration,size','-of','json',str(video)]))['format']
        with video.open('rb') as source_stream:
            digest=hashlib.file_digest(source_stream,'sha256').hexdigest()
        start=time.time()
        data={'target_langs':','.join(LANGUAGES),'source_lang':'en','voice_mode':'male','max_speakers':'1',
            'whisper_model':'base','remove_vocals':'true','original_volume':'.15','output_format':'mp3','translation_engine':'gemini'}
        if args.chunk_upload:
            response=session.post(args.base+'/api/uploads',json={'filename':f'concurrent-part{part}.mp4','size':video.stat().st_size},timeout=45)
            response.raise_for_status();upload=response.json();offset=0
            with video.open('rb') as stream:
                while chunk:=stream.read(upload['chunk_bytes']):
                    for attempt in range(3):
                        try:
                            response=session.put(args.base+'/api/uploads/'+upload['upload_id'],params={'offset':offset},data=chunk,timeout=180)
                            response.raise_for_status();break
                        except requests.RequestException:
                            if attempt==2:raise
                            time.sleep(2)
                    offset=response.json()['offset']
            data['upload_id']=upload['upload_id']
            response=session.post(args.base+'/api/jobs',data=data,timeout=60)
        else:
            with video.open('rb') as stream:
                response=session.post(args.base+'/api/jobs',files={'file':(f'concurrent-part{part}.mp4',stream,'video/mp4')},data=data,timeout=(60,600))
        response.raise_for_status();iid=response.json()['job_id']
        job={'id':iid,'part':part,'source_duration_ms':round(float(info['duration'])*1000),
            'source_bytes':int(info['size']),'source_sha256':digest,'submitted_epoch':time.time(),
            'upload_seconds':time.time()-start}
        state['jobs'].append(job);event('job_submitted',part=part,job_id=iid,upload_seconds=job['upload_seconds'])
    state.setdefault('both_submitted_epoch',time.time());markers={};deadline=time.time()+2*3600
    while time.time()<deadline:
        terminal=True
        for job in state['jobs']:
            if job.get('status') in ('completed','partial','failed'):
                continue
            current=get('/api/jobs/'+job['id']);job.update(current)
            marker=(current['status'],current.get('progress'),current.get('completed_langs'),current.get('failed_langs'))
            if markers.get(job['id'])!=marker:
                event('job_progress',job_id=job['id'],part=job['part'],status=marker[0],progress=marker[1],completed_langs=marker[2],failed_langs=marker[3]);markers[job['id']]=marker
            if current['status'] in ('completed','partial','failed'):
                job['finished_observed_epoch']=time.time()
            else:terminal=False
        if terminal:break
        time.sleep(5)
    else:raise TimeoutError('Concurrent full-course benchmark deadline exceeded')
    state['processing_finished_epoch']=time.time()
    state['batch_submit_to_finish_seconds']=state['processing_finished_epoch']-min(j['submitted_epoch'] for j in state['jobs'])
    event('both_jobs_terminal',batch_seconds=state['batch_submit_to_finish_seconds'])
    # Validation is deliberately outside the measured processing interval.
    for job in state['jobs']:
        folder=output/job['id'];folder.mkdir(mode=0o700, exist_ok=True)
        metrics_path=Path(args.metrics)/(job['id']+'.jsonl')
        metrics=[json.loads(line) for line in metrics_path.read_text().splitlines()]
        (folder/'metrics.json').write_text(json.dumps(metrics,indent=2))
        job['max_tempo']=max([e['factor'] for e in metrics if e['event']=='tempo_adjustment'] or [1.0])
        launches=[e for e in metrics if e['event']=='gpu_launch_accepted']
        uploaded=[e for e in metrics if e['event']=='gpu_input_uploaded']
        job['gpu_slot_wait_seconds']=(launches[0]['epoch']-uploaded[0]['epoch']) if launches and uploaded else None
        if job.get('started_at') and job.get('finished_at'):
            job['worker_wall_seconds']=(dt.datetime.fromisoformat(job['finished_at'])-dt.datetime.fromisoformat(job['started_at'])).total_seconds()
        archive=folder/'outputs.zip'
        response=session.get(args.base+'/api/jobs/'+job['id']+'/download-all',stream=True,timeout=(30,600));response.raise_for_status()
        with archive.open('wb') as stream:
            for chunk in response.iter_content(1024*1024):stream.write(chunk)
        validations=[]
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for name in z.namelist():
                assert Path(name).name==name
                if name.endswith('.mp3'):
                    path=folder/name;path.write_bytes(z.read(name))
                    pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-ac','1','-ar','24000','-f','s16le','-'])
                    duration_ms=len(pcm)/2/24000*1000
                    validations.append({'file':name,'decoded_duration_ms':duration_ms,'exact':abs(duration_ms-job['source_duration_ms'])<.03})
                    path.unlink()
        job['audio_validation']=validations;job['archive_crc_pass']=True
        event('job_validated',job_id=job['id'],audio_tracks=len(validations),exact_durations=all(v['exact'] for v in validations),max_tempo=job['max_tempo'])
    state['finished_epoch']=time.time()
    state['accepted']=all(j['status']=='completed' and len(j['audio_validation'])==22 and all(v['exact'] for v in j['audio_validation']) and j['max_tempo']<=1.5 for j in state['jobs'])
    event('concurrent_benchmark_complete',accepted=state['accepted'],batch_seconds=state['batch_submit_to_finish_seconds'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:8000')
    parser.add_argument('--origin',default='https://aichatbot.marinepals.com')
    parser.add_argument('--metrics',default='/var/lib/sonitranslate/metrics');parser.add_argument('--output',required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--chunk-upload',action='store_true');parser.add_argument('videos',nargs=2);main(parser.parse_args())
