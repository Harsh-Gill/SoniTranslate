"""Summarize measured concurrent jobs without keys, transcript text or URLs."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import sys
import zipfile

RATES={'gemini-2.5-flash-lite':(.1,.4,.01),'gemini-3.1-flash-lite':(.25,1.5,.025)}


def timestamp(value):
    return dt.datetime.fromisoformat(value).replace(tzinfo=dt.timezone.utc).timestamp()


def cues(text):
    values=[]
    for block in re.split(r'\n\s*\n',text.strip()):
        lines=block.splitlines()
        if len(lines)<3:continue
        match=re.fullmatch(r'(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)',lines[1])
        if not match:raise ValueError('Malformed subtitle time')
        n=list(map(int,match.groups()));start=(n[0]*3600+n[1]*60+n[2])*1000+n[3];end=(n[4]*3600+n[5]*60+n[6])*1000+n[7]
        values.append((start,end,'\n'.join(lines[2:])))
    return values


def readable_cues(rows, duration_ms):
    return bool(rows) and all(0<=a<b<=duration_ms and b-a<=7000 and 1<=len(t.splitlines())<=2 and all(len(line)<=42 for line in t.splitlines()) for a,b,t in rows) and all(rows[i][1]<=rows[i+1][0] for i in range(len(rows)-1))


def analyse(root, application_root):
    sys.path.insert(0,str(application_root))
    from language_validation import target_script_valid
    state=json.loads((root/'status.json').read_text());jobs=[]
    for j in state['jobs']:
        events=json.loads((root/j['id']/'metrics.json').read_text());cost=0;unpriced=[]
        for e in events:
            if e['event']!='provider_request':continue
            model=e.get('returned_model') or e.get('requested_model');usage=e.get('usage') or {}
            if model not in RATES or not e.get('usage_available'):unpriced.append({'model':model,'status':e.get('http_status')});continue
            inp,out,cached=RATES[model];p=usage.get('prompt_tokens',0);c=usage.get('cached_tokens',0)
            cost+=((p-c)*inp+usage.get('completion_tokens',0)*out+c*cached)/1e6
        worker=next((e for e in events if e['event']=='gpu_worker_complete'),{})
        launch=next((e for e in events if e['event']=='gpu_launch_accepted'),{})
        release=next((e for e in events if e['event']=='gpu_cleanup'),{})
        subtitle=[]
        with zipfile.ZipFile(root/j['id']/'outputs.zip') as z:
            source=[n for n in z.namelist() if n.endswith('__en.srt')];assert len(source)==1
            source_count=len(cues(z.read(source[0]).decode('utf-8-sig')))
            for lang in filter(None,j['completed_langs'].split(',')):
                matches=[n for n in z.namelist() if n.endswith('__'+lang+'.srt')];assert len(matches)==1
                rows=cues(z.read(matches[0]).decode('utf-8-sig'))
                ok=readable_cues(rows,j['source_duration_ms']) and all(target_script_valid(t,lang) for a,b,t in rows)
                subtitle.append({'language':lang,'cues':len(rows),'passed':ok})
        jobs.append({'part':j['part'],'job_id':j['id'],'status':j['status'],'completed_languages':len(list(filter(None,j['completed_langs'].split(',')))),'failed_languages':j['failed_langs'],
            'started_epoch':timestamp(j['started_at']),'finished_epoch':timestamp(j['finished_at']),'worker_wall_seconds':j['worker_wall_seconds'],
            'gpu_instance_id':launch.get('instance_id'),'warm_reused':launch.get('warm_reused',False),'gpu_launch_epoch':launch.get('epoch'),'gpu_finished_epoch':worker.get('epoch'),'gpu_release_epoch':release.get('epoch'),
            'gpu_slot_wait_seconds':j['gpu_slot_wait_seconds'],'gpu_metrics':worker.get('metrics',{}),'preinstalled':worker.get('preinstalled',False),'model_cache':worker.get('model_cache',{}),
            'gpu_estimate_usd':j.get('gpu_estimated_cost'),'gemini_estimate_usd':cost,'unpriced_requests':unpriced,
            'exact_audio_durations':all(v['exact'] for v in j['audio_validation']),'max_tempo':j['max_tempo'],'subtitle_validation':subtitle})
    start=min(j['submitted_epoch'] for j in state['jobs']);finish=max(j['finished_epoch'] for j in jobs)
    first,second=sorted(jobs,key=lambda j:j['gpu_launch_epoch'])
    overlap=max(0,min(first['finished_epoch'],second['gpu_finished_epoch'])-max(first['gpu_release_epoch'],second['gpu_launch_epoch']))
    samples=[json.loads(l) for l in (root/'host-resource-samples.jsonl').read_text().splitlines()]
    result={'batch_wall_seconds':finish-start,'source_minutes':sum(j['source_duration_ms'] for j in state['jobs'])/60000,'languages':22,'jobs':jobs,
        'observed_gpu_language_overlap_seconds':overlap,'gemini_estimate_usd':sum(j['gemini_estimate_usd'] for j in jobs),
        'gpu_estimate_usd':sum(j['gpu_estimate_usd'] or 0 for j in jobs),'resource_sample_start_epoch':samples[0]['epoch'],
        'sampled_peak_memory_bytes':max(r['memory_current_bytes'] for r in samples),'minimum_host_available_memory_bytes':min(r['host_memory_available_bytes'] for r in samples),
        'maximum_recorded_oom_kills':max(r['memory_events'].get('oom_kill',0) for r in samples),
        'mean_sampled_cpu_percent_two_cores':sum(r.get('cpu_percent_of_two_cores',0) for r in samples[1:])/max(1,len(samples)-1),
        'resource_samples':len(samples),'energy_measured':False,'gpu_slot_limit':1,'distinct_gpu_instances':len({j['gpu_instance_id'] for j in jobs if j['gpu_instance_id']}),'same_warm_rental_shared':bool(first['gpu_instance_id']) and first['gpu_instance_id']==second['gpu_instance_id'] and second['warm_reused'],
        'accepted':state['accepted'] and all(all(v['passed'] for v in j['subtitle_validation']) and not j['unpriced_requests'] for j in jobs)}
    (root/'analysis.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--application-root',type=Path,default=Path(__file__).resolve().parents[1]/'live_site');a=p.parse_args()
    result=analyse(a.output,a.application_root)
    print(json.dumps({k:v for k,v in result.items() if k!='jobs'}))
