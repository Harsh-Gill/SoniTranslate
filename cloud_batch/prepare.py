"""Prepare a private run directory without launching or publishing anything."""
import argparse,json,subprocess,shutil,time
from pathlib import Path
import boto3
p=argparse.ArgumentParser();p.add_argument('run_dir');p.add_argument('videos',nargs='+');p.add_argument('--profile',default='default');p.add_argument('--region',default='us-west-2');p.add_argument('--ami',required=True);p.add_argument('--vpc',required=True);p.add_argument('--subnet',required=True);a=p.parse_args()
assert a.region=='us-west-2','This launcher is validated for Oregon; review pricing and bucket creation before using another region'
r=Path(a.run_dir).resolve();r.mkdir();(r/'private').mkdir(mode=0o700);here=Path(__file__).resolve().parent
voices=json.loads((here/'voices.json').read_text());videos=[]
for i,name in enumerate(a.videos,1):
 source=Path(name).resolve();info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','json',str(source)]));folder=r/f'Part{i}';folder.mkdir();subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),'-vn','-c:a','copy',str(folder/'input.m4a')],check=True);videos.append({'part':i,'source':str(source),'duration_ms':round(float(info['format']['duration'])*1000)})
(r/'inputs.json').write_text(json.dumps({'videos':videos,'languages':list(voices),'voices':voices,'max_speed':1.5,'created_epoch':time.time()},indent=2))
account=boto3.Session(profile_name=a.profile,region_name=a.region).client('sts').get_caller_identity()['Account']
(r/'plan.json').write_text(json.dumps({'account_id':account,'profile':a.profile,'region':a.region,'instance_type':'g4dn.xlarge','ami':a.ami,'vpc_id':a.vpc,'subnet_id':a.subnet,'hourly_compute_usd':.526,'scope':'Fresh GPU preprocessing, one pass per course; no translation credentials on VM'},indent=2))
for name in ['worker.py','bootstrap.sh.template']:shutil.copy2(here/name,r/name)
print(r)
