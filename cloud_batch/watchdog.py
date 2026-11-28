from pathlib import Path
import json,time,sys,boto3
root=Path(sys.argv[1]);deadline=float(sys.argv[2]);plan=json.loads((root/'plan.json').read_text());ec2=boto3.Session(profile_name=plan['profile'],region_name=plan['region']).client('ec2')
while time.time()<deadline:
 if (root/'private/cleanup-confirmed').exists():raise SystemExit(0)
 time.sleep(15)
state=json.loads((root/'private/resources.json').read_text());iid=state.get('instance_id')
if not iid:
 matches=ec2.describe_instances(Filters=[{'Name':'tag:BenchmarkJob','Values':[root.name]},{'Name':'instance-state-name','Values':['pending','running','stopping','stopped']}])['Reservations']
 ids=[i['InstanceId'] for reservation in matches for i in reservation['Instances']]
 iid=ids[0] if ids else None
if iid and not (root/'private/cleanup-confirmed').exists():
 d=ec2.describe_instances(InstanceIds=[iid])['Reservations'][0]['Instances'][0]
 if any(t['Key']=='BenchmarkJob' and t['Value']==root.name for t in d.get('Tags',[])) and d['State']['Name'] not in ['terminated','shutting-down']:
  ec2.terminate_instances(InstanceIds=[iid]);print('WATCHDOG TERMINATED',iid,flush=True)
