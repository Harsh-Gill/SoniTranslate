from pathlib import Path
import boto3,botocore,json,time,datetime,base64,subprocess,sys,urllib.error
root=Path(sys.argv[1]).resolve();plan=json.loads((root/'plan.json').read_text());region=plan['region'];session=boto3.Session(profile_name=plan['profile'],region_name=region)
assert session.client('sts').get_caller_identity()['Account']==plan['account_id'],'Wrong AWS account'
ec2=session.client('ec2');s3=session.client('s3',endpoint_url=f'https://s3.{region}.amazonaws.com',config=botocore.config.Config(signature_version='s3v4'));delivery=Path(plan.get('delivery_root',str(root)));state={};events=[];result={'status':'preparing','plan':{k:v for k,v in plan.items() if k!='account_id'}}
def save_state():
 p=root/'private/resources.json';p.write_text(json.dumps(state,indent=2));p.chmod(0o600)
def event(stage,**data):
 row={'stage':stage,'epoch':time.time(),**data};events.append(row);(root/'events.json').write_text(json.dumps(events,indent=2));print(json.dumps(row),flush=True)
def get_report():
 try:return json.loads(s3.get_object(Bucket=state['bucket'],Key='report.json')['Body'].read())
 except botocore.exceptions.ClientError as e:
  if e.response['Error']['Code'] in ['NoSuchKey','404']:return None
  raise
try:
 token=root.name;bucket='mp-'+token
 s3.create_bucket(Bucket=bucket,CreateBucketConfiguration={'LocationConstraint':region});state['bucket']=bucket;save_state()
 s3.put_public_access_block(Bucket=bucket,PublicAccessBlockConfiguration={k:True for k in ['BlockPublicAcls','IgnorePublicAcls','BlockPublicPolicy','RestrictPublicBuckets']})
 s3.put_bucket_encryption(Bucket=bucket,ServerSideEncryptionConfiguration={'Rules':[{'ApplyServerSideEncryptionByDefault':{'SSEAlgorithm':'AES256'}}]})
 s3.put_bucket_tagging(Bucket=bucket,Tagging={'TagSet':[{'Key':'BenchmarkJob','Value':token}]})
 t=time.perf_counter()
 for local,key in [(f"Part{v['part']}/input.m4a",f"Part{v['part']}/input.m4a") for v in json.loads((root/'inputs.json').read_text())['videos']]+[('worker.py','worker.py')]:s3.upload_file(str(root/local),bucket,key)
 result['input_staging_seconds']=time.perf_counter()-t;event('private_input_staged',seconds=result['input_staging_seconds'])
 def get_url(key):return s3.generate_presigned_url('get_object',Params={'Bucket':bucket,'Key':key},ExpiresIn=3600)
 def put_url(key,typ):return s3.generate_presigned_url('put_object',Params={'Bucket':bucket,'Key':key,'ContentType':typ},ExpiresIn=3600)
 inputs=json.loads((root/'inputs.json').read_text())
 cfg={'report_put':put_url('report.json','application/json'),'parts':[{'part':v['part'],'duration_ms':v['duration_ms'],'audio_get':get_url(f"Part{v['part']}/input.m4a"),'transcript_put':put_url(f"Part{v['part']}/transcript.json",'application/json'),'background_put':put_url(f"Part{v['part']}/background.m4a",'audio/mp4')} for v in inputs['videos']]}
 import urllib.request
 with urllib.request.urlopen(get_url('worker.py'),timeout=30) as check:assert check.read()==(root/'worker.py').read_bytes()
 req=urllib.request.Request(put_url('transfer-check.json','application/json'),data=b'{}',method='PUT',headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=30) as check:assert check.status==200
 event('signed_transfer_verified')
 worker_url=get_url('worker.py');config_b64=base64.b64encode(json.dumps(cfg).encode()).decode()
 userdata=(root/'bootstrap.sh.template').read_text().replace('CONFIG_B64',config_b64).replace('WORKER_URL',worker_url)
 (root/'private/userdata.sh').write_text(userdata);(root/'private/userdata.sh').chmod(0o600)
 sg=ec2.create_security_group(GroupName=token,Description='Temporary benchmark outbound only; no inbound rules',VpcId=plan['vpc_id'])['GroupId'];state['security_group']=sg;save_state()
 tags=[{'Key':'Name','Value':token},{'Key':'BenchmarkJob','Value':token},{'Key':'ExpiresAt','Value':datetime.datetime.fromtimestamp(time.time()+1800,datetime.timezone.utc).isoformat()}]
 result['launch_requested_epoch']=time.time();t=time.perf_counter();event('launch_requested',instance_type=plan['instance_type'])
 with (root/'private/watchdog.log').open('w') as log:subprocess.Popen([sys.executable,str(Path(__file__).with_name('watchdog.py')),str(root),str(time.time()+28*60)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 response=ec2.run_instances(ImageId=plan['ami'],InstanceType=plan['instance_type'],MinCount=1,MaxCount=1,ClientToken=token,NetworkInterfaces=[{'DeviceIndex':0,'SubnetId':plan['subnet_id'],'AssociatePublicIpAddress':True,'Groups':[sg],'DeleteOnTermination':True}],BlockDeviceMappings=[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':40,'VolumeType':'gp3','Encrypted':True,'DeleteOnTermination':True}}],InstanceInitiatedShutdownBehavior='terminate',MetadataOptions={'HttpTokens':'required','HttpPutResponseHopLimit':1},UserData=userdata,TagSpecifications=[{'ResourceType':'instance','Tags':tags},{'ResourceType':'volume','Tags':tags}])
 instance=response['Instances'][0];iid=instance['InstanceId'];state['instance_id']=iid;state['volumes']=[m['Ebs']['VolumeId'] for m in instance.get('BlockDeviceMappings',[]) if 'Ebs' in m];save_state();result['launch_api_seconds']=time.perf_counter()-t;result['instance_id']=iid;event('launch_accepted',api_seconds=result['launch_api_seconds'])
 deadline=time.time()+27*60;last_stage=None;downloaded=set()
 while time.time()<deadline:
  d=ec2.describe_instances(InstanceIds=[iid])['Reservations'][0]['Instances'][0];status=d['State']['Name']
  if not state.get('volumes') and d.get('BlockDeviceMappings'):state['volumes']=[m['Ebs']['VolumeId'] for m in d['BlockDeviceMappings'] if 'Ebs' in m];save_state()
  if status=='running' and 'running_observed_epoch' not in result:
   result['running_observed_epoch']=time.time();event('ec2_running',seconds_since_request=time.time()-result['launch_requested_epoch'])
  report=get_report()
  if report:
   (root/'worker-result.json').write_text(json.dumps(report,indent=2));stage=report['stage']
   if stage!=last_stage:event('worker_'+stage,seconds_since_request=time.time()-result['launch_requested_epoch']);last_stage=stage
   for part,info in report.get('parts',{}).items():
    if info.get('ready') and part not in downloaded:
     for key in ['transcript.json','background.m4a']:s3.download_file(bucket,f'Part{part}/{key}',str(delivery/f'Part{part}'/key))
     (delivery/f'Part{part}/.preprocess-ready').touch();downloaded.add(part);event('part_downloaded',part=part)
   if report['status'] in ['complete','failed']:result['worker']=report;break
  if status=='terminated':raise RuntimeError('Instance terminated before benchmark completion; see worker/console evidence')
  time.sleep(5)
 else:raise TimeoutError('Benchmark exceeded test deadline')
 result['status']=result['worker']['status']
 event('benchmark_finished',status=result['status'])
except BaseException as exc:
 if isinstance(exc,urllib.error.HTTPError):
  import re
  body=exc.read().decode(errors='replace');print('TRANSFER_ERROR',re.findall(r'<(?:Code|Message)>(.*?)</(?:Code|Message)>',body),flush=True)
 result['status']='failed';result['error_type']=type(exc).__name__;result['error']=str(exc)[:600];event('benchmark_error',error_type=type(exc).__name__,message=str(exc)[:250])
 if state.get('instance_id'):
  try:(root/'private/console-output.txt').write_text(ec2.get_console_output(InstanceId=state['instance_id'],Latest=True).get('Output',''))
  except Exception:pass
finally:
 cleanup={}
 if state.get('instance_id'):
  iid=state['instance_id'];result['termination_requested_epoch']=time.time()
  try:
   ec2.terminate_instances(InstanceIds=[iid],Force=True,SkipOsShutdown=True);event('termination_requested');ec2.get_waiter('instance_terminated').wait(InstanceIds=[iid],WaiterConfig={'Delay':10,'MaxAttempts':100});cleanup['instance_terminated']=True;event('instance_terminated')
  except Exception as exc:cleanup['instance_terminated']=False;cleanup['instance_error']=str(exc)[:300]
  if cleanup.get('instance_terminated'):
   (root/'private/cleanup-confirmed').write_text('terminated')
   for volume in state.get('volumes',[]):
    for attempt in range(12):
     try:vs=ec2.describe_volumes(VolumeIds=[volume])['Volumes']
     except botocore.exceptions.ClientError as exc:
      if exc.response['Error']['Code']=='InvalidVolume.NotFound':vs=[]
      else:raise
     if not vs:break
     if vs[0]['State']=='available':ec2.delete_volume(VolumeId=volume)
     time.sleep(5)
    cleanup['volume_'+volume+'_deleted']=not bool(vs)
 if state.get('security_group'):
  for attempt in range(12):
   try:ec2.delete_security_group(GroupId=state['security_group']);cleanup['security_group_deleted']=True;break
   except botocore.exceptions.ClientError as exc:
    if attempt==11:cleanup['security_group_error']=str(exc)[:300]
    else:time.sleep(5)
 if state.get('bucket'):
  try:
   objects=s3.list_objects_v2(Bucket=state['bucket']).get('Contents',[])
   if objects:s3.delete_objects(Bucket=state['bucket'],Delete={'Objects':[{'Key':o['Key']} for o in objects],'Quiet':True})
   s3.delete_bucket(Bucket=state['bucket']);cleanup['bucket_deleted']=True
  except Exception as exc:cleanup['bucket_error']=str(exc)[:300]
 result['cleanup']=cleanup
 if result.get('launch_requested_epoch') and result.get('termination_requested_epoch'):
  result['instance_elapsed_before_termination_seconds']=result['termination_requested_epoch']-result['launch_requested_epoch'];result['estimated_ec2_compute_usd']=result['instance_elapsed_before_termination_seconds']/3600*plan['hourly_compute_usd']
 if result.get('status')=='failed':(delivery/'gpu-error.json').write_text(json.dumps({'status':'failed','error':result.get('error',result.get('worker',{}).get('error','GPU preprocessing failed'))}))
 (root/'results.json').write_text(json.dumps(result,indent=2));event('cleanup_finished',cleanup=cleanup);print('FINAL_STATUS',result['status'],flush=True)
