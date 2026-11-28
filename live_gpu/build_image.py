"""Build a private, sanitized image on a bounded temporary CPU builder."""
import argparse
import json
from pathlib import Path
import shlex
import time
import uuid
import boto3
from botocore.config import Config


def build(args):
    session=boto3.Session(region_name=args.region)
    assert session.client('sts').get_caller_identity()['Account']==args.account,'Wrong AWS account'
    ec2=session.client('ec2');s3=session.client('s3',endpoint_url='https://s3.'+args.region+'.amazonaws.com',config=Config(signature_version='s3v4'));prefix='builders/'+uuid.uuid4().hex
    source=Path(__file__).with_name('image_setup.py').read_bytes()
    s3.put_object(Bucket=args.bucket,Key=prefix+'/setup.py',Body=source,ServerSideEncryption='AES256')
    def signed(name,method='get_object'):
        return s3.generate_presigned_url(method,Params={'Bucket':args.bucket,'Key':prefix+'/'+name},ExpiresIn=3600)
    script='''#!/bin/bash
set -eo pipefail
exec > >(tee /dev/console) 2>&1
curl -fsSL -X PUT --data '{"stage":"bootstrap"}' REPORT
systemd-run --unit=image-builder-expiry --on-active=25m /usr/sbin/shutdown -h now
trap '/usr/sbin/shutdown -h now' EXIT
curl -fsSL SETUP -o /tmp/image-setup.py
PY=/opt/pytorch/bin/python
if [ ! -x "$PY" ]; then PY=/opt/conda/envs/pytorch/bin/python; fi
if [ ! -x "$PY" ]; then PY=/usr/bin/python3; fi
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
echo "Using Python: $PY"
"$PY" /tmp/image-setup.py REPORT
rm -f /tmp/image-setup.py
'''.replace('SETUP',shlex.quote(signed('setup.py'))).replace('REPORT',shlex.quote(signed('report.json','put_object')))
    tags=[{'Key':'Service','Value':'sonitranslate-image-builder-v1'}]
    iid=None
    budget_key=None;reservation=None
    if args.instance_type == 'g4dn.xlarge':
        # Operator-driven image baking uses the same budget as live rentals.
        import os
        os.environ['GPU_BUCKET']=args.bucket
        import broker
        broker.BUCKET=args.bucket
        reservation=uuid.uuid4().hex;budget_key=broker.reserve_budget(reservation)
    try:
        r=ec2.run_instances(ImageId=args.ami,InstanceType=args.instance_type,MinCount=1,MaxCount=1,UserData=script,
            NetworkInterfaces=[{'DeviceIndex':0,'SubnetId':args.subnet,'Groups':[args.security_group],'AssociatePublicIpAddress':True,'DeleteOnTermination':True}],
            BlockDeviceMappings=[{'DeviceName':'/dev/sda1','Ebs':{'VolumeSize':40,'VolumeType':'gp3','Encrypted':True,'DeleteOnTermination':True}}],
            MetadataOptions={'HttpTokens':'required','HttpPutResponseHopLimit':1},InstanceInitiatedShutdownBehavior='stop',
            TagSpecifications=[{'ResourceType':kind,'Tags':tags} for kind in ('instance','volume')])
        iid=r['Instances'][0]['InstanceId']
        if budget_key:
            ledger=broker.read_json(budget_key);ledger['reservations'][reservation]['instance_id']=iid;broker.put_json(budget_key,ledger)
        Path(args.output).write_text(json.dumps({'builder':iid,'prefix':prefix,'state':'building'}));deadline=time.monotonic()+25*60
        report={}
        while time.monotonic()<deadline:
            try:report=json.loads(s3.get_object(Bucket=args.bucket,Key=prefix+'/report.json')['Body'].read())
            except s3.exceptions.NoSuchKey:pass
            if report.get('stage')=='failed':raise RuntimeError('Image setup failed: '+report.get('error_type','unknown'))
            state=ec2.describe_instances(InstanceIds=[iid])['Reservations'][0]['Instances'][0]['State']['Name']
            print(json.dumps({'builder_state':state,'stage':report.get('stage','booting')}),flush=True)
            if state=='stopped':break
            time.sleep(20)
        assert state=='stopped' and report.get('sanitized') and report.get('stage')=='complete','Image is not safely ready to capture'
        image=ec2.create_image(InstanceId=iid,Name='sonitranslate-preinstalled-'+str(int(time.time())),NoReboot=True,TagSpecifications=[{'ResourceType':'image','Tags':tags}])['ImageId']
        # Image capture has a separate finite timeout; no builder compute accrues while stopped.
        for _ in range(90):
            status=ec2.describe_images(ImageIds=[image])['Images'][0]['State']
            if status=='available':break
            if status=='failed':raise RuntimeError('Image creation failed')
            print('Private image snapshot: '+status,flush=True);time.sleep(20)
        assert status=='available','Image snapshot still pending'
        metadata=ec2.describe_images(ImageIds=[image])['Images'][0]
        assert not metadata['Public'] and metadata['OwnerId']==args.account,'Image must remain private'
        Path(args.output).write_text(json.dumps({'ami':image,'region':args.region,'versions':report['versions'],'private':True},indent=2))
        print('Private preinstalled image available: '+image)
    finally:
        if iid:
            console=ec2.get_console_output(InstanceId=iid,Latest=True).get('Output','')
            if console:print(__import__('re').sub(r'https?://\S+','[URL]',console[-3000:]),flush=True)
            ec2.terminate_instances(InstanceIds=[iid],Force=True,SkipOsShutdown=True)
        keys=s3.list_objects_v2(Bucket=args.bucket,Prefix=prefix+'/').get('Contents',[])
        if keys:s3.delete_objects(Bucket=args.bucket,Delete={'Objects':[{'Key':x['Key']} for x in keys]})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('account','bucket','ami','subnet','security-group','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--region',default='us-west-2');p.add_argument('--instance-type',choices=['m5.xlarge','g4dn.xlarge'],default='m5.xlarge');build(p.parse_args())
