"""Deploy a private, stateless speech relay without AWS execution permissions."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import boto3


def main(args):
    os.umask(0o077)
    session=boto3.Session(region_name=args.region)
    account=session.client('sts').get_caller_identity()['Account']
    assert account==args.account,'Wrong AWS account'
    lam=session.client('lambda');iam=session.client('iam')
    name='sonitranslate-tts-relay-v1';role_name='SoniTranslateTtsRelayV1'
    arn=f'arn:aws:lambda:{args.region}:{account}:function:{name}'
    trust={'Version':'2012-10-17','Statement':[{'Effect':'Allow','Principal':{'Service':'lambda.amazonaws.com'},'Action':'sts:AssumeRole'}]}
    try:role=iam.create_role(RoleName=role_name,AssumeRolePolicyDocument=json.dumps(trust))['Role']
    except iam.exceptions.EntityAlreadyExistsException:role=iam.get_role(RoleName=role_name)['Role']
    assert not iam.list_role_policies(RoleName=role_name)['PolicyNames'],'Relay role must have no inline permissions'
    assert not iam.list_attached_role_policies(RoleName=role_name)['AttachedPolicies'],'Relay role must have no managed permissions'
    source=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--platform','manylinux2014_x86_64','--implementation','cp','--python-version','3.12','--only-binary=:all:','--target',folder,'edge-tts==7.3.1'],check=True,stdout=subprocess.DEVNULL)
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for p in Path(folder).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(p.relative_to(folder)))
            for n in ['tts_relay.py','tts_voices.json']:z.write(source/n,n)
        try:
            lam.get_function(FunctionName=name);lam.update_function_code(FunctionName=name,ZipFile=buf.getvalue())
        except lam.exceptions.ResourceNotFoundException:
            for attempt in range(20):
                try:
                    lam.create_function(FunctionName=name,Runtime='python3.12',Role=role['Arn'],Handler='tts_relay.handler',Code={'ZipFile':buf.getvalue()},Timeout=55,MemorySize=256)
                    break
                except lam.exceptions.InvalidParameterValueException:
                    if attempt==19:raise
                    time.sleep(3)
    lam.get_waiter('function_active_v2').wait(FunctionName=name)
    lam.get_waiter('function_updated_v2').wait(FunctionName=name)
    lam.put_function_concurrency(FunctionName=name,ReservedConcurrentExecutions=12)
    # Reuse the already-approved service identity, without creating another key.
    broker=f'arn:aws:lambda:{args.region}:{account}:function:sonitranslate-gpu-broker-v1'
    iam.put_user_policy(UserName='SoniTranslateGpuInvokeOnlyV1',PolicyName='InvokeGpuBrokerOnly',PolicyDocument=json.dumps({'Version':'2012-10-17','Statement':[{'Effect':'Allow','Action':'lambda:InvokeFunction','Resource':[broker,arn]}]}))
    out=Path(args.output).resolve()
    assert not out.is_relative_to(source.parents[0]),'Private config output must be outside Git'
    config=out/'host-gpu.json';value=json.loads(config.read_text());value['tts_function']=name;config.write_text(json.dumps(value,indent=2));config.chmod(0o600)
    (out/'tts-deployment.json').write_text(json.dumps({'function':name,'role':role_name,'aws_execution_permissions':[],'public_endpoint':False,'region':args.region,'epoch':time.time()},indent=2))
    print(json.dumps({'function':name,'public_endpoint':False,'aws_execution_permissions':[]}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--account',required=True);p.add_argument('--region',default='us-west-2');p.add_argument('--output',required=True);main(p.parse_args())
