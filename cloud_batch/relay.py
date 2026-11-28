"""Create/delete an explicitly authorized private Gemini relay in the run account."""
import argparse,io,json,time,zipfile
from pathlib import Path
import boto3
p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','cleanup']);p.add_argument('run_dir');a=p.parse_args();r=Path(a.run_dir).resolve();plan=json.loads((r/'plan.json').read_text());s=boto3.Session(profile_name=plan['profile'],region_name=plan['region']);assert s.client('sts').get_caller_identity()['Account']==plan['account_id'];iam=s.client('iam');lam=s.client('lambda');path=r/'private/relay-resources.json'
if a.action=='setup':
 if path.exists():raise RuntimeError('Relay state already exists; inspect it before creating another role')
 name='mp-gemini-'+r.name[-12:];state={}
 def save():path.write_text(json.dumps(state,indent=2));path.chmod(0o600)
 trust={'Version':'2012-10-17','Statement':[{'Effect':'Allow','Principal':{'Service':'lambda.amazonaws.com'},'Action':'sts:AssumeRole'}]}
 role=iam.create_role(RoleName=name,AssumeRolePolicyDocument=json.dumps(trust),Description='Temporary private Gemini relay; no AWS permission policies',Tags=[{'Key':'BatchJob','Value':r.name}])['Role'];state['role']=name;save();code=io.BytesIO()
 with zipfile.ZipFile(code,'w') as z:z.write(Path(__file__).with_name('lambda_function.py'),'gemini_relay.py')
 for attempt in range(12):
  try:
   response=lam.create_function(FunctionName=name,Runtime='python3.12',Role=role['Arn'],Handler='gemini_relay.handler',Code={'ZipFile':code.getvalue()},Timeout=170,MemorySize=256,Tags={'BatchJob':r.name},Description='Temporary private invocation; no public endpoint or logging permissions');break
  except lam.exceptions.InvalidParameterValueException:
   if attempt==11:raise
   time.sleep(5)
 state.update(function=name,arn=response['FunctionArn']);save();lam.get_waiter('function_active_v2').wait(FunctionName=name);print(name)
else:
 state=json.loads(path.read_text());cleanup={}
 if state.get('function'):
  try:
   function=lam.get_function(FunctionName=state['function']);assert function['Tags'].get('BatchJob')==r.name;lam.delete_function(FunctionName=state['function'])
  except lam.exceptions.ResourceNotFoundException:pass
  try:lam.get_function(FunctionName=state['function']);raise RuntimeError('Function remains')
  except lam.exceptions.ResourceNotFoundException:cleanup['function_deleted']=True
 if state.get('role'):
  try:
   role=iam.get_role(RoleName=state['role'])['Role'];assert any(t['Key']=='BatchJob' and t['Value']==r.name for t in role.get('Tags',[]));assert not iam.list_attached_role_policies(RoleName=state['role'])['AttachedPolicies'];assert not iam.list_role_policies(RoleName=state['role'])['PolicyNames'];iam.delete_role(RoleName=state['role'])
  except iam.exceptions.NoSuchEntityException:pass
  try:iam.get_role(RoleName=state['role']);raise RuntimeError('Role remains')
  except iam.exceptions.NoSuchEntityException:cleanup['role_deleted']=True
 (r/'relay-cleanup.json').write_text(json.dumps(cleanup,indent=2));print(json.dumps(cleanup))
