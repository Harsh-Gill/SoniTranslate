"""Provision the private GPU broker. Credentials are written only to a private output directory."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import boto3
from botocore.exceptions import ClientError


def archive(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, path in files.items():
            bundle.writestr(name, path.read_bytes())
    return buffer.getvalue()


def deploy(args):
    os.umask(0o077)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    account = session.client("sts").get_caller_identity()["Account"]
    assert account == args.account, "Wrong AWS account"
    ec2, s3, iam, lam, events, logs = [session.client(n) for n in ("ec2", "s3", "iam", "lambda", "events", "logs")]
    name = "sonitranslate-gpu-broker-v1"
    role_name = "SoniTranslateGpuBrokerV1"
    user_name = "SoniTranslateGpuInvokeOnlyV1"
    bucket = "sonitranslate-gpu-" + account + "-" + args.region
    function_arn = f"arn:aws:lambda:{args.region}:{account}:function:{name}"
    root = Path(__file__).resolve().parents[1]
    if out.is_relative_to(root):
        raise ValueError("Credential output must be outside the Git checkout")
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": args.region})
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=bucket, ServerSideEncryptionConfiguration={"Rules": [
        {"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
    s3.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration={"Rules": [
        {"ID": "ExpireJobArtifacts", "Status": "Enabled", "Filter": {"Prefix": "jobs/"},
         "Expiration": {"Days": 1}, "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 1}},
        {"ID": "ExpireWarmCommands", "Status": "Enabled", "Filter": {"Prefix": "pools/"}, "Expiration": {"Days": 1}},
        {"ID": "ExpireImageBuildStaging", "Status": "Enabled", "Filter": {"Prefix": "builders/"}, "Expiration": {"Days": 1}}]})
    subnet = ec2.describe_subnets(SubnetIds=[args.subnet])["Subnets"][0]
    groups = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": [name]},
                                                  {"Name": "vpc-id", "Values": [subnet["VpcId"]]}])["SecurityGroups"]
    sg = groups[0]["GroupId"] if groups else ec2.create_security_group(
        GroupName=name, Description="SoniTranslate outbound-only temporary GPU workers", VpcId=subnet["VpcId"])["GroupId"]
    assert not ec2.describe_security_groups(GroupIds=[sg])["SecurityGroups"][0]["IpPermissions"], "GPU inbound rules are forbidden"
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        role = iam.create_role(RoleName=role_name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]
    except iam.exceptions.EntityAlreadyExistsException:
        role = iam.get_role(RoleName=role_name)["Role"]
    arn_base = f"arn:aws:ec2:{args.region}:{account}:"
    policy = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": "ec2:RunInstances", "Resource": [arn_base + "instance/*", arn_base + "volume/*"],
         "Condition": {"StringEquals": {"aws:RequestTag/Service": "sonitranslate-gpu-v1", "ec2:InstanceType": "g4dn.xlarge"}}},
        {"Effect": "Allow", "Action": "ec2:RunInstances", "Resource": [
            f"arn:aws:ec2:{args.region}::image/{args.ami}", arn_base + "subnet/" + args.subnet,
            arn_base + "security-group/" + sg, arn_base + "network-interface/*"]},
        {"Effect": "Allow", "Action": "ec2:CreateTags", "Resource": [arn_base + "instance/*", arn_base + "volume/*"],
         "Condition": {"StringEquals": {"ec2:CreateAction": "RunInstances", "aws:RequestTag/Service": "sonitranslate-gpu-v1"}}},
        {"Effect": "Allow", "Action": ["ec2:TerminateInstances", "ec2:StartInstances", "ec2:StopInstances", "ec2:ModifyInstanceAttribute"], "Resource": arn_base + "instance/*",
         "Condition": {"StringEquals": {"ec2:ResourceTag/Service": "sonitranslate-gpu-v1"}}},
        {"Effect": "Allow", "Action": "ec2:DescribeInstances", "Resource": "*"},
        {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::" + bucket},
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
         "Resource": "arn:aws:s3:::" + bucket + "/*"},
        {"Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
         "Resource": f"arn:aws:logs:{args.region}:{account}:log-group:/aws/lambda/{name}:*"}]}
    # Instance type is an instance-resource condition, not an EBS-volume condition.
    policy["Statement"][0]["Resource"] = arn_base + "instance/*"
    policy["Statement"].insert(1, {"Effect": "Allow", "Action": "ec2:RunInstances", "Resource": arn_base + "volume/*",
        "Condition": {"StringEquals": {"aws:RequestTag/Service": "sonitranslate-gpu-v1"}}})
    iam.put_role_policy(RoleName=role_name, PolicyName="GpuBrokerScopedResources", PolicyDocument=json.dumps(policy))
    worker = archive({"worker.py": root / "live_gpu/worker.py", "translate_audio.py": root / "live_site/translate_audio.py",
                      "job_metrics.py": root / "live_site/job_metrics.py", "encoder_progress.py": root / "live_site/encoder_progress.py", "warm_worker.py": root / "live_gpu/warm_worker.py"})
    worker_key = "workers/" + hashlib.sha256(worker).hexdigest() + ".zip"
    s3.put_object(Bucket=bucket, Key=worker_key, Body=worker, ServerSideEncryption="AES256")
    code = archive({"broker.py": root / "live_gpu/broker.py", "persistent.py":root / "live_gpu/persistent.py"})
    env = {"GPU_BUCKET": bucket, "GPU_AMI": args.ami, "GPU_SUBNET": args.subnet, "GPU_SG": sg,
           "GPU_WORKER_KEY": worker_key, "GPU_MONTHLY_USD": "20", "GPU_WARM_ENABLED": "1", "GPU_PERSISTENT_ENABLED":"1", "GPU_HOURLY_USD": ".526"}
    try:
        logs.create_log_group(logGroupName="/aws/lambda/" + name)
    except logs.exceptions.ResourceAlreadyExistsException:
        pass
    logs.put_retention_policy(logGroupName="/aws/lambda/" + name, retentionInDays=7)
    try:
        lam.get_function(FunctionName=name)
        lam.update_function_code(FunctionName=name, ZipFile=code)
        lam.get_waiter("function_updated_v2").wait(FunctionName=name)
        lam.update_function_configuration(FunctionName=name, Environment={"Variables": env}, Timeout=60, MemorySize=256)
    except lam.exceptions.ResourceNotFoundException:
        for attempt in range(20):
            try:
                lam.create_function(FunctionName=name, Runtime="python3.12", Role=role["Arn"], Handler="broker.handler",
                                    Code={"ZipFile": code}, Environment={"Variables": env}, Timeout=60, MemorySize=256)
                break
            except lam.exceptions.InvalidParameterValueException:
                if attempt == 19:
                    raise
                time.sleep(3)
    lam.get_waiter("function_active_v2").wait(FunctionName=name)
    lam.get_waiter("function_updated_v2").wait(FunctionName=name)
    lam.put_function_concurrency(FunctionName=name, ReservedConcurrentExecutions=1)
    rule = events.put_rule(Name=name + "-expiry", ScheduleExpression="rate(1 minute)", State="ENABLED")
    try:
        lam.add_permission(FunctionName=name, StatementId="ExpiryOnly", Action="lambda:InvokeFunction",
                           Principal="events.amazonaws.com", SourceArn=rule["RuleArn"])
    except lam.exceptions.ResourceConflictException:
        pass
    events.put_targets(Rule=name + "-expiry", Targets=[{"Id": "GpuExpiry", "Arn": function_arn,
                                                       "Input": json.dumps({"op": "reap"})}])
    try:
        iam.create_user(UserName=user_name)
    except iam.exceptions.EntityAlreadyExistsException:
        pass
    credentials_file = out / "host-gpu.json"
    invoke_resources = [function_arn]
    if credentials_file.exists() and json.loads(credentials_file.read_text()).get("tts_function") == "sonitranslate-tts-relay-v1":
        relay = lam.get_function(FunctionName="sonitranslate-tts-relay-v1")
        invoke_resources.append(relay["Configuration"]["FunctionArn"])
    iam.put_user_policy(UserName=user_name, PolicyName="InvokeGpuBrokerOnly", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "lambda:InvokeFunction", "Resource": invoke_resources}]}))
    if not credentials_file.exists():
        assert not iam.list_access_keys(UserName=user_name)["AccessKeyMetadata"], "Existing service key requires operator recovery"
        key = iam.create_access_key(UserName=user_name)["AccessKey"]
        credentials_file.write_text(json.dumps({"enabled": True, "region": args.region, "function": name,
            "aws_access_key_id": key["AccessKeyId"], "aws_secret_access_key": key["SecretAccessKey"]}, indent=2))
        credentials_file.chmod(0o600)
    result = {"function": name, "function_arn": function_arn, "region": args.region,
              "bucket": bucket, "role": role_name, "security_group": sg, "worker_key": worker_key,
              "limits": {"concurrent_gpus": 1, "instance_minutes": 25, "monthly_gpu_usd": 20},
              "host_permissions": "Invoke approved private Lambda functions only", "deployed_epoch": time.time()}
    (out / "deployment.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("function", "region", "limits", "host_permissions")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("account", "subnet", "ami", "output"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--profile", default="default")
    parser.add_argument("--region", default="us-west-2")
    deploy(parser.parse_args())
