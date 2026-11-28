"""Private Lambda control plane. Workers have no IAM role or provider keys."""
import base64
import datetime as dt
import json
import os
import re
import shlex
import time

import boto3
from botocore.exceptions import ClientError
from botocore.config import Config

REGION = os.environ.get("AWS_REGION", "us-west-2")
BUCKET = os.environ.get("GPU_BUCKET", "")
SERVICE = "sonitranslate-gpu-v1"
TTL = 25 * 60
ec2 = boto3.client("ec2", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION, endpoint_url=f"https://s3.{REGION}.amazonaws.com",
                  config=Config(signature_version="s3v4"))


def read_json(key, default=None):
    try:
        return json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except ClientError as error:
        if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return default
        raise


def put_json(key, value):
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(value).encode(),
                  ContentType="application/json", ServerSideEncryption="AES256")


def signed(key, method="get_object"):
    return s3.generate_presigned_url(method, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=3600)


def instances(token=None, include_terminated=False):
    filters = [{"Name": "tag:Service", "Values": [SERVICE]}]
    if not include_terminated:
        filters.append({"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped", "shutting-down"]})
    if token:
        filters.append({"Name": "tag:GPUJob", "Values": [token]})
    return [i for r in ec2.describe_instances(Filters=filters)["Reservations"] for i in r["Instances"]]


def lease_for(token, prefix):
    lease = read_json(prefix + "lease.json")
    if lease and lease.get("instance_id"):
        return lease
    found = instances(token, include_terminated=True)
    if found:
        return {"instance_id": found[0]["InstanceId"], "requested_epoch": found[0]["LaunchTime"].timestamp()}
    return None


def reap():
    expired = [i["InstanceId"] for i in instances()
               if time.time() - i["LaunchTime"].timestamp() > TTL]
    if expired:
        ec2.terminate_instances(InstanceIds=expired, Force=True, SkipOsShutdown=True)
    return {"expired_terminated": len(expired)}


def validate_options(options):
    task = options.get("task", "preprocess")
    if task not in ("preprocess", "compress"):
        raise ValueError("Unsupported GPU task")
    model = options.get("model", "base")
    if model not in ("tiny", "base", "small", "medium", "large-v2", "large-v3"):
        raise ValueError("Unsupported transcription model")
    language = options.get("source_lang")
    if language is not None and not re.fullmatch(r"[a-z]{2,3}", language):
        raise ValueError("Invalid source language")
    duration = options.get("duration_ms")
    if not isinstance(duration, int) or not 0 < duration <= 6 * 3600 * 1000:
        raise ValueError("Invalid source duration")
    return {"task": task, "model": model, "source_lang": language,
            "duration_ms": duration, "transcribe": bool(options.get("transcribe", True)),
            "separate": bool(options.get("separate", True))}


def handler(event, context):
    if event.get("source") == "aws.events" or event.get("op") == "reap":
        return reap()
    token = event.get("token", "")
    if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Invalid job token")
    prefix = "jobs/" + token + "/"
    op = event.get("op")
    if op == "prepare":
        options = validate_options(event.get("options", {}))
        put_json(prefix + "options.json", options)
        return {"upload_url": signed(prefix + "input", "put_object")}
    if op == "launch":
        reap()
        own = instances(token, include_terminated=True)
        if own:
            return {"status": "launched", "instance_id": own[0]["InstanceId"]}
        active = [i for i in instances() if i["State"]["Name"] != "shutting-down"]
        if active:
            return {"status": "busy"}
        options = read_json(prefix + "options.json")
        if options is None:
            raise ValueError("GPU job was not prepared")
        size = s3.head_object(Bucket=BUCKET, Key=prefix + "input")["ContentLength"]
        if not 0 < size <= 2 * 1024 ** 3:
            raise ValueError("GPU input is outside size limits")
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        counter_key = "control/" + day + ".json"
        counter = read_json(counter_key, {"launches": 0})
        if counter["launches"] >= int(os.environ.get("GPU_DAILY_LAUNCH_LIMIT", "8")):
            raise RuntimeError("Daily GPU rental limit reached")
        cfg = {**options, "input_url": signed(prefix + "input"),
               "report_url": signed(prefix + "report.json", "put_object"),
               "transcript_url": signed(prefix + "transcript.json", "put_object"),
               "background_url": signed(prefix + "background.wav", "put_object"),
               "video_url": signed(prefix + "video.mp4", "put_object")}
        encoded = base64.b64encode(json.dumps(cfg).encode()).decode()
        bundle_url = signed(os.environ["GPU_WORKER_KEY"])
        bootstrap = """#!/bin/bash
set -eo pipefail
systemd-run --unit=sonitranslate-expiry --on-active=25m /usr/sbin/shutdown -h now || shutdown -h +25
trap '/usr/sbin/shutdown -h now' EXIT
install -d -m 700 /opt/sonitranslate-worker
cd /opt/sonitranslate-worker
curl -fsSL --connect-timeout 15 --max-time 180 BUNDLE_URL -o worker.zip
unzip -oq worker.zip
printf '%s' CONFIG_B64 | base64 -d > config.json
chmod 600 config.json
PY=/opt/pytorch/bin/python
if [ ! -x "$PY" ]; then PY=/opt/conda/envs/pytorch/bin/python; fi
if [ ! -x "$PY" ]; then PY=/usr/bin/python3; fi
source "$(dirname "$PY")/activate" || true
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
export LD_LIBRARY_PATH="$("$PY" -c 'import glob,sys; print(":".join(glob.glob(sys.prefix+"/lib/python*/site-packages/nvidia/*/lib")+glob.glob(sys.prefix+"/lib/python*/site-packages/torch/lib")))'):${LD_LIBRARY_PATH:-}"
"$PY" -u worker.py config.json 2>&1 | tee /var/log/sonitranslate-worker.log /dev/console
""".replace("BUNDLE_URL", shlex.quote(bundle_url)).replace("CONFIG_B64", shlex.quote(encoded))
        tags = [{"Key": "Service", "Value": SERVICE}, {"Key": "GPUJob", "Value": token},
                {"Key": "Name", "Value": "SoniTranslate temporary T4"}]
        counter["launches"] += 1
        put_json(counter_key, counter)
        requested_epoch = time.time()
        put_json(prefix + "lease.json", {"requested_epoch": requested_epoch})
        response = ec2.run_instances(
            ImageId=os.environ["GPU_AMI"], InstanceType="g4dn.xlarge", MinCount=1, MaxCount=1,
            ClientToken=token, UserData=bootstrap,
            NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": os.environ["GPU_SUBNET"],
                                "AssociatePublicIpAddress": True, "Groups": [os.environ["GPU_SG"]],
                                "DeleteOnTermination": True}],
            BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 40,
                                  "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True}}],
            MetadataOptions={"HttpTokens": "required", "HttpPutResponseHopLimit": 1},
            InstanceInitiatedShutdownBehavior="terminate",
            TagSpecifications=[{"ResourceType": kind, "Tags": tags} for kind in ("instance", "volume")])
        launched = response["Instances"][0]
        put_json(prefix + "lease.json", {"instance_id": launched["InstanceId"], "requested_epoch": requested_epoch})
        return {"status": "launched", "instance_id": launched["InstanceId"]}
    if op == "poll":
        report = read_json(prefix + "report.json", {"status": "starting", "stage": "booting"})
        lease = lease_for(token, prefix)
        if report.get("status") == "complete":
            report["result_urls"] = {name: signed(prefix + name) for name in report.get("artifacts", [])}
        if lease:
            report["lease_requested_epoch"] = lease["requested_epoch"]
            found = ec2.describe_instances(InstanceIds=[lease["instance_id"]])["Reservations"][0]["Instances"][0]
            report["instance_state"] = found["State"]["Name"]
        return report
    if op == "close":
        lease = lease_for(token, prefix)
        terminated = True
        compute_stopped = True
        if lease:
            found = ec2.describe_instances(InstanceIds=[lease["instance_id"]])["Reservations"][0]["Instances"][0]
            terminated = found["State"]["Name"] == "terminated"
            compute_stopped = found["State"]["Name"] in ("shutting-down", "terminated")
            if not terminated:
                ec2.terminate_instances(InstanceIds=[lease["instance_id"]], Force=True, SkipOsShutdown=True)
            elapsed = max(60, time.time() - lease["requested_epoch"])
        else:
            elapsed = None
        if terminated:
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
                keys = [{"Key": x["Key"]} for x in page.get("Contents", [])]
                if keys:
                    s3.delete_objects(Bucket=BUCKET, Delete={"Objects": keys})
        return {"terminated": terminated, "compute_stopped": compute_stopped,
                "termination_pending": compute_stopped and not terminated, "lease_seconds_observed": elapsed,
                "estimated_compute_usd": (elapsed / 3600 * float(os.environ.get("GPU_HOURLY_USD", ".526"))) if elapsed is not None else None}
    raise ValueError("Unsupported broker operation")
