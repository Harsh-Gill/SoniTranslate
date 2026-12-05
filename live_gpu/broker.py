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
    if os.environ.get('GPU_PERSISTENT_ENABLED') == '1':
        from persistent import reconcile
        reconcile(__import__(__name__))
        settle_budget()
        return {'persistent_reconciled': True}
    expired = [i["InstanceId"] for i in instances()
               if time.time() - i["LaunchTime"].timestamp() > TTL]
    pool = read_json("control/warm.json", {})
    if pool and not pool.get("active_token"):
        report = read_json("pools/"+pool["pool_token"]+"/report.json", {})
        if report.get("status") == "stopped" and any(i["InstanceId"] == pool["instance_id"] for i in instances()):
            expired.append(pool["instance_id"])
    expired = list(set(expired))
    if expired:
        ec2.terminate_instances(InstanceIds=expired, Force=True, SkipOsShutdown=True)
    settle_budget()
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
    profile=options.get("compression_profile","smallest")
    if profile not in ("smallest","fast"):raise ValueError("Unsupported GPU compression profile")
    return {"task": task, "model": model, "source_lang": language,
            "duration_ms": duration, "transcribe": bool(options.get("transcribe", True)),
            "separate": bool(options.get("separate", True)), "compression_profile":profile}


def settle_budget():
    # A stopped rental is settled from AWS lifecycle timestamps, not job totals.
    now=dt.datetime.now(dt.timezone.utc)
    months={now.strftime("%Y-%m"),(now-dt.timedelta(days=1)).strftime("%Y-%m")}
    for month in months:
        key="control/budget-"+month+".json"
        ledger=read_json(key)
        if not ledger:continue
        changed=False
        for value in ledger.get("reservations",{}).values():
            if value.get("settled") or not value.get("instance_id"):continue
            found=ec2.describe_instances(InstanceIds=[value["instance_id"]])["Reservations"]
            if not found:continue
            instance=found[0]["Instances"][0]
            if instance["State"]["Name"] not in ("stopped","shutting-down","terminated"):continue
            match=re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) GMT",instance.get("StateTransitionReason",""))
            if match:
                stop=dt.datetime.strptime(match[1],"%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
                basis="aws_transition_timestamp"
            else:
                # Guest shutdown can omit a timestamp. This observation is a
                # conservative bound, never an inferred earlier billing stop.
                stop=time.time()
                basis="first_nonbillable_observation_upper_bound"
            actual=max(60,stop-value["epoch"])/3600*value.get("hourly_usd",.526)
            value.update(reserved_usd=actual,settled=True,settlement_basis=basis,compute_stop_upper_epoch=stop)
            changed=True
        if changed:put_json(key,ledger)


def reserve_budget(token):
    # Reserve the lifetime plus one expiry-sweep interval before billing starts.
    month = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m")
    key = "control/budget-" + month + ".json"
    ledger = read_json(key, {"baseline_usd": 0, "reservations": {}})
    amount = (TTL + 5*60) / 3600 * float(os.environ.get("GPU_HOURLY_USD", ".526"))
    if token not in ledger["reservations"]:
        storage = 3.20 if os.environ.get('GPU_PERSISTENT_ENABLED') == '1' else 0
        ledger['storage_reserved_usd'] = max(storage, ledger.get('storage_reserved_usd', 0))
        total = ledger.get("baseline_usd", 0) + ledger['storage_reserved_usd'] + sum(v["reserved_usd"] for v in ledger["reservations"].values())
        if total + amount > float(os.environ.get("GPU_MONTHLY_USD", "20")):
            raise RuntimeError("Monthly GPU budget exhausted")
        ledger["reservations"][token] = {"reserved_usd": amount, "epoch": time.time(), "hourly_usd": float(os.environ.get("GPU_HOURLY_USD", ".526"))}
        put_json(key, ledger)
    return key


def job_config(options, token, prefix):
    return {**options, "token": token, "input_url": signed(prefix + "input"),
        "report_url": signed(prefix + "report.json", "put_object"),
        "transcript_url": signed(prefix + "transcript.json", "put_object"),
        "background_url": signed(prefix + "background.wav", "put_object"),
        "video_url": signed(prefix + "video.mp4", "put_object")}


def attach_warm(token, prefix):
    pool = read_json("control/warm.json")
    if not pool or pool.get("active_token") or time.time()-pool["requested_epoch"] > 19*60:
        return None
    found = instances()
    if not any(i["InstanceId"] == pool["instance_id"] and i["State"]["Name"] == "running" for i in found):
        return None
    heartbeat = read_json("pools/"+pool["pool_token"]+"/report.json", {})
    if heartbeat.get("status") != "idle" or time.time()-heartbeat.get("epoch", 0) > 12:
        return None
    options = read_json(prefix+"options.json")
    if not options: raise ValueError("GPU job was not prepared")
    size=s3.head_object(Bucket=BUCKET,Key=prefix+"input")["ContentLength"]
    if not 0 < size <= 2*1024**3: raise ValueError("GPU input is outside size limits")
    pool["active_token"] = token
    put_json("control/warm.json",pool)
    put_json(prefix+"lease.json",{"instance_id":pool["instance_id"],"requested_epoch":time.time(),"warm":True,"pool_token":pool["pool_token"]})
    put_json("pools/"+pool["pool_token"]+"/command.json",job_config(options,token,prefix))
    return {"status":"launched","instance_id":pool["instance_id"],"warm_reused":True}


def bootstrap_script(cfg, warm):
    encoded = base64.b64encode(json.dumps(cfg).encode()).decode()
    bundle_url = signed(os.environ["GPU_WORKER_KEY"])
    script = """#!/bin/bash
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
export SONITRANSLATE_WARM_WORKER=WARM_FLAG
"$PY" -u WORKER_ENTRY config.json 2>&1 | tee /var/log/sonitranslate-worker.log /dev/console
""".replace("BUNDLE_URL", shlex.quote(bundle_url)).replace("CONFIG_B64", shlex.quote(encoded)).replace("WARM_FLAG", "1" if warm else "0").replace("WORKER_ENTRY", "warm_worker.py" if warm else "worker.py")
    if cfg.get('persistent'):
        # cloud-init runs per-boot scripts on restart, but user-data only once.
        # Fetch the broker's freshly replaced user-data through IMDSv2 each boot.
        hook = '''install -d -m 700 /var/lib/cloud/scripts/per-boot
cat > /var/lib/cloud/scripts/per-boot/sonitranslate-resume <<'RESUME'
#!/bin/bash
set -eu
/usr/sbin/shutdown -h +25
trap '/usr/sbin/shutdown -h now' EXIT
TOKEN=$(curl -fsS --max-time 10 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)
curl -fsS --max-time 15 -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/user-data -o /run/sonitranslate-boot.sh
chmod 600 /run/sonitranslate-boot.sh
/bin/bash /run/sonitranslate-boot.sh
RESUME
chmod 700 /var/lib/cloud/scripts/per-boot/sonitranslate-resume
'''
        script = script.replace('install -d -m 700 /opt/sonitranslate-worker', hook+'install -d -m 700 /opt/sonitranslate-worker', 1)
    return script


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
        # Reserve an existing idle worker while the next source uploads. This
        # never launches a rental and cannot extend the worker's hard lifetime.
        pool = read_json("control/warm.json", {})
        if os.environ.get("GPU_WARM_ENABLED") == "1" and pool and not pool.get("active_token"):
            command_key = "pools/" + pool["pool_token"] + "/command.json"
            command = read_json(command_key, {})
            command["upload_hold_until"] = time.time() + 330
            put_json(command_key, command)
        return {"upload_url": signed(prefix + "input", "put_object")}
    if op == "launch":
        reap()
        existing = read_json(prefix + "lease.json")
        if existing and existing.get("instance_id"):
            if existing.get('start_pending'):
                if time.time()-existing['requested_epoch'] > TTL:
                    raise RuntimeError('GPU restart intent expired')
                current=ec2.describe_instances(InstanceIds=[existing['instance_id']])['Reservations'][0]['Instances'][0]
                if current['State']['Name']=='stopped':
                    ec2.start_instances(InstanceIds=[existing['instance_id']])
                elif current['State']['Name'] not in ('pending','running'):
                    return {'status':'busy'}
                existing.pop('start_pending')
                put_json(prefix+'lease.json',existing)
            return {"status": "launched", "instance_id": existing["instance_id"]}
        if os.environ.get('GPU_PERSISTENT_ENABLED') == '1':
            from persistent import launch_existing
            result = launch_existing(__import__(__name__), token, prefix)
            if result is not None:
                return result
        own = instances(token, include_terminated=True)
        if own:
            return {"status": "launched", "instance_id": own[0]["InstanceId"]}
        active = [i for i in instances() if i["State"]["Name"] != "shutting-down"]
        if active:
            attached = attach_warm(token, prefix) if os.environ.get("GPU_WARM_ENABLED") == "1" else None
            return attached or {"status": "busy"}
        options = read_json(prefix + "options.json")
        if options is None:
            raise ValueError("GPU job was not prepared")
        size = s3.head_object(Bucket=BUCKET, Key=prefix + "input")["ContentLength"]
        if not 0 < size <= 2 * 1024 ** 3:
            raise ValueError("GPU input is outside size limits")
        budget_key = reserve_budget(token)
        cfg = job_config(options, token, prefix)
        warm = os.environ.get("GPU_WARM_ENABLED") == "1"
        if warm:
            pool_prefix="pools/"+token+"/"
            put_json(pool_prefix+"command.json",cfg)
            cfg={"command_url":signed(pool_prefix+"command.json"),"pool_report_url":signed(pool_prefix+"report.json","put_object")}
            if os.environ.get('GPU_PERSISTENT_ENABLED') == '1':
                cfg.update(persistent=True, activation=token, deadline_epoch=time.time()+TTL-120)
        encoded = base64.b64encode(json.dumps(cfg).encode()).decode()
        bundle_url = signed(os.environ["GPU_WORKER_KEY"])
        bootstrap = bootstrap_script(cfg, warm)
        tags = [{"Key": "Service", "Value": SERVICE}, {"Key": "GPUJob", "Value": token},
                {"Key": "Name", "Value": "SoniTranslate temporary T4"}]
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
            InstanceInitiatedShutdownBehavior="stop" if cfg.get('persistent') else "terminate",
            TagSpecifications=[{"ResourceType": kind, "Tags": tags} for kind in ("instance", "volume")])
        launched = response["Instances"][0]
        ledger=read_json(budget_key)
        ledger["reservations"][token]["instance_id"]=launched["InstanceId"]
        put_json(budget_key,ledger)
        put_json(prefix + "lease.json", {"instance_id": launched["InstanceId"], "requested_epoch": requested_epoch, "warm": warm, "pool_token": token})
        if warm:
            put_json("control/warm.json",{"instance_id":launched["InstanceId"],"requested_epoch":requested_epoch,"pool_token":token,"active_token":token,
                "persistent":bool(cfg.get('persistent')), "activation":token})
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
        if lease and lease.get('warm'):
            pool=read_json('control/warm.json',{})
            if pool.get('instance_id')==lease['instance_id'] and pool.get('active_token')!=token:
                # A late or duplicate close must not kill another video's task.
                return {'terminated':False,'warm_released':True,'superseded':True}
        if lease and lease.get("warm") and read_json(prefix+"report.json",{}).get("status") == "complete":
            pool=read_json("control/warm.json",{})
            if pool.get("active_token") == token:
                pool["active_token"]=None
                put_json("control/warm.json",pool)
            return {"terminated":False,"compute_stopped":False,"warm_released":True,
                "lease_seconds_observed":max(0,time.time()-lease["requested_epoch"]),
                "estimated_compute_usd":max(0,time.time()-lease["requested_epoch"])/3600*float(os.environ.get("GPU_HOURLY_USD",".526"))}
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
