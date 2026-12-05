"""Single retained, credential-free worker; compute is reserved per activation."""
import time


def reconcile(b):
    pool = b.read_json('control/warm.json', {})
    found = b.instances()
    keep = pool.get('instance_id') if pool.get('persistent') else None
    for instance in found:
        iid = instance['InstanceId']; state = instance['State']['Name']
        if iid != keep:
            if time.time()-instance['LaunchTime'].timestamp() > b.TTL:
                b.ec2.terminate_instances(InstanceIds=[iid], Force=True, SkipOsShutdown=True)
            continue
        heartbeat = b.read_json('pools/'+pool['pool_token']+'/report.json', {})
        current = heartbeat.get('activation') == pool.get('activation')
        expired = time.time()-pool['requested_epoch'] > b.TTL
        if state in ('pending', 'running') and expired:
            # Unknown/unfinished work must not be parked as a healthy worker.
            if pool.get('active_token'):
                b.ec2.terminate_instances(InstanceIds=[iid], Force=True, SkipOsShutdown=True)
            else:
                b.ec2.stop_instances(InstanceIds=[iid], Force=True, SkipOsShutdown=True)
        elif state == 'stopping' and current and heartbeat.get('status') == 'stopped':
            # Worker reports this only after task cleanup/artifact PUTs finish.
            if time.time()-heartbeat.get('epoch', time.time()) > 90:
                if not pool.get('stop_forced_epoch'):
                    b.ec2.stop_instances(InstanceIds=[iid], Force=True, SkipOsShutdown=True)
                    pool['stop_forced_epoch']=time.time()
                    b.put_json('control/warm.json',pool)
                elif time.time()-pool['stop_forced_epoch'] > 8*60:
                    # A host that cannot park is unhealthy. Delete it rather
                    # than block the queue forever or keep charging compute.
                    b.ec2.terminate_instances(InstanceIds=[iid],Force=True,SkipOsShutdown=True)
        elif state == 'running' and current and heartbeat.get('status') == 'stopped':
            b.ec2.stop_instances(InstanceIds=[iid], Force=True, SkipOsShutdown=True)


def launch_existing(b, token, prefix):
    pool = b.read_json('control/warm.json', {})
    if not pool.get('persistent'):
        return None
    found = [i for i in b.instances() if i['InstanceId'] == pool['instance_id']]
    if not found:
        return None
    state = found[0]['State']['Name']
    if state == 'shutting-down':
        return {'status': 'busy'}
    if state == 'stopped':
        # Settle the previous activation BEFORE restarting the same instance,
        # otherwise the prior compute interval could run into the new one.
        b.settle_budget()
        budget_key = b.reserve_budget(token)
        options = b.read_json(prefix+'options.json')
        if not options:
            raise ValueError('GPU job was not prepared')
        size = b.s3.head_object(Bucket=b.BUCKET, Key=prefix+'input')['ContentLength']
        if not 0 < size <= 2*1024**3:
            raise ValueError('GPU input is outside size limits')
        command_key = 'pools/'+pool['pool_token']+'/command.json'
        b.put_json(command_key, b.job_config(options, token, prefix))
        now = time.time()
        cfg = {'command_url': b.signed(command_key),
               'pool_report_url': b.signed('pools/'+pool['pool_token']+'/report.json', 'put_object'),
               'persistent': True, 'activation': token, 'deadline_epoch': now+b.TTL-120}
        # New user-data refreshes all signed URLs and runtime source on restart.
        # ModifyInstanceAttribute.Value is a blob: botocore base64-encodes it.
        # RunInstances.UserData is a string with different SDK handling.
        data = b.bootstrap_script(cfg, True).encode()
        b.ec2.modify_instance_attribute(InstanceId=pool['instance_id'], UserData={'Value': data})
        ledger = b.read_json(budget_key)
        ledger['reservations'][token]['instance_id'] = pool['instance_id']
        b.put_json(budget_key, ledger)
        pool.update(requested_epoch=now, active_token=token, activation=token)
        pool.pop('stop_forced_epoch',None)
        b.put_json('control/warm.json', pool)
        lease = {'instance_id': pool['instance_id'], 'requested_epoch': now,
                 'warm': True, 'pool_token': pool['pool_token']}
        # Save durable intent before StartInstances; an ambiguous network error
        # is reconciled by a launch retry, never by renting another GPU.
        lease['start_pending'] = True
        b.put_json(prefix+'lease.json', lease)
        b.ec2.start_instances(InstanceIds=[pool['instance_id']])
        lease.pop('start_pending')
        b.put_json(prefix+'lease.json', lease)
        return {'status':'launched', 'instance_id':pool['instance_id'], 'warm_reused':True}
    if state == 'running':
        heartbeat = b.read_json('pools/'+pool['pool_token']+'/report.json', {})
        if heartbeat.get('activation') != pool.get('activation'):
            return {'status':'busy'}
        return b.attach_warm(token, prefix) or {'status':'busy'}
    return {'status':'busy'}
