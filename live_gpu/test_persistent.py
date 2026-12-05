import base64
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT))
import persistent


class PersistentTests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('persistent_test_broker',ROOT/'broker.py')
        self.b=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'boto3':types.SimpleNamespace(client=lambda *a,**k:Mock())}):spec.loader.exec_module(self.b)
        self.modules=patch.dict(sys.modules,{'persistent_test_broker':self.b});self.modules.start();self.addCleanup(self.modules.stop)
        self.env=patch.dict(os.environ,{'GPU_PERSISTENT_ENABLED':'1','GPU_WARM_ENABLED':'1','GPU_WORKER_KEY':'worker.zip'});self.env.start();self.addCleanup(self.env.stop)
        self.token='a'*32;self.prefix='jobs/'+self.token+'/'
        self.pool={'persistent':True,'instance_id':'i-retained','pool_token':'b'*32,'activation':'c'*32,'requested_epoch':100,'active_token':None}
        self.store={'control/warm.json':self.pool,self.prefix+'options.json':{'task':'compress','duration_ms':1000}}
        self.b.read_json=lambda k,d=None:self.store.get(k,d)
        self.b.put_json=lambda k,v:self.store.__setitem__(k,json.loads(json.dumps(v)))
        self.b.signed=lambda key,method='get_object':'https://private.example/'+key+'?fresh='+method
        self.b.s3.head_object.return_value={'ContentLength':100}
        self.instance={'InstanceId':'i-retained','State':{'Name':'stopped'},'LaunchTime':dt.datetime.now(dt.timezone.utc)}
        self.b.instances=lambda *a,**k:[self.instance]
        self.b.ec2.describe_instances.return_value={'Reservations':[{'Instances':[self.instance]}]}

    def test_restart_refreshes_urls_reserves_once_and_does_not_rent(self):
        b=self.b
        with patch.object(b,'settle_budget') as settle,patch.object(b,'reserve_budget',return_value='budget') as reserve:
            self.store['budget']={'reservations':{self.token:{'reserved_usd':.263}}}
            result=persistent.launch_existing(b,self.token,self.prefix)
        self.assertTrue(result['warm_reused']);settle.assert_called_once();reserve.assert_called_once_with(self.token)
        b.ec2.run_instances.assert_not_called();b.ec2.start_instances.assert_called_once_with(InstanceIds=['i-retained'])
        value=b.ec2.modify_instance_attribute.call_args.kwargs['UserData']['Value']
        self.assertIsInstance(value,bytes)
        self.assertTrue(value.startswith(b'#!/bin/bash\n'))
        data=value.decode()
        self.assertIn('latest/user-data',data);self.assertIn('X-aws-ec2-metadata-token',data);self.assertIn('--on-active=25m',data)
        self.assertNotIn('start_pending',self.store[self.prefix+'lease.json'])
        cfg=json.loads(base64.b64decode(data.split("printf '%s' ")[1].split(' |')[0].strip("'")))
        self.assertEqual(cfg['activation'],self.token);self.assertTrue(cfg['persistent']);self.assertIn('fresh=',cfg['command_url'])
        with tempfile.NamedTemporaryFile(mode='w',suffix='.sh') as f:
            f.write(data);f.flush();subprocess.run(['bash','-n',f.name],check=True)

    def test_ambiguous_start_retry_uses_saved_intent_without_second_booking(self):
        self.store[self.prefix+'lease.json']={'instance_id':'i-retained','requested_epoch':100,'start_pending':True}
        with patch.object(self.b,'reap'),patch.object(self.b.time,'time',return_value=120),patch.object(self.b,'reserve_budget') as reserve:
            result=self.b.handler({'op':'launch','token':self.token},None)
        self.assertEqual(result['status'],'launched');reserve.assert_not_called();self.b.ec2.run_instances.assert_not_called()
        self.b.ec2.start_instances.assert_called_once()

    def test_stale_idle_report_cannot_attach_after_restart(self):
        self.instance['State']['Name']='running';self.store['pools/'+self.pool['pool_token']+'/report.json']={'status':'idle','epoch':100,'activation':'old'}
        with patch.object(self.b,'attach_warm') as attach:result=persistent.launch_existing(self.b,self.token,self.prefix)
        self.assertEqual(result,{'status':'busy'});attach.assert_not_called()

    def test_stopped_disk_is_retained_and_previous_activation_settled(self):
        with patch.object(self.b,'settle_budget') as settle:
            self.b.reap()
        settle.assert_called_once();self.b.ec2.terminate_instances.assert_not_called();self.b.ec2.start_instances.assert_not_called()

    def test_stuck_clean_stop_is_finalized_but_stale_report_is_ignored(self):
        self.instance['State']['Name']='stopping';key='pools/'+self.pool['pool_token']+'/report.json'
        self.store[key]={'activation':'old','status':'stopped','epoch':0}
        with patch.object(persistent.time,'time',return_value=200):persistent.reconcile(self.b)
        self.b.ec2.stop_instances.assert_not_called()
        self.store[key]['activation']=self.pool['activation']
        with patch.object(persistent.time,'time',return_value=200):persistent.reconcile(self.b)
        self.b.ec2.stop_instances.assert_called_once_with(InstanceIds=['i-retained'],Force=True,SkipOsShutdown=True)
        with patch.object(persistent.time,'time',return_value=260):persistent.reconcile(self.b)
        self.b.ec2.stop_instances.assert_called_once()
        with patch.object(persistent.time,'time',return_value=700):persistent.reconcile(self.b)
        self.b.ec2.terminate_instances.assert_called_once()

    def test_hard_deadline_terminates_unfinished_work(self):
        self.instance['State']['Name']='running';self.pool['active_token']=self.token
        with patch.object(persistent.time,'time',return_value=1700):persistent.reconcile(self.b)
        self.b.ec2.terminate_instances.assert_called_once();self.b.ec2.start_instances.assert_not_called()

    def test_disk_reserve_is_inside_monthly_budget(self):
        self.b.read_json=lambda *a,**k:{'baseline_usd':16.6,'reservations':{}}
        with self.assertRaisesRegex(RuntimeError,'Monthly GPU'):self.b.reserve_budget(self.token)
        self.b.ec2.start_instances.assert_not_called()

    def test_late_failed_close_cannot_kill_current_job(self):
        self.store[self.prefix+'lease.json']={'instance_id':'i-retained','warm':True,'requested_epoch':100}
        self.pool['active_token']='d'*32
        result=self.b.handler({'op':'close','token':self.token},None)
        self.assertTrue(result['superseded']);self.b.ec2.terminate_instances.assert_not_called()

    def test_previous_activation_is_settled_while_stopped(self):
        ledger={'reservations':{'old':{'epoch':100,'instance_id':'i-retained','reserved_usd':.263}}}
        self.b.read_json=lambda *a,**k:ledger
        with patch.object(self.b.time,'time',return_value=200):self.b.settle_budget()
        self.assertTrue(ledger['reservations']['old']['settled'])
        self.assertAlmostEqual(ledger['reservations']['old']['reserved_usd'],100/3600*.526)

if __name__=='__main__':unittest.main()
