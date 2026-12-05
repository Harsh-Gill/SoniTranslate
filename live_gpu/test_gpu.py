import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_site"))
import gpu_client


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.wav"
        self.source.write_bytes(b"source")
        self.options = dict(task="preprocess", model="base", source_lang="en",
                            duration_ms=1000, transcribe=True, separate=False)
        self.calls = []

    def client(self, fail_worker=False):
        def invoke(**kwargs):
            request = json.loads(kwargs["Payload"])
            self.calls.append(request)
            op = request["op"]
            if op == "prepare":
                result = {"upload_url": "https://example.invalid/upload"}
            elif op == "launch":
                result = {"status": "launched"}
            elif op == "poll":
                result = ({"status": "failed", "stage": "failed", "error_type": "ModelError"} if fail_worker else
                    {"status": "complete", "stage": "complete", "gpu": "NVIDIA T4",
                     "result_urls": {"transcript.json": "https://example.invalid/result"}})
            else:
                result = {"terminated": True, "lease_seconds_observed": 60, "estimated_compute_usd": .0087667}
            return {"Payload": io.BytesIO(json.dumps(result).encode())}
        return gpu_client.GpuClient({"function": "private-broker"}, invoke=invoke, sleep=lambda value: None)

    def test_downloaded_results_are_bound_to_a_verified_gpu_and_cleanup(self):
        download = Mock()
        download.__enter__ = Mock(return_value=download)
        download.__exit__ = Mock(return_value=False)
        download.iter_content.return_value = [b'{"segments":[]}']
        with patch.object(gpu_client.requests, "put", return_value=Mock()), patch.object(gpu_client.requests, "get", return_value=download):
            result = self.client().run(self.source, self.root, self.options)
        self.assertEqual(result["gpu"], "NVIDIA T4")
        self.assertEqual(self.calls[-1]["op"], "close")
        self.assertEqual(len({row["token"] for row in self.calls}), 1)
        self.assertTrue(result["lease"]["terminated"])
        self.assertTrue((self.root / "transcript.json").exists())

    def test_worker_failure_releases_rental_without_cpu_fallback(self):
        with patch.object(gpu_client.requests, "put", return_value=Mock()):
            with self.assertRaisesRegex(gpu_client.GpuUnavailable, "ModelError"):
                self.client(True).run(self.source, self.root, self.options)
        self.assertEqual(self.calls[-1]["op"], "close")
        self.assertFalse((self.root / "transcript.json").exists())

    def test_upload_failure_also_cleans_prepared_storage(self):
        with patch.object(gpu_client.requests, "put", side_effect=ConnectionError("upload")):
            with self.assertRaises(ConnectionError):
                self.client().run(self.source, self.root, self.options)
        self.assertEqual([row["op"] for row in self.calls], ["prepare", "close"])

    def test_released_compute_does_not_claim_final_termination(self):
        client = self.client()
        client.call = Mock(return_value={"terminated": False, "compute_stopped": True,
            "termination_pending": True})
        result = client.close("d" * 32)
        self.assertTrue(result["termination_pending"])
        self.assertFalse(result["terminated"])
        self.assertEqual(client.call.call_count, 1)

    def test_compression_requires_gpu_for_both_profiles(self):
        with patch.object(gpu_client,"configuration",return_value=None):
            with self.assertRaises(gpu_client.GpuUnavailable):gpu_client.compress("source","folder",1000)
        with patch.object(gpu_client,"configuration",return_value={"enabled":True}),patch.object(gpu_client,"GpuClient") as client:
            client.return_value.run.return_value={"gpu":"T4"}
            for profile in ("smallest","fast"):
                self.assertEqual(gpu_client.compress("source","folder",1000,profile=profile),{"gpu":"T4"})
                self.assertEqual(client.return_value.run.call_args[0][2]["compression_profile"],profile)

    def test_missing_gpu_fails_heavy_preprocessing_but_supplied_artifacts_need_no_rental(self):
        with patch.object(gpu_client,"configuration",return_value=None):
            with self.assertRaises(gpu_client.GpuUnavailable):gpu_client.preprocess("missing","missing","base","en",True,True,1000)
            self.assertIsNone(gpu_client.preprocess("missing","missing","base","en",False,False,1000))


class BrokerTests(unittest.TestCase):
    def setUp(self):
        stub = types.SimpleNamespace(client=lambda *args, **kwargs: Mock())
        spec = importlib.util.spec_from_file_location("tested_gpu_broker", ROOT / "live_gpu/broker.py")
        self.broker = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"boto3": stub}):
            spec.loader.exec_module(self.broker)

    def test_prepare_holds_existing_idle_worker_without_launch(self):
        b=self.broker;pool={'pool_token':'pool','active_token':None}
        def read(key,default=None):return pool if key=='control/warm.json' else {'token':'previous'}
        with patch.dict(b.os.environ,{'GPU_WARM_ENABLED':'1'}),patch.object(b,'read_json',side_effect=read),patch.object(b,'put_json') as put,patch.object(b,'signed',return_value='upload'),patch.object(b.time,'time',return_value=100):
            b.handler({'op':'prepare','token':'a'*32,'options':{'task':'compress','duration_ms':1000}},None)
        self.assertEqual(put.call_args.args,('pools/pool/command.json',{'token':'previous','upload_hold_until':430}))
        b.ec2.run_instances.assert_not_called()

    def test_invalid_token_never_calls_cloud(self):
        with self.assertRaises(ValueError):
            self.broker.handler({"op": "launch", "token": "../control"}, None)
        self.broker.ec2.run_instances.assert_not_called()

    def test_restart_probe_cannot_be_enabled_through_normal_job_options(self):
        result=self.broker.validate_options({'task':'preprocess','duration_ms':1000,
            'restart_probe':{'deadline_epoch':9999999999}})
        self.assertNotIn('restart_probe',result)

    def test_invalid_model_and_task_are_rejected(self):
        for options in ({"task": "shell", "duration_ms": 1000}, {"model": "arbitrary", "duration_ms": 1000},
                        {"source_lang": "en; command", "duration_ms": 1000}, {"compression_profile":"cpu", "duration_ms":1000}):
            with self.assertRaises(ValueError):
                self.broker.validate_options(options)

    def test_active_rental_blocks_second_launch(self):
        with patch.object(self.broker, "read_json", return_value=None), patch.object(self.broker, "reap"), patch.object(self.broker, "instances", side_effect=lambda token=None, **kwargs: [] if token else [{"InstanceId": "i-existing", "Tags": [], "State": {"Name":"running"}}]):
            self.assertEqual(self.broker.handler({"op": "launch", "token": "a" * 32}, None), {"status": "busy"})
        self.broker.ec2.run_instances.assert_not_called()

    def test_monthly_budget_blocks_launch(self):
        def read(key, default=None):
            return {"baseline_usd": 20, "reservations": {}} if key.startswith("control/") else {"task": "preprocess"}
        self.broker.s3.head_object.return_value = {"ContentLength": 10}
        with patch.object(self.broker, "reap"), patch.object(self.broker, "instances", return_value=[]), patch.object(self.broker, "read_json", side_effect=read):
            with self.assertRaisesRegex(RuntimeError, "Monthly GPU"):
                self.broker.handler({"op": "launch", "token": "b" * 32}, None)
        self.broker.ec2.run_instances.assert_not_called()

    def test_worker_has_no_role_inbound_access_or_arbitrary_instance_type(self):
        def read(key, default=None):
            return {"baseline_usd": 0, "reservations": {"c"*32:{"reserved_usd":.22,"epoch":0}}} if key.startswith("control/") else dict(task="preprocess", model="base", source_lang="en", duration_ms=1000, transcribe=True, separate=True)
        b = self.broker
        b.s3.head_object.return_value = {"ContentLength": 10}
        b.ec2.run_instances.return_value = {"Instances": [{"InstanceId": "i-test"}]}
        with patch.dict(os.environ, {"GPU_WORKER_KEY": "worker.zip", "GPU_AMI": "ami-test", "GPU_SUBNET": "subnet-test", "GPU_SG": "sg-test"}), patch.object(b, "reap"), patch.object(b, "instances", return_value=[]), patch.object(b, "read_json", side_effect=read), patch.object(b, "put_json"), patch.object(b, "signed", return_value="https://example.invalid/signed"):
            self.assertEqual(b.handler({"op": "launch", "token": "c" * 32}, None), {"status": "launched", "instance_id": "i-test"})
        values = b.ec2.run_instances.call_args.kwargs
        self.assertEqual(values["InstanceType"], "g4dn.xlarge")
        self.assertEqual(values["MaxCount"], 1)
        self.assertNotIn("IamInstanceProfile", values)
        self.assertNotIn("InstanceMarketOptions", values)
        self.assertNotIn("KeyName", values)
        self.assertEqual(values["MetadataOptions"]["HttpTokens"], "required")
        self.assertEqual(values["InstanceInitiatedShutdownBehavior"], "terminate")
        self.assertTrue(values["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"])
        self.assertIn("--on-active=25m", values["UserData"])
        self.assertNotIn("gemini_api_key", values["UserData"])

    def test_warm_release_keeps_rental_for_next_video(self):
        b=self.broker
        def read(key, default=None):
            if key.endswith('lease.json'):return {'instance_id':'i-warm','requested_epoch':0,'warm':True}
            if key.endswith('report.json'):return {'status':'complete'}
            if key=='control/warm.json':return {'active_token':'e'*32}
            return default
        with patch.object(b,'read_json',side_effect=read),patch.object(b,'put_json') as put:
            result=b.handler({'op':'close','token':'e'*32},None)
        self.assertTrue(result['warm_released']);self.assertFalse(result['terminated'])
        b.ec2.terminate_instances.assert_not_called()
        self.assertIsNone(put.call_args.args[1]['active_token'])

    def test_warm_attach_uses_same_instance_without_another_launch(self):
        import time
        b=self.broker
        def read(key, default=None):
            if key=='control/warm.json':return {'active_token':None,'instance_id':'i-warm','requested_epoch':time.time(),'pool_token':'a'*32}
            if key.endswith('report.json'):return {'status':'idle','epoch':time.time()}
            if key.endswith('options.json'):return {'task':'preprocess'}
            return default
        b.s3.head_object.return_value={'ContentLength':100}
        with patch.object(b,'read_json',side_effect=read),patch.object(b,'put_json'),patch.object(b,'signed',return_value='signed'),patch.object(b,'instances',return_value=[{'InstanceId':'i-warm','State':{'Name':'running'}}]):
            result=b.attach_warm('f'*32,'jobs/'+ 'f'*32+'/')
        self.assertTrue(result['warm_reused']);self.assertEqual(result['instance_id'],'i-warm')
        b.ec2.run_instances.assert_not_called()

    def test_budget_reserves_maximum_before_next_launch(self):
        b=self.broker
        with patch.object(b,'read_json',return_value={'baseline_usd':19.9,'reservations':{}}),patch.object(b,'put_json') as put:
            with self.assertRaisesRegex(RuntimeError,'Monthly GPU'):b.reserve_budget('a'*32)
        put.assert_not_called()

    def test_budget_settles_from_aws_termination_time(self):
        import datetime
        b=self.broker
        start=datetime.datetime(2026,11,28,10,0,tzinfo=datetime.timezone.utc).timestamp()
        ledger={'baseline_usd':0,'reservations':{'a'*32:{'instance_id':'i-finished','epoch':start,'reserved_usd':.263,'hourly_usd':.526}}}
        b.ec2.describe_instances.return_value={'Reservations':[{'Instances':[{'State':{'Name':'terminated'},'StateTransitionReason':'User initiated (2026-11-28 10:02:00 GMT)'}]}]}
        with patch.object(b,'read_json',return_value=ledger),patch.object(b,'put_json') as put:
            b.settle_budget()
        value=ledger['reservations']['a'*32]
        self.assertTrue(value['settled']);self.assertAlmostEqual(value['reserved_usd'],120/3600*.526)
        put.assert_called_once()

    def test_reaper_terminates_idle_stopped_pool_before_hard_expiry(self):
        import datetime
        b=self.broker
        owned={'InstanceId':'i-idle','LaunchTime':datetime.datetime.now(datetime.timezone.utc)}
        def read(key, default=None):
            if key=='control/warm.json':return {'active_token':None,'pool_token':'a'*32,'instance_id':'i-idle'}
            if key.endswith('report.json'):return {'status':'stopped'}
            return default
        with patch.object(b,'instances',return_value=[owned]),patch.object(b,'read_json',side_effect=read),patch.object(b,'settle_budget'):
            b.reap()
        b.ec2.terminate_instances.assert_called_once_with(InstanceIds=['i-idle'],Force=True,SkipOsShutdown=True)

    def test_native_shutdown_without_timestamp_reconciles_conservatively(self):
        b=self.broker
        ledger={'baseline_usd':0,'reservations':{'a'*32:{'instance_id':'i-native','epoch':1000,'reserved_usd':.263,'hourly_usd':.526}}}
        b.ec2.describe_instances.return_value={'Reservations':[{'Instances':[{'State':{'Name':'shutting-down'},'StateTransitionReason':'User initiated'}]}]}
        with patch.object(b,'read_json',return_value=ledger),patch.object(b,'put_json'),patch.object(b.time,'time',return_value=1600):b.settle_budget()
        value=ledger['reservations']['a'*32]
        self.assertTrue(value['settled']);self.assertAlmostEqual(value['reserved_usd'],600/3600*.526)
        self.assertEqual(value['settlement_basis'],'first_nonbillable_observation_upper_bound')

    def test_missing_lease_is_recovered_from_instance_tags_before_cleanup(self):
        import datetime
        b = self.broker
        instance = {"InstanceId": "i-owned", "LaunchTime": datetime.datetime.now(datetime.timezone.utc)}
        b.ec2.describe_instances.return_value = {"Reservations": [{"Instances": [{"State": {"Name": "running"}}]}]}
        with patch.object(b, "read_json", return_value=None), patch.object(b, "instances", return_value=[instance]):
            result = b.handler({"op": "close", "token": "d" * 32}, None)
        self.assertFalse(result["terminated"])
        b.ec2.terminate_instances.assert_called_once_with(InstanceIds=["i-owned"], Force=True, SkipOsShutdown=True)


if __name__ == "__main__":
    unittest.main()
