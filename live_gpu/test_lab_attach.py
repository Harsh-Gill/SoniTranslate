import importlib.util
from pathlib import Path
import time
import unittest
from unittest.mock import Mock

spec=importlib.util.spec_from_file_location('lab_attach',Path(__file__).with_name('lab_attach.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class AttachOnlyTests(unittest.TestCase):
    def test_launch_without_owned_instance_cannot_rent(self):
        ec2=Mock();broker=module.AttachOnlyBroker(Mock(),ec2,'bucket','lab/',time.time()+1000,lambda o:o)
        self.assertEqual(broker.handle({'op':'launch','token':'a'*32}),{'status':'busy'})
        ec2.run_instances.assert_not_called();ec2.start_instances.assert_not_called()

    def test_invalid_token_never_reaches_cloud(self):
        s3=Mock();broker=module.AttachOnlyBroker(s3,Mock(),'bucket','lab/',time.time()+1000,lambda o:o)
        with self.assertRaises(ValueError):broker.handle({'op':'prepare','token':'../control'})
        s3.put_object.assert_not_called()

    def test_launch_starts_only_named_owned_instance_once(self):
        ec2=Mock();broker=module.AttachOnlyBroker(Mock(),ec2,'bucket','lab/',time.time()+1000,lambda o:o)
        broker.instance_id='i-owned';broker.armed=True;broker.read=lambda *a,**k:None;broker.state=lambda:'stopped'
        for _ in range(2):self.assertEqual(broker.handle({'op':'launch','token':'a'*32}),{'status':'busy'})
        ec2.start_instances.assert_called_once_with(InstanceIds=['i-owned']);ec2.run_instances.assert_not_called()
