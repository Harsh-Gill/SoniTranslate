import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'webapp'))
from chunk_uploads import ChunkUploads
from fastapi import HTTPException

class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.store=ChunkUploads(self.root,100,{'.mp4'})
    def tearDown(self):self.temp.cleanup()
    def test_retry_and_consume(self):
        token=self.store.create('course.mp4',6,'session')['upload_id']
        self.store.append(token,0,b'abc','session');self.assertEqual(self.store.append(token,0,b'abc','session')['offset'],3)
        self.store.append(token,3,b'def','session');dest=self.root/'saved.mp4';self.store.consume(token,'session',dest)
        self.assertEqual(dest.read_bytes(),b'abcdef')
        with self.assertRaises(HTTPException):self.store.filename(token,'session')
    def test_reject_wrong_owner_offset_and_partial(self):
        token=self.store.create('course.mp4',6,'session')['upload_id']
        for action in [lambda:self.store.append(token,0,b'a','other'),lambda:self.store.append(token,3,b'a','session'),lambda:self.store.consume(token,'session',self.root/'bad')]:
            with self.assertRaises(HTTPException):action()
    def test_size_and_paths(self):
        for name,size in [('../x.mp4',1),('x.exe',1),('x.mp4',101),('x.mp4',0)]:
            with self.assertRaises(HTTPException):self.store.create(name,size,'session')
