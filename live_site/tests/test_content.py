"""Exercise persistence, concurrency and authentication without media dependencies."""
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'webapp'))
from fastapi import FastAPI, HTTPException, Request
from starlette.testclient import TestClient
from content import attach_content

class ContentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / 'content.db'
        @contextmanager
        def db():
            conn = sqlite3.connect(path); conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        self.db = db
        def auth(request: Request):
            if request.headers.get('x-test-auth') != 'yes':
                raise HTTPException(401)
        self.app = FastAPI(); attach_content(self.app, db, auth)
        self.client = TestClient(self.app); self.client.__enter__(); self.addCleanup(self.client.__exit__,None,None,None)
        self.client.headers['x-test-auth'] = 'yes'
        self.value = dict(title='Navigation safety',owner='Content team',stage='Storyboard',due_date='2026-12-15',brief='Objective',scenes=[dict(title='Introduction',visual='Bridge',narration='Welcome',duration='10s')])
    def test_roundtrip_conflict_comments_and_restart(self):
        c = self.client
        created = c.post('/api/content',json=self.value).json(); key = created['id']
        self.assertEqual(created['revision'],1)
        self.assertEqual(c.get('/api/content').json()['items'][0]['title'],self.value['title'])
        changed = dict(self.value,revision=1,title='Updated course')
        self.assertEqual(c.put('/api/content/'+key,json=changed).status_code,200)
        self.assertEqual(c.put('/api/content/'+key,json=changed).status_code,409)
        self.assertEqual(c.post('/api/content/'+key+'/comments',json=dict(author='Reviewer',body='<script>text</script>')).status_code,200)
        stored = c.get('/api/content/'+key).json()
        self.assertEqual(stored['comments'][0]['body'],'<script>text</script>')
        self.assertEqual(stored['revision'],2)
        second = FastAPI(); attach_content(second,self.db,lambda:None)
        with TestClient(second) as other:
            self.assertEqual(other.get('/api/content/'+key).json(),stored)
    def test_auth_validation_and_missing(self):
        c=self.client
        c.headers.pop('x-test-auth')
        for method,path in [('get',''),('post',''),('get','/missing'),('put','/missing'),('post','/missing/comments')]:
            self.assertEqual(c.request(method,'/api/content'+path).status_code,401)
        c.headers['x-test-auth']='yes'
        for value in [[],dict(self.value,stage='Wrong'),dict(self.value,title=''),dict(self.value,due_date='invalid'),dict(self.value,scenes=[{}]*101),dict(self.value,scenes=[dict(visual=123)])]:
            self.assertEqual(c.post('/api/content',json=value).status_code,422)
        self.assertEqual(c.post('/api/content',content='x'*150001).status_code,413)
        self.assertEqual(c.post('/api/content/missing/comments',json=dict(author='A',body='Test')).status_code,404)
        self.assertEqual(c.get('/api/content/missing').status_code,404)
