import unittest,tempfile,os,json
from pathlib import Path
from unittest.mock import patch,Mock
from concurrent.futures import ThreadPoolExecutor
import job_metrics as m
class MetricsTests(unittest.TestCase):
 def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.env=patch.dict(os.environ,{'SONITRANSLATE_METRICS_DIR':str(self.root)});self.env.start()
 def tearDown(self):self.env.stop();self.temp.cleanup()
 def rows(self):return [json.loads(x) for p in self.root.glob('*.jsonl') for x in p.read_text().splitlines()]
 def test_context_propagates_into_nested_pool(self):
  @m.phase('language',language_arg='target_lang')
  def lang(target_lang):
   with ThreadPoolExecutor(2) as pool:return m.submit_traced(pool,lambda:m.emit('nested')).result()
  @m.trace_job
  def job(job_id):
   with ThreadPoolExecutor(2) as pool:m.submit_traced(pool,lang,'hi').result()
  job('a'*12);row=next(r for r in self.rows() if r['event']=='nested');self.assertEqual(row['job_id'],'a'*12);self.assertEqual(row['language'],'hi')
 def test_tokens_are_recorded_without_prompt_or_key(self):
  response=Mock(status_code=200);response.json.return_value={'model':'gemini-2.5-flash-lite','usage':{'prompt_tokens':123,'completion_tokens':34,'total_tokens':157}}
  @m.trace_job
  def job(job_id):return m.metered_post(lambda *a,**k:response,'https://generativelanguage.googleapis.com/test?secret=never-log',headers={'Authorization':'Bearer never-log'},json={'model':'gemini-2.5-flash-lite','messages':[{'content':'private words never-log'}]})
  self.assertIs(job('b'*12),response);row=next(r for r in self.rows() if r['event']=='provider_request');self.assertEqual(row['usage']['total_tokens'],157);self.assertNotIn('never-log',json.dumps(self.rows()));self.assertNotIn('private words',json.dumps(self.rows()))
 def test_provider_errors_propagate_and_are_timed(self):
  @m.trace_job
  def job(job_id):m.metered_post(Mock(side_effect=TimeoutError('private')),'https://example.com',json={'model':'test'})
  with self.assertRaises(TimeoutError):job('c'*12)
  row=next(r for r in self.rows() if r['event']=='provider_request');self.assertEqual(row['error_type'],'TimeoutError');self.assertFalse(row['usage_available'])
 def test_stage_errors_do_not_disappear(self):
  @m.phase('stage')
  def fail():raise ValueError('private')
  @m.trace_job
  def job(job_id):fail()
  with self.assertRaises(ValueError):job('d'*12)
  row=next(r for r in self.rows() if r['event']=='stage_finished');self.assertEqual(row['outcome'],'raised');self.assertEqual(row['error_type'],'ValueError');self.assertEqual(m._CONTEXT.get(),{})
 def test_no_job_context_does_not_write(self):m.emit('not_a_job');self.assertEqual(self.rows(),[])
 def test_disk_failure_does_not_fail_job(self):
  @m.trace_job
  def job(job_id):return 42
  with patch.object(Path,'mkdir',side_effect=OSError('disk unavailable')):self.assertEqual(job('e'*12),42)
if __name__=='__main__':unittest.main()
