import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock,AsyncMock
from translate import Batch
class UsageTests(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);(self.root/'inputs.json').write_text(json.dumps({'max_speed':1.5,'languages':['hi'],'voices':{'hi':'test'}}));self.env=patch.dict(os.environ,{'GEMINI_API_KEY':'unit-test-not-a-real-key','GEMINI_RELAY_FUNCTION':''});self.env.start();self.batch=Batch(self.root);self.cache=self.root/'translation.json'
 async def asyncTearDown(self):self.env.stop();self.tmp.cleanup()
 def response(self,text,prompt_tokens=100):
  response=Mock();response.status_code=200;response.json.return_value={'candidates':[{'content':{'parts':[{'text':text}]}}],'usageMetadata':{'promptTokenCount':prompt_tokens,'candidatesTokenCount':20,'totalTokenCount':prompt_tokens+20},'modelVersion':'gemini-2.5-flash'};return response
 async def test_cached_response_does_not_double_count_or_call_provider(self):
  with patch('translate.requests.post',return_value=self.response('[{"id":0,"text":"translated"}]')) as post:
   await self.batch.gemini('source text',self.cache);await self.batch.gemini('source text',self.cache)
  self.assertEqual(post.call_count,1);records=self.batch.state['api_usage']['translation.json']['requests'];self.assertEqual(len(records),1);self.assertEqual(records[0]['tokens']['promptTokenCount'],100);self.assertNotIn('unit-test-not-a-real-key',json.dumps(records));self.assertNotIn('source text',json.dumps(records))
 async def test_billable_malformed_response_is_kept_when_retried(self):
  with patch('translate.requests.post',side_effect=[self.response('not json',100),self.response('[{"id":0,"text":"translated"}]',200)]),patch('translate.asyncio.sleep',new_callable=AsyncMock):
   await self.batch.gemini('source text',self.cache)
  records=self.batch.state['api_usage']['translation.json']['requests'];self.assertEqual(len(records),2);self.assertEqual(sum(x['tokens']['promptTokenCount'] for x in records),300)
 async def test_old_cache_without_usage_is_unavailable_not_zero(self):
  self.cache.write_text('[{"id":0,"text":"translated"}]')
  with patch('translate.requests.post') as post:await self.batch.gemini('source',self.cache)
  self.assertFalse(post.called);record=self.batch.state['api_usage']['translation.json'];self.assertFalse(record['metadata_available']);self.assertEqual(record['requests'],[])
if __name__=='__main__':unittest.main()
