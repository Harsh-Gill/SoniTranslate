from pathlib import Path
import ast,json,sys,threading,types,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live_site'))
from language_validation import target_script_valid

class ScriptTests(unittest.TestCase):
 def test_amharic_is_not_accepted_as_sinhala(self):
  self.assertFalse(target_script_valid('በዕቅድ በግንኙነት ወይም በአፈጻጸም ውድቀት','si'))
  self.assertTrue(target_script_valid('කපාටය 2 විවෘත කිරීමට පෙර එන්ජිම නවත්වන්න.','si'))
 def test_technical_terms_digits_and_units_are_preserved(self):
  for text in ['STS','PPE 2','manifold','ΔP 2','MSDS São Paulo']:
   self.assertTrue(target_script_valid(text,'si'))
  self.assertTrue(target_script_valid('STS ක්‍රියාකාරකම් 2 PPE','si'))
 def test_other_requested_scripts_reject_obvious_mismatches(self):
  for target,text in [('bn','কাজ শুরু করার আগে'),('hi','काम शुरू करने से पहले'),('my','သင်္ဘောမှူး'),('th','หยุดเครื่องยนต์'),('ru','Остановите двигатель'),('bg','Спрете двигателя'),('el','Σταματήστε τον κινητήρα'),('ar','أوقف المحرك'),('zh','停止发动机'),('ja','エンジンを停止'),('ko','엔진을 멈추세요')]:
   self.assertTrue(target_script_valid(text,target));self.assertFalse(target_script_valid('በዕቅድ በግንኙነት ወይም',target))
 def test_wrong_script_response_is_retried_before_speech(self):
  path=Path(__file__).resolve().parents[1]/'live_site/translate_audio.py';tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_openrouter_batch'];calls=[]
  class Response:
   status_code=200
   def raise_for_status(self):pass
   def json(self):
    text='በዕቅድ በግንኙነት ወይም' if len(calls)==1 else 'කපාටය 2 විවෘත කිරීමට පෙර එන්ජිම නවත්වන්න.'
    return {'choices':[{'message':{'content':json.dumps({'segments':[{'id':0,'text':text}]})}}]}
  def post(send,url,**kwargs):calls.append(kwargs['json']);return Response()
  class Unavailable(RuntimeError):pass
  ns={'_LANGUAGE_NAMES':{'si':'Sinhala','en':'English'},'_LLM_STATE_LOCK':threading.Lock(),'_LLM_BLOCKED_KEYS':{},'_LLM_LIMIT':threading.BoundedSemaphore(1),'_metric_post':post,'TranslationProviderUnavailable':Unavailable,'json':json}
  exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
  with patch('time.sleep'):
   result=ns['_openrouter_batch']([{'id':0,'text':'Stop the engine before opening valve 2.','available_seconds':5}],'si','en','test-key','gemini-2.5-flash-lite')
  self.assertIn('කපාටය',result[0]);self.assertEqual([p['model'] for p in calls],['gemini-3.1-flash-lite','gemini-3.1-flash-lite']);self.assertIn('si-LK',calls[0]['messages'][0]['content'])
