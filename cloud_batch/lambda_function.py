"""Private invocation only: never log or persist the API key or source text."""
import json,urllib.request,urllib.error
MODEL='gemini-2.5-flash'
def handler(event,context):
 req=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/'+MODEL+':generateContent',data=json.dumps(event['request']).encode(),headers={'Content-Type':'application/json','x-goog-api-key':event['api_key']})
 try:
  with urllib.request.urlopen(req,timeout=145) as response:return {'status':response.status,'body':json.loads(response.read())}
 except urllib.error.HTTPError as exc:return {'status':exc.code,'body':json.loads(exc.read())}
