"""Best-effort per-job metadata only: never log keys, prompts, text or URLs."""
import contextvars,functools,inspect,json,os,re,threading,time
from pathlib import Path
from urllib.parse import urlsplit
_CONTEXT=contextvars.ContextVar('sonitranslate_metrics',default={})
_LOCK=threading.Lock()
def emit(event,**fields):
 context=_CONTEXT.get();job=str(context.get('job_id',''))
 if not re.fullmatch(r'[0-9a-f]{8,64}',job):return
 row={'event':event,'epoch':time.time(),**context,**fields}
 try:
  folder=Path(os.environ.get('SONITRANSLATE_METRICS_DIR',str(Path(os.environ.get('SONITRANSLATE_DATA','/var/lib/sonitranslate'))/'metrics')));folder.mkdir(parents=True,exist_ok=True,mode=0o700)
  data=(json.dumps(row,separators=(',',':'))+'\n').encode()
  with _LOCK:
   fd=os.open(folder/(job+'.jsonl'),os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
   try:os.write(fd,data)
   finally:os.close(fd)
 except (OSError,ValueError,TypeError):
  # A metrics failure must not change a customer job's outcome.
  pass

def trace_job(fn):
 @functools.wraps(fn)
 def wrapped(job_id,*args,**kwargs):
  token=_CONTEXT.set({'job_id':str(job_id)});start=time.perf_counter();emit('job_started')
  try:return fn(job_id,*args,**kwargs)
  finally:emit('job_returned',elapsed_seconds=time.perf_counter()-start);_CONTEXT.reset(token)
 return wrapped

def trace_job_stage(name):
 def decorate(fn):
  @functools.wraps(fn)
  def wrapped(job_id,*args,**kwargs):
   token=_CONTEXT.set({'job_id':str(job_id)});start=time.perf_counter();outcome='returned';error_type=None
   emit('stage_started',stage=name)
   try:return fn(job_id,*args,**kwargs)
   except BaseException as exc:outcome='raised';error_type=type(exc).__name__;raise
   finally:
    emit('stage_finished',stage=name,elapsed_seconds=time.perf_counter()-start,outcome=outcome,error_type=error_type)
    _CONTEXT.reset(token)
  return wrapped
 return decorate

def phase(name,language_arg=None):
 def decorate(fn):
  signature=inspect.signature(fn)
  @functools.wraps(fn)
  def wrapped(*args,**kwargs):
   context=dict(_CONTEXT.get());token=None
   if language_arg:
    try:
     value=signature.bind_partial(*args,**kwargs).arguments.get(language_arg)
     if value is not None:context['language']=str(value);token=_CONTEXT.set(context)
    except TypeError:pass
   start=time.perf_counter();outcome='returned';error_type=None;emit('stage_started',stage=name)
   try:return fn(*args,**kwargs)
   except BaseException as exc:outcome='raised';error_type=type(exc).__name__;raise
   finally:
    emit('stage_finished',stage=name,elapsed_seconds=time.perf_counter()-start,outcome=outcome,error_type=error_type)
    if token is not None:_CONTEXT.reset(token)
  return wrapped
 return decorate

def submit_traced(executor,fn,*args,**kwargs):
 return executor.submit(contextvars.copy_context().run,fn,*args,**kwargs)

def metered_post(send,url,*args,**kwargs):
 start=time.perf_counter();status=None;usage={};returned_model=None;error_type=None
 payload=kwargs.get('json') or {};requested_model=payload.get('model')
 try:
  response=send(url,*args,**kwargs);status=response.status_code
  try:
   body=response.json();returned_model=body.get('model',body.get('modelVersion'));raw=body.get('usageMetadata',body.get('usage'))
   if isinstance(raw,dict):
    for native,standard in [('promptTokenCount','prompt_tokens'),('candidatesTokenCount','completion_tokens'),('totalTokenCount','total_tokens')]:
     value=raw.get(native,raw.get(standard))
     if isinstance(value,int):usage[standard]=value
    value=raw.get('thoughtsTokenCount',(raw.get('completion_tokens_details') or {}).get('reasoning_tokens'))
    if isinstance(value,int):usage['reasoning_tokens']=value
    value=raw.get('cachedContentTokenCount',(raw.get('prompt_tokens_details') or {}).get('cached_tokens'))
    if isinstance(value,int):usage['cached_tokens']=value
  except (ValueError,AttributeError,TypeError):pass
  return response
 except BaseException as exc:error_type=type(exc).__name__;raise
 finally:emit('provider_request',provider=urlsplit(url).hostname,requested_model=requested_model,returned_model=returned_model,http_status=status,elapsed_seconds=time.perf_counter()-start,usage_available=bool(usage),usage=usage,error_type=error_type)

def tempo(fn):
 @functools.wraps(fn)
 def wrapped(audio,factor):
  emit('tempo_adjustment',factor=float(factor))
  return fn(audio,factor)
 return wrapped
