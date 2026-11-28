"""Outbound-only GPU preprocessing; no cloud credentials or translation API keys."""
import json,os,sys,time,subprocess,urllib.request,traceback,re
from pathlib import Path

def main():
 cfg=json.loads(Path(sys.argv[1]).read_text());root=Path('/tmp/course-worker');root.mkdir(exist_ok=True)
 report={'status':'running','stage':'starting','started_epoch':time.time(),'parts':{},'metrics':{}}
 def put(url,data,content_type):
  request=urllib.request.Request(url,data=data,method='PUT',headers={'Content-Type':content_type})
  with urllib.request.urlopen(request,timeout=120) as response:response.read()
 def publish(stage):
  report.update(stage=stage,updated_epoch=time.time());put(cfg['report_put'],json.dumps(report).encode(),'application/json')
 def measure(name,fn):
  start=time.perf_counter();value=fn();report['metrics'][name]=time.perf_counter()-start;publish(name);return value
 try:
  publish('worker_started');report['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip();report['gpu_ready_epoch']=time.time();publish('gpu_ready')
  def install():
   subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','faster-whisper','demucs==4.0.1','soundfile','imageio-ffmpeg'],check=True)
  measure('dependencies_seconds',install)
  import torch,soundfile as sf,numpy as np,torchaudio
  from faster_whisper import WhisperModel,BatchedInferencePipeline
  from demucs.pretrained import get_model
  from demucs.apply import apply_model
  torch.set_num_threads(4);assert torch.cuda.is_available()
  model=measure('asr_model_load_seconds',lambda:WhisperModel('small.en',device='cuda',compute_type='float16',download_root=str(root/'models')))
  asr=BatchedInferencePipeline(model=model)
  demucs=measure('separation_model_load_seconds',lambda:get_model('htdemucs').to('cuda'))
  report['models_ready_epoch']=time.time();publish('models_ready')
  for item in cfg['parts']:
   part=str(item['part']);folder=root/part;folder.mkdir(exist_ok=True);audio=folder/'input.m4a'
   with urllib.request.urlopen(item['audio_get'],timeout=120) as response,audio.open('wb') as out:
    import shutil;shutil.copyfileobj(response,out)
   import imageio_ffmpeg
   decoded=folder/'decoded.wav';subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-i',str(audio),'-ar','44100','-ac','2',str(decoded)],check=True)
   data,sr=sf.read(decoded,dtype='float32',always_2d=True)
   from scipy.signal import resample_poly
   mono=resample_poly(data.mean(axis=1),160,441).astype(np.float32)
   def transcribe():
    segments,info=asr.transcribe(mono,batch_size=8,language='en',beam_size=5,word_timestamps=True,vad_filter=True,condition_on_previous_text=False)
    raw=[{'start':s.start,'end':s.end,'text':s.text.strip(),'words':[{'start':w.start,'end':w.end,'text':w.word} for w in (s.words or [])]} for s in segments if s.text.strip()]
    assert raw,'No speech transcribed'
    grouped=[];current=None
    for s in raw:
     if current and (s['end']-current['start']>20 or (current['end']-current['start']>=9 and re.search(r'[.!?]$',current['text'])) or s['start']-current['end']>1.5):grouped.append(current);current=None
     if current is None:current={'start':s['start'],'end':s['end'],'text':s['text']}
     else:current['end']=s['end'];current['text']+=' '+s['text']
    if current:grouped.append(current)
    duration=item['duration_ms']/1000
    for i,s in enumerate(grouped):
     s['start']=max(0,min(s['start'],duration));s['end']=min(s['end'],duration)
     s['slot_end']=min(grouped[i+1]['start'] if i+1<len(grouped) else duration,duration)
     assert s['end']>s['start'] and s['slot_end']>s['start']
    return {'segments':grouped,'raw_segments':raw,'duration_ms':item['duration_ms'],'model':'faster-whisper small.en','language':'en'}
   transcript=measure('part'+part+'_asr_seconds',transcribe)
   def separate():
    wave=torch.from_numpy(data.T.copy())
    if sr!=demucs.samplerate:wave=torchaudio.functional.resample(wave,sr,demucs.samplerate)
    if wave.shape[0]==1:wave=wave.repeat(2,1)
    torch.manual_seed(0);torch.cuda.synchronize()
    with torch.no_grad():stems=apply_model(demucs,wave.unsqueeze(0).to('cuda'),device='cuda',shifts=1,split=True,overlap=.25,progress=False)
    torch.cuda.synchronize();bg=sum(stems[0,i] for i,n in enumerate(demucs.sources) if n!='vocals').cpu().numpy().T
    sf.write(folder/'background.wav',bg,demucs.samplerate,subtype='PCM_16')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-i',str(folder/'background.wav'),'-c:a','aac','-b:a','96k',str(folder/'background.m4a')],check=True)
   measure('part'+part+'_separation_seconds',separate)
   put(item['transcript_put'],json.dumps(transcript).encode(),'application/json');put(item['background_put'],(folder/'background.m4a').read_bytes(),'audio/mp4')
   report['parts'][part]={'ready':True,'segments':len(transcript['segments']),'ready_epoch':time.time()};publish('part'+part+'_ready')
  report['status']='complete';report['elapsed_seconds']=time.time()-report['started_epoch'];publish('complete')
 except BaseException as exc:
  report.update(status='failed',error_type=type(exc).__name__,error=re.sub(r'https?://\S+','[URL]',str(exc))[:350])
  try:publish('failed')
  except Exception:pass
  traceback.print_exc();raise
if __name__=='__main__':main()
