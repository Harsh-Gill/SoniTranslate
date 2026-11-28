"""Compress each source once; mux accepted tracks and deliver one ZIP per course."""
import asyncio,json,time,zipfile,sys,shutil
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve();INPUTS=json.loads((ROOT/'inputs.json').read_text())
async def command(*args):
 p=await asyncio.create_subprocess_exec(*map(str,args),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE);out,err=await p.communicate()
 if p.returncode:raise RuntimeError(err.decode(errors='replace')[-600:])
 return out
async def probe(path):return json.loads(await command('ffprobe','-v','error','-show_entries','format=duration,size:stream=codec_type,duration,codec_name','-of','json',path))
async def course(video):
 part=video['part'];folder=ROOT/f'Part{part}';archive=ROOT/f'Ship_to_Ship_Part{part}_22Languages.zip'
 if archive.exists() and (folder/'release.json').exists():return
 base=folder/'.compressed-video.mp4';started=time.time()
 if base.exists():
  try:await probe(base)
  except Exception:base.unlink()
 if not base.exists():
  await command('ffmpeg','-v','error','-y','-i',video['source'],'-map','0:v:0','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','26','-pix_fmt','yuv420p','-movflags','+faststart',base)
  if base.stat().st_size>Path(video['source']).stat().st_size:
   await command('ffmpeg','-v','error','-y','-i',video['source'],'-map','0:v:0','-an','-c:v','copy','-movflags','+faststart',base)
  (folder/'compression.json').write_text(json.dumps({'seconds':time.time()-started,'source_bytes':Path(video['source']).stat().st_size,'video_only_bytes':base.stat().st_size,'profile':'libx264 veryfast CRF26; original video stream retained if encode larger'},indent=2))
 if not (folder/'compression.json').exists():(folder/'compression.json').write_text(json.dumps({'seconds':None,'resumed_prepared_video':True,'source_bytes':Path(video['source']).stat().st_size,'video_only_bytes':base.stat().st_size,'profile':'libx264 veryfast CRF26; resumed from interrupted packaging client'},indent=2))
 print('BASE_VIDEO_READY',part,base.stat().st_size,flush=True)
 reports={};pending=set(INPUTS['languages'])
 while pending:
  for lang in list(pending):
   validation=folder/f'{lang}.validation.json'
   if not validation.exists():continue
   report=json.loads(validation.read_text());assert report['exact_duration_match'] and report['maximum_tempo_factor']<=1.5
   target=folder/f'{lang}.mp4'
   if not target.exists() or target.stat().st_mtime<(folder/f'{lang}.mp3').stat().st_mtime:
    await command('ffmpeg','-v','error','-y','-i',base,'-i',folder/f'{lang}.mp3','-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','96k','-af','apad','-t',f"{video['duration_ms']/1000:.3f}",'-movflags','+faststart',target)
   info=await probe(target);streams={s['codec_type']:float(s['duration']) for s in info['streams']};difference=abs(streams['audio']-streams['video']);assert difference<=.045,(lang,streams)
   assert abs(float(info['format']['duration'])-video['duration_ms']/1000)<=.045
   reports[lang]={**report,'video_stream_duration_seconds':streams['video'],'audio_stream_duration_seconds':streams['audio'],'mp4_duration_difference_ms':difference*1000,'mp4_bytes':target.stat().st_size};pending.remove(lang);print('VIDEO_READY',part,lang,flush=True)
  if pending:
   status=ROOT/'batch-status.json'
   if status.exists():
    d=json.loads(status.read_text());done=any(x['event']=='batch_finished' for x in d['events'])
    if done and any(f'Part{part}/{lang}' in d['failed'] for lang in pending):raise RuntimeError('Translations require repair: '+','.join(sorted(pending)))
   await asyncio.sleep(3)
 report={'video':video,'languages':reports,'language_count':len(reports),'max_speed':1.5,'speech_quality_review':'Automated technical checks only; native-speaker listening review not performed.','compression':json.loads((folder/'compression.json').read_text())}
 (folder/'delivery-validation.json').write_text(json.dumps(report,indent=2))
 readme='Fresh translations into 22 languages: Bengali, Sinhala and Polish plus all 19 original targets. English is the source and is not counted as a translated language.\nEach language includes compressed MP4, 96 kbps MP3 and SRT.\nSpeech is synthesized at its natural rate and fitted with a hard 1.5x tempo cap. Overruns are rephrased using Gemini and remeasured. No segment is accepted above the cap.\nDecoded MP3 duration matches the source exactly. MP4 AAC stream duration may differ from the video by up to one codec frame (under 45 ms). See validation.json for actual values.\nTranslation and listening quality have not been reviewed by native speakers. Maritime safety material should receive editorial review before training use.\n'
 temp=archive.with_suffix('.zip.tmp')
 with zipfile.ZipFile(temp,'w') as z:
  for lang in INPUTS['languages']:
   for ext in ['mp4','mp3','srt']:z.write(folder/f'{lang}.{ext}',f'{lang}/{lang}.{ext}',compress_type=zipfile.ZIP_DEFLATED if ext=='srt' else zipfile.ZIP_STORED)
  z.write(folder/'en.srt','English-source.srt',compress_type=zipfile.ZIP_DEFLATED);z.write(folder/'delivery-validation.json','validation.json',compress_type=zipfile.ZIP_DEFLATED);z.writestr('README.txt',readme)
 with zipfile.ZipFile(temp) as z:assert z.testzip() is None
 temp.replace(archive)
 release={'status':'accepted','accepted_pairs':len(reports),'archive':archive.name,'archive_bytes':archive.stat().st_size,'completed_epoch':time.time(),'source_duration_ms':video['duration_ms']};(folder/'release.json').write_text(json.dumps(release,indent=2));print('COURSE_ACCEPTED',json.dumps(release),flush=True)
 for lang in INPUTS['languages']:(folder/f'{lang}.mp4').unlink()
 shutil.rmtree(folder/'.speech',ignore_errors=True)
 for path in [base,folder/'.background.pcm',folder/'input.flac',folder/'input.m4a',folder/'background.m4a']:path.unlink(missing_ok=True)
async def main():await asyncio.gather(*(course(v) for v in INPUTS['videos']))
asyncio.run(main())
