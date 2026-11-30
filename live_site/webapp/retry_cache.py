"""Private bounded-lifetime preprocessing cache for failed-language recovery."""
import json,shutil,time
from pathlib import Path

def cache_path(data_dir,job_id):return Path(data_dir)/'retry_cache'/job_id

def save_preprocessed(data_dir,job_id,preprocessed):
    destination=cache_path(data_dir,job_id);source=Path(preprocessed['work_dir'])
    if not source.exists():return preprocessed  # Test doubles / unavailable temporary data.
    if source.resolve()!=destination.resolve():
        destination.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        if destination.exists():shutil.rmtree(destination)
        shutil.move(str(source),str(destination))
    result=dict(preprocessed)
    for key in ['audio_wav','bg_audio','work_dir']:
        value=result.get(key)
        if value:
            try:relative=Path(value).relative_to(source);result[key]=str(destination/relative)
            except ValueError:pass
    result['work_dir']=str(destination)
    metadata=destination/'retry-metadata.json';temporary=destination/'.retry-metadata.tmp'
    temporary.write_text(json.dumps(result,default=lambda v:v.item()),encoding='utf-8');temporary.chmod(0o600);temporary.replace(metadata)
    return result

def load_preprocessed(data_dir,job_id):
    folder=cache_path(data_dir,job_id);metadata=folder/'retry-metadata.json'
    if not metadata.exists() or time.time()-metadata.stat().st_mtime>7*86400:return None
    try:
        result=json.loads(metadata.read_text())
        if all(not result.get(key) or Path(result[key]).is_file() for key in ['audio_wav','bg_audio']):return result
    except (ValueError,OSError):pass
    return None

def clear_preprocessed(data_dir,job_id):shutil.rmtree(cache_path(data_dir,job_id),ignore_errors=True)
