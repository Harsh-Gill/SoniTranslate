"""Bake only public dependencies/models; no course content or provider credentials."""
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

def main(report_url):
    def report(value):
        with urllib.request.urlopen(urllib.request.Request(report_url,data=json.dumps(value).encode(),method='PUT'),timeout=60) as r:r.read()
    try:
        report({'stage':'installing'})
        subprocess.run(['apt-get','update','-qq'],check=True)
        subprocess.run(['apt-get','install','-y','-qq','--no-install-recommends','ffmpeg'],check=True)
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--upgrade-strategy','only-if-needed','whisperx==3.8.2','transformers==4.57.6','demucs==4.0.1','edge-tts==7.3.1','faster-whisper==1.2.1','pyannote.audio==4.0.4','torch==2.8.0','torchaudio==2.8.0','nest-asyncio','deep-translator','soundfile','pydub','numpy','tqdm','requests'],check=True)
        report({'stage':'public_models'})
        import whisperx
        from demucs.pretrained import get_model
        whisperx.load_model('base','cpu',compute_type='int8',language='en')
        whisperx.load_align_model(language_code='en',device='cpu')
        get_model('htdemucs')
        from importlib.metadata import version
        versions={n:version(n) for n in ['torch','torchaudio','whisperx','transformers','demucs','faster-whisper','pyannote.audio']}
        Path('/opt/sonitranslate-preinstalled.json').write_text(json.dumps(versions))
        # Remove bootstrap URLs and host identity before capturing the stopped disk.
        import shutil
        for path in ['/var/lib/cloud','/root/.ssh','/root/.bash_history']:
            item=Path(path)
            if item.is_dir():shutil.rmtree(item)
            else:item.unlink(missing_ok=True)
        for pattern in ['cloud-init*','sonitranslate*']:
            for item in Path('/var/log').glob(pattern):
                if item.is_file():item.write_text('')
        Path('/etc/machine-id').write_text('')
        report({'stage':'complete','versions':versions,'sanitized':True})
    except BaseException as e:
        report({'stage':'failed','error_type':type(e).__name__});raise

if __name__=='__main__':main(sys.argv[1])
