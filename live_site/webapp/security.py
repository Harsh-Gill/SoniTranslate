"""Security boundary for the single-worker translation service."""
import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.responses import JSONResponse

PUBLIC_FIELDS = frozenset('id filename source_lang target_langs voice_mode max_speakers whisper_model remove_vocals original_volume status progress current_lang completed_langs failed_langs output_format srt_filename translation_engine created_at started_at finished_at job_type output_files compute_backend gpu_lease_seconds gpu_estimated_cost compression_profile language_errors stage compression_status compression_summary retrying running_languages compression_progress preprocessing_status'.split())


def deliverable_name(filename, job_id):
    name = Path(filename).name.removeprefix(str(job_id) + '_')
    return re.sub(r'^(?:Backlog compression|GPU acceptance|Untried live test) \d{8} - ', '', name)


def public_job(job):
    result = {k: v for k, v in job.items() if k in PUBLIC_FIELDS}
    if job.get('job_type') == 'optimise' and job.get('status') != 'completed':
        result['output_files'] = []
    if 'filename' in result:
        result['filename'] = deliverable_name(result['filename'], job.get('id', ''))
    if result.get('progress'):
        result['progress'] = re.sub(r'(?:AIza[A-Za-z0-9_-]{20,}|sk-or-v1-[A-Za-z0-9]+|hf_[A-Za-z0-9]+)', '[redacted]', str(result['progress']))
    result['error'] = 'Processing failed. Contact the administrator with the job ID.' if job.get('error') else None
    if 'Monthly GPU rental budget reached' in str(job.get('error', '')):
        result['error'] = 'Monthly GPU rental budget reached. Contact the administrator or try again next month.'
    if job.get('error') == 'Server restarted while job was running':
        result['error'] = 'Interrupted by a service restart. Retry failed only to resume unfinished work.'
    allowed_reasons={
        'timing_overrun':'speech could not fit within the 1.5× speed and caption limits after recovery',
        'subtitle_limits':'subtitle readability checks failed after recovery',
        'speech_unavailable':'speech provider did not return valid audio after retries',
        'provider_unavailable':'translation provider credentials, credit or availability need administrator attention',
        'processing_error':'processing failed after recovery; the administrator has the detailed log'}
    try:
        errors=json.loads(job.get('language_errors') or '{}')
        if not isinstance(errors,dict):errors={}
    except (ValueError,TypeError):errors={}
    result['language_errors']={str(lang):allowed_reasons[code] for lang,code in errors.items() if isinstance(lang,str) and re.fullmatch(r'[a-z]{2,3}',lang) and isinstance(code,str) and code in allowed_reasons}
    if result['language_errors']:
        labels={'th':'Thai','bn':'Bengali','si':'Sinhala','my':'Burmese'}
        result['error']='; '.join(labels.get(lang,lang)+': '+reason for lang,reason in result['language_errors'].items())
    try:
        running=json.loads(job.get('running_languages') or '{}')
        result['running_languages']={code:str(stage)[:160] for code,stage in running.items()
            if re.fullmatch(r'[a-z]{2,3}',code) and isinstance(stage,str)} if isinstance(running,dict) else {}
    except (ValueError,TypeError):result['running_languages']={}
    return result


class SessionSecurity:
    def __init__(self, config_path=None, clock=time.monotonic):
        self.config = json.loads(Path(config_path or os.environ.get('SONITRANSLATE_SECRETS', '/etc/sonitranslate/secrets.json')).read_text())
        self.clock = clock
        self.sessions = OrderedDict()
        self.attempts = OrderedDict()
        self.upload_lock = asyncio.Lock()
        self.origin = self.config.get('origin', 'https://aichatbot.marinepals.com')
        self.max_upload = int(self.config.get('max_upload_bytes', 1024 * 1024 * 1024))

    def check_password(self, username, password):
        if len(password) > 1024:
            return False
        actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(self.config['password_salt']), n=16384, r=8, p=1).hex()
        return hmac.compare_digest(actual, self.config['password_hash']) and hmac.compare_digest(username, self.config['username'])

    def check_login_rate(self, request):
        # Uvicorn trusts forwarding headers only from the loopback Nginx proxy.
        ip = request.client.host if request.client else 'unknown'
        now = self.clock()
        times = [t for t in self.attempts.get(ip, []) if now - t < 900]
        if len(times) >= 5:
            raise HTTPException(429, 'Too many login attempts. Try again in 15 minutes.', headers={'Retry-After': '900'})
        times.append(now)
        self.attempts[ip] = times
        self.attempts.move_to_end(ip)
        while len(self.attempts) > 10000:
            self.attempts.popitem(last=False)

    def create_session(self, token):
        now = self.clock()
        self.sessions[hashlib.sha256(token.encode()).hexdigest()] = [now, now]
        while len(self.sessions) > 100:
            self.sessions.popitem(last=False)

    def valid_session(self, token):
        if not token or len(token) != 64:
            return False
        key = hashlib.sha256(token.encode()).hexdigest()
        session = self.sessions.get(key)
        now = self.clock()
        if not session:
            return False
        if now - session[0] >= 28800 or now - session[1] >= 1800:
            self.sessions.pop(key, None)
            return False
        session[1] = now
        return True

    def remove_session(self, token):
        self.sessions.pop(hashlib.sha256(token.encode()).hexdigest(), None)

    def check_capacity(self, get_db):
        with get_db() as db:
            count = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','processing')").fetchone()[0]
        if count >= 20:
            raise HTTPException(429, 'The queue contains 20 videos. Wait for a job to finish, then retry the remaining files.')

    async def save_upload(self, upload, path, limit=None):
        total = 0
        try:
            with open(path, 'xb') as target:
                os.chmod(path, 0o600)
                while chunk := await upload.read(1024 * 1024):
                    total += len(chunk)
                    if total > (limit or self.max_upload):
                        raise HTTPException(413, 'Upload exceeds configured limit')
                    target.write(chunk)
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    async def middleware(self, request, call_next):
        async def handle():
            if request.headers.get('host') != urlsplit(self.origin).netloc:
                return JSONResponse({'detail': 'Invalid host'}, status_code=400)
            if request.method not in ('GET', 'HEAD', 'OPTIONS'):
                origin = request.headers.get('origin')
                referer = request.headers.get('referer', '')
                parsed = urlsplit(referer)
                ref_origin = f'{parsed.scheme}://{parsed.netloc}'
                if (origin != self.origin if origin else ref_origin != self.origin):
                    return JSONResponse({'detail': 'Cross-site request rejected'}, status_code=403)
            if request.url.path in ('/api/jobs', '/api/optimise') and request.method == 'POST':
                if not self.valid_session(request.cookies.get('session_token')):
                    return JSONResponse({'detail': 'Not authenticated'}, status_code=401)
                try:
                    size = int(request.headers.get('content-length', '0'))
                except ValueError:
                    return JSONResponse({'detail': 'Invalid content length'}, status_code=400)
                if size > self.max_upload + 10 * 1024 * 1024:
                    return JSONResponse({'detail': 'Upload too large'}, status_code=413)
                if self.upload_lock.locked():
                    return JSONResponse({'detail': 'Another upload is in progress'}, status_code=429)
                async with self.upload_lock:
                    return await call_next(request)
            return await call_next(request)
        try:
            response = await handle()
        except Exception:
            response = JSONResponse({'detail': 'Internal server error'}, status_code=500)
        response.headers.update({
            'Cache-Control': 'no-store',
            'X-Content-Type-Options': 'nosniff',
            'X-Frame-Options': 'DENY',
            'Referrer-Policy': 'same-origin',
            'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
            'Strict-Transport-Security': 'max-age=31536000',
            'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        })
        return response
