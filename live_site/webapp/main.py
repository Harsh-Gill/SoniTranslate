#!/usr/bin/env python3
"""
SoniTranslate Web App — FastAPI backend with SQLite job tracking.

Run:
    cd SoniTranslate/webapp
    pip install fastapi uvicorn python-multipart aiofiles
    python main.py

Then open http://localhost:8000 in your browser.
"""

import os
import json
import re
from urllib.parse import quote
from starlette.background import BackgroundTask
from security import SessionSecurity, public_job, deliverable_name
import sys
import time
import uuid
import secrets
import hashlib
import sqlite3
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

GPU_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-stage")
JOB_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="media-job")
LANGUAGE_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="translation-language")
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException, Depends, Cookie, Query
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

# ─── Paths ──────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent  # SoniTranslate/
DATA_DIR = Path(os.environ.get("SONITRANSLATE_DATA", str(BASE_DIR)))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
DB_PATH = DATA_DIR / "sonitranslate.db"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Add parent dir to path so we can import translate_audio
sys.path.insert(0, str(PARENT_DIR))
from gpu_client import configuration as gpu_configuration
from job_metrics import trace_job as _trace_job, submit_traced as _metric_submit, trace_job_stage as _trace_job_stage

from translate_audio import preprocess_audio, translate_from_preprocessed
from batch_translate import ALL_LANGUAGES, DEFAULT_VOICES, FEMALE_VOICES
from optimise import optimise_media, VIDEO_EXTS, AUDIO_EXTS

# ─── Auth ───────────────────────────────────────────────────────────────────

SECURITY = SessionSecurity()
AUTH_USERNAME = SECURITY.config["username"]
os.environ["HF_TOKEN"] = SECURITY.config.get("hf_token", "")
os.environ["OPENROUTER_API_KEY"] = SECURITY.config.get("openrouter_api_key", "")


def require_auth(request: Request, session_token: str | None = Cookie(None)):
    if not SECURITY.valid_session(session_token):
        raise HTTPException(status_code=401, detail="Not authenticated")
    return session_token


# ─── Allowed extensions (security) ─────────────────────────────────────────

ALLOWED_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma",
}

from retry_cache import save_preprocessed, load_preprocessed, clear_preprocessed, cache_path
from chunk_uploads import ChunkUploads, CHUNK_BYTES
CHUNK_UPLOADS = ChunkUploads(DATA_DIR / "upload_parts", SECURITY.max_upload, ALLOWED_EXTENSIONS)

LANGUAGE_NAMES = {
    "hi": "Hindi", "zh": "Chinese", "es": "Spanish", "ja": "Japanese",
    "de": "German", "fr": "French", "ko": "Korean", "pt": "Portuguese",
    "el": "Greek", "id": "Indonesian", "th": "Thai", "vi": "Vietnamese",
    "ru": "Russian", "my": "Myanmar", "ar": "Arabic",
    "ro": "Romanian", "bg": "Bulgarian", "sw": "Swahili", "tl": "Tagalog", "bn": "Bengali", "si": "Sinhala", "pl": "Polish",
}

# ─── Database ───────────────────────────────────────────────────────────────

def init_db():
    """Create the jobs table if it doesn't exist."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                source_lang TEXT,
                target_langs TEXT NOT NULL,
                voice_mode TEXT NOT NULL DEFAULT 'male',
                max_speakers INTEGER NOT NULL DEFAULT 1,
                hf_token TEXT,
                whisper_model TEXT NOT NULL DEFAULT 'base',
                remove_vocals INTEGER NOT NULL DEFAULT 0,
                original_volume REAL NOT NULL DEFAULT 0.15,
                status TEXT NOT NULL DEFAULT 'queued',
                progress TEXT DEFAULT '',
                current_lang TEXT DEFAULT '',
                completed_langs TEXT DEFAULT '',
                failed_langs TEXT DEFAULT '',
                output_format TEXT NOT NULL DEFAULT 'mp3',
                srt_filename TEXT,
                translation_engine TEXT NOT NULL DEFAULT 'openrouter',
                openrouter_api_key TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                error TEXT
            )
        """)
        # Migrate older DBs that lack new columns
        existing = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "max_speakers" not in existing:
            conn.execute("ALTER TABLE jobs ADD COLUMN max_speakers INTEGER NOT NULL DEFAULT 1")
        if "hf_token" not in existing:
            conn.execute("ALTER TABLE jobs ADD COLUMN hf_token TEXT")
        if "srt_filename" not in existing:
            conn.execute("ALTER TABLE jobs ADD COLUMN srt_filename TEXT")
        if "translation_engine" not in existing:
            conn.execute("ALTER TABLE jobs ADD COLUMN translation_engine TEXT NOT NULL DEFAULT 'openrouter'")
        if "openrouter_api_key" not in existing:
            conn.execute("ALTER TABLE jobs ADD COLUMN openrouter_api_key TEXT")
        if "job_type" not in existing:
            conn.execute("ALTER TABLE jobs ADD COLUMN job_type TEXT NOT NULL DEFAULT 'translate'")

        for column, declaration in {"compute_backend":"TEXT NOT NULL DEFAULT 'cpu'", "gpu_lease_seconds":"REAL", "gpu_estimated_cost":"REAL", "compression_profile":"TEXT NOT NULL DEFAULT 'smallest'", "language_errors":"TEXT NOT NULL DEFAULT '{}'", "stage":"TEXT NOT NULL DEFAULT 'queued'", "compression_status":"TEXT NOT NULL DEFAULT 'not_requested'", "compression_summary":"TEXT NOT NULL DEFAULT ''", "retrying":"INTEGER NOT NULL DEFAULT 0", "running_languages":"TEXT NOT NULL DEFAULT '{}'", "compression_progress":"INTEGER NOT NULL DEFAULT 0", "preprocessing_status":"TEXT NOT NULL DEFAULT 'not_requested'"}.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} {declaration}")

        conn.execute("UPDATE jobs SET compression_status='completed',compression_summary=progress WHERE job_type='combined' AND progress LIKE 'Source compressed%' AND compression_status='not_requested'")
        conn.execute("UPDATE jobs SET compression_status=CASE WHEN status='completed' THEN 'completed' WHEN status IN ('queued','processing') THEN 'queued' ELSE 'failed' END,compression_summary=CASE WHEN status='completed' THEN progress ELSE '' END WHERE job_type='optimise' AND compression_status='not_requested'")
        conn.execute("UPDATE jobs SET stage=status WHERE status IN ('completed','partial','failed')")

        # Queued jobs survive restarts. Interrupted work is resumed from its
        # completed-language/cache records, never discarded as a startup error.
        conn.execute("UPDATE jobs SET status='queued',stage='queued',retrying=1,"
                     "running_languages='{}',error=NULL,finished_at=NULL,"
                     "progress='Resuming after service restart' WHERE status='processing'")


def resume_pending_jobs():
    with get_db() as conn:
        pending = conn.execute("SELECT id,retrying FROM jobs WHERE status='queued' ORDER BY created_at").fetchall()
    for row in pending:
        enqueue_job(row['id'], bool(row['retrying']))


@contextmanager
def get_db():
    """Thread-safe SQLite connection context manager."""
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def update_job(job_id: str, **kwargs):
    """Update job fields in the database."""
    if not kwargs:
        return
    encoded=re.search(r'(\d+)% encoded',str(kwargs.get('progress','')))
    if encoded:kwargs['compression_progress']=min(99,int(encoded[1]))
    if kwargs.get('compression_status')=='completed':kwargs['compression_progress']=100
    elif kwargs.get('compression_status') in ('queued','processing'):kwargs['compression_progress']=0
    if 'stage' not in kwargs:
        message=str(kwargs.get('progress','')).lower()
        if kwargs.get('status') in ('completed','partial','failed','queued'):kwargs['stage']=kwargs['status']
        elif 'retrying' in message:kwargs['stage']='retrying_failed'
        elif 'compress' in message or 'optimis' in message:kwargs['stage']='compressing'
        elif 'processing' in message and 'languages' in message:kwargs['stage']='translation_and_speech'
        elif 'preprocess' in message or 'transcrib' in message:kwargs['stage']='preprocessing'
    cols = ", ".join(f"{k} = ?" for k in kwargs)
    vals = list(kwargs.values())
    vals.append(job_id)
    with get_db() as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", vals)


def get_job(job_id: str) -> dict | None:
    """Get a single job by ID."""
    with get_db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def get_all_jobs() -> list[dict]:
    """Get all jobs, newest first."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


# ─── Worker Thread ──────────────────────────────────────────────────────────

def process_optimise_job(job_id: str):
    """Run a file through the production optimisation profile only.

    Re-encodes audio to 64k mono mp3, or video to libx264 veryslow CRF 28
    with AAC 64k mono. Includes the 'original-if-smaller' safety guard and
    an AV-sync check that flags drift between audio and video streams.
    """
    job = get_job(job_id)
    if not job:
        return

    update_job(job_id, status="processing",compression_status="processing", started_at=datetime.now().isoformat(),
               progress="Optimising media...")

    upload_path = UPLOAD_DIR / job["filename"]
    job_output_dir = OUTPUT_DIR / job_id
    job_output_dir.mkdir(exist_ok=True)

    # Strip leading "<job_id>_" so the deliverable has the user's name
    stem = Path(job["filename"]).stem
    if "_" in stem and stem.split("_", 1)[0] == job_id:
        stem = stem.split("_", 1)[1]
    out_path = job_output_dir / f"{stem}.optimised"

    try:
        result = optimise_media(upload_path, out_path, profile=job.get("compression_profile") or "fast",
            progress=lambda message: update_job(job_id, progress=message))
    except Exception as e:
        update_job(job_id, status="failed",compression_status="failed",
                   error=f"Optimise crashed: {e}",
                   finished_at=datetime.now().isoformat())
        return

    if not result.get("ok"):
        update_job(job_id, status="failed",compression_status="failed",
                   error=result.get("reason", "optimise failed"),
                   finished_at=datetime.now().isoformat())
        return

    lease = result.get("gpu_lease") or {}
    update_job(job_id, compute_backend=result.get("compute_backend", "cpu"),
        gpu_lease_seconds=lease.get("lease_seconds_observed"), gpu_estimated_cost=lease.get("estimated_compute_usd"))

    # Build a short human-readable summary string for the UI
    parts = [
        f"{result['kind']}",
        f"{result['savings_pct']}% smaller"
        if not result.get("kept_original")
        else "kept original (smaller than encode)",
    ]
    if result.get("duration_diff_sec") is not None:
        parts.append(f"Δdur {result['duration_diff_sec']:+.3f}s")
    if result.get("av_sync_ok") is False:
        parts.append("⚠ A/V drift")
    summary = " · ".join(parts)

    update_job(job_id, status="completed",compression_status="completed",compression_summary=summary,
               progress=summary,
               completed_langs="optimise",
               finished_at=datetime.now().isoformat())


def process_translation_job(job_id: str, retry_only: bool = False):
    """Run the translation pipeline in a background thread."""
    job = get_job(job_id)
    if not job:
        return

    # Optimise-only jobs take a completely different (much shorter) path
    if (job.get("job_type") or "translate") == "optimise":
        process_optimise_job(job_id)
        return

    update_job(job_id, status="processing", started_at=job.get("started_at") or datetime.now().isoformat(),
               compute_backend="gpu" if job.get("compute_backend")=="gpu" else "gpu_requested" if gpu_configuration() else "cpu")

    upload_path = UPLOAD_DIR / job["filename"]
    target_langs = job["target_langs"].split(",")
    work_langs = [code for code in target_langs if code not in job.get('completed_langs', '').split(',')] if retry_only else target_langs
    if not work_langs:return "completed"
    voice_mode = job["voice_mode"]
    whisper_model = job["whisper_model"]
    remove_vocals = bool(job["remove_vocals"])
    original_volume = job["original_volume"]
    output_format = job["output_format"]
    translation_engine = job.get("translation_engine") or "openrouter"
    openrouter_api_key = SECURITY.config.get("openrouter_api_key", "")
    openrouter_model = "x-ai/grok-4.3"
    gemini_api_key = SECURITY.config.get("gemini_api_key", "")
    gemini_model = "gemini-2.5-flash-lite"

    # Create output subfolder for this job
    job_output_dir = OUTPUT_DIR / job_id
    job_output_dir.mkdir(exist_ok=True)

    completed = []
    failed = []

    try:
        preprocessed = load_preprocessed(DATA_DIR,job_id)
        if preprocessed is None:
            if job.get('preprocessing_status') == 'completed':
                raise RuntimeError('Prepared source is unavailable; retry unfinished work')
            preprocessed = prepare_source(job)
    except Exception as e:
        update_job(job_id,status="processing" if job.get("job_type") == "combined" else "failed",
                   error=f"Preprocessing failed: {e}",finished_at=datetime.now().isoformat())
        return "failed"

    try:
        # Export the English (source) SRT once
        from translate_audio import export_srt
        stem = Path(job["filename"]).stem
        if not retry_only or not (job_output_dir / f"{stem}__en.srt").exists():
            export_srt(preprocessed["segments"], str(job_output_dir / f"{stem}__en.srt"),duration_ms=preprocessed.get("input_duration_ms"))

        failure_reasons={}
        running_languages={}
        language_state_lock=threading.Lock()
        def language_state(lang,stage):
            with language_state_lock:
                if stage is None:running_languages.pop(lang,None)
                else:running_languages[lang]=stage
                update_job(job_id,running_languages=json.dumps(running_languages))
        def run_language(lang):
            output_file = str(job_output_dir / f"{stem}__{lang}.{output_format}")

            # Pick voice
            if voice_mode == "mixed":
                voice = None  # auto-detect per speaker via pitch
            elif voice_mode == "female":
                voice = FEMALE_VOICES.get(lang)
            else:
                voice = DEFAULT_VOICES.get(lang)

            # Both native Vietnamese voices currently return no audio from
            # this deployment. These multilingual voices speak Vietnamese
            # and preserve the gender selected in the web form.
            if lang == "vi" and voice_mode in ("male", "female"):
                voice = ("en-US-EmmaMultilingualNeural" if voice_mode == "female"
                         else "en-US-BrianMultilingualNeural")

            # Force single-speaker mode when a specific voice is chosen so
            # the pipeline does not fall back to diarized multi-voice.
            effective_max_speakers = 1 if voice_mode in ("male", "female") else max_speakers

            try:
                language_state(lang,"Translating text")
                translate_from_preprocessed(
                    preprocessed,
                    target_lang=lang,
                    output_file=output_file,
                    voice=voice,
                    original_volume=original_volume,
                    max_speakers=effective_max_speakers,
                    skip_original_srt=True,
                    translation_engine=translation_engine,
                    openrouter_api_key=openrouter_api_key,
                    openrouter_model=openrouter_model,
                    gemini_api_key=gemini_api_key,
                    gemini_model=gemini_model,
                    progress_callback=lambda message: language_state(lang,message),
                )

                failure_reasons.pop(lang,None)
                # MP3 is now mixed, duration-bounded and encoded once at 64 kbps mono.
                return True
            except Exception as e:
                message=str(e)
                failure_reasons[lang] = ('provider_unavailable' if type(e).__name__=='TranslationProviderUnavailable' else
                    'timing_overrun' if 'maximum permitted speed' in message or 'exceeds its window' in message or 'seven seconds' in message else
                    'subtitle_limits' if 'Subtitle' in message or 'subtitle' in message else
                    'speech_unavailable' if 'Speech generation failed' in message else 'processing_error')
                print(f"  [JOB {job_id}] Failed {lang}: {e}")
                return False
            finally:
                language_state(lang,None)

        # Keep at most six pending tasks per job. The shared pool bounds all
        # jobs together; refilling only after completion lets other jobs enter.
        remaining=iter(work_langs)
        pending={}
        outcomes={code:True for code in job.get("completed_langs", "").split(",") if code and retry_only}
        def schedule_next():
            lang=next(remaining,None)
            if lang is not None:
                pending[_metric_submit(LANGUAGE_POOL,run_language,lang)]=lang
        for _ in range(min(6,len(work_langs))):
            schedule_next()
        while pending:
            update_job(job_id,current_lang=",".join(pending.values()),
                stage="translation_and_speech",
                progress=f"Translation & speech · {sum(value is True for value in outcomes.values())}/{len(target_langs)} complete")
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                lang=pending.pop(future)
                try:
                    outcomes[lang]=future.result()
                except Exception:
                    outcomes[lang]=False
                schedule_next()
            completed=[lang for lang in target_langs if outcomes.get(lang) is True]
            failed=[lang for lang in target_langs if outcomes.get(lang) is False]
            update_job(job_id,completed_langs=",".join(completed),failed_langs=",".join(failed),language_errors=json.dumps(dict(failure_reasons)))

        # Retry only failed, recoverable languages once, reusing preprocessing.
        for lang in list(failed):
            if failure_reasons.get(lang)=='provider_unavailable':continue
            update_job(job_id,current_lang=lang,progress=f"Retrying {LANGUAGE_NAMES.get(lang,lang)} (1/1); completed languages are retained…")
            future=_metric_submit(LANGUAGE_POOL,run_language,lang)
            outcomes[lang]=future.result()
            completed=[code for code in target_langs if outcomes.get(code) is True]
            failed=[code for code in target_langs if outcomes.get(code) is False]
            update_job(job_id,completed_langs=",".join(completed),failed_langs=",".join(failed),language_errors=json.dumps(dict(failure_reasons)))

        # Done
        status = "completed" if not failed else ("partial" if completed else "failed")
        update_job(
            job_id,
            status="processing" if job.get("job_type") == "combined" else status,
            progress="",
            current_lang="",
            finished_at=None if job.get("job_type") == "combined" else datetime.now().isoformat(),
        )
        return status
    finally:
        # Never remove shared source files while a language still reads them.
        outstanding=list(locals().get("pending",{}))
        for future in outstanding:
            future.cancel()
        if outstanding:
            wait(outstanding)
        if Path(preprocessed['work_dir']).resolve()!=cache_path(DATA_DIR,job_id).resolve():
            shutil.rmtree(preprocessed['work_dir'],ignore_errors=True)
        elif not failed and job.get('job_type')!='combined':clear_preprocessed(DATA_DIR,job_id)


@_trace_job
def process_job(job_id: str,retry_only: bool=False):
    try:
        return _process_job(job_id,retry_only)
    except Exception as error:
        # ThreadPool futures otherwise swallow unexpected errors and leave a
        # customer row permanently queued/processing.
        print(f"[JOB {job_id}] Worker stopped: {type(error).__name__}: {error}")
        update_job(job_id,status='failed',stage='failed',error='Unexpected worker failure',finished_at=datetime.now().isoformat())
    finally:
        update_job(job_id,retrying=0,running_languages="{}")

def _process_job(job_id: str,retry_only: bool=False):
    job = get_job(job_id)
    if not job:
        return
    if job.get("job_type") != "combined":
        return process_translation_job(job_id,retry_only)
    translation_status = "failed"
    try:
        translation_status = process_translation_job(job_id,retry_only) or "failed"
    except Exception as error:
        print(f"[JOB {job_id}] Translation phase failed: {error}")
    if job.get('compression_status')=='completed' or (job.get('preprocessing_status') in ('completed','not_required') and job.get('compression_status')=='failed'):
        compression_done=job.get('compression_status')=='completed'
        status='completed' if translation_status=='completed' and compression_done else 'partial' if compression_done or get_job(job_id).get('completed_langs') else 'failed'
        update_job(job_id,status=status,error=None if status=='completed' else 'Unfinished translation or compression steps remain; available files are retained',progress=job.get('compression_summary') or job.get('progress',''),finished_at=datetime.now().isoformat())
        if status=='completed':clear_preprocessed(DATA_DIR,job_id)
        return
    compression_ok, summary = compress_combined_source(job)
    any_translation = bool(get_job(job_id).get("completed_langs"))
    status = "completed" if translation_status == "completed" and compression_ok else "partial" if any_translation or compression_ok else "failed"
    update_job(job_id, status=status, progress=summary, current_lang="", compression_status="completed" if compression_ok else "failed",compression_summary=summary,
        error=None if status == "completed" else "One or more translation/compression steps failed. Available files are retained.",
        finished_at=datetime.now().isoformat())
    if status=="completed":clear_preprocessed(DATA_DIR,job_id)


def compress_combined_source(job):
    """GPU source compression is independent of translated audio; publish atomically."""
    job_id = job['id']
    update_job(job_id, status="processing", compression_status="processing", finished_at=None, current_lang="", progress="Compressing source media…")
    output_dir = OUTPUT_DIR / job_id
    output_dir.mkdir(exist_ok=True)
    compression_ok = False
    summary = "Compression failed; translated files are retained."
    try:
        # Never expose an in-progress encoder output through the download routes.
        import tempfile
        with tempfile.TemporaryDirectory(prefix=".compression-", dir=output_dir) as temp:
            result = optimise_media(UPLOAD_DIR / job["filename"], Path(temp) / "compressed.media",
                profile=job.get("compression_profile") or "smallest",
                progress=lambda message: update_job(job_id, progress=message))
            if result.get("ok"):
                encoded = Path(result["output_path"])
                stem = Path(job["filename"]).stem.removeprefix(job_id + "_")
                shutil.move(str(encoded), output_dir / (stem + "_compressed" + encoded.suffix))
                compression_ok = True
                update_job(job_id,compute_backend=result.get("compute_backend","gpu"))
                summary = "Source compressed · " + ("original retained (already smaller)" if result.get("kept_original") else f"{result['savings_pct']}% smaller")
                if result.get("duration_diff_sec") is not None:summary+=f" · Δdur {result['duration_diff_sec']:+.3f}s"
            else:
                print(f"[JOB {job_id}] Compression failed: {result.get('reason', 'unknown')}")
    except Exception as error:
        print(f"[JOB {job_id}] Compression failed: {error}")
    update_job(job_id,compression_status="completed" if compression_ok else "failed",compression_summary=summary)
    return compression_ok, summary


def prepare_source(job):
    """Persist source preparation before handing work to the translation workers."""
    job_id=job['id']
    cached=load_preprocessed(DATA_DIR,job_id)
    if cached is not None:return cached
    update_job(job_id,stage='preprocessing',preprocessing_status='processing',progress='Transcribing and separating vocals on the shared GPU queue…')
    max_speakers=1 if job['voice_mode'] in ('male','female') else (job.get('max_speakers') or 1)
    prepared=preprocess_audio(input_file=str(UPLOAD_DIR/job['filename']),source_lang=job.get('source_lang') or None,
        whisper_model=job['whisper_model'],min_speakers=1,max_speakers=max_speakers,
        hf_token=job.get('hf_token') or SECURITY.config.get('hf_token') or None,
        remove_vocals=bool(job['remove_vocals'] and job['original_volume']>0),
        srt_file=str(UPLOAD_DIR/job['srt_filename']) if job.get('srt_filename') else None,
        detect_genders=job['voice_mode']=='mixed',progress_callback=lambda message:update_job(job_id,progress=message))
    prepared=save_preprocessed(DATA_DIR,job_id,prepared)
    lease=(prepared.get('gpu_metrics') or {}).get('lease') or {}
    update_job(job_id,preprocessing_status='completed',compute_backend=prepared.get('compute_backend','gpu'),
        gpu_lease_seconds=lease.get('lease_seconds_observed'),gpu_estimated_cost=lease.get('estimated_compute_usd'))
    return prepared


def enqueue_job(job_id, retry_only=False):
    """One GPU lane feeds the separate bounded translation lane.

    GPU work is completed up front, even while earlier jobs are translating.
    Failed-language-only retries with a valid source cache need no GPU slot.
    """
    job=get_job(job_id)
    if not job:return
    if job.get('job_type')=='optimise' and Path(job['filename']).suffix.lower() in AUDIO_EXTS:
        return JOB_POOL.submit(process_job,job_id,retry_only)
    targets=set(filter(None,job.get('target_langs','').split(',')))
    remaining=targets-set(filter(None,job.get('completed_langs','').split(',')))
    preparation_needed=bool(remaining) and load_preprocessed(DATA_DIR,job_id) is None
    compression_needed=job.get('job_type') in ('combined','optimise') and job.get('compression_status')!='completed'
    if job.get('job_type')!='optimise' and not preparation_needed and not compression_needed:
        update_job(job_id,stage='ready_for_translation',progress='GPU steps complete · waiting for a translation worker')
        return JOB_POOL.submit(process_job,job_id,True)
    return GPU_POOL.submit(stage_job,job_id,retry_only)


@_trace_job_stage("gpu_queue")
def stage_job(job_id,retry_only=False):
    """Serialize preprocessing + compression, then immediately advance the GPU queue."""
    job=get_job(job_id)
    if not job:return
    if job.get('job_type')=='optimise':return process_job(job_id,retry_only)
    update_job(job_id,status='processing',started_at=job.get('started_at') or datetime.now().isoformat(),
               compute_backend='gpu_requested',error=None,finished_at=None)
    prep_error=None
    try:
        remaining=set(filter(None,job['target_langs'].split(',')))-set(filter(None,job.get('completed_langs','').split(',')))
        if remaining:
            try:
                prepare_source(job)
                update_job(job_id,preprocessing_status='completed')
            except Exception as error:
                prep_error=error
                update_job(job_id,preprocessing_status='failed')
        else:
            update_job(job_id,preprocessing_status='not_required')
        if job.get('job_type')=='combined' and job.get('compression_status')!='completed':
            compress_combined_source(job)
        if prep_error:
            latest=get_job(job_id)
            status='partial' if latest.get('completed_langs') or latest.get('compression_status')=='completed' else 'failed'
            update_job(job_id,status=status,error=f'Preprocessing failed: {prep_error}',retrying=0,finished_at=datetime.now().isoformat())
            return
        update_job(job_id,stage='ready_for_translation',progress='GPU steps complete · waiting for a translation worker')
        # Translation consumes the persisted source; it must not rent another GPU.
        return _metric_submit(JOB_POOL,process_job,job_id,True)
    except Exception as error:
        latest=get_job(job_id) or job
        status='partial' if latest.get('completed_langs') or latest.get('compression_status')=='completed' else 'failed'
        update_job(job_id,status=status,error=f'GPU queue failed: {error}',retrying=0,running_languages='{}',finished_at=datetime.now().isoformat())


# ─── FastAPI App ────────────────────────────────────────────────────────────

app = FastAPI(title="MarinePalsTranslate", version="1.0", docs_url=None, redoc_url=None, openapi_url=None)
app.middleware("http")(SECURITY.middleware)


@app.on_event("startup")
def startup():
    init_db()
    resume_pending_jobs()


# ─── Auth Endpoints ─────────────────────────────────────────────────────────

@app.get("/login", response_class=HTMLResponse)
async def login_page():
    """Serve the login page."""
    login_html = (BASE_DIR / "static" / "login.html").read_text(encoding="utf-8")
    return HTMLResponse(login_html)


@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    """Validate credentials and set session cookie."""
    SECURITY.check_login_rate(request)
    if not SECURITY.check_password(username, password):
        return HTMLResponse(
            (BASE_DIR / "static" / "login.html").read_text(encoding="utf-8").replace(
                '<!--ERROR-->', '<p style="color:#dc2626;margin-top:12px;">Invalid username or password</p>'
            ),
            status_code=401,
        )
    token = secrets.token_hex(32)
    SECURITY.create_session(token)
    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie("session_token", token, httponly=True, secure=True, samesite="strict", max_age=28800, path="/")
    return response


@app.get("/logout")
async def logout(session_token: str | None = Cookie(None)):
    """Clear session and redirect to login."""
    if session_token:
        SECURITY.remove_session(session_token)
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie("session_token")
    return response


# ─── Pages ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(session_token: str | None = Cookie(None)):
    """Serve the main page (requires auth)."""
    if not SECURITY.valid_session(session_token):
        return RedirectResponse(url="/login", status_code=303)
    html_path = BASE_DIR / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


# ─── API Endpoints ──────────────────────────────────────────────────────────

@app.get("/api/languages")
async def list_languages():
    """Return available target languages."""
    return [
        {"code": code, "name": LANGUAGE_NAMES.get(code, code)}
        for code in ALL_LANGUAGES
    ]


@app.post("/api/uploads")
async def begin_upload(request: Request, _auth=Depends(require_auth)):
    SECURITY.check_capacity(get_db)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise HTTPException(413, "Upload metadata too large")
        body.extend(chunk)
    try:
        value = json.loads(body)
    except ValueError:
        raise HTTPException(400, "Invalid upload metadata")
    if not isinstance(value, dict):
        raise HTTPException(400, "Invalid upload metadata")
    return CHUNK_UPLOADS.create(value.get("filename"), value.get("size"), _auth)


@app.put("/api/uploads/{token}")
async def append_upload(token: str, request: Request, offset: int = Query(...), _auth=Depends(require_auth)):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > CHUNK_BYTES:
            raise HTTPException(413, "Chunk exceeds upload limit")
        body.extend(chunk)
    return CHUNK_UPLOADS.append(token, offset, bytes(body), _auth)


@app.delete("/api/uploads/{token}")
async def cancel_upload(token: str, _auth=Depends(require_auth)):
    CHUNK_UPLOADS.delete(token, _auth)
    return {"deleted": True}


@app.post("/api/jobs")
async def create_job(
    _auth=Depends(require_auth),
    file: UploadFile | None = File(None),
    upload_id: str = Form(""),
    srt_file: UploadFile | None = File(None),
    target_langs: str = Form("all"),
    source_lang: str = Form(""),
    voice_mode: str = Form("male"),
    max_speakers: int = Form(1),
    hf_token: str = Form(""),
    whisper_model: str = Form("base"),
    remove_vocals: bool = Form(False),
    original_volume: float = Form(0.15),
    output_format: str = Form("mp3"),
    translation_engine: str = Form("gemini"),
    workflow: str = Form("both"),
    compression_profile: str = Form("smallest"),
):
    """Upload a file and start a translation job."""
    SECURITY.check_capacity(get_db)
    if workflow not in ("both", "translate") or compression_profile not in ("smallest", "fast"):
        raise HTTPException(400, "Invalid workflow or compression profile")
    if hf_token:
        raise HTTPException(400, "Configure provider tokens on the server; browser token submission is disabled")
    # Validate extension
    if bool(file) == bool(upload_id):
        raise HTTPException(400, "Supply either a file or a completed upload")
    media_name = CHUNK_UPLOADS.filename(upload_id, _auth) if upload_id else file.filename
    ext = Path(media_name or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    # Validate target languages
    langs = [l.strip() for l in target_langs.split(",") if l.strip()]
    if not langs:
        raise HTTPException(400, "No target languages specified")

    if "all" in [l.lower() for l in langs]:
        langs = list(ALL_LANGUAGES)

    for l in langs:
        if l not in LANGUAGE_NAMES:
            raise HTTPException(400, f"Unknown language: {l}")

    if not 1 <= max_speakers <= 16 or not 0 <= original_volume <= 1:
        raise HTTPException(400, "Invalid speaker count or volume")

    # Validate other params
    if whisper_model not in ("tiny", "base", "small", "medium", "large-v2", "large-v3"):
        raise HTTPException(400, f"Invalid whisper model: {whisper_model}")
    if voice_mode not in ("male", "female", "mixed"):
        raise HTTPException(400, f"Invalid voice mode: {voice_mode}")
    if voice_mode == "mixed" and max_speakers < 2:
        max_speakers = 8  # sensible default for mixed mode
    if voice_mode in ("male", "female"):
        max_speakers = 1  # single voice — never run diarization/multi-voice
    if output_format not in ("mp3", "wav", "ogg"):
        raise HTTPException(400, f"Invalid output format: {output_format}")
    if translation_engine not in ("google", "openrouter", "gemini"):
        raise HTTPException(400, f"Invalid translation engine: {translation_engine}")

    # Save uploaded video/audio file with a safe name
    job_id = uuid.uuid4().hex[:12]
    safe_name = f"{job_id}_{Path(media_name).name}"
    upload_path = UPLOAD_DIR / safe_name

    if upload_id:
        CHUNK_UPLOADS.consume(upload_id, _auth, upload_path)
    else:
        await SECURITY.save_upload(file, upload_path)

    # Save optional SRT file
    srt_safe_name = None
    if srt_file and srt_file.filename:
        srt_ext = Path(srt_file.filename).suffix.lower()
        if srt_ext != ".srt":
            raise HTTPException(400, "SRT file must have a .srt extension")
        srt_safe_name = f"{job_id}_{Path(srt_file.filename).name}"
        srt_upload_path = UPLOAD_DIR / srt_safe_name
        await SECURITY.save_upload(srt_file, srt_upload_path, limit=10 * 1024 * 1024)

    # Create DB record
    with get_db() as conn:
        conn.execute(
            """INSERT INTO jobs
               (id, filename, source_lang, target_langs, voice_mode,
                max_speakers, hf_token, whisper_model, remove_vocals,
                original_volume, output_format, srt_filename,
                translation_engine, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)""",
            (
                job_id, safe_name, source_lang or None,
                ",".join(langs), voice_mode, max_speakers,
                hf_token or None, whisper_model,
                int(remove_vocals), original_volume,
                output_format, srt_safe_name,
                translation_engine, datetime.now().isoformat(),
            ),
        )

    update_job(job_id, job_type="combined" if workflow == "both" else "translate", compression_profile=compression_profile,compression_status="queued" if workflow=="both" else "not_requested")

    # Start worker thread
    enqueue_job(job_id)

    return {"job_id": job_id, "status": "queued", "target_langs": langs}


@app.post("/api/optimise")
async def create_optimise_job(
    _auth=Depends(require_auth),
    file: UploadFile | None = File(None),
    upload_id: str = Form(""),
    profile: str = Form("smallest"),
):
    """Upload a media file and queue an optimise-only job (no translation)."""
    if profile not in ("fast", "smallest"):
        raise HTTPException(400, "Unsupported compression profile")
    SECURITY.check_capacity(get_db)
    if bool(file) == bool(upload_id):
        raise HTTPException(400, "Supply either a file or a completed upload")
    media_name = CHUNK_UPLOADS.filename(upload_id, _auth) if upload_id else file.filename
    ext = Path(media_name or "").suffix.lower()
    if ext not in (VIDEO_EXTS | AUDIO_EXTS):
        raise HTTPException(400, f"Unsupported file type: {ext}")

    job_id = uuid.uuid4().hex[:12]
    safe_name = f"{job_id}_{Path(media_name).name}"
    upload_path = UPLOAD_DIR / safe_name

    if upload_id:
        CHUNK_UPLOADS.consume(upload_id, _auth, upload_path)
    else:
        await SECURITY.save_upload(file, upload_path)

    with get_db() as conn:
        conn.execute(
            """INSERT INTO jobs
               (id, filename, source_lang, target_langs, voice_mode,
                max_speakers, hf_token, whisper_model, remove_vocals,
                original_volume, output_format, srt_filename,
                translation_engine, job_type, status, created_at)
               VALUES (?, ?, NULL, '', 'male', 1, NULL, 'base', 0,
                       0.0, ?, NULL, 'openrouter', 'optimise', 'queued', ?)""",
            (
                job_id, safe_name,
                "mp4" if ext in VIDEO_EXTS else "mp3",
                datetime.now().isoformat(),
            ),
        )

    update_job(job_id, compression_profile=profile,compression_status="queued")
    enqueue_job(job_id)

    return {"job_id": job_id, "status": "queued", "type": "optimise"}


@app.get("/api/jobs")
async def list_jobs(
    _auth=Depends(require_auth),
    offset: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    search: str = Query("", max_length=200),
    status: str = Query("", max_length=20),
):
    """List jobs with pagination, search, and status filter."""
    with get_db() as conn:
        conditions = []
        params = []

        if search:
            conditions.append("filename LIKE ?")
            params.append(f"%{search}%")
        if status:
            conditions.append("status = ?")
            params.append(status)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        total = conn.execute(
            f"SELECT COUNT(*) FROM jobs {where}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"SELECT * FROM jobs {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()
        jobs = [dict(r) for r in rows]

    for job in jobs:
        job_output_dir = OUTPUT_DIR / job["id"]
        output_files = []
        if job_output_dir.exists():
            for f in sorted(job_output_dir.iterdir()):
                if f.is_file() and not f.name.startswith("."):
                    output_files.append({
                        "name": deliverable_name(f.name, job["id"]),
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                        "url": f"/outputs/{job['id']}/{quote(f.name, safe='')}",
                    })
        job["output_files"] = output_files

    return {"jobs": [public_job(j) for j in jobs], "total": total, "offset": offset, "limit": limit}


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str, _auth=Depends(require_auth)):
    """Get status of a specific job."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    # Add list of output files
    job_output_dir = OUTPUT_DIR / job_id
    output_files = []
    if job_output_dir.exists():
        for f in sorted(job_output_dir.iterdir()):
            if f.is_file() and not f.name.startswith("."):
                output_files.append({
                    "name": deliverable_name(f.name, job["id"]),
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                    "url": f"/outputs/{job_id}/{quote(f.name, safe='')}",
                })

    job["output_files"] = output_files
    return public_job(job)


@app.get("/api/jobs/{job_id}/download-all")
async def download_all(job_id: str, _auth=Depends(require_auth)):
    """Download all output files for a job as a single .zip."""
    import zipfile
    import tempfile

    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    if job.get("job_type") == "optimise" and job.get("status") != "completed":
        raise HTTPException(409, "Compression is not complete yet")

    job_output_dir = OUTPUT_DIR / job_id
    if not job_output_dir.exists():
        raise HTTPException(404, "No output files found")

    files = [f for f in sorted(job_output_dir.iterdir()) if f.is_file() and not f.name.startswith(".")]
    if not files:
        raise HTTPException(404, "No output files found")

    # Create zip in a temp file
    stem = Path(deliverable_name(job["filename"], job_id)).stem
    zip_name = f"{stem}_{'compressed' if job.get('job_type') == 'optimise' else 'translations'}.zip"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
    tmp.close()

    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, deliverable_name(f.name, job_id))

    return FileResponse(
        tmp.name,
        media_type="application/zip",
        filename=zip_name,
        background=BackgroundTask(Path(tmp.name).unlink, missing_ok=True),
    )


@app.post('/api/jobs/{job_id}/retry')
async def retry_failed(job_id: str,_auth=Depends(require_auth)):
    with get_db() as db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT * FROM jobs WHERE id=?',(job_id,)).fetchone()
        if not row:raise HTTPException(404,'Job not found')
        job=dict(row)
        if job['status'] not in ('partial','failed') or job.get('retrying'):raise HTTPException(409,'This job is already running or has no failed work')
        if db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','processing')").fetchone()[0]>=20:raise HTTPException(429,'Queue full; retry when a job finishes')
        failed=[c for c in job['target_langs'].split(',') if c and c not in job.get('completed_langs','').split(',')] if job['job_type']!='optimise' else []
        if not failed and job['job_type']!='optimise' and job.get('compression_status')=='completed':raise HTTPException(409,'No failed work to retry')
        db.execute("UPDATE jobs SET status='queued',stage='queued',retrying=1,error=NULL,started_at=NULL,finished_at=NULL WHERE id=?",(job_id,))
    enqueue_job(job_id,True)
    return {'job_id':job_id,'status':'queued','retry_languages':failed,'retry_compression':job.get('compression_status')!='completed' and job['job_type'] in ('optimise','combined')}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, _auth=Depends(require_auth)):
    """Delete a job and its files."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    if job["status"] in ("queued","processing"):
        raise HTTPException(409,"Wait for processing to finish before deleting this job")
    clear_preprocessed(DATA_DIR,job_id)

    # Allow deleting stale processing jobs (no active thread tracking)
    # Only block deletion if we had a way to check the thread is alive

    # Delete output files
    job_output_dir = OUTPUT_DIR / job_id
    if job_output_dir.exists():
        shutil.rmtree(job_output_dir, ignore_errors=True)

    # Delete uploaded file
    upload_path = UPLOAD_DIR / job["filename"]
    if upload_path.exists():
        upload_path.unlink()

    # Delete uploaded SRT file if any
    if job.get("srt_filename"):
        srt_path = UPLOAD_DIR / job["srt_filename"]
        if srt_path.exists():
            srt_path.unlink()

    # Delete DB record
    with get_db() as conn:
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    return {"ok": True}


# ─── Static File Mounts (must be after all route definitions) ───────────────

@app.get("/outputs/{job_id}/{filename:path}")
async def protected_output(job_id: str, filename: str, _auth=Depends(require_auth)):
    job = get_job(job_id) if re.fullmatch(r"[a-f0-9]{12}", job_id) else None
    if not job:
        raise HTTPException(404, "File not found")
    if job.get("job_type") == "optimise" and job.get("status") != "completed":
        raise HTTPException(409, "Compression is not complete yet")
    root = (OUTPUT_DIR / job_id).resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file() or path.name.startswith(".") or path.is_symlink():
        raise HTTPException(404, "File not found")
    return FileResponse(path, filename=deliverable_name(path.name, job_id), media_type="application/octet-stream")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


# ─── Run ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("\n  MarinePalsTranslate Web App")
    print("  Open http://localhost:80 in your browser\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)
