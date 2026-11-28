#!/usr/bin/env python3
"""
Batch Audio Translator — Process all files in a folder with the same settings.

Usage:
    python batch_translate.py ./my_videos/ --target all
    python batch_translate.py ./my_videos/ --target es
    python batch_translate.py ./lectures/ --target all --remove-vocals --max-speakers 2 --hf-token hf_xxx
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from translate_audio import translate_audio, preprocess_audio, translate_from_preprocessed

# File extensions we'll try to process
SUPPORTED_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv",  # video
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma",  # audio
}

# 22 target languages (English remains the source)
ALL_LANGUAGES = [
    "hi",   # Hindi
    "zh",   # Chinese (Simplified)
    "es",   # Spanish
    "ja",   # Japanese
    "de",   # German
    "fr",   # French
    "ko",   # Korean
    "pt",   # Portuguese
    "el",   # Greek
    "id",   # Indonesian
    "th",   # Thai
    "vi",   # Vietnamese
    "ru",   # Russian
    "my",   # Myanmar (Burmese)
    "ar",   # Arabic
    "ro",   # Romanian
    "bg",   # Bulgarian
    "sw",   # Swahili
    "tl",   # Tagalog (Filipino)
    "bn",   # Bengali
    "si",   # Sinhala
    "pl",   # Polish
]

# Default male TTS voice for each language
DEFAULT_VOICES = {
    "hi": "hi-IN-MadhurNeural",
    "zh": "zh-CN-YunxiNeural",
    "es": "es-ES-AlvaroNeural",
    "ja": "ja-JP-KeitaNeural",
    "de": "de-DE-ConradNeural",
    "fr": "fr-FR-HenriNeural",
    "ko": "ko-KR-InJoonNeural",
    "pt": "pt-BR-AntonioNeural",
    "el": "el-GR-NestorasNeural",
    "id": "id-ID-ArdiNeural",
    "th": "th-TH-NiwatNeural",
    "vi": "vi-VN-NamMinhNeural",
    "ru": "en-US-BrianMultilingualNeural",
    "my": "my-MM-ThihaNeural",
    "ar": "ar-SA-HamedNeural",
    "ro": "ro-RO-EmilNeural",
    "bg": "bg-BG-BorislavNeural",
    "sw": "sw-KE-RafikiNeural",
    "tl": "fil-PH-AngeloNeural",
    "bn": "bn-BD-PradeepNeural",
    "si": "si-LK-SameeraNeural",
    "pl": "pl-PL-MarekNeural",
}

# Default female TTS voice for each language
FEMALE_VOICES = {
    "hi": "hi-IN-SwaraNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "es": "es-ES-ElviraNeural",
    "ja": "ja-JP-NanamiNeural",
    "de": "de-DE-KatjaNeural",
    "fr": "fr-FR-DeniseNeural",
    "ko": "ko-KR-SunHiNeural",
    "pt": "pt-BR-FranciscaNeural",
    "el": "el-GR-AthinaNeural",
    "id": "id-ID-GadisNeural",
    "th": "th-TH-PremwadeeNeural",
    "vi": "vi-VN-HoaiMyNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "my": "my-MM-NilarNeural",
    "ar": "ar-SA-ZariyahNeural",
    "ro": "ro-RO-AlinaNeural",
    "bg": "bg-BG-KalinaNeural",
    "sw": "sw-KE-ZuriNeural",
    "tl": "fil-PH-BlessicaNeural",
    "bn": "bn-BD-NabanitaNeural",
    "si": "si-LK-ThiliniNeural",
    "pl": "pl-PL-AgnieszkaNeural",
}


def find_media_files(folder: str) -> list[str]:
    """Find all supported audio/video files in a folder (non-recursive)."""
    folder_path = Path(folder)
    files = []
    for f in sorted(folder_path.iterdir()):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(str(f))
    return files


def main():
    parser = argparse.ArgumentParser(
        description="Batch translate all audio/video files in a folder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  READY-TO-USE COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  # MALE voice — all 15 languages (mp3 output, ~10x smaller than wav)
  python batch_translate.py ./male-voice --target all --source en --remove-vocals --model base

  # FEMALE voice — all 15 languages
  python batch_translate.py ./female-voice --target all --source en --remove-vocals --female --model base

  # MIXED voice (auto gender detection via pitch) — all 15 languages
  python batch_translate.py ./mixed-voice --target all --source en --remove-vocals --max-speakers 8 --hf-token YOUR_HF_TOKEN --model base

  # Use wav format instead of mp3 (larger files but lossless)
  python batch_translate.py ./male-voice --target all --source en --remove-vocals --model base --format wav

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

General examples:
  python batch_translate.py ./videos/ --target all                  # every language (male)
  python batch_translate.py ./videos/ --target es,fr,de,ja          # specific languages
  python batch_translate.py ./videos/ --target es                   # single language
  python batch_translate.py ./videos/ --target all --female         # female voices
  python batch_translate.py ./videos/ --target all --max-speakers 8 --hf-token hf_xxx  # auto gender detect
        """,
    )

    parser.add_argument(
        "folder",
        help="Folder containing audio/video files to translate",
    )
    parser.add_argument(
        "--target", "-t",
        required=True,
        help="Target language code (e.g. es, fr, ja, de, hi) or 'all' for every language",
    )
    parser.add_argument(
        "--source", "-s",
        default=None,
        help="Source language code (default: auto-detect)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: same folder as input files)",
    )
    parser.add_argument(
        "--model", "-m",
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--voice", "-v",
        default=None,
        help="Edge TTS voice override (default: uses per-language voice from DEFAULT_VOICES)",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=1,
        help="Minimum number of speakers for diarization (default: 1)",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=1,
        help="Max speakers for diarization (default: 1, set >1 to enable)",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="HuggingFace token for pyannote diarization",
    )
    parser.add_argument(
        "--remove-vocals",
        action="store_true",
        help="Remove original vocals and keep only background music",
    )
    parser.add_argument(
        "--original-volume",
        type=float,
        default=0.15,
        help="Volume of original audio in mix (0.0-1.0, default: 0.15)",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary files for debugging",
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Search subfolders recursively",
    )
    parser.add_argument(
        "--female",
        action="store_true",
        help="Use female voices instead of male (per-language defaults)",
    )
    parser.add_argument(
        "--format",
        default="mp3",
        choices=["mp3", "wav", "ogg"],
        help="Output audio format (default: mp3). mp3 is ~10x smaller than wav.",
    )

    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"Error: '{args.folder}' is not a directory.")
        sys.exit(1)

    # Find files
    if args.recursive:
        files = []
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(str(f))
    else:
        files = find_media_files(args.folder)

    if not files:
        print(f"No supported media files found in '{args.folder}'.")
        print(f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(0)

    # Determine target languages
    if args.target.lower() == "all":
        target_langs = ALL_LANGUAGES
    else:
        # Support comma-separated: --target es,fr,de
        target_langs = [l.strip() for l in args.target.split(",") if l.strip()]

    # Output directory: <input-folder>-output/ by default
    if args.output_dir:
        base_out_dir = Path(args.output_dir)
    else:
        folder_str = str(folder).rstrip("/")
        base_out_dir = Path(f"{folder_str}-output")
    base_out_dir.mkdir(parents=True, exist_ok=True)

    # Build the full job list: (file, language)
    jobs = [(f, lang) for f in files for lang in target_langs]

    # Skip source language if known
    if args.source:
        jobs = [(f, lang) for f, lang in jobs if lang != args.source]

    # Determine voice mode label
    if args.voice:
        voice_mode = f"Voice override: {args.voice}"
    elif args.female:
        voice_mode = "Female voices (FEMALE_VOICES)"
    else:
        voice_mode = "Male voices (DEFAULT_VOICES)"
    if args.max_speakers > 1:
        voice_mode += " + pitch-based gender detection"

    # Log file in output directory
    log_path = base_out_dir / "batch_log.txt"

    def log(msg: str):
        """Print to console and append to log file."""
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    # Write header to log
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("")  # truncate
    log(f"Batch Translate — Started {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  Files: {len(files)} | Languages: {len(target_langs)} | Jobs: {len(jobs)}")
    log(f"  Languages: {', '.join(target_langs)}")
    log(f"  Model: {args.model} | Voices: {voice_mode} | Format: {args.format}")
    log(f"  Output: {base_out_dir}/")
    log(f"  Log: {log_path}")
    log("=" * 60)

    print(f"\n  Files:")
    for i, f in enumerate(files, 1):
        print(f"    {i}. {Path(f).name}")
    print()

    # ─── Process: preprocess once per file, then loop languages ──────
    results = []
    total_start = time.time()
    job_idx = 0  # running counter across all (file, lang) pairs

    for file_idx, input_file in enumerate(files, 1):
        input_path = Path(input_file)

        # Which languages for this file?
        file_langs = [l for l in target_langs if l != args.source] if args.source else list(target_langs)
        if not file_langs:
            continue

        # Filter out languages whose output already exists (resume support)
        pending_langs = []
        for lang in file_langs:
            out_path = base_out_dir / f"{input_path.stem}__{lang}.{args.format}"
            # Also check for legacy .wav outputs when using mp3
            legacy_path = base_out_dir / f"{input_path.stem}__{lang}.wav" if args.format != "wav" else None
            if out_path.exists() or (legacy_path and legacy_path.exists()):
                job_idx += 1
                found_path = str(out_path) if out_path.exists() else str(legacy_path)
                results.append(("SKIP", input_path.name, lang, found_path, 0.0))
                log(f"  ⏭ [{job_idx}/{len(jobs)}] {input_path.name} → {lang}  SKIPPED (output exists)")
            else:
                pending_langs.append(lang)

        if not pending_langs:
            continue

        # ── Preprocess (expensive — once per file) ──
        print(f"\n{'━' * 60}")
        print(f"  ▶ [{file_idx}/{len(files)}] Preprocessing: {input_path.name}")
        print(f"    (extract → demucs → whisper → diarize → gender detect)")
        print(f"{'━' * 60}\n")

        preprocess_start = time.time()
        try:
            preprocessed = preprocess_audio(
                input_file=input_file,
                source_lang=args.source,
                whisper_model=args.model,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
                hf_token=args.hf_token,
                remove_vocals=args.remove_vocals,
            )
        except Exception as e:
            preprocess_elapsed = time.time() - preprocess_start
            log(f"  ✗ Preprocess FAILED for {input_path.name}: {e} ({preprocess_elapsed:.1f}s)")
            # Mark all pending languages for this file as failed
            for lang in pending_langs:
                job_idx += 1
                results.append(("FAIL", input_path.name, lang, f"preprocess: {e}", preprocess_elapsed / len(file_langs)))
            continue

        preprocess_elapsed = time.time() - preprocess_start
        log(f"  ▶ Preprocessed {input_path.name} in {preprocess_elapsed:.1f}s (reusing for {len(pending_langs)} languages)")

        # ── Translate each language (cheap — reuses cached preprocess) ──
        try:
            for lang in pending_langs:
                job_idx += 1
                output_file = str(base_out_dir / f"{input_path.stem}__{lang}.{args.format}")

                # Pick voice
                if args.voice:
                    lang_voice = args.voice
                elif args.female:
                    lang_voice = FEMALE_VOICES.get(lang)
                else:
                    lang_voice = DEFAULT_VOICES.get(lang)

                mode_label = "female" if args.female else "male"
                print(f"\n{'━' * 60}")
                print(f"  [{job_idx}/{len(jobs)}] {input_path.name} → {lang}  ({mode_label}: {lang_voice or 'auto'})")
                print(f"{'━' * 60}\n")

                lang_start = time.time()
                try:
                    result = translate_from_preprocessed(
                        preprocessed,
                        target_lang=lang,
                        output_file=output_file,
                        voice=lang_voice,
                        original_volume=args.original_volume,
                        max_speakers=args.max_speakers,
                    )
                    elapsed = time.time() - lang_start
                    results.append(("OK", input_path.name, lang, result, elapsed))

                    # Live stats
                    wall = time.time() - total_start
                    ok_so_far = [r for r in results if r[0] == "OK"]
                    ok_times = [t for _, _, _, _, t in ok_so_far]
                    avg = sum(ok_times) / len(ok_times)
                    remaining = len(jobs) - job_idx
                    eta = avg * remaining

                    status = (
                        f"  ✓ [{job_idx}/{len(jobs)}] {input_path.name} → {lang}  "
                        f"{elapsed:.1f}s  |  avg {avg:.1f}s  |  elapsed {wall/60:.1f}m  |  "
                        f"ETA {eta/60:.1f}m ({remaining} left)"
                    )
                    log(status)

                except Exception as e:
                    elapsed = time.time() - lang_start
                    results.append(("FAIL", input_path.name, lang, str(e), elapsed))
                    status = f"  ✗ [{job_idx}/{len(jobs)}] {input_path.name} → {lang}  FAILED {elapsed:.1f}s: {e}"
                    log(status)

        finally:
            # Clean up preprocess temp files after all languages for this file
            if not args.keep_temp:
                import shutil
                shutil.rmtree(preprocessed["work_dir"], ignore_errors=True)
            else:
                print(f"\n    Preprocess temp files kept at: {preprocessed['work_dir']}")

    # ─── Final Summary ──────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    ok = [r for r in results if r[0] == "OK"]
    failed = [r for r in results if r[0] == "FAIL"]
    skipped = [r for r in results if r[0] == "SKIP"]
    ok_times = [t for _, _, _, _, t in ok]

    summary_lines = [
        "",
        "=" * 60,
        "  BATCH COMPLETE",
        "=" * 60,
        f"  Finished:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Jobs:      {len(ok)}/{len(results)} succeeded, {len(failed)} failed, {len(skipped)} skipped",
        f"  Total:     {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)",
    ]
    if ok_times:
        summary_lines += [
            f"  Average:   {sum(ok_times)/len(ok_times):.1f}s per job",
            f"  Fastest:   {min(ok_times):.1f}s",
            f"  Slowest:   {max(ok_times):.1f}s",
        ]
    summary_lines.append(f"  Output:    {base_out_dir}/")
    summary_lines.append("=" * 60)

    if ok:
        summary_lines.append(f"\n  Succeeded ({len(ok)}):")
        for _, name, lang, out, t in ok:
            summary_lines.append(f"    ✓ {name} → {lang} ({t:.1f}s)")

    if failed:
        summary_lines.append(f"\n  Failed ({len(failed)}):")
        for _, name, lang, err, t in failed:
            summary_lines.append(f"    ✗ {name} → {lang}: {err}")

    # Per-language timing breakdown
    if len(ok) > 1:
        lang_times: dict[str, list[float]] = {}
        for _, _, lang, _, t in ok:
            lang_times.setdefault(lang, []).append(t)
        summary_lines.append(f"\n  Per-language averages:")
        for lang in sorted(lang_times):
            times = lang_times[lang]
            summary_lines.append(f"    {lang}: {sum(times)/len(times):.1f}s avg ({len(times)} files)")

    summary_lines.append("")

    for line in summary_lines:
        log(line)

    print(f"\n  Full log saved: {log_path}")


if __name__ == "__main__":
    main()
