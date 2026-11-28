"""Single final encode for duration-bounded mixed MP3 deliverables."""
from pathlib import Path
import subprocess


def export_mixed_mp3(background, narration, output, duration_ms, background_volume):
    output = Path(output)
    temporary = output.with_name(output.stem + ".rendering.mp3")
    seconds = f"{duration_ms / 1000:.3f}"
    filters = (f"[0:a]volume={float(background_volume)},apad,atrim=duration={seconds}[bg];"
               f"[1:a]apad,atrim=duration={seconds}[speech];"
               f"[bg][speech]amix=inputs=2:duration=longest:normalize=0,atrim=duration={seconds}[mixed]")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(background), "-i", str(narration),
            "-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[mixed]",
            "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "64k",
            "-threads", "1", str(temporary)], check=True, capture_output=True, timeout=900)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
