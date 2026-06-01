"""Whisper MCP Server — exposes audio transcription as an MCP tool.

Runs on Windows with GPU (CUDA) support. Clients (e.g. Kiro CLI on WSL)
connect via stdio transport.
"""

import subprocess
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("whisper-transcribe")

AUDIO_DIR = Path(r"C:\Users\lqita\tmp_transcribe")
AUDIO_DIR.mkdir(exist_ok=True)


def _download_audio(url: str) -> Path:
    """Download audio from URL using yt-dlp."""
    output = AUDIO_DIR / "audio.%(ext)s"
    subprocess.run(
        ["yt-dlp", "-x", "--audio-format", "mp3", "-o", str(output), url],
        check=True,
    )
    # yt-dlp replaces %(ext)s with actual extension
    for f in AUDIO_DIR.glob("audio.*"):
        if f.suffix in (".mp3", ".m4a", ".wav", ".opus", ".webm"):
            return f
    raise FileNotFoundError("yt-dlp download failed: no audio file found")


def _detect_language(model, audio_path: str) -> tuple[str, float]:
    """Detect language by sampling 30s from the middle of the audio."""
    import whisper

    audio = whisper.load_audio(audio_path)
    sr = 16000
    total_samples = len(audio)
    offset = int(total_samples * 0.4)
    window = 30 * sr
    sample = audio[offset : offset + window]
    sample = whisper.pad_or_trim(sample)
    mel = whisper.log_mel_spectrogram(sample).to(model.device)
    _, probs = model.detect_language(mel)
    lang = max(probs, key=probs.get)
    return lang, probs[lang]


@mcp.tool()
def transcribe(
    source: str,
    language: str = "auto",
    model_name: str = "medium",
    output_format: str = "timestamped",
) -> str:
    """Transcribe audio/video to text using Whisper with GPU acceleration.

    Args:
        source: URL (YouTube, podcast, etc.) or local file path.
        language: Language code ('en', 'zh', 'ja', etc.) or 'auto' for detection.
        model_name: Whisper model size ('tiny', 'base', 'small', 'medium', 'large-v3').
        output_format: 'timestamped' (default, [MM:SS] text), 'srt', or 'plain'.

    Returns:
        Transcription text in the requested format.
    """
    import whisper

    source_path = Path(source)

    # Resolve audio file
    if source_path.exists():
        audio_path = str(source_path)
    else:
        # Treat as URL, download
        downloaded = _download_audio(source)
        audio_path = str(downloaded)

    # Load model
    model = whisper.load_model(model_name, device="cuda")

    # Language detection
    detected_lang = None
    if language == "auto":
        detected_lang, conf = _detect_language(model, audio_path)
        language = detected_lang

    # Transcribe
    result = model.transcribe(audio_path, language=language, verbose=False)

    # Format output
    lines = []

    if detected_lang:
        lines.append(f"[Detected language: {detected_lang}]")
        lines.append("")

    if output_format == "srt":
        for i, seg in enumerate(result["segments"], 1):
            start = _format_srt_ts(seg["start"])
            end = _format_srt_ts(seg["end"])
            lines.append(f"{i}")
            lines.append(f"{start} --> {end}")
            lines.append(seg["text"].strip())
            lines.append("")
    elif output_format == "plain":
        lines.append(result["text"].strip())
    else:  # timestamped
        for seg in result["segments"]:
            ts = _format_short_ts(seg["start"])
            lines.append(f"[{ts}] {seg['text'].strip()}")

    return "\n".join(lines)


def _format_srt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_short_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


if __name__ == "__main__":
    mcp.run()
