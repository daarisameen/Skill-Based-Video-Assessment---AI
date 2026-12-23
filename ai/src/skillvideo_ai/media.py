"""Media handling for skill recordings: probing, normalising, proxies, clips and audio.

Browser recordings arrive as WebM (Chrome, Android) or MP4 (Safari) with a
variable frame rate and sometimes no duration in the header. Everything
downstream reads the normalised MP4 this module writes: H.264 and AAC at a
constant frame rate, which every browser can play back for faculty review.

All commands are built as argument lists (never a shell string) and only
read and write files inside the job's temporary directory.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

FFMPEG_TIMEOUT_S = 900
NORMALISED_FPS = 30
NORMALISED_MAX_WIDTH = 1280
PROXY_MAX_BYTES = 18 * 1024 * 1024
PROXY_MIN_KBPS = 120
PROXY_MAX_KBPS = 900
_BITS_PER_BYTE = 8
_KILO = 1000
_INT16_FULL_SCALE = 32768.0
_SAMPLE_WIDTH_16_BIT = 2


class MediaError(RuntimeError):
    """A recording could not be read or converted."""


class MediaToolMissingError(MediaError):
    """ffmpeg or ffprobe is not installed."""


class MediaTimeoutError(MediaError):
    """ffmpeg or ffprobe ran out of time: a server-side limit, not proof that the recording is unreadable."""


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        msg = f"{name} is not installed on this server."
        raise MediaToolMissingError(msg)
    return path


def media_tools_available() -> bool:
    """True when both ffmpeg and ffprobe are on PATH."""
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _run(args: list[str], *, stdin: bytes | None = None) -> bytes:
    try:
        completed = subprocess.run(args, input=stdin, capture_output=True, timeout=FFMPEG_TIMEOUT_S, check=False)  # noqa: S603
    except subprocess.TimeoutExpired as exc:
        msg = f"{Path(args[0]).name} timed out after {FFMPEG_TIMEOUT_S} s."
        raise MediaTimeoutError(msg) from exc
    if completed.returncode != 0:
        tail = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()[-3:]
        msg = f"{Path(args[0]).name} failed: {' | '.join(tail)}"
        raise MediaError(msg)
    return completed.stdout


@dataclass(frozen=True)
class MediaInfo:
    """What ffprobe reports about a recording."""

    duration_s: float
    width: int
    height: int
    fps: float
    video_codec: str
    has_audio: bool
    audio_channels: int
    audio_sample_rate: int
    frame_count: int = 0  # video packets, only when probed with count_frames=True

    def to_dict(self) -> dict[str, object]:
        """Serialise for the job result."""
        return {
            "durationS": round(self.duration_s, 2),
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 2),
            "videoCodec": self.video_codec,
            "hasAudio": self.has_audio,
            "audioChannels": self.audio_channels,
        }


def _rate(text: str | None) -> float:
    if not text or text in {"0/0", "N/A"}:
        return 0.0
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        return float(numerator) / float(denominator) if float(denominator) else 0.0
    return float(text)


def probe(path: Path, *, count_frames: bool = False) -> MediaInfo:
    """Read duration, size, frame rate and audio layout with ffprobe.

    ``count_frames`` also counts the video packets (a full demux, no decode): a browser recording is
    variable-rate and its header rate (often 0/0 or 1000/1) says nothing about how choppy it is.
    """
    count = ["-count_packets"] if count_frames else []
    output = _run([_tool("ffprobe"), "-v", "error", *count, "-print_format", "json", "-show_streams", "-show_format", str(path)])
    data = json.loads(output or b"{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        msg = "The recording has no video track."
        raise MediaError(msg)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float((data.get("format") or {}).get("duration") or video.get("duration") or 0.0)
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    rotation = _rotation(video)
    if rotation in {90, 270}:
        width, height = height, width
    return MediaInfo(
        duration_s=duration,
        width=width,
        height=height,
        fps=fps,
        video_codec=str(video.get("codec_name") or ""),
        has_audio=audio is not None,
        audio_channels=int(audio.get("channels") or 0) if audio else 0,
        audio_sample_rate=int(audio.get("sample_rate") or 0) if audio else 0,
        frame_count=int(video.get("nb_read_packets") or 0) if count_frames else 0,
    )


def _rotation(video: dict) -> int:
    tags = video.get("tags") or {}
    if "rotate" in tags:
        return abs(int(float(tags["rotate"]))) % 360
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            return abs(int(float(side["rotation"]))) % 360
    return 0


def normalise(source: Path, target: Path, *, max_width: int = NORMALISED_MAX_WIDTH, fps: int = NORMALISED_FPS) -> None:
    """Re-encode to H.264/AAC MP4 at a constant frame rate, applying any phone rotation."""
    scale = f"scale='min({max_width},iw)':-2,fps={fps}"
    _run(
        [
            _tool("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            scale,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )


def proxy_bitrate_kbps(duration_s: float, max_bytes: int = PROXY_MAX_BYTES) -> int:
    """Video bitrate that keeps a proxy under ``max_bytes`` (inline model input limit)."""
    if duration_s <= 0:
        return PROXY_MAX_KBPS
    budget = int(max_bytes * _BITS_PER_BYTE * 0.9 / duration_s / _KILO)
    return max(PROXY_MIN_KBPS, min(PROXY_MAX_KBPS, budget))


def make_silent_proxy(source: Path, target: Path, *, duration_s: float, width: int = 640, fps: int = 10) -> None:
    """Small video with the audio removed, so the vision passes cannot hear the narration."""
    kbps = proxy_bitrate_kbps(duration_s)
    _run(
        [
            _tool("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-an",
            "-vf",
            f"scale='min({width},iw)':-2,fps={fps}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-b:v",
            f"{kbps}k",
            "-maxrate",
            f"{kbps}k",
            "-bufsize",
            f"{2 * kbps}k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )


def cut_clip(source: Path, target: Path, start_s: float, end_s: float, *, width: int | None = 640, keep_audio: bool = False) -> None:
    """Re-encode ``[start_s, end_s]`` of ``source`` into its own file."""
    if end_s <= start_s:
        msg = "A clip must end after it starts."
        raise MediaError(msg)
    args = [_tool("ffmpeg"), "-y", "-v", "error", "-ss", f"{max(0.0, start_s):.3f}", "-i", str(source), "-t", f"{end_s - max(0.0, start_s):.3f}"]
    if width:
        args += ["-vf", f"scale='min({width},iw)':-2"]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p"]
    args += ["-c:a", "aac", "-b:a", "96k"] if keep_audio else ["-an"]
    args += ["-movflags", "+faststart", str(target)]
    _run(args)


def extract_audio(source: Path, target: Path, *, sample_rate: int = 16000, mono: bool = False) -> None:
    """Write the audio track as 16-bit PCM WAV, keeping channels unless ``mono``."""
    args = [_tool("ffmpeg"), "-y", "-v", "error", "-i", str(source), "-vn", "-acodec", "pcm_s16le", "-ar", str(sample_rate)]
    if mono:
        args += ["-ac", "1"]
    _run([*args, str(target)])


def extract_speech_audio(source: Path, target: Path, *, sample_rate: int = 16000) -> None:
    """Write mono FLAC for transcription: small enough to send inline, lossless for speech."""
    _run([_tool("ffmpeg"), "-y", "-v", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "flac", str(target)])


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV as ``(channels x samples)`` floats in [-1, 1]."""
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != _SAMPLE_WIDTH_16_BIT:
            msg = "Only 16-bit PCM audio is supported."
            raise MediaError(msg)
        channels = handle.getnchannels()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / _INT16_FULL_SCALE
    return samples.reshape(-1, channels).T.copy(), rate


def iter_frames(
    path: Path,
    *,
    target_fps: float,
    start_s: float = 0.0,
    end_s: float | None = None,
    max_width: int | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(time_s, BGR frame)`` at about ``target_fps`` between ``start_s`` and ``end_s``."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        msg = f"Could not open {path.name} for reading."
        raise MediaError(msg)
    try:
        if start_s > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, start_s * _KILO)
        interval = 1.0 / target_fps if target_fps > 0 else 0.0
        next_time = start_s
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / _KILO
            if end_s is not None and time_s > end_s:
                break
            if time_s + 1e-6 < next_time:
                continue
            next_time = time_s + interval
            if max_width and frame.shape[1] > max_width:
                scale = max_width / frame.shape[1]
                frame = cv2.resize(frame, (max_width, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            yield time_s, frame
    finally:
        capture.release()
