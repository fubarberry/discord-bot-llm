# media_utils.py
"""
Cost-safe media classification, pure-Python container duration probing,
timestamp clipping parser, and lightweight YouTube metadata inspection.

Optimized for low-power hosts (e.g. Raspberry Pi 3): zero subprocesses,
zero ffmpeg/ffprobe/yt-dlp dependencies, and zero temporary disk writes.
Uses stdlib + optional aiohttp only (imports zero repository modules).
"""

import asyncio
import hashlib
import html as _html
import io
import json
import math
import os
import re
import struct
import urllib.parse
import wave
from typing import Any, Dict, List, Optional, Tuple

try:
    import aiohttp
except ImportError:
    aiohttp = None

# Video processing mode constants
VIDEO_MODE_AGENTIC = "agentic"
VIDEO_MODE_AUDIO_ONLY = "audio_only"
VIDEO_MODE_TRANSCRIPT_ONLY = "transcript_only"
VIDEO_MODE_OFF = "off"
VALID_VIDEO_MODES = (
    VIDEO_MODE_AGENTIC,
    VIDEO_MODE_AUDIO_ONLY,
    VIDEO_MODE_TRANSCRIPT_ONLY,
    VIDEO_MODE_OFF,
)

# Supported media extensions and MIME mappings
SUPPORTED_AUDIO_EXTENSIONS = (
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac",
    ".opus", ".aiff", ".aif", ".mpeg", ".mpga", ".weba",
)
AUDIO_EXT_TO_MIME: Dict[str, str] = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/m4a",
    ".aac": "audio/aac",
    ".opus": "audio/opus",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".weba": "audio/webm",
}

SUPPORTED_VIDEO_EXTENSIONS = (
    ".mp4", ".mov", ".webm", ".avi", ".mpeg",
    ".mpg", ".wmv", ".flv", ".3gp", ".3gpp", ".m4v",
)
SUPPORTED_HLS_EXTENSIONS = (".m3u8", ".m3u")
HLS_MIME_TYPES = (
    "application/vnd.apple.mpegurl",
    "application/x-mpegurl",
    "audio/mpegurl",
    "audio/x-mpegurl",
)
VIDEO_EXT_TO_MIME: Dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/mov",
    ".webm": "video/webm",
    ".avi": "video/avi",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpg",
    ".wmv": "video/wmv",
    ".flv": "video/x-flv",
    ".3gp": "video/3gpp",
    ".3gpp": "video/3gpp",
}
_KNOWN_IFRAME_VIDEO_HOSTS = {
    "open.spotify.com",
    "w.soundcloud.com",
    "player.vimeo.com",
    "player.twitch.tv",
    "clips.twitch.tv",
    "embed.music.apple.com",
    "embed.podcasts.apple.com",
    "coub.com",
    "geo.dailymotion.com",
    "kick.com",
    "bandcamp.com",
}
_NON_VIDEO_EMBED_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
    ".svg", ".ico", ".avif", ".pdf", ".html", ".htm",
)

# Size, count, duration, quota, cooldown, cache, and concurrency defaults (tuned for Pi 3 RAM)
INLINE_MEDIA_MAX_BYTES = 14 * 1024 * 1024  # Use Files API above 14 MB so base64 stays safely under 20 MB
MAX_AUDIO_FILE_SIZE = 20 * 1024 * 1024
MAX_VIDEO_FILE_SIZE = 25 * 1024 * 1024
MAX_STREAMED_VIDEO_FILE_SIZE = 100 * 1024 * 1024
MAX_VIDEOS_PER_REQUEST = 1
MAX_AUDIO_PER_REQUEST = 2
DEFAULT_LOCAL_VIDEO_MAX_DURATION = 180   # 3 min
DEFAULT_EXTERNAL_VIDEO_MAX_DURATION = 600  # 10 min
DEFAULT_AUDIO_MAX_DURATION = 600         # 10 min
DEFAULT_VIDEO_DAILY_LIMIT = 5
DEFAULT_AUDIO_DAILY_LIMIT = 15
DEFAULT_VIDEO_COOLDOWN_SECONDS = 60
DEFAULT_MEDIA_CACHE_TTL_SECONDS = 86400  # 24 hours
MAX_MEDIA_CACHE_ENTRIES = 50
MAX_CACHED_SUMMARY_CHARS = 2500
MAX_GLOBAL_CONCURRENT_MEDIA = 2

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
}
_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def normalize_video_mode(value: Any) -> str:
    """Normalizes a video processing mode into 'agentic', 'audio_only', 'transcript_only', or 'off'."""
    if value is None:
        return VIDEO_MODE_AGENTIC
    if isinstance(value, bool):
        return VIDEO_MODE_AGENTIC if value else VIDEO_MODE_OFF
    if isinstance(value, str):
        cleaned = value.strip().lower().replace("-", "_").replace(" ", "_")
        if cleaned in ("agentic", "default", "full", "smart", "auto"):
            return VIDEO_MODE_AGENTIC
        if cleaned in ("audio_only", "audioonly", "audio", "sound_only", "sound"):
            return VIDEO_MODE_AUDIO_ONLY
        if cleaned in ("transcript_only", "transcriptonly", "transcript", "text", "captions"):
            return VIDEO_MODE_TRANSCRIPT_ONLY
        if cleaned in ("off", "none", "disabled", "disable", "false", "0", "no"):
            return VIDEO_MODE_OFF
    return VIDEO_MODE_AGENTIC


def format_video_mode(mode: Any) -> str:
    """Returns a human-readable label for a video processing mode."""
    normalized = normalize_video_mode(mode)
    if normalized == VIDEO_MODE_AGENTIC:
        return "Agentic Mode"
    if normalized == VIDEO_MODE_AUDIO_ONLY:
        return "Audio-Only Mode"
    if normalized == VIDEO_MODE_TRANSCRIPT_ONLY:
        return "Transcript Only (Ultra Cost Saver)"
    return "Off (Disabled)"


_VIDEO_MODE_RANK: Dict[str, int] = {
    VIDEO_MODE_OFF: 0,
    VIDEO_MODE_TRANSCRIPT_ONLY: 1,
    VIDEO_MODE_AUDIO_ONLY: 2,
    VIDEO_MODE_AGENTIC: 3,
}


def resolve_downgraded_video_mode(
    current_mode: str,
    suggested_mode: Optional[str],
) -> Tuple[str, bool]:
    """
    Applies a downgrade-only video mode suggestion (agentic -> audio_only/transcript_only,
    or audio_only -> transcript_only). Never upgrades past current_mode and never switches to off.
    Returns (effective_mode, was_downgraded).
    """
    current = normalize_video_mode(current_mode)
    if current == VIDEO_MODE_OFF or not isinstance(suggested_mode, str) or not suggested_mode.strip():
        return current, False

    cleaned = suggested_mode.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in ("agentic", "default", "full", "smart", "auto"):
        suggested = VIDEO_MODE_AGENTIC
    elif cleaned in ("audio_only", "audioonly", "audio", "sound_only", "sound"):
        suggested = VIDEO_MODE_AUDIO_ONLY
    elif cleaned in ("transcript_only", "transcriptonly", "transcript", "text", "captions"):
        suggested = VIDEO_MODE_TRANSCRIPT_ONLY
    else:
        return current, False

    if _VIDEO_MODE_RANK[suggested] < _VIDEO_MODE_RANK[current]:
        return suggested, True
    return current, False


def format_duration(seconds: Optional[float]) -> str:
    """Formats a duration in seconds as M:SS or H:MM:SS."""
    if seconds is None:
        return "unknown"
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return "unknown"
    if total <= 0:
        return "0:00"
    if total < 3600:
        mins, secs = divmod(total, 60)
        return f"{mins}:{secs:02d}"
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours}:{mins:02d}:{secs:02d}"


def parse_iso8601_duration(iso_str: Optional[str]) -> Optional[float]:
    """Parses an ISO 8601 duration string like 'PT1H2M3S', 'PT45S', or 'P1DT2H' into seconds."""
    if not iso_str or not isinstance(iso_str, str):
        return None
    m = re.fullmatch(
        r"P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?",
        iso_str.strip().upper(),
    )
    if not m:
        return None
    days_s, hours_s, mins_s, secs_s = m.groups()
    if all(g is None for g in (days_s, hours_s, mins_s, secs_s)):
        return None
    total = 0.0
    if days_s:
        total += float(days_s) * 86400.0
    if hours_s:
        total += float(hours_s) * 3600.0
    if mins_s:
        total += float(mins_s) * 60.0
    if secs_s:
        total += float(secs_s)
    return total if total >= 0.0 else None


def parse_google_duration(dur_str: Optional[str]) -> Optional[float]:
    """Parses a Google protobuf duration string like '125s' or '125.5s' into float seconds."""
    if dur_str is None:
        return None
    if isinstance(dur_str, (int, float)) and not isinstance(dur_str, bool):
        val = float(dur_str)
        return val if val >= 0.0 else None
    if not isinstance(dur_str, str):
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*s\s*", dur_str, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    return val if val >= 0.0 else None


# ---------------------------------------------------------------------------
# Attachment & URL classification
# ---------------------------------------------------------------------------

def _get_attachment_fields(attachment: Any) -> Tuple[str, str]:
    if isinstance(attachment, dict):
        ct = attachment.get("content_type") or ""
        fn = attachment.get("filename") or ""
    else:
        ct = getattr(attachment, "content_type", "") or ""
        fn = getattr(attachment, "filename", "") or ""
    return (ct if isinstance(ct, str) else "").lower().strip(), (fn if isinstance(fn, str) else "").strip()


def is_audio_attachment(attachment: Any) -> bool:
    """Returns True if the attachment (discord.Attachment or dict) is a supported audio file."""
    ct, fn = _get_attachment_fields(attachment)
    base_ct = ct.split(";", 1)[0].strip()
    return base_ct.startswith("audio/") or fn.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS)


def is_video_attachment(attachment: Any) -> bool:
    """Returns True if the attachment (discord.Attachment or dict) is a supported video file."""
    ct, fn = _get_attachment_fields(attachment)
    base_ct = ct.split(";", 1)[0].strip()
    return base_ct.startswith("video/") or fn.lower().endswith(SUPPORTED_VIDEO_EXTENSIONS)


def _extract_path_ext(filename_or_url: str) -> str:
    if not filename_or_url:
        return ""
    clean = filename_or_url.split("?", 1)[0].split("#", 1)[0]
    _, ext = os.path.splitext(clean)
    return ext.lower()


def infer_audio_mime(content_type: str = "", filename_or_url: str = "") -> str:
    """Infers a Gemini-supported audio MIME type from Content-Type header and/or filename/URL."""
    base_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if base_ct.startswith("audio/"):
        if base_ct == "audio/x-wav":
            return "audio/wav"
        if base_ct == "audio/x-m4a":
            return "audio/m4a"
        if base_ct == "audio/x-flac":
            return "audio/flac"
        if base_ct == "audio/mp4":
            return "audio/m4a"
        return base_ct
    ext = _extract_path_ext(filename_or_url)
    return AUDIO_EXT_TO_MIME.get(ext, "audio/mp3")


def infer_video_mime(content_type: str = "", filename_or_url: str = "") -> str:
    """Infers a Gemini-supported video MIME type from Content-Type header and/or filename/URL."""
    base_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if base_ct.startswith("video/"):
        if base_ct == "video/quicktime":
            return "video/mov"
        if base_ct == "video/x-msvideo":
            return "video/avi"
        if base_ct == "video/x-ms-wmv":
            return "video/wmv"
        return base_ct
    ext = _extract_path_ext(filename_or_url)
    return VIDEO_EXT_TO_MIME.get(ext, "video/mp4")


def extract_youtube_video_id(url: str) -> Optional[str]:
    """
    Extracts and validates an 11-character YouTube video ID from common YouTube URL formats:
    watch?v=, youtu.be/, shorts/, embed/, live/ (including m./music./www. subdomains).
    """
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return None

    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    candidate: Optional[str] = None

    if host in ("youtu.be", "www.youtu.be"):
        segs = [s for s in path.split("/") if s]
        if segs:
            candidate = segs[0]
    elif host in _YOUTUBE_HOSTS:
        segs = [s for s in path.split("/") if s]
        if path == "/watch" or (segs and segs[0] == "watch"):
            qs = urllib.parse.parse_qs(parsed.query)
            v_list = qs.get("v")
            if v_list:
                candidate = v_list[0]
        elif len(segs) >= 2 and segs[0] in ("shorts", "embed", "live", "v"):
            candidate = segs[1]

    if candidate and _YOUTUBE_ID_RE.fullmatch(candidate):
        return candidate
    return None


def is_youtube_url(url: str) -> bool:
    """Returns True if url points to a valid YouTube video."""
    return extract_youtube_video_id(url) is not None


def canonicalize_youtube_url(url: str) -> Optional[str]:
    """Returns canonical https://www.youtube.com/watch?v={id} URL or None if not a YouTube video URL."""
    vid = extract_youtube_video_id(url)
    return f"https://www.youtube.com/watch?v={vid}" if vid else None


def is_direct_video_url(url: str) -> bool:
    """Returns True if url path ends with a supported video file extension."""
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    return parsed.path.lower().endswith(SUPPORTED_VIDEO_EXTENSIONS)


def is_direct_audio_url(url: str) -> bool:
    """Returns True if url path ends with a supported audio file extension."""
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    return parsed.path.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS)


def is_hls_playlist_url(url: str) -> bool:
    """Returns True if url path ends with a supported HLS playlist extension (.m3u8/.m3u)."""
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    return parsed.path.lower().endswith(SUPPORTED_HLS_EXTENSIONS)


def is_known_html_iframe_video_url(url: str) -> bool:
    """Returns True if url matches a known HTML iframe/player embed rather than a direct media stream."""
    if not url or not isinstance(url, str):
        return False
    if is_direct_video_url(url) or is_hls_playlist_url(url):
        return False
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if host in _KNOWN_IFRAME_VIDEO_HOSTS or host.endswith(".bandcamp.com"):
        return True
    if host in ("vimeo.com", "www.vimeo.com") and "/video/" in path:
        return True
    segs = [s for s in path.split("/") if s]
    if any(s in ("embed", "embeddedplayer") for s in segs):
        return True
    if path.startswith("/player/"):
        return True
    return False


def is_candidate_embed_video_url(url: str, embed_type: str = "") -> bool:
    """
    Returns True if a Discord embed.video URL is a candidate playable video stream
    (direct video file, HLS playlist, or extensionless social proxy such as d.fxtwitter.com),
    excluding gifv embeds, YouTube URLs, known HTML iframes, and non-video file extensions.
    """
    if (embed_type or "").strip().lower() == "gifv":
        return False
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if is_youtube_url(cleaned) or is_known_html_iframe_video_url(cleaned):
        return False
    if is_direct_video_url(cleaned) or is_hls_playlist_url(cleaned):
        return True
    if parsed.path.lower().endswith(_NON_VIDEO_EMBED_EXTENSIONS):
        return False
    return True


def parse_bluesky_video_url(url: str) -> Optional[Tuple[str, str]]:
    """
    Extracts (did, cid) from Bluesky video CDN/watch URLs:
    - https://video.bsky.app/watch/{did}/{cid}/...
    - https://video.cdn.bsky.app/hls/{did}/{cid}/...
    """
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip().strip("<>").rstrip(".,;:!?)")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    segs = [s for s in (parsed.path or "").split("/") if s]
    if host == "video.bsky.app" and len(segs) >= 3 and segs[0] == "watch":
        raw_did, raw_cid = segs[1], segs[2]
    elif host == "video.cdn.bsky.app" and len(segs) >= 3 and segs[0] == "hls":
        raw_did, raw_cid = segs[1], segs[2]
    else:
        return None
    did = urllib.parse.unquote(raw_did).strip()
    cid = urllib.parse.unquote(raw_cid).strip()
    if not did.startswith(("did:plc:", "did:web:")) or any(ch.isspace() or ch == "/" for ch in did):
        return None
    if len(cid) < 10 or not re.fullmatch(r"[A-Za-z0-9]+", cid):
        return None
    return (did, cid)


def video_mime_to_extension(mime_type: str) -> str:
    """Maps a video MIME type to a file extension (defaults to '.mp4')."""
    base_ct = (mime_type or "").split(";", 1)[0].strip().lower()
    mapping = {
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/mov": ".mov",
        "video/quicktime": ".mov",
        "video/avi": ".avi",
        "video/x-msvideo": ".avi",
        "video/mpeg": ".mpeg",
        "video/mpg": ".mpeg",
        "video/3gpp": ".3gp",
        "video/wmv": ".wmv",
        "video/x-ms-wmv": ".wmv",
        "video/x-flv": ".flv",
    }
    return mapping.get(base_ct, ".mp4")


def build_media_dedup_key(
    kind: str,
    *,
    youtube_id: Optional[str] = None,
    attachment_id: Optional[Any] = None,
    url: Optional[str] = None,
    filename: Optional[str] = None,
    size: Optional[int] = None,
) -> str:
    """Constructs a deterministic deduplication key for tracking already-processed media per channel."""
    prefix = (kind or "media").strip().lower()
    if youtube_id:
        return f"youtube:{youtube_id}"
    if attachment_id is not None and str(attachment_id).strip():
        return f"{prefix}:att:{attachment_id}"
    if url:
        clean_url = url.strip().split("#", 1)[0]
        yt_id = extract_youtube_video_id(clean_url)
        if yt_id:
            return f"youtube:{yt_id}"
        digest = hashlib.sha256(clean_url.encode("utf-8", errors="ignore")).hexdigest()[:16]
        return f"{prefix}:url:{digest}"
    meta = f"{filename or 'file'}:{size if size is not None else 0}"
    digest = hashlib.sha256(meta.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{prefix}:file:{digest}"


# ---------------------------------------------------------------------------
# Pure-Python container duration parsers (no mandatory external binaries)
# ---------------------------------------------------------------------------

def probe_mp4_duration(data: bytes) -> Optional[float]:
    """Parses ISO BMFF (MP4/MOV/M4V/M4A/3GP) moov -> mvhd box duration in seconds."""
    if not data or len(data) < 16:
        return None

    total_len = len(data)
    max_iterations = 2000
    iterations = 0

    def _walk(start: int, end: int, depth: int) -> Optional[float]:
        nonlocal iterations
        if depth > 4:
            return None
        pos = start
        while pos + 8 <= end and iterations < max_iterations:
            iterations += 1
            size32, box_type = struct.unpack_from(">I4s", data, pos)
            header_size = 8
            if size32 == 1:
                if pos + 16 > end:
                    return None
                box_size = struct.unpack_from(">Q", data, pos + 8)[0]
                header_size = 16
            elif size32 == 0:
                box_size = end - pos
            else:
                box_size = size32

            if box_size < header_size or pos + box_size > end:
                return None

            payload_start = pos + header_size
            box_end = pos + box_size

            if box_type == b"mvhd":
                payload_len = box_end - payload_start
                if payload_len < 20:
                    return None
                version = data[payload_start]
                if version == 0:
                    if payload_len < 20:
                        return None
                    timescale, duration = struct.unpack_from(">II", data, payload_start + 12)
                elif version == 1:
                    if payload_len < 32:
                        return None
                    timescale, duration = struct.unpack_from(">IQ", data, payload_start + 20)
                else:
                    return None
                if timescale > 0:
                    return float(duration) / float(timescale)
                return None

            if box_type == b"moov":
                found = _walk(payload_start, box_end, depth + 1)
                if found is not None:
                    return found

            pos = box_end
        return None

    return _walk(0, total_len, 0)


def _read_ebml_vint(data: bytes, pos: int, end: int, keep_marker: bool = False) -> Tuple[Optional[int], int]:
    if pos >= end:
        return None, pos
    first = data[pos]
    if first == 0:
        return None, pos
    length = 1
    mask = 0x80
    while length <= 8 and not (first & mask):
        length += 1
        mask >>= 1
    if length > 8 or pos + length > end:
        return None, pos
    val = first if keep_marker else (first & (mask - 1))
    for i in range(1, length):
        val = (val << 8) | data[pos + i]
    if not keep_marker and val == (1 << (7 * length)) - 1:
        # Unknown/indeterminate EBML size
        return -1, pos + length
    return val, pos + length


def probe_webm_duration(data: bytes) -> Optional[float]:
    """Parses EBML/Matroska (WebM/MKV) Segment -> Info -> TimestampScale & Duration."""
    if not data or len(data) < 16 or data[:4] != b"\x1a\x45\xdf\xa3":
        return None

    total_len = len(data)
    pos = 0
    # Skip EBML header element
    elem_id, p2 = _read_ebml_vint(data, pos, total_len, keep_marker=True)
    if elem_id != 0x1A45DFA3:
        return None
    ebml_size, p3 = _read_ebml_vint(data, p2, total_len, keep_marker=False)
    if ebml_size is None or ebml_size < 0:
        return None
    pos = p3 + ebml_size

    max_iterations = 500
    iters = 0
    while pos < total_len and iters < max_iterations:
        iters += 1
        elem_id, p2 = _read_ebml_vint(data, pos, total_len, keep_marker=True)
        if elem_id is None:
            return None
        elem_size, p3 = _read_ebml_vint(data, p2, total_len, keep_marker=False)
        if elem_size is None:
            return None
        elem_end = total_len if elem_size < 0 else min(total_len, p3 + elem_size)

        if elem_id == 0x18538067:  # Segment
            spos = p3
            siters = 0
            while spos < elem_end and siters < max_iterations:
                siters += 1
                sub_id, sp2 = _read_ebml_vint(data, spos, elem_end, keep_marker=True)
                if sub_id is None:
                    break
                sub_size, sp3 = _read_ebml_vint(data, sp2, elem_end, keep_marker=False)
                if sub_size is None:
                    break
                sub_end = elem_end if sub_size < 0 else min(elem_end, sp3 + sub_size)

                if sub_id == 0x1549A966:  # Info
                    ts_scale = 1_000_000  # default nanoseconds per tick (1ms)
                    raw_duration: Optional[float] = None
                    ipos = sp3
                    iiters = 0
                    while ipos < sub_end and iiters < 200:
                        iiters += 1
                        info_id, ip2 = _read_ebml_vint(data, ipos, sub_end, keep_marker=True)
                        if info_id is None:
                            break
                        info_size, ip3 = _read_ebml_vint(data, ip2, sub_end, keep_marker=False)
                        if info_size is None or info_size < 0:
                            break
                        info_end = min(sub_end, ip3 + info_size)
                        payload = data[ip3:info_end]
                        if info_id == 0x2AD7B1 and 1 <= len(payload) <= 8:  # TimestampScale
                            ts_scale = int.from_bytes(payload, "big")
                        elif info_id == 0x4489:  # Duration
                            if len(payload) == 4:
                                raw_duration = struct.unpack(">f", payload)[0]
                            elif len(payload) == 8:
                                raw_duration = struct.unpack(">d", payload)[0]
                        ipos = info_end
                    if raw_duration is not None and raw_duration >= 0.0 and ts_scale > 0:
                        return (raw_duration * float(ts_scale)) / 1_000_000_000.0
                    return None

                if sub_size < 0:
                    break
                spos = sub_end
            return None

        if elem_size < 0:
            return None
        pos = elem_end
    return None


def probe_avi_duration(data: bytes) -> Optional[float]:
    """Parses RIFF AVI main header (avih) to compute duration in seconds."""
    if not data or len(data) < 48 or data[:4] != b"RIFF" or data[8:12] != b"AVI ":
        return None
    idx = data.find(b"avih", 12, min(len(data), 4096))
    if idx < 0 or idx + 28 > len(data):
        return None
    chunk_size = struct.unpack_from("<I", data, idx + 4)[0]
    if chunk_size < 20 or idx + 8 + 20 > len(data):
        return None
    microsec_per_frame = struct.unpack_from("<I", data, idx + 8)[0]
    total_frames = struct.unpack_from("<I", data, idx + 24)[0]
    if microsec_per_frame > 0 and total_frames > 0:
        return (float(microsec_per_frame) * float(total_frames)) / 1_000_000.0
    return None


def probe_wav_duration(data: bytes) -> Optional[float]:
    """Parses WAV duration via stdlib wave module."""
    if not data or len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0 and frames >= 0:
                return float(frames) / float(rate)
    except Exception:
        return None
    return None


def probe_flac_duration(data: bytes) -> Optional[float]:
    """Parses FLAC STREAMINFO block for sample rate and total samples."""
    if not data or len(data) < 42 or data[:4] != b"fLaC":
        return None
    block_header = data[4]
    block_type = block_header & 0x7F
    block_len = int.from_bytes(data[5:8], "big")
    if block_type != 0 or block_len < 34 or 8 + 34 > len(data):
        return None
    # STREAMINFO bytes 10..17 (8 bytes = 64 bits):
    # 20 bits sample_rate | 3 bits channels-1 | 5 bits bps-1 | 36 bits total_samples
    packed = int.from_bytes(data[8 + 10:8 + 18], "big")
    sample_rate = (packed >> 44) & 0xFFFFF
    total_samples = packed & ((1 << 36) - 1)
    if sample_rate > 0 and total_samples > 0:
        return float(total_samples) / float(sample_rate)
    return None


def probe_ogg_duration(data: bytes) -> Optional[float]:
    """Parses OGG (Opus or Vorbis) header and trailing OggS page granule position."""
    if not data or len(data) < 36 or data[:4] != b"OggS":
        return None

    sample_rate = 0
    pre_skip = 0
    opus_idx = data.find(b"OpusHead", 0, min(len(data), 4096))
    if opus_idx >= 0 and opus_idx + 12 <= len(data):
        sample_rate = 48000
        pre_skip = struct.unpack_from("<H", data, opus_idx + 10)[0]
    else:
        vorbis_idx = data.find(b"\x01vorbis", 0, min(len(data), 4096))
        if vorbis_idx >= 0 and vorbis_idx + 16 <= len(data):
            sample_rate = struct.unpack_from("<I", data, vorbis_idx + 12)[0]

    if sample_rate <= 0:
        return None

    search_start = max(0, len(data) - 65536)
    pos = len(data)
    while pos > search_start:
        idx = data.rfind(b"OggS", search_start, pos)
        if idx < 0:
            break
        if idx + 14 <= len(data):
            version = data[idx + 4]
            granule = struct.unpack_from("<q", data, idx + 6)[0]
            if version == 0 and granule > 0:
                adjusted = max(0, granule - pre_skip)
                return float(adjusted) / float(sample_rate)
        pos = idx
    return None


_MPEG1_L3_BITRATES = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
_MPEG2_L3_BITRATES = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0]
_MPEG1_SRATES = [44100, 48000, 32000, 0]
_MPEG2_SRATES = [22050, 24000, 16000, 0]
_MPEG25_SRATES = [11025, 12000, 8000, 0]


def probe_mp3_duration(data: bytes) -> Optional[float]:
    """Parses MP3 duration using Xing/Info/VBRI header if present, otherwise CBR bitrate estimate."""
    if not data or len(data) < 4:
        return None

    total_len = len(data)
    offset = 0
    if data[:3] == b"ID3" and total_len >= 10:
        tag_size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        offset = 10 + tag_size
        if data[5] & 0x10:  # Footer present
            offset += 10
    if offset >= total_len - 4:
        return None

    # Strip trailing ID3v1 tag length from audio payload estimate
    end_offset = total_len - 128 if (total_len >= 128 and data[-128:-125] == b"TAG") else total_len
    scan_limit = min(end_offset - 4, offset + 65536)

    pos = offset
    while pos <= scan_limit:
        if data[pos] == 0xFF and (data[pos + 1] & 0xE0) == 0xE0:
            hdr = struct.unpack_from(">I", data, pos)[0]
            version_bits = (hdr >> 19) & 0x3   # 3=MPEG1, 2=MPEG2, 0=MPEG2.5
            layer_bits = (hdr >> 17) & 0x3     # 1=Layer III
            bitrate_idx = (hdr >> 12) & 0xF
            srate_idx = (hdr >> 10) & 0x3
            channel_mode = (hdr >> 6) & 0x3    # 3=mono

            if version_bits != 1 and layer_bits == 1 and 0 < bitrate_idx < 15 and srate_idx < 3:
                if version_bits == 3:
                    sample_rate = _MPEG1_SRATES[srate_idx]
                    bitrate_kbps = _MPEG1_L3_BITRATES[bitrate_idx]
                    samples_per_frame = 1152
                    xing_offset = 17 if channel_mode == 3 else 32
                else:
                    sample_rate = _MPEG2_SRATES[srate_idx] if version_bits == 2 else _MPEG25_SRATES[srate_idx]
                    bitrate_kbps = _MPEG2_L3_BITRATES[bitrate_idx]
                    samples_per_frame = 576
                    xing_offset = 9 if channel_mode == 3 else 17

                if sample_rate > 0 and bitrate_kbps > 0:
                    # Check Xing / Info VBR header
                    x_pos = pos + 4 + xing_offset
                    if x_pos + 12 <= total_len and data[x_pos:x_pos + 4] in (b"Xing", b"Info"):
                        flags = struct.unpack_from(">I", data, x_pos + 4)[0]
                        if flags & 0x1:
                            frame_count = struct.unpack_from(">I", data, x_pos + 8)[0]
                            if frame_count > 0:
                                return (float(frame_count) * float(samples_per_frame)) / float(sample_rate)

                    # Check VBRI header (always at offset 32 after 4-byte frame header)
                    v_pos = pos + 4 + 32
                    if v_pos + 18 <= total_len and data[v_pos:v_pos + 4] == b"VBRI":
                        frame_count = struct.unpack_from(">I", data, v_pos + 14)[0]
                        if frame_count > 0:
                            return (float(frame_count) * float(samples_per_frame)) / float(sample_rate)

                    # Fallback: CBR estimate
                    audio_bytes = max(0, end_offset - pos)
                    if audio_bytes > 0:
                        return (float(audio_bytes) * 8.0) / (float(bitrate_kbps) * 1000.0)
        pos += 1
    return None


def probe_media_duration_bytes(data: bytes, mime_type: str = "", filename: str = "") -> Optional[float]:
    """Dispatches pure-Python duration probing by extension, MIME type, and magic bytes."""
    if not data:
        return None
    ext = _extract_path_ext(filename)
    mt = (mime_type or "").split(";", 1)[0].strip().lower()

    # Try format-specific parser first
    candidates = []
    if ext in (".mp4", ".m4v", ".mov", ".m4a", ".3gp", ".3gpp") or mt in (
        "video/mp4", "video/mov", "video/quicktime", "video/3gpp", "audio/m4a", "audio/mp4"
    ):
        candidates.append(probe_mp4_duration)
    if ext in (".webm", ".weba", ".mkv") or mt in ("video/webm", "audio/webm"):
        candidates.append(probe_webm_duration)
    if ext == ".avi" or mt in ("video/avi", "video/x-msvideo"):
        candidates.append(probe_avi_duration)
    if ext == ".wav" or mt in ("audio/wav", "audio/x-wav"):
        candidates.append(probe_wav_duration)
    if ext == ".flac" or mt in ("audio/flac", "audio/x-flac"):
        candidates.append(probe_flac_duration)
    if ext in (".ogg", ".opus") or mt in ("audio/ogg", "audio/opus"):
        candidates.append(probe_ogg_duration)
    if ext in (".mp3", ".mpga") or mt in ("audio/mp3", "audio/mpeg"):
        candidates.append(probe_mp3_duration)

    for fn in candidates:
        dur = fn(data)
        if dur is not None and dur > 0:
            return dur

    # Magic-byte fallback
    if len(data) >= 12 and data[:4] == b"RIFF":
        if data[8:12] == b"WAVE":
            dur = probe_wav_duration(data)
            if dur is not None and dur > 0:
                return dur
        elif data[8:12] == b"AVI ":
            dur = probe_avi_duration(data)
            if dur is not None and dur > 0:
                return dur
    if len(data) >= 4 and data[:4] == b"\x1a\x45\xdf\xa3":
        dur = probe_webm_duration(data)
        if dur is not None and dur > 0:
            return dur
    if len(data) >= 4 and data[:4] == b"fLaC":
        dur = probe_flac_duration(data)
        if dur is not None and dur > 0:
            return dur
    if len(data) >= 4 and data[:4] == b"OggS":
        dur = probe_ogg_duration(data)
        if dur is not None and dur > 0:
            return dur
    if len(data) >= 12 and data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide"):
        dur = probe_mp4_duration(data)
        if dur is not None and dur > 0:
            return dur
    return None


async def probe_local_media_duration(
    data: bytes,
    mime_type: str = "",
    filename: str = "",
    attachment_duration: Optional[float] = None,
) -> Optional[float]:
    """
    Determines duration in seconds for a local media payload using pure-Python
    in-memory container parsing (zero subprocesses, zero temp disk writes).
    Checks Discord attachment_duration first, then pure-Python container parsers.
    """
    if isinstance(attachment_duration, (int, float)) and not isinstance(attachment_duration, bool):
        if attachment_duration > 0:
            return float(attachment_duration)

    return probe_media_duration_bytes(data, mime_type=mime_type, filename=filename)


# ---------------------------------------------------------------------------
# YouTube metadata & duration probing
# ---------------------------------------------------------------------------

def _extract_yt_player_response_json(html: str) -> Optional[Dict[str, Any]]:
    """Extracts ytInitialPlayerResponse JSON object from a YouTube watch page HTML."""
    marker = "ytInitialPlayerResponse"
    idx = html.find(marker)
    while idx >= 0:
        eq_idx = html.find("=", idx)
        if eq_idx < 0:
            break
        brace_idx = html.find("{", eq_idx)
        if brace_idx < 0 or brace_idx - eq_idx > 16:
            idx = html.find(marker, idx + len(marker))
            continue
        try:
            decoder = json.JSONDecoder()
            obj, _ = decoder.raw_decode(html, brace_idx)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        idx = html.find(marker, idx + len(marker))
    return None


def _parse_youtube_html_metadata(html: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Populates a YouTube metadata result dict from watch page HTML."""
    result["metadata_source"] = "html"
    player = _extract_yt_player_response_json(html)
    if isinstance(player, dict):
        playability = player.get("playabilityStatus") if isinstance(player.get("playabilityStatus"), dict) else {}
        status = str(playability.get("status") or "").upper()
        reason = str(playability.get("reason") or "").strip()

        video_details = player.get("videoDetails") if isinstance(player.get("videoDetails"), dict) else {}
        title = video_details.get("title")
        if isinstance(title, str) and title.strip():
            result["title"] = title.strip()

        raw_len = video_details.get("lengthSeconds")
        duration_sec: Optional[float] = None
        if raw_len is not None:
            try:
                parsed_len = float(raw_len)
                if parsed_len >= 0:
                    duration_sec = parsed_len
            except (TypeError, ValueError):
                pass
        if duration_sec is not None and duration_sec > 0:
            result["duration_seconds"] = duration_sec

        micro = (
            player.get("microformat", {}).get("playerMicroformatRenderer", {})
            if isinstance(player.get("microformat"), dict)
            else {}
        )
        if not isinstance(micro, dict):
            micro = {}

        author = video_details.get("author") or micro.get("ownerChannelName")
        if isinstance(author, str) and author.strip():
            result["channel_title"] = author.strip()

        raw_desc = video_details.get("shortDescription")
        if not (isinstance(raw_desc, str) and raw_desc.strip()):
            micro_desc = micro.get("description")
            if isinstance(micro_desc, dict):
                raw_desc = micro_desc.get("simpleText")
            elif isinstance(micro_desc, str):
                raw_desc = micro_desc
        if isinstance(raw_desc, str) and raw_desc.strip():
            result["description"] = raw_desc.strip()[:2000]

        raw_keywords = video_details.get("keywords")
        if isinstance(raw_keywords, list):
            result["tags"] = [str(k).strip() for k in raw_keywords if isinstance(k, str) and k.strip()][:15]

        if micro.get("isUnlisted") is True:
            result["privacy_status"] = "unlisted"
            result["is_unlisted"] = True

        live_details = micro.get("liveBroadcastDetails") if isinstance(micro.get("liveBroadcastDetails"), dict) else {}

        is_live_flag = bool(video_details.get("isLive"))
        is_live_now = bool(live_details.get("isLiveNow"))
        is_live_content = bool(video_details.get("isLiveContent"))

        if status == "LIVE_STREAM_OFFLINE":
            result["is_live"] = True
        elif is_live_flag or is_live_now:
            result["is_live"] = True
        elif is_live_content and (duration_sec is None or duration_sec == 0):
            result["is_live"] = True

        if status in ("LOGIN_REQUIRED", "ERROR", "UNPLAYABLE"):
            result["is_private_or_unavailable"] = True
            reason_lower = reason.lower()
            if status == "LOGIN_REQUIRED":
                result["requires_sign_in"] = True
                if (
                    any(
                        k in reason_lower
                        for k in ("confirm your age", "age-restricted", "age restricted", "inappropriate for some users", "mature")
                    )
                    or "age" in reason_lower
                ):
                    result["is_age_restricted"] = True
                    result["unavailable_reason"] = "age_restricted"
                elif (
                    "not a bot" in reason_lower
                    or "confirm you're not a bot" in reason_lower
                    or "confirm you\u2019re not a bot" in reason_lower
                ):
                    result["unavailable_reason"] = "bot_check"
                elif "private" in reason_lower:
                    result["unavailable_reason"] = "private"
                else:
                    result["unavailable_reason"] = "sign_in_required"
            else:
                if "private" in reason_lower:
                    result["unavailable_reason"] = "private"
                elif any(k in reason_lower for k in ("deleted", "removed", "no longer available", "unavailable")):
                    result["unavailable_reason"] = "deleted"
                else:
                    result["unavailable_reason"] = "unavailable"
            if reason and not result.get("error"):
                result["error"] = reason

        if result["duration_seconds"] is None and micro.get("lengthSeconds") is not None:
            try:
                mlen = float(micro["lengthSeconds"])
                if mlen > 0:
                    result["duration_seconds"] = mlen
            except (TypeError, ValueError):
                pass

    # Regex/meta tag fallbacks
    if result["duration_seconds"] is None:
        m_iso = re.search(r'<meta[^>]+itemprop=["\']duration["\'][^>]+content=["\']([^"\']+)["\']', html, re.IGNORECASE)
        if m_iso:
            parsed_iso = parse_iso8601_duration(m_iso.group(1))
            if parsed_iso is not None and parsed_iso > 0:
                result["duration_seconds"] = parsed_iso

    if not result.get("title"):
        for pat in (
            r'<meta[^>]+name=["\']title["\'][^>]+content=["\']([^"\']+)["\']',
            r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
        ):
            m_title = re.search(pat, html, re.IGNORECASE)
            if m_title:
                cand_title = _html.unescape(m_title.group(1)).strip()
                if cand_title and cand_title.lower() not in ("youtube", "- youtube"):
                    result["title"] = cand_title
                    break

    if not result.get("description"):
        for pat in (
            r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']',
            r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)["\']',
        ):
            m_desc = re.search(pat, html, re.IGNORECASE)
            if m_desc:
                cand_desc = _html.unescape(m_desc.group(1)).strip()
                if cand_desc and "enjoy the videos and music you love" not in cand_desc.lower():
                    result["description"] = cand_desc[:2000]
                    break

    if not result["is_live"]:
        m_live = re.search(
            r'<meta[^>]+itemprop=["\']isLiveBroadcast["\'][^>]+content=["\']true["\']',
            html,
            re.IGNORECASE,
        )
        if m_live and (result["duration_seconds"] is None or result["duration_seconds"] == 0):
            result["is_live"] = True

    return result


async def probe_youtube_metadata(
    url: str,
    timeout: float = 10.0,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Probes YouTube video metadata (title, channel, description, tags, duration_seconds,
    is_live, is_private_or_unavailable, is_age_restricted, is_unlisted, unavailable_reason)
    without downloading the video stream.
    """
    video_id = extract_youtube_video_id(url)
    canonical = f"https://www.youtube.com/watch?v={video_id}" if video_id else None
    result: Dict[str, Any] = {
        "video_id": video_id,
        "canonical_url": canonical,
        "title": None,
        "channel_title": None,
        "description": None,
        "tags": [],
        "duration_seconds": None,
        "privacy_status": None,
        "is_live": False,
        "is_private_or_unavailable": False,
        "is_age_restricted": False,
        "is_unlisted": False,
        "requires_sign_in": False,
        "unavailable_reason": None,
        "metadata_source": None,
        "error": None,
    }
    if not video_id or not canonical:
        result["error"] = "Invalid YouTube URL."
        return result

    if aiohttp is None:
        result["error"] = "aiohttp is not installed."
        return result

    yt_api_key = (api_key.strip() if isinstance(api_key, str) else "") or os.getenv("YOUTUBE_API_KEY", "").strip()
    if yt_api_key:
        api_url = (
            "https://www.googleapis.com/youtube/v3/videos"
            f"?part=contentDetails,snippet,liveStreamingDetails,status&id={video_id}&key={urllib.parse.quote(yt_api_key)}"
        )
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.get(api_url) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        items = data.get("items") if isinstance(data, dict) else None
                        if isinstance(items, list) and items:
                            item = items[0]
                            snippet = item.get("snippet") or {}
                            details = item.get("contentDetails") or {}
                            live_info = item.get("liveStreamingDetails") or {}
                            vid_status = item.get("status") or {}
                            result["metadata_source"] = "youtube_api"
                            raw_title = snippet.get("title")
                            if isinstance(raw_title, str) and raw_title.strip():
                                result["title"] = raw_title.strip()
                            raw_ch = snippet.get("channelTitle")
                            if isinstance(raw_ch, str) and raw_ch.strip():
                                result["channel_title"] = raw_ch.strip()
                            raw_desc = snippet.get("description")
                            if isinstance(raw_desc, str) and raw_desc.strip():
                                result["description"] = raw_desc.strip()[:2000]
                            raw_tags = snippet.get("tags")
                            if isinstance(raw_tags, list):
                                result["tags"] = [str(t).strip() for t in raw_tags if isinstance(t, str) and t.strip()][:15]
                            dur = parse_iso8601_duration(details.get("duration"))
                            if dur is not None and dur > 0:
                                result["duration_seconds"] = dur
                            content_rating = details.get("contentRating")
                            if isinstance(content_rating, dict) and content_rating.get("ytRating") == "ytAgeRestricted":
                                result["is_age_restricted"] = True
                                result["requires_sign_in"] = True
                            privacy = str(vid_status.get("privacyStatus") or "").strip().lower()
                            if privacy:
                                result["privacy_status"] = privacy
                            if privacy == "unlisted":
                                result["is_unlisted"] = True
                                result["unavailable_reason"] = "unlisted"
                            elif privacy == "private":
                                result["is_private_or_unavailable"] = True
                                result["unavailable_reason"] = "private"
                                result["error"] = "This video is private."
                            b_content = str(snippet.get("liveBroadcastContent") or "").lower()
                            if b_content in ("live", "upcoming"):
                                result["is_live"] = True
                            elif live_info.get("actualStartTime") and not live_info.get("actualEndTime"):
                                result["is_live"] = True
                            if (
                                result["duration_seconds"] is not None
                                or result["is_live"]
                                or result["is_private_or_unavailable"]
                                or result["is_unlisted"]
                            ):
                                return result
                        elif isinstance(items, list) and len(items) == 0:
                            result["metadata_source"] = "youtube_api"
                            result["is_private_or_unavailable"] = True
                            result["unavailable_reason"] = "private"
                            result["error"] = "Video is private, deleted, or unavailable."
                            return result
                    else:
                        result["error"] = f"YouTube API returned HTTP {resp.status}."
        except Exception as exc:
            result["error"] = f"YouTube API lookup failed: {exc}"

    # Default path: watch page HTML probe
    watch_url = f"{canonical}&hl=en"
    headers = {
        "User-Agent": _BROWSER_UA,
        "Accept-Language": "en-US,en;q=0.9",
        "Cookie": "CONSENT=YES+cb; SOCS=CAI",
    }
    try:
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.get(watch_url, allow_redirects=True) as resp:
                if resp.status == 200:
                    html = await resp.text(errors="ignore")
                    _parse_youtube_html_metadata(html, result)
                elif resp.status in (403, 404, 410):
                    result["is_private_or_unavailable"] = True
                    result["unavailable_reason"] = "private" if resp.status == 403 else "deleted"
                    result["error"] = f"YouTube returned HTTP {resp.status}."
                else:
                    result["error"] = f"YouTube returned HTTP {resp.status}."
    except Exception as exc:
        if not result.get("error"):
            result["error"] = str(exc)

    return result


def format_youtube_public_metadata(meta: Dict[str, Any]) -> str:
    """Formats public YouTube metadata into a concise text block for metadata-only fallbacks."""
    if not isinstance(meta, dict):
        return ""
    title = str(meta.get("title") or "").strip()
    description = str(meta.get("description") or "").strip()
    if not title and not description:
        return ""

    lines: List[str] = []
    if title:
        lines.append(f"Title: {title}")
    channel = str(meta.get("channel_title") or "").strip()
    if channel:
        lines.append(f"Channel: {channel}")
    dur = meta.get("duration_seconds")
    if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur > 0:
        lines.append(f"Duration: {format_duration(float(dur))}")
    if meta.get("is_age_restricted"):
        lines.append("Content Rating: Age-Restricted (18+ / sign-in required on YouTube)")
    if meta.get("is_unlisted"):
        lines.append("Visibility: Unlisted")
    tags = meta.get("tags")
    if isinstance(tags, list) and tags:
        clean_tags = [str(t).strip() for t in tags[:15] if isinstance(t, str) and t.strip()]
        if clean_tags:
            lines.append(f"Tags: {', '.join(clean_tags)}")
    if description:
        lines.append(f"Description:\n{description[:1600]}")
    canon_url = str(meta.get("canonical_url") or "").strip()
    if canon_url:
        lines.append(f"URL: {canon_url}")

    block = "\n".join(lines)
    if len(block) > 2400:
        block = block[:2397] + "..."
    return block


# ---------------------------------------------------------------------------
# Pure-Python timestamp clip parser (for startOffset / endOffset clipping)
# ---------------------------------------------------------------------------

_TS_COLON_PATTERN = r"\d{1,2}:\d{2}(?::\d{2})?"
_TS_UNIT_PATTERN = r"(?:\d+\s*h(?:ours?|rs?)?\s*(?:\d+\s*m(?:in(?:ute)?s?)?\s*)?(?:\d+\s*s(?:ec(?:ond)?s?)?)?|\d+\s*m(?:in(?:ute)?s?)?\s*(?:\d+\s*s(?:ec(?:ond)?s?)?)?|\d+\s*s(?:ec(?:ond)?s?)?)"
_TS_TOKEN_PATTERN = rf"(?:{_TS_COLON_PATTERN}|{_TS_UNIT_PATTERN})"
_AMPM_LOOKAHEAD = r"(?!\s*(?:a\.?m\.?|p\.?m\.?)\b)"
_URL_STRIP_RE = re.compile(r'https?://[^\s<>"\'`]+', re.IGNORECASE)

_TS_RANGE_RE = re.compile(
    rf"(?<!\w)(?:from\s+|between\s+)?(?P<start>{_TS_TOKEN_PATTERN}){_AMPM_LOOKAHEAD}"
    rf"\s*(?:to|until|through|and|-|–|—)\s*"
    rf"(?P<end>{_TS_TOKEN_PATTERN}){_AMPM_LOOKAHEAD}(?!\w)",
    re.IGNORECASE,
)

_TS_REL_EDGE_RE = re.compile(
    r"\b(?P<edge>first|last)\s+(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)\b",
    re.IGNORECASE,
)

_TS_SINGLE_PREFIX_RE = re.compile(
    rf"(?:\b(?:at|around|about|near|timestamp|mark)\s+(?:the\s+)?|@\s*)"
    rf"(?P<ts>{_TS_TOKEN_PATTERN}){_AMPM_LOOKAHEAD}(?!\w)",
    re.IGNORECASE,
)

_TS_SINGLE_SUFFIX_RE = re.compile(
    rf"(?<!\w)(?P<ts>{_TS_TOKEN_PATTERN}){_AMPM_LOOKAHEAD}\s*(?:mark|timestamp)\b",
    re.IGNORECASE,
)


def _parse_ts_token_to_seconds(token: str) -> Optional[int]:
    """Parses HH:MM:SS, MM:SS, or XhYmZs/XmYs/Xs into non-negative whole seconds."""
    if not token or not isinstance(token, str):
        return None
    clean = token.strip().lower()
    if ":" in clean:
        parts = clean.split(":")
        try:
            nums = [int(p) for p in parts]
        except ValueError:
            return None
        if len(nums) == 2:
            mins, secs = nums
            if mins < 0 or secs < 0 or secs >= 60:
                return None
            return mins * 60 + secs
        if len(nums) == 3:
            hours, mins, secs = nums
            if hours < 0 or mins < 0 or secs < 0 or mins >= 60 or secs >= 60:
                return None
            return hours * 3600 + mins * 60 + secs
        return None

    m = re.fullmatch(
        r"(?:(\d+)\s*h(?:ours?|rs?)?\s*)?(?:(\d+)\s*m(?:in(?:ute)?s?)?\s*)?(?:(\d+)\s*s(?:ec(?:ond)?s?)?)?",
        clean,
    )
    if not m:
        return None
    h_s, m_s, s_s = m.groups()
    if h_s is None and m_s is None and s_s is None:
        return None
    total = 0
    if h_s:
        total += int(h_s) * 3600
    if m_s:
        total += int(m_s) * 60
    if s_s:
        total += int(s_s)
    return total if total >= 0 else None


def _unit_to_seconds(num_str: str, unit_str: str) -> Optional[int]:
    try:
        num = float(num_str)
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    u = unit_str.strip().lower()
    if u.startswith("h"):
        return int(round(num * 3600.0))
    if u.startswith("m"):
        return int(round(num * 60.0))
    if u.startswith("s"):
        return int(round(num))
    return None


def parse_timestamp_clip(
    prompt: str,
    total_duration: Optional[float] = None,
    default_window_radius: int = 60,
) -> Optional[Tuple[int, int]]:
    """
    Extracts a (start_seconds, end_seconds) clipping interval from a user prompt.
    Supports explicit ranges ('12:00-14:30', 'from 1:00 to 2:30'), relative edges
    ('first 2 minutes', 'last 90 seconds'), and contextual single timestamps
    ('at 12:30', 'around 2m30s', '05:10 mark').
    Returns None if no valid sub-clip is found or if start >= total_duration.
    """
    if not prompt or not isinstance(prompt, str):
        return None
    cleaned = _URL_STRIP_RE.sub(" ", prompt)
    if not cleaned.strip():
        return None

    start_s: Optional[int] = None
    end_s: Optional[int] = None

    # 1. Explicit range
    for m_range in _TS_RANGE_RE.finditer(cleaned):
        raw_start = m_range.group("start")
        raw_end = m_range.group("end")
        # Require colon or explicit unit suffix on both endpoints
        s_val = _parse_ts_token_to_seconds(raw_start)
        e_val = _parse_ts_token_to_seconds(raw_end)
        if s_val is not None and e_val is not None:
            if e_val <= s_val:
                return None
            start_s, end_s = s_val, e_val
            break

    # 2. Relative edges ('first N minutes', 'last N seconds')
    if start_s is None:
        m_edge = _TS_REL_EDGE_RE.search(cleaned)
        if m_edge:
            dur = _unit_to_seconds(m_edge.group("num"), m_edge.group("unit"))
            if dur and dur > 0:
                edge = m_edge.group("edge").lower()
                if edge == "first":
                    start_s, end_s = 0, dur
                elif edge == "last" and total_duration is not None and total_duration > 0:
                    tot_int = int(math.ceil(float(total_duration)))
                    start_s, end_s = max(0, tot_int - dur), tot_int

    # 3. Single timestamp with context ('at 12:30', 'around 5m', '02:15 mark')
    if start_s is None:
        m_single = _TS_SINGLE_PREFIX_RE.search(cleaned) or _TS_SINGLE_SUFFIX_RE.search(cleaned)
        if m_single:
            t_val = _parse_ts_token_to_seconds(m_single.group("ts"))
            if t_val is not None:
                radius = max(1, int(default_window_radius))
                start_s = max(0, t_val - radius)
                end_s = t_val + radius

    if start_s is None or end_s is None or end_s <= start_s or start_s < 0:
        return None

    if total_duration is not None and total_duration > 0:
        tot_float = float(total_duration)
        if start_s >= tot_float:
            return None
        tot_ceil = int(math.ceil(tot_float))
        end_s = min(tot_ceil, int(end_s))
        if start_s == 0 and end_s >= int(tot_float):
            return None

    if end_s <= start_s:
        return None
    return (int(start_s), int(end_s))


# ---------------------------------------------------------------------------
# Pure-Python HLS playlist probing, fMP4 assembly, and Bluesky PDS resolution
# ---------------------------------------------------------------------------

def _parse_hls_attr_list(raw_attrs: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for m in re.finditer(r'([A-Za-z0-9-]+)=("([^"]*)"|[^,]*)', raw_attrs or ""):
        key = m.group(1).upper()
        val = m.group(3) if m.group(3) is not None else m.group(2)
        attrs[key] = val.strip()
    return attrs


def parse_hls_master_variants(m3u8_text: str, base_url: str) -> List[Dict[str, Any]]:
    """Parses #EXT-X-STREAM-INF variants from an HLS master playlist, sorted lowest bandwidth first."""
    variants: List[Dict[str, Any]] = []
    if not m3u8_text or not isinstance(m3u8_text, str):
        return variants

    pending_attrs: Optional[Dict[str, str]] = None
    for raw_line in m3u8_text.splitlines():
        line = raw_line.strip().lstrip("\ufeff")
        if not line:
            continue
        if line.startswith("#EXT-X-STREAM-INF:"):
            pending_attrs = _parse_hls_attr_list(line.split(":", 1)[1])
            continue
        if line.startswith("#"):
            continue
        if pending_attrs is not None:
            raw_bw = pending_attrs.get("BANDWIDTH") or pending_attrs.get("AVERAGE-BANDWIDTH") or "0"
            try:
                bw = int(raw_bw)
            except ValueError:
                bw = 0
            try:
                avg_bw = int(pending_attrs.get("AVERAGE-BANDWIDTH", "0"))
            except ValueError:
                avg_bw = bw
            variants.append({
                "url": urllib.parse.urljoin(base_url, line),
                "bandwidth": bw,
                "average_bandwidth": avg_bw,
                "resolution": pending_attrs.get("RESOLUTION", ""),
                "codecs": pending_attrs.get("CODECS", ""),
            })
            pending_attrs = None

    variants.sort(key=lambda v: (v["bandwidth"] if v["bandwidth"] > 0 else float("inf")))
    return variants


def parse_hls_media_playlist(m3u8_text: str, base_url: str) -> Dict[str, Any]:
    """Parses an HLS media playlist into VOD/live state, duration, encryption, and segment URLs."""
    total_extinf = 0.0
    extinf_count = 0
    has_endlist = False
    playlist_type = ""
    init_segment_url: Optional[str] = None
    is_encrypted = False
    segment_urls: List[str] = []

    for raw_line in (m3u8_text or "").splitlines():
        line = raw_line.strip().lstrip("\ufeff")
        if not line:
            continue
        upper = line.upper()
        if upper == "#EXT-X-ENDLIST":
            has_endlist = True
        elif upper.startswith("#EXT-X-PLAYLIST-TYPE:"):
            playlist_type = line.split(":", 1)[1].strip().upper()
        elif upper.startswith("#EXT-X-MAP:"):
            attrs = _parse_hls_attr_list(line.split(":", 1)[1])
            map_uri = attrs.get("URI")
            if map_uri:
                init_segment_url = urllib.parse.urljoin(base_url, map_uri)
        elif upper.startswith("#EXT-X-KEY:"):
            attrs = _parse_hls_attr_list(line.split(":", 1)[1])
            method = (attrs.get("METHOD") or "").upper()
            if method and method != "NONE":
                is_encrypted = True
        elif upper.startswith("#EXTINF:"):
            dur_part = line.split(":", 1)[1].split(",", 1)[0].strip()
            try:
                dur_val = float(dur_part)
                if dur_val >= 0 and math.isfinite(dur_val):
                    total_extinf += dur_val
                    extinf_count += 1
            except ValueError:
                pass
        elif not line.startswith("#"):
            segment_urls.append(urllib.parse.urljoin(base_url, line))

    is_vod = has_endlist or playlist_type == "VOD"
    is_live = not is_vod
    duration_seconds = round(total_extinf, 3) if extinf_count > 0 else None
    is_fmp4 = bool(init_segment_url) or (
        bool(segment_urls)
        and all(_extract_path_ext(u) in (".m4s", ".mp4", ".m4v") for u in segment_urls)
    )
    return {
        "is_vod": is_vod,
        "is_live": is_live,
        "is_encrypted": is_encrypted,
        "duration_seconds": duration_seconds,
        "init_segment_url": init_segment_url,
        "segment_urls": segment_urls,
        "is_fmp4": is_fmp4,
    }


async def _fetch_hls_text(session: Any, url: str, max_bytes: int = 1024 * 1024) -> Tuple[Optional[str], str, Optional[str]]:
    async with session.get(url, allow_redirects=True) as resp:
        if resp.status != 200:
            return None, str(getattr(resp, "url", url)), f"HTTP {resp.status}"
        chunks: List[bytes] = []
        total = 0
        async for chunk in resp.content.iter_chunked(32768):
            total += len(chunk)
            if total > max_bytes:
                return None, str(getattr(resp, "url", url)), "HLS playlist exceeds 1MB limit."
            chunks.append(chunk)
        text = b"".join(chunks).decode("utf-8", errors="replace")
        final_url = str(getattr(resp, "url", url))
        return text, final_url, None


async def probe_hls_playlist(playlist_url: str, timeout: float = 15.0) -> Dict[str, Any]:
    """
    Fetches and inspects an HLS (.m3u8) playlist (master or media) without ffmpeg.
    Hard-capped at 1 MB per playlist fetch. Picks the lowest-bandwidth video variant
    when given a master playlist to stay friendly to low-power hosts.
    """
    if aiohttp is None:
        return {"error": "aiohttp is not installed"}
    if not playlist_url or not isinstance(playlist_url, str):
        return {"error": "Invalid HLS playlist URL."}

    try:
        headers = {"User-Agent": _BROWSER_UA}
        client_timeout = aiohttp.ClientTimeout(total=max(5.0, float(timeout)))
        async with aiohttp.ClientSession(headers=headers, timeout=client_timeout) as session:
            text, final_url, err = await _fetch_hls_text(session, playlist_url)
            if err or text is None:
                return {"error": err or "Could not fetch HLS playlist."}
            stripped = text.lstrip("\ufeff \t\r\n")
            if not stripped.startswith("#EXTM3U"):
                return {"error": "Response is not a valid HLS playlist."}

            variant_url = final_url
            if "#EXT-X-STREAM-INF" in stripped:
                variants = parse_hls_master_variants(text, final_url)
                if not variants:
                    return {"error": "HLS master playlist contains no variants."}
                # Prefer lowest-bandwidth variant that is not clearly audio-only
                chosen = variants[0]
                for cand in variants:
                    codecs = (cand.get("codecs") or "").lower()
                    res = (cand.get("resolution") or "").strip()
                    if res or not codecs or any(v in codecs for v in ("avc", "hvc", "hev", "av01", "vp09", "vp9", "mp4v")):
                        chosen = cand
                        break
                var_text, var_final_url, var_err = await _fetch_hls_text(session, chosen["url"])
                if var_err or var_text is None:
                    return {"error": var_err or "Could not fetch HLS variant playlist."}
                if not var_text.lstrip("\ufeff \t\r\n").startswith("#EXTM3U"):
                    return {"error": "HLS variant response is not a valid playlist."}
                parsed = parse_hls_media_playlist(var_text, var_final_url)
                variant_url = var_final_url
            else:
                parsed = parse_hls_media_playlist(text, final_url)

            parsed["playlist_url"] = playlist_url
            parsed["variant_url"] = variant_url
            parsed["error"] = None
            return parsed
    except Exception as exc:
        return {"error": str(exc)}


async def download_fmp4_hls_bytes(
    hls_meta: Dict[str, Any],
    max_size: int = MAX_VIDEO_FILE_SIZE,
    timeout: float = 30.0,
) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Concatenates unencrypted fMP4 HLS init + media segments in memory with a strict cumulative cap.
    """
    if aiohttp is None:
        return None, "aiohttp is not installed."
    urls: List[str] = []
    init_url = hls_meta.get("init_segment_url")
    if isinstance(init_url, str) and init_url:
        urls.append(init_url)
    for seg_url in (hls_meta.get("segment_urls") or []):
        if isinstance(seg_url, str) and seg_url:
            urls.append(seg_url)
    if not urls:
        return None, "HLS playlist has no downloadable segments."

    buf = bytearray()
    try:
        headers = {"User-Agent": _BROWSER_UA}
        client_timeout = aiohttp.ClientTimeout(total=max(10.0, float(timeout)))
        async with aiohttp.ClientSession(headers=headers, timeout=client_timeout) as session:
            for seg_url in urls:
                async with session.get(seg_url, allow_redirects=True) as resp:
                    if resp.status != 200:
                        return None, f"Failed to fetch HLS segment (HTTP {resp.status})."
                    async for chunk in resp.content.iter_chunked(65536):
                        if len(buf) + len(chunk) > max_size:
                            mb_limit = max_size / (1024 * 1024)
                            return None, f"Embedded video exceeds the {mb_limit:.0f}MB limit."
                        buf.extend(chunk)
        if not buf:
            return None, "Downloaded HLS video stream was empty."
        return bytes(buf), None
    except Exception as exc:
        return None, str(exc)


async def resolve_bluesky_blob_url(did: str, cid: str, timeout: float = 10.0) -> Optional[str]:
    """
    Resolves a Bluesky ATProto user DID + blob CID to its PDS com.atproto.sync.getBlob MP4 URL.
    Returns None on invalid inputs or any lookup error.
    """
    if aiohttp is None or not did or not cid:
        return None
    clean_did = did.strip()
    clean_cid = cid.strip()
    if clean_did.startswith("did:plc:"):
        did_doc_url = f"https://plc.directory/{urllib.parse.quote(clean_did, safe=':')}"
    elif clean_did.startswith("did:web:"):
        host = clean_did[len("did:web:"):]
        if not host or "/" in host or any(ch.isspace() for ch in host):
            return None
        did_doc_url = f"https://{host}/.well-known/did.json"
    else:
        return None

    try:
        headers = {"User-Agent": _BROWSER_UA}
        client_timeout = aiohttp.ClientTimeout(total=max(5.0, float(timeout)))
        async with aiohttp.ClientSession(headers=headers, timeout=client_timeout) as session:
            async with session.get(did_doc_url, allow_redirects=True) as resp:
                if resp.status != 200:
                    return None
                raw = await resp.text()
                doc = json.loads(raw) if raw else {}
        if not isinstance(doc, dict):
            return None
        services = doc.get("service")
        if not isinstance(services, list):
            return None
        endpoint: Optional[str] = None
        for svc in services:
            if not isinstance(svc, dict):
                continue
            if svc.get("id") == "#atproto_pds" or svc.get("type") == "AtprotoPersonalDataServer":
                cand = svc.get("serviceEndpoint")
                if isinstance(cand, str) and cand.startswith(("http://", "https://")):
                    endpoint = cand.rstrip("/")
                    break
        if not endpoint:
            return None
        q_did = urllib.parse.quote(clean_did, safe=":")
        q_cid = urllib.parse.quote(clean_cid, safe="")
        return f"{endpoint}/xrpc/com.atproto.sync.getBlob?did={q_did}&cid={q_cid}"
    except Exception:
        return None

