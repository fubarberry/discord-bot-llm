# bot.py
import asyncio
import discord
from discord import app_commands
from discord.ext import commands
from llm_client import (
    get_llm_response,
    GROUNDING_MODE_OFF,
    GROUNDING_MODE_WEBSEARCH,
    GROUNDING_MODE_GOOGLE,
    normalize_grounding_mode,
    format_grounding_mode,
)
from decision_agent import (
    decide_message_routing,
    RoutingDecision,
    DEFAULT_DECISION_MODEL,
    prompt_requests_transparency,
    prompt_requests_pfp_edit,
    prompt_requests_file_output,
)
from llm_client_gemini import (
    generate_gemini_image,
    model_supports_agentic_video,
    upload_gemini_file,
    upload_gemini_file_from_url,
    delete_gemini_file,
    DEFAULT_GEMINI_IMAGE_MODEL,
    MAX_IMAGE_GENERATION_SIZE,
    MAX_IMAGE_GENERATION_INPUT_IMAGES,
    DEFAULT_IMAGE_THINKING_LEVEL,
    VALID_IMAGE_THINKING_LEVELS,
    normalize_image_thinking_level,
)
from media_utils import (
    VIDEO_MODE_AGENTIC,
    VIDEO_MODE_AUDIO_ONLY,
    VIDEO_MODE_TRANSCRIPT_ONLY,
    VIDEO_MODE_OFF,
    VALID_VIDEO_MODES,
    MAX_AUDIO_FILE_SIZE,
    MAX_VIDEO_FILE_SIZE,
    MAX_STREAMED_VIDEO_FILE_SIZE,
    MAX_VIDEOS_PER_REQUEST,
    MAX_AUDIO_PER_REQUEST,
    DEFAULT_LOCAL_VIDEO_MAX_DURATION,
    DEFAULT_EXTERNAL_VIDEO_MAX_DURATION,
    DEFAULT_AUDIO_MAX_DURATION,
    DEFAULT_VIDEO_DAILY_LIMIT,
    DEFAULT_AUDIO_DAILY_LIMIT,
    DEFAULT_VIDEO_COOLDOWN_SECONDS,
    DEFAULT_MEDIA_CACHE_TTL_SECONDS,
    MAX_MEDIA_CACHE_ENTRIES,
    MAX_CACHED_SUMMARY_CHARS,
    MAX_GLOBAL_CONCURRENT_MEDIA,
    HLS_MIME_TYPES,
    normalize_video_mode,
    resolve_downgraded_video_mode,
    format_video_mode,
    format_duration,
    parse_timestamp_clip,
    is_audio_attachment,
    is_video_attachment,
    infer_audio_mime,
    infer_video_mime,
    video_mime_to_extension,
    extract_youtube_video_id,
    is_youtube_url,
    canonicalize_youtube_url,
    is_direct_video_url,
    is_direct_audio_url,
    is_hls_playlist_url,
    is_candidate_embed_video_url,
    parse_bluesky_video_url,
    build_media_dedup_key,
    probe_local_media_duration,
    probe_youtube_metadata,
    format_youtube_public_metadata,
    probe_hls_playlist,
    download_fmp4_hls_bytes,
    resolve_bluesky_blob_url,
)
from search_agent import consolidate_source_citations
from pricing import build_api_call_record, format_usd, summarize_request_cost
from settings_menu import (
    SettingsMenuView,
    SETTINGS_CATEGORY_CHOICES,
    normalize_settings_category,
    is_interaction_admin,
)
from datetime import datetime, timezone
import io
import json
import inspect
import time
from typing import List, Dict, Optional, Any, Tuple, Set
import random
import re
import os
import urllib.parse
import aiohttp

# Stub-safe base class for interactive Discord Views (offline test stubs may omit discord.ui)
_DISCORD_UI = getattr(discord, "ui", None)
_BaseDiscordView = getattr(_DISCORD_UI, "View", object)

# The maximum number of messages to keep in the history for each channel.
# This is set via the MAX_HISTORY environment variable.
MAX_HISTORY = int(os.getenv("MAX_HISTORY", 20))

SUPPORTED_IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp', '.gif')
MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20MB limit
MAX_IMAGES = 5
MAX_EMBED_TEXT_CHARS = 6000
EMBED_UNFURL_WAIT_TIMEOUT = 2.0
EMBED_UNFURL_FALLBACK_DELAY = 0.8
MAX_PROCESSED_MEDIA_PER_CHANNEL = 30
UNKNOWN_AUDIO_DURATION_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_LONG_RESPONSE_FILE_THRESHOLD = 4000
FILE_OUTPUT_TASK_MIN_CHARS = 500
MAX_HISTORY_ASSISTANT_CHARS = 6000
POPULAR_GEMINI_VIDEO_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-2.5-flash-lite",
]


# Backward compatibility patch for discord.py versions < 2.5 that do not parse message_snapshots
if not hasattr(discord.Message, "message_snapshots"):
    class CompatMessageSnapshot:
        """Lightweight snapshot representing a forwarded message for older discord.py versions."""
        def __init__(self, content: str = "", attachments: Optional[List[Any]] = None, embeds: Optional[List[Any]] = None):
            self.content = content
            self.attachments = attachments or []
            self.embeds = embeds or []

    _orig_message_update = discord.Message._update

    def _compat_message_update(self, data: Dict[str, Any]):
        _orig_message_update(self, data)
        raw_snapshots = data.get("message_snapshots", [])
        snapshots = []
        for snap in raw_snapshots:
            msg_data = snap.get("message", {}) if isinstance(snap, dict) else {}
            atts = []
            for a in msg_data.get("attachments", []):
                try:
                    atts.append(discord.Attachment(data=a, state=self._state))
                except Exception:
                    atts.append(a)
            embs = []
            for e in msg_data.get("embeds", []):
                try:
                    embs.append(discord.Embed.from_dict(e))
                except Exception:
                    pass
            content = msg_data.get("content", "")
            snapshots.append(CompatMessageSnapshot(content=content, attachments=atts, embeds=embs))
        self.message_snapshots = snapshots

    discord.Message._update = _compat_message_update


def _is_image_attachment(attachment: Any) -> bool:
    """Returns True if the attachment (discord.Attachment or dict) is a supported image."""
    if isinstance(attachment, dict):
        content_type = attachment.get("content_type") or ""
        filename = attachment.get("filename") or ""
    else:
        content_type = getattr(attachment, "content_type", "") or ""
        filename = getattr(attachment, "filename", "") or ""
    return content_type.startswith("image/") or filename.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)


async def _fetch_image_from_attachment(attachment: Any) -> Optional[Dict[str, Any]]:
    """Downloads and returns image data if attachment is a supported image (supports discord.Attachment or dict)."""
    if isinstance(attachment, dict):
        content_type = attachment.get("content_type") or ""
        filename = attachment.get("filename") or ""
        size = attachment.get("size") or 0
        url = attachment.get("url") or attachment.get("proxy_url")
        is_image = content_type.startswith("image/") or filename.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
        if not is_image or size > MAX_IMAGE_SIZE:
            return None
        if url:
            return await _fetch_image_from_url(url)
        return None

    content_type = getattr(attachment, "content_type", "") or ""
    filename = getattr(attachment, "filename", "") or ""
    size = getattr(attachment, "size", 0) or 0
    is_image = content_type.startswith("image/") or filename.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
    if not is_image:
        return None
    if size > MAX_IMAGE_SIZE:
        print(f"Skipping attachment {filename}: size {size} exceeds 20MB limit.")
        return None
    try:
        data = await attachment.read()
        mime = content_type if content_type.startswith("image/") else "image/png"
        return {"data": data, "mime_type": mime, "filename": filename}
    except Exception as e:
        print(f"Error reading attachment {filename}: {e}")
        # Fall back to URL fetch if attachment.read() fails
        url = getattr(attachment, "url", None) or getattr(attachment, "proxy_url", None)
        if url:
            return await _fetch_image_from_url(url)
        return None


async def _fetch_user_avatar_image(user: Any) -> Optional[Dict[str, Any]]:
    """
    Fetches a Discord user/member's display avatar as a static PNG image dict suitable for image editing.
    Supports real discord.Asset objects (converting animated avatars to 1024px PNG) as well as mock avatars.
    """
    avatar = getattr(user, "display_avatar", None) or getattr(user, "avatar", None)
    if avatar is None:
        return None

    display_name = getattr(user, "display_name", None) or getattr(user, "name", None) or "user"
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(display_name)).strip("_") or "user"
    owner_id = getattr(user, "id", None)

    target_asset = avatar
    if isinstance(avatar, discord.Asset):
        try:
            target_asset = avatar.replace(format="png", size=1024)
        except Exception:
            target_asset = avatar

    read_fn = getattr(target_asset, "read", None)
    if callable(read_fn):
        try:
            res = read_fn()
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, (bytes, bytearray)) and res:
                return {
                    "data": bytes(res),
                    "mime_type": "image/png",
                    "filename": f"{safe_name}_pfp.png",
                    "pfp_owner": str(display_name),
                    "pfp_owner_id": owner_id,
                }
        except Exception as exc:
            print(f"Error reading avatar asset for {display_name}: {exc}")

    avatar_url = getattr(target_asset, "url", None)
    if isinstance(avatar_url, str) and avatar_url.startswith(("http://", "https://")):
        fetched = await _fetch_image_from_url(avatar_url)
        if fetched:
            fetched["filename"] = f"{safe_name}_pfp.png"
            fetched["pfp_owner"] = str(display_name)
            fetched["pfp_owner_id"] = owner_id
            return fetched

    return None


DISCORD_BOT_USER_AGENT = "Mozilla/5.0 (compatible; Discordbot/2.0; +https://discordapp.com)"
BROWSER_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"


async def _fetch_image_from_url(url: str) -> Optional[Dict[str, Any]]:
    """Downloads image bytes from a URL (e.g. from Discord embeds, CDN links, or media services)."""
    user_agents = [DISCORD_BOT_USER_AGENT, BROWSER_USER_AGENT]
    clean_url_path = url.split("?")[0].split("#")[0].lower()

    for ua in user_agents:
        headers = {
            "User-Agent": ua,
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        }
        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10), allow_redirects=True) as resp:
                    if resp.status == 200:
                        ct = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
                        is_image_type = ct.startswith("image/") or any(
                            clean_url_path.endswith(ext) for ext in SUPPORTED_IMAGE_EXTENSIONS
                        )
                        if is_image_type:
                            data = await resp.read()
                            if 0 < len(data) <= MAX_IMAGE_SIZE:
                                mime = ct if ct.startswith("image/") else "image/png"
                                return {"data": data, "mime_type": mime, "filename": "embed_image", "source_url": url}
        except Exception as e:
            print(f"Error fetching image from URL {url} with UA ({ua[:30]}...): {e}")

    return None


def _clean_str(val: Any) -> str:
    """Returns val.strip() if val is a str, otherwise an empty string (avoids str() on mocks)."""
    return val.strip() if isinstance(val, str) else ""


def _get_attr_or_key(obj: Any, key: str) -> Any:
    """Safely fetches a key from a dict or an attribute from an object."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _get_message_snapshots(msg: Any) -> List[Any]:
    """Returns forwarded message snapshots as a list, guarding against non-sequence mocks."""
    if msg is None:
        return []
    raw = getattr(msg, "message_snapshots", None)
    if not isinstance(raw, (list, tuple)):
        raw = getattr(msg, "snapshots", None)
    return list(raw) if isinstance(raw, (list, tuple)) else []


def _unpack_snapshot(snapshot: Any) -> Tuple[str, Any, Any]:
    """Extracts (content, attachments, embeds) from a MessageSnapshot object or raw dict."""
    if isinstance(snapshot, dict):
        inner = snapshot.get("message", snapshot) if isinstance(snapshot.get("message"), dict) else snapshot
        return _clean_str(inner.get("content")), inner.get("attachments"), inner.get("embeds")
    return (
        _clean_str(getattr(snapshot, "content", None)),
        getattr(snapshot, "attachments", None),
        getattr(snapshot, "embeds", None),
    )


def _extract_forwarded_text_from_message(msg: Any) -> str:
    """Joins non-empty text captions across all forwarded message snapshots on msg."""
    texts: List[str] = []
    for snapshot in _get_message_snapshots(msg):
        content, _, _ = _unpack_snapshot(snapshot)
        if content:
            texts.append(content)
    return " ".join(texts)


def _has_visible_text(text: str) -> bool:
    """Returns True if text contains characters other than whitespace or zero-width spaces."""
    return bool(text.replace("\u200b", "").strip())


def _format_single_embed_text(embed: Any) -> str:
    """
    Formats readable text fields from a Discord embed (object or dict).
    Returns an empty string for pure media/gifv embeds without substantive text.
    """
    if embed is None:
        return ""

    provider_name = _clean_str(_get_attr_or_key(_get_attr_or_key(embed, "provider"), "name"))
    author_name = _clean_str(_get_attr_or_key(_get_attr_or_key(embed, "author"), "name"))
    title = _clean_str(_get_attr_or_key(embed, "title"))
    description = _clean_str(_get_attr_or_key(embed, "description"))
    footer_text = _clean_str(_get_attr_or_key(_get_attr_or_key(embed, "footer"), "text"))
    url = _clean_str(_get_attr_or_key(embed, "url"))

    formatted_fields: List[str] = []
    raw_fields = _get_attr_or_key(embed, "fields")
    if isinstance(raw_fields, (list, tuple)):
        for field in raw_fields:
            f_name = _clean_str(_get_attr_or_key(field, "name"))
            f_val = _clean_str(_get_attr_or_key(field, "value"))
            has_name = _has_visible_text(f_name)
            has_val = _has_visible_text(f_val)
            if has_name and has_val:
                if "\n" in f_val:
                    formatted_fields.append(f"{f_name}:\n{f_val}")
                else:
                    formatted_fields.append(f"{f_name}: {f_val}")
            elif has_name:
                formatted_fields.append(f_name)
            elif has_val:
                formatted_fields.append(f_val)

    timestamp_str = ""
    raw_ts = _get_attr_or_key(embed, "timestamp")
    if isinstance(raw_ts, datetime):
        if raw_ts.tzinfo is not None:
            timestamp_str = raw_ts.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        else:
            timestamp_str = raw_ts.strftime("%Y-%m-%d %H:%M")
    elif isinstance(raw_ts, str) and raw_ts.strip():
        timestamp_str = raw_ts.strip()

    has_substantive_text = (
        _has_visible_text(author_name)
        or _has_visible_text(title)
        or _has_visible_text(description)
        or bool(formatted_fields)
        or _has_visible_text(footer_text)
    )
    if not has_substantive_text:
        return ""

    header = f"[Embed ({provider_name})]" if _has_visible_text(provider_name) else "[Embed]"
    lines: List[str] = [header]
    if _has_visible_text(author_name):
        lines.append(f"Author: {author_name}")
    if _has_visible_text(title) and title != author_name:
        lines.append(f"Title: {title}")
    if _has_visible_text(description):
        lines.append(f"Description: {description}")
    lines.extend(formatted_fields)
    if _has_visible_text(footer_text):
        lines.append(f"Footer: {footer_text}")
    if timestamp_str:
        lines.append(f"Timestamp: {timestamp_str}")
    if url:
        lines.append(f"URL: {url}")

    return "\n".join(lines)


def _extract_embed_text_from_source(embeds: Any, seen_blocks: Optional[Set[str]] = None) -> List[str]:
    """Extracts unique formatted text blocks from a sequence of embeds."""
    if not isinstance(embeds, (list, tuple)):
        return []
    blocks: List[str] = []
    tracker = seen_blocks if seen_blocks is not None else set()
    for embed in embeds:
        block = _format_single_embed_text(embed)
        if block and block not in tracker:
            tracker.add(block)
            blocks.append(block)
    return blocks


def _extract_embed_text_from_message(msg: Any, extra_embeds: Optional[List[Any]] = None) -> str:
    """Extracts and truncates readable text from message embeds, fallback event embeds, and forwarded snapshots."""
    seen_blocks: Set[str] = set()
    blocks: List[str] = []

    if msg is not None:
        blocks.extend(_extract_embed_text_from_source(getattr(msg, "embeds", None), seen_blocks))
    if extra_embeds:
        blocks.extend(_extract_embed_text_from_source(extra_embeds, seen_blocks))
    if msg is not None:
        for snapshot in _get_message_snapshots(msg):
            _, _, snap_embeds = _unpack_snapshot(snapshot)
            blocks.extend(_extract_embed_text_from_source(snap_embeds, seen_blocks))

    if not blocks:
        return ""

    combined = "\n\n".join(blocks)
    if len(combined) > MAX_EMBED_TEXT_CHARS:
        combined = combined[:MAX_EMBED_TEXT_CHARS] + "\n...[embed text truncated]"
    return combined


def _message_has_unsuppressed_urls(msg: Any) -> bool:
    """Returns True if msg has at least one http(s) URL that is not wrapped in <...> or embed-suppressed."""
    if msg is None:
        return False
    content = getattr(msg, "content", None)
    if not isinstance(content, str) or not content:
        return False

    flags = getattr(msg, "flags", None)
    if flags is not None and getattr(flags, "suppress_embeds", False) is True:
        return False

    for match in re.finditer(r'https?://[^\s<>"\'`]+', content):
        start, end = match.start(), match.end()
        wrapped = start > 0 and content[start - 1] == "<" and end < len(content) and content[end] == ">"
        if not wrapped:
            return True
    return False


def _is_urls_only_text(text: str) -> bool:
    """Returns True if text is non-empty and consists solely of http(s) URLs."""
    if not isinstance(text, str) or not text.strip():
        return False
    tokens = text.split()
    for token in tokens:
        cleaned = token.lstrip("<").rstrip(">")
        cleaned = re.sub(r'[.,;:!?)]+$', '', cleaned)
        if not re.fullmatch(r'https?://[^\s<>"\'`]+', cleaned):
            return False
    return True


def _format_reply_context(
    ref_author_name: str,
    clean_ref_content: str,
    ref_embed_text: str,
    is_only_media_link: bool = False,
    has_ref_images: bool = False,
) -> str:
    """Formats the context prefix for a message that replies to another message."""
    has_ref_text = bool(clean_ref_content and not is_only_media_link)
    if has_ref_text and ref_embed_text:
        return (
            f"[Context: Replying to a message by {ref_author_name}: \"{clean_ref_content}\"\n"
            f"Embedded content in referenced message:\n{ref_embed_text}]"
        )
    if has_ref_text:
        return f"[Context: Replying to a message by {ref_author_name}: \"{clean_ref_content}\"]"
    if ref_embed_text:
        return (
            f"[Context: Replying to a message by {ref_author_name} with embedded content:\n"
            f"{ref_embed_text}]"
        )
    if has_ref_images:
        return f"[Context: Replying to an image posted by {ref_author_name}]"
    return ""


def _is_youtube_thumbnail_url(url: Optional[str]) -> bool:
    """Returns True if a URL belongs to YouTube thumbnail CDNs."""
    if not url or not isinstance(url, str):
        return False
    lowered = url.lower()
    return "ytimg.com/" in lowered or "img.youtube.com/" in lowered


def _is_cacheable_media_response(text: Optional[str]) -> bool:
    """Returns False for empty, error, or leaked internal tool-call (`process_media`) media responses."""
    if not text or not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith(("⚠️", "🚫", "❌", "⏳", "💸")):
        return False
    if re.search(r"\bprocess_media\b", stripped, re.IGNORECASE):
        return False
    return True


_TRANSCRIPT_REQUEST_RE = re.compile(
    r"\b(?:full\s+)?transcripts?\b|\btranscrib(?:e|ing|ed)\b|\bverbatim\b|"
    r"\bword[\s-]for[\s-]word\b|\bexact\s+quotes?\b|\btimestamp(?:ed|s)?\b|"
    r"\bcaptions?\b|\bsubtitles?\b",
    re.IGNORECASE,
)
_REWATCH_REQUEST_RE = re.compile(
    r"\bre-?(?:watch|analy[sz]e|process|check|listen|view)\b|"
    r"\bwatch\s+(?:it|this|the\s+video)\s+again\b|"
    r"\bfresh\s+(?:watch|analysis|summary)\b",
    re.IGNORECASE,
)
_VISUAL_DETAIL_REQUEST_RE = re.compile(
    r"\b(?:on[\s-]?screen|visuals?|slides?|chart|diagram|wearing|"
    r"look(?:s|ed)?\s+like|show(?:s|n|ing)?|scene|text\s+on\s+screen|"
    r"background|color|colour)\b",
    re.IGNORECASE,
)


def _prompt_requires_fresh_video_watch(
    raw_prompt: str,
    cached_videos: List[Dict[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """
    Checks whether a non-bare user prompt requires fresh video processing rather than
    reusing an abbreviated cached summary.
    Returns (requires_fresh_watch, optional_mode_hint).
    """
    if not raw_prompt or not isinstance(raw_prompt, str):
        return (False, None)
    non_url_text = re.sub(r'https?://[^\s<>"\'`]+', " ", raw_prompt).strip()
    if not non_url_text:
        return (False, None)

    if _TRANSCRIPT_REQUEST_RE.search(non_url_text):
        return (True, VIDEO_MODE_TRANSCRIPT_ONLY)
    if _REWATCH_REQUEST_RE.search(non_url_text):
        return (True, None)
    if parse_timestamp_clip(non_url_text) is not None:
        return (True, None)

    if cached_videos:
        cached_modes = {
            normalize_video_mode(entry.get("mode"))
            for entry in cached_videos
            if isinstance(entry, dict) and entry.get("mode")
        }
        if cached_modes and VIDEO_MODE_AGENTIC not in cached_modes and _VISUAL_DETAIL_REQUEST_RE.search(non_url_text):
            return (True, VIDEO_MODE_AGENTIC)

    return (False, None)


def _is_youtube_access_or_restriction_error(
    llm_response: Optional[str],
    is_age_restricted: bool = False,
) -> bool:
    """
    Returns True if a Gemini response indicates a YouTube video was blocked/inaccessible
    (safety/policy filter, age restriction, private/unlisted rejection, or missing candidate).
    Explicitly returns False for transient, quota, timeout, auth, and mode-rejection errors.
    """
    if not llm_response or not isinstance(llm_response, str):
        return False
    stripped = llm_response.strip()
    if not stripped.startswith("⚠️"):
        return False
    for non_access_marker in (
        "Rate Limit",
        "Quota",
        "Overloaded",
        "Timeout",
        "Invalid Key",
        "Model Not Found",
        "Configuration Error",
        "Audio-Only Video Error",
        "Transcript-Only Video Error",
    ):
        if non_access_marker in stripped:
            return False
    if any(m in stripped for m in ("Finish reason:", "Block reason:", "No candidate responses")):
        return True
    if "Gemini API Error" in stripped:
        if is_age_restricted:
            return True
        lowered = stripped.lower()
        return any(
            k in lowered
            for k in (
                "403",
                "permission_denied",
                "failed_precondition",
                "400",
                "invalid_argument",
                "cannot access",
                "unable to access",
                "unavailable",
                "restricted",
                "private",
                "age",
                "sign in",
                "login",
                "blocked",
                "prohibited",
            )
        )
    return False


def _build_youtube_metadata_fallback_prompt(
    base_prompt: str,
    metadata_text: str,
    reason: str,
    youtube_url: str,
) -> str:
    """Builds a grounded text-only prompt summarizing or giving content warnings from public YouTube metadata."""
    reason_labels = {
        "unlisted": "the video is unlisted (Gemini only processes public YouTube videos directly)",
        "age_restricted": "the video is age-restricted and requires sign-in on YouTube",
        "sign_in_required": "the video requires signing in on YouTube",
        "restricted": "Gemini could not access or process the video stream directly due to access or content restrictions",
    }
    reason_desc = reason_labels.get(reason, reason_labels["restricted"])
    user_req = (base_prompt or "").strip()
    task_line = (
        f"User request:\n{user_req}"
        if user_req
        else (
            "The user shared this video without a specific question. Provide a brief summary and "
            "highlight any potential content warnings or notable themes."
        )
    )
    return (
        f"Note: The actual YouTube video frames and audio could not be watched because {reason_desc}.\n"
        f"Video URL: {youtube_url}\n\n"
        f"[Public YouTube Video Metadata]\n{metadata_text}\n\n"
        f"{task_line}\n\n"
        "Instructions: Respond strictly from the public metadata above (and any web context if provided). "
        "Do NOT invent, guess, or fabricate unseen scenes, quotes, or timestamps from inside the video. "
        "If the user asked for a summary or whether it is safe to watch, give a concise summary/content-warning "
        "heads-up based solely on the title, channel, rating, tags, and description."
    )


def _format_youtube_metadata_fallback_footer(reason: str, has_api_key: bool) -> str:
    """Returns a concise subtext footer noting that a reply used public YouTube metadata only."""
    if reason == "unlisted":
        why = "unlisted video"
    elif reason == "age_restricted":
        why = "age-restricted / sign-in-gated video"
    elif reason == "sign_in_required":
        why = "sign-in-gated video"
    else:
        why = "video playback/access restriction"
    footer = f"-# ℹ️ Based on public YouTube metadata only ({why}) — video playback was not processed and no video quota was used."
    if not has_api_key:
        footer += " Tip: Add a free YouTube Data API v3 key in `/settings` → **Video & Audio** for richer metadata."
    return footer


def _classify_embed_video(embed: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Classifies a Discord embed as ('youtube', url), ('video', url), or (None, None).
    Handles YouTube URLs, direct video URLs, HLS (.m3u8) playlists, and extensionless
    playable social proxy embeds (excluding gifv and known HTML iframe players).
    """
    emb_type = _clean_str(_get_attr_or_key(embed, "type")).lower()
    emb_url = _clean_str(_get_attr_or_key(embed, "url"))
    vid_obj = _get_attr_or_key(embed, "video")
    vid_url = ""
    if vid_obj is not None:
        vid_url = _clean_str(_get_attr_or_key(vid_obj, "url")) or _clean_str(_get_attr_or_key(vid_obj, "proxy_url"))

    if emb_url and is_youtube_url(emb_url):
        return ("youtube", canonicalize_youtube_url(emb_url) or emb_url)
    if vid_url and is_youtube_url(vid_url):
        return ("youtube", canonicalize_youtube_url(vid_url) or vid_url)
    if emb_type == "gifv":
        return (None, None)
    if emb_url and (is_direct_video_url(emb_url) or is_hls_playlist_url(emb_url)):
        return ("video", emb_url)
    if vid_url and is_candidate_embed_video_url(vid_url, emb_type):
        return ("video", vid_url)
    return (None, None)


def _normalize_page_url(url: str) -> Tuple[str, str]:
    cleaned = (url or "").strip().strip("<>").rstrip(".,;:!?)").split("#", 1)[0].rstrip("/")
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except Exception:
        return (cleaned.lower(), "")
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = (parsed.path or "").rstrip("/")
    norm_full = f"{scheme}://{netloc}{path}"
    if parsed.query:
        norm_full = f"{norm_full}?{parsed.query}"
    return (norm_full, path)


def _url_matches_video_embed_page(url: str, page_urls: List[str]) -> bool:
    """Returns True if url matches a video embed's page URL (exact or same multi-segment path across proxy domains)."""
    if not url or not page_urls:
        return False
    norm_u, path_u = _normalize_page_url(url)
    path_u_stripped = path_u.strip("/")
    for page_u in page_urls:
        if not page_u:
            continue
        norm_p, path_p = _normalize_page_url(page_u)
        if norm_u and norm_u == norm_p:
            return True
        path_p_stripped = path_p.strip("/")
        if (
            path_u_stripped
            and path_u_stripped == path_p_stripped
            and len(path_u_stripped) >= 4
            and "/" in path_u_stripped
        ):
            return True
    return False


async def _fetch_media_bytes_from_url(
    url: str,
    max_size: int,
    timeout: float = 20.0,
    *,
    reject_non_video_html: bool = False,
) -> Tuple[Optional[bytes], str, Optional[str]]:
    """
    Streams bytes from a URL with a hard max_size byte cap to prevent OOM.
    Returns (bytes_or_None, content_type, error_msg_or_None).
    """
    try:
        headers = {"User-Agent": BROWSER_USER_AGENT}
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.get(url, allow_redirects=True) as resp:
                if resp.status != 200:
                    return None, "", f"HTTP {resp.status}"
                ct = resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if reject_non_video_html:
                    if ct in HLS_MIME_TYPES:
                        return None, ct, "__HLS_PLAYLIST__"
                    if ct in ("text/html", "application/xhtml+xml", "application/json") or ct.startswith("image/"):
                        return None, ct, "This link embeds a web page/player instead of a downloadable video file."
                cl_raw = resp.headers.get("Content-Length")
                if cl_raw:
                    try:
                        cl_val = int(cl_raw)
                        if cl_val > max_size:
                            if reject_non_video_html and ct.startswith("video/") and cl_val <= MAX_STREAMED_VIDEO_FILE_SIZE:
                                return None, ct, "__STREAM_LARGE_VIDEO__"
                            mb_limit = max_size / (1024 * 1024)
                            return None, ct, f"File exceeds the {mb_limit:.0f}MB limit."
                    except ValueError:
                        pass
                chunks: List[bytes] = []
                total = 0
                async for chunk in resp.content.iter_chunked(65536):
                    total += len(chunk)
                    if total > max_size:
                        mb_limit = max_size / (1024 * 1024)
                        return None, ct, f"File exceeds the {mb_limit:.0f}MB limit."
                    chunks.append(chunk)
                if total == 0:
                    return None, ct, "Downloaded file was empty."
                return b"".join(chunks), ct, None
    except Exception as exc:
        return None, "", str(exc)


async def _fetch_media_from_attachment(
    attachment: Any,
    max_size: int,
) -> Tuple[Optional[bytes], str, str, Optional[float], Optional[Any], Optional[str]]:
    """
    Reads bytes and metadata from a Discord attachment (or dict) with a hard max_size cap.
    Returns (bytes_or_None, content_type, filename, duration_hint, attachment_id, error_or_None).
    """
    if isinstance(attachment, dict):
        ct = str(attachment.get("content_type") or "")
        fn = str(attachment.get("filename") or "media")
        size = attachment.get("size") or 0
        dur_hint = attachment.get("duration")
        att_id = attachment.get("id")
        url = attachment.get("url") or attachment.get("proxy_url")
        if isinstance(size, (int, float)) and size > max_size:
            mb_limit = max_size / (1024 * 1024)
            return None, ct, fn, dur_hint, att_id, f"`{fn}` exceeds the {mb_limit:.0f}MB limit."
        if url:
            data, fetched_ct, err = await _fetch_media_bytes_from_url(url, max_size=max_size)
            return data, (ct or fetched_ct), fn, dur_hint, att_id, err
        return None, ct, fn, dur_hint, att_id, f"Could not read attachment `{fn}`."

    ct = str(getattr(attachment, "content_type", "") or "")
    fn = str(getattr(attachment, "filename", "") or "media")
    size = getattr(attachment, "size", 0) or 0
    dur_hint = getattr(attachment, "duration", None)
    if not isinstance(dur_hint, (int, float)) or isinstance(dur_hint, bool):
        dur_hint = None
    att_id = getattr(attachment, "id", None)
    if not isinstance(att_id, (int, str)):
        att_id = None
    if isinstance(size, (int, float)) and size > max_size:
        mb_limit = max_size / (1024 * 1024)
        return None, ct, fn, dur_hint, att_id, f"`{fn}` exceeds the {mb_limit:.0f}MB limit."

    try:
        data = await attachment.read()
        if isinstance(data, (bytes, bytearray)):
            if len(data) > max_size:
                mb_limit = max_size / (1024 * 1024)
                return None, ct, fn, dur_hint, att_id, f"`{fn}` exceeds the {mb_limit:.0f}MB limit."
            return bytes(data), ct, fn, dur_hint, att_id, None
    except Exception as exc:
        print(f"Error reading media attachment {fn}: {exc}")

    url = getattr(attachment, "url", None) or getattr(attachment, "proxy_url", None)
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        data, fetched_ct, err = await _fetch_media_bytes_from_url(url, max_size=max_size)
        return data, (ct or fetched_ct), fn, dur_hint, att_id, err
    return None, ct, fn, dur_hint, att_id, f"Could not read attachment `{fn}`."


async def _extract_images_from_source(
    attachments: Optional[List[Any]],
    embeds: Optional[List[Any]],
    content: Optional[str],
    seen_urls: set,
    current_images: List[Dict[str, Any]],
    max_images: int = MAX_IMAGES,
    skip_youtube_thumbnails: bool = False,
) -> None:
    """Helper to extract images from attachments, embeds, and content URLs into current_images."""
    # 1. Attachments
    if attachments:
        for att in attachments:
            if len(current_images) >= max_images:
                return
            img = await _fetch_image_from_attachment(att)
            if img:
                current_images.append(img)
                if len(current_images) >= max_images:
                    return

    # 2. Embeds
    if len(current_images) < max_images and isinstance(embeds, (list, tuple)) and embeds:
        for embed in embeds:
            if skip_youtube_thumbnails:
                vid_kind, _ = _classify_embed_video(embed)
                if vid_kind is not None:
                    continue
            urls_to_try: List[str] = []
            for key in ("image", "thumbnail", "video"):
                media_obj = _get_attr_or_key(embed, key)
                if media_obj is None:
                    continue
                proxy_url = _get_attr_or_key(media_obj, "proxy_url")
                direct_url = _get_attr_or_key(media_obj, "url")
                if isinstance(proxy_url, str) and proxy_url:
                    if not (skip_youtube_thumbnails and (_is_youtube_thumbnail_url(proxy_url) or is_direct_video_url(proxy_url) or is_hls_playlist_url(proxy_url))):
                        urls_to_try.append(proxy_url)
                if isinstance(direct_url, str) and direct_url and direct_url != proxy_url:
                    if not (skip_youtube_thumbnails and (_is_youtube_thumbnail_url(direct_url) or is_direct_video_url(direct_url) or is_hls_playlist_url(direct_url))):
                        urls_to_try.append(direct_url)

            for u in urls_to_try:
                if not u or u in seen_urls:
                    continue
                seen_urls.add(u)
                img = await _fetch_image_from_url(u)
                if img:
                    current_images.append(img)
                    if len(current_images) >= max_images:
                        return
                    break

    # 3. Direct URLs in message text
    if len(current_images) < max_images and content and isinstance(content, str):
        url_matches = re.findall(r'https?://[^\s<>"\'`]+', content)
        for raw_u in url_matches:
            clean_u = re.sub(r'[.,;:!?)]+$', '', raw_u)
            if not clean_u or clean_u in seen_urls:
                continue
            if skip_youtube_thumbnails and (
                is_youtube_url(clean_u)
                or _is_youtube_thumbnail_url(clean_u)
                or is_direct_video_url(clean_u)
                or is_hls_playlist_url(clean_u)
            ):
                continue
            seen_urls.add(clean_u)
            img = await _fetch_image_from_url(clean_u)
            if img:
                img["source_url"] = clean_u
                current_images.append(img)
                if len(current_images) >= max_images:
                    return


async def _extract_images_from_message(
    msg: discord.Message,
    extra_embeds: Optional[List[Any]] = None,
    skip_youtube_thumbnails: bool = False,
) -> List[Dict[str, Any]]:
    """Extracts images from message attachments, embeds, direct media URLs, and forwarded message snapshots."""
    images: List[Dict[str, Any]] = []
    seen_urls = set()

    msg_embeds = getattr(msg, "embeds", None)
    effective_embeds = msg_embeds if isinstance(msg_embeds, (list, tuple)) and msg_embeds else extra_embeds

    # 1. Extract from the direct message
    await _extract_images_from_source(
        attachments=getattr(msg, "attachments", None),
        embeds=effective_embeds,
        content=getattr(msg, "content", None),
        seen_urls=seen_urls,
        current_images=images,
        max_images=MAX_IMAGES,
        skip_youtube_thumbnails=skip_youtube_thumbnails,
    )

    # 2. Extract from forwarded message snapshots (Discord Message Forwarding)
    if len(images) < MAX_IMAGES:
        for snapshot in _get_message_snapshots(msg):
            if len(images) >= MAX_IMAGES:
                break
            snap_content, snap_attachments, snap_embeds = _unpack_snapshot(snapshot)
            await _extract_images_from_source(
                attachments=snap_attachments,
                embeds=snap_embeds,
                content=snap_content,
                seen_urls=seen_urls,
                current_images=images,
                max_images=MAX_IMAGES,
                skip_youtube_thumbnails=skip_youtube_thumbnails,
            )

    return images


def _inspect_source_media(
    attachments: Any,
    embeds: Any,
    content: Any
) -> Dict[str, Any]:
    """Inspects attachments, embeds, and content URLs without downloading any media."""
    image_attachments: List[str] = []
    audio_attachments: List[str] = []
    video_attachments: List[str] = []
    youtube_urls: List[str] = []
    video_urls: List[str] = []
    video_embed_page_urls: List[str] = []
    audio_urls: List[str] = []
    embed_descriptions: List[str] = []
    urls: List[str] = []
    video_keys: List[str] = []
    audio_keys: List[str] = []
    seen_urls: Set[str] = set()
    seen_yt_ids: Set[str] = set()
    seen_vid_urls: Set[str] = set()
    seen_aud_urls: Set[str] = set()

    def _add_unique_key(target: List[str], key: str) -> None:
        if key and key not in target:
            target.append(key)

    if isinstance(attachments, (list, tuple)):
        for att in attachments:
            if isinstance(att, dict):
                ct = att.get("content_type") or ""
                fn = att.get("filename") or ""
                size = att.get("size") or 0
                att_id = att.get("id")
                att_dur = att.get("duration")
            else:
                ct = getattr(att, "content_type", "")
                fn = getattr(att, "filename", "")
                size = getattr(att, "size", 0)
                att_id = getattr(att, "id", None)
                att_dur = getattr(att, "duration", None)
            ct = ct if isinstance(ct, str) else ""
            fn = fn if isinstance(fn, str) else ""
            valid_id = att_id if isinstance(att_id, (int, str)) else None
            valid_size = size if isinstance(size, (int, float)) and not isinstance(size, bool) else None
            dur_suffix = (
                f", {format_duration(float(att_dur))}"
                if isinstance(att_dur, (int, float)) and not isinstance(att_dur, bool) and att_dur > 0
                else ""
            )

            is_img = ct.lower().startswith("image/") or fn.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
            if is_img and (valid_size is None or valid_size <= MAX_IMAGE_SIZE):
                label = fn or "image"
                if ct:
                    label = f"{label} ({ct})"
                image_attachments.append(label)
                continue

            if is_video_attachment(att):
                label = fn or "video"
                ct_info = ct or infer_video_mime("", fn)
                video_attachments.append(f"{label} ({ct_info}{dur_suffix})")
                _add_unique_key(
                    video_keys,
                    build_media_dedup_key("video", attachment_id=valid_id, filename=fn, size=int(valid_size) if valid_size is not None else None),
                )
                continue

            if is_audio_attachment(att):
                label = fn or "audio"
                ct_info = ct or infer_audio_mime("", fn)
                audio_attachments.append(f"{label} ({ct_info}{dur_suffix})")
                _add_unique_key(
                    audio_keys,
                    build_media_dedup_key("audio", attachment_id=valid_id, filename=fn, size=int(valid_size) if valid_size is not None else None),
                )

    if isinstance(embeds, (list, tuple)):
        for emb in embeds:
            is_video_embed = False
            emb_url = _clean_str(_get_attr_or_key(emb, "url"))
            vid_kind, detected_vid_url = _classify_embed_video(emb)
            if vid_kind == "youtube" and detected_vid_url:
                is_video_embed = True
                yt_id = extract_youtube_video_id(detected_vid_url)
                canon = canonicalize_youtube_url(detected_vid_url)
                if yt_id and canon and yt_id not in seen_yt_ids:
                    seen_yt_ids.add(yt_id)
                    youtube_urls.append(canon)
                    _add_unique_key(video_keys, build_media_dedup_key("video", youtube_id=yt_id))
            elif vid_kind == "video" and detected_vid_url:
                is_video_embed = True
                if detected_vid_url not in seen_vid_urls:
                    seen_vid_urls.add(detected_vid_url)
                    video_urls.append(detected_vid_url)
                    _add_unique_key(video_keys, build_media_dedup_key("video", url=detected_vid_url))

            if is_video_embed and emb_url and emb_url not in video_embed_page_urls:
                video_embed_page_urls.append(emb_url)

            has_media = False
            for key in ("image", "thumbnail", "video"):
                media_obj = _get_attr_or_key(emb, key)
                if isinstance(media_obj, dict):
                    if isinstance(media_obj.get("url"), str) or isinstance(media_obj.get("proxy_url"), str):
                        has_media = True
                        break
                elif media_obj is not None:
                    if isinstance(getattr(media_obj, "url", None), str) or isinstance(getattr(media_obj, "proxy_url", None), str):
                        has_media = True
                        break
            if has_media and not is_video_embed:
                label = (
                    _clean_str(_get_attr_or_key(emb, "title"))
                    or _clean_str(_get_attr_or_key(_get_attr_or_key(emb, "author"), "name"))
                    or _clean_str(_get_attr_or_key(emb, "type"))
                    or "media embed"
                )
                embed_descriptions.append(label)

    if isinstance(content, str) and content:
        for raw_u in re.findall(r'https?://[^\s<>"\'`]+', content):
            clean_u = re.sub(r'[.,;:!?)]+$', '', raw_u)
            if not clean_u or clean_u in seen_urls:
                continue
            seen_urls.add(clean_u)
            urls.append(clean_u)
            if is_youtube_url(clean_u):
                yt_id = extract_youtube_video_id(clean_u)
                canon = canonicalize_youtube_url(clean_u)
                if yt_id and canon and yt_id not in seen_yt_ids:
                    seen_yt_ids.add(yt_id)
                    youtube_urls.append(canon)
                    _add_unique_key(video_keys, build_media_dedup_key("video", youtube_id=yt_id))
            elif is_direct_video_url(clean_u) or is_hls_playlist_url(clean_u):
                if clean_u not in seen_vid_urls:
                    seen_vid_urls.add(clean_u)
                    video_urls.append(clean_u)
                    _add_unique_key(video_keys, build_media_dedup_key("video", url=clean_u))
            elif is_direct_audio_url(clean_u):
                if clean_u not in seen_aud_urls:
                    seen_aud_urls.add(clean_u)
                    audio_urls.append(clean_u)
                    _add_unique_key(audio_keys, build_media_dedup_key("audio", url=clean_u))

    return {
        "image_attachments": image_attachments,
        "audio_attachments": audio_attachments,
        "video_attachments": video_attachments,
        "youtube_urls": youtube_urls,
        "video_urls": video_urls,
        "video_embed_page_urls": video_embed_page_urls,
        "audio_urls": audio_urls,
        "embeds": embed_descriptions,
        "urls": urls,
        "video_keys": video_keys,
        "audio_keys": audio_keys,
    }


def _inspect_message_media(msg: Any, extra_embeds: Optional[List[Any]] = None) -> Dict[str, Any]:
    """
    Collects lightweight metadata about potential images, audio, and video in a Discord message
    (attachments, embeds, URLs, and forwarded snapshots) without network downloads.
    """
    if msg is None:
        return {
            "image_attachments": [],
            "audio_attachments": [],
            "video_attachments": [],
            "youtube_urls": [],
            "video_urls": [],
            "video_embed_page_urls": [],
            "audio_urls": [],
            "embeds": [],
            "urls": [],
            "video_keys": [],
            "audio_keys": [],
            "snapshot_media": {"has_media": False, "attachments": 0, "audio": 0, "videos": 0, "embeds": 0, "urls": 0},
            "has_image_media": False,
            "has_audio_media": False,
            "has_video_media": False,
            "has_media": False,
        }

    msg_embeds = getattr(msg, "embeds", None)
    effective_embeds = msg_embeds if isinstance(msg_embeds, (list, tuple)) and msg_embeds else extra_embeds

    direct = _inspect_source_media(
        attachments=getattr(msg, "attachments", None),
        embeds=effective_embeds,
        content=getattr(msg, "content", None),
    )

    snap_att_count = 0
    snap_aud_count = 0
    snap_vid_count = 0
    snap_emb_count = 0
    snap_url_count = 0
    snap_non_media_url_count = 0
    all_video_keys = list(direct["video_keys"])
    all_audio_keys = list(direct["audio_keys"])

    for snapshot in _get_message_snapshots(msg):
        s_cnt, s_att, s_emb = _unpack_snapshot(snapshot)
        snap_info = _inspect_source_media(s_att, s_emb, s_cnt)
        snap_att_count += len(snap_info["image_attachments"])
        snap_aud_count += len(snap_info["audio_attachments"]) + len(snap_info["audio_urls"])
        snap_vid_count += len(snap_info["video_attachments"]) + len(snap_info["youtube_urls"]) + len(snap_info["video_urls"])
        snap_emb_count += len(snap_info["embeds"])
        snap_url_count += len(snap_info["urls"])
        snap_page_urls = snap_info["video_embed_page_urls"]
        snap_non_media_url_count += len([
            u for u in snap_info["urls"]
            if (
                u not in snap_info["video_urls"]
                and u not in snap_info["audio_urls"]
                and not is_youtube_url(u)
                and not _url_matches_video_embed_page(u, snap_page_urls)
            )
        ])
        for k in snap_info["video_keys"]:
            if k not in all_video_keys:
                all_video_keys.append(k)
        for k in snap_info["audio_keys"]:
            if k not in all_audio_keys:
                all_audio_keys.append(k)

    snap_has_media = (snap_att_count + snap_aud_count + snap_vid_count + snap_emb_count + snap_url_count) > 0
    direct_page_urls = direct["video_embed_page_urls"]
    non_media_urls = [
        u for u in direct["urls"]
        if (
            u not in direct["video_urls"]
            and u not in direct["audio_urls"]
            and not is_youtube_url(u)
            and not _url_matches_video_embed_page(u, direct_page_urls)
        )
    ]
    has_image_media = bool(
        direct["image_attachments"]
        or direct["embeds"]
        or non_media_urls
        or snap_att_count > 0
        or snap_emb_count > 0
        or snap_non_media_url_count > 0
    )
    has_audio_media = bool(direct["audio_attachments"] or direct["audio_urls"] or snap_aud_count > 0)
    has_video_media = bool(
        direct["video_attachments"]
        or direct["youtube_urls"]
        or direct["video_urls"]
        or snap_vid_count > 0
    )
    has_media = bool(has_image_media or has_audio_media or has_video_media or snap_has_media)

    return {
        "image_attachments": direct["image_attachments"],
        "audio_attachments": direct["audio_attachments"],
        "video_attachments": direct["video_attachments"],
        "youtube_urls": direct["youtube_urls"],
        "video_urls": direct["video_urls"],
        "video_embed_page_urls": direct_page_urls,
        "audio_urls": direct["audio_urls"],
        "embeds": direct["embeds"],
        "urls": direct["urls"],
        "video_keys": all_video_keys,
        "audio_keys": all_audio_keys,
        "snapshot_media": {
            "has_media": snap_has_media,
            "attachments": snap_att_count,
            "audio": snap_aud_count,
            "videos": snap_vid_count,
            "embeds": snap_emb_count,
            "urls": snap_url_count,
        },
        "has_image_media": has_image_media,
        "has_audio_media": has_audio_media,
        "has_video_media": has_video_media,
        "has_media": has_media,
    }


def chunk_discord_message(content: str, max_len: int = 2000) -> List[str]:
    """
    Splits a response into <= max_len Discord message chunks without breaking
    source citations, markdown hyperlinks, URLs, or lines across messages.
    """
    if not content:
        return [content]
    content = consolidate_source_citations(content)
    if len(content) <= max_len:
        return [content]

    link_or_url_re = re.compile(r'\[[^\]]+\]\(<?https?://[^)\s>]+>?\)|<?https?://[^\s>]+>?')
    chunks: List[str] = []
    remaining = content

    while len(remaining) > max_len:
        window = remaining[:max_len + 1]
        split_at: Optional[int] = None

        # Priority 1: Keep a trailing -# Source: block together if it fits in one message
        for m in re.finditer(r'\n\n', window):
            idx = m.start()
            if idx > 0:
                after = remaining[idx + 2:].lstrip('\r\n')
                if after.lower().startswith("-# source:") and len(after) <= max_len:
                    split_at = idx
                    break

        if split_at is None:
            para_idx = window.rfind('\n\n')
            if para_idx >= max_len // 2:
                split_at = para_idx

        # Priority 2: Split on a single line boundary so no source/footer line is broken
        if split_at is None:
            nl_idx = window.rfind('\n')
            if nl_idx > 0:
                split_at = nl_idx

        # Priority 3: Protect inline markdown links / bare URLs and split on whitespace
        if split_at is None:
            limit = max_len
            for m in link_or_url_re.finditer(remaining):
                start, end = m.start(), m.end()
                if start >= max_len:
                    break
                if 0 < start < max_len < end and (end - start) <= max_len:
                    limit = start
                    break

            search_slice = remaining[:limit + 1]
            ws_idx = max(search_slice.rfind(' '), search_slice.rfind('\t'))
            if ws_idx > 0:
                split_at = ws_idx
            elif limit < max_len and limit > 0:
                split_at = limit

        # Priority 4: Hard split fallback for single unbreakable tokens > max_len
        if split_at is None or split_at <= 0:
            split_at = max_len

        chunk = remaining[:split_at].rstrip()
        rest = remaining[split_at:].lstrip('\r\n ')
        if not chunk:
            chunk = remaining[:max_len]
            rest = remaining[max_len:]

        chunks.append(chunk)
        remaining = rest

    if remaining:
        chunks.append(remaining)

    return chunks or [content]


_CODE_FENCE_LANG_EXT: Dict[str, Tuple[str, str]] = {
    "python": ("script", ".py"),
    "py": ("script", ".py"),
    "py3": ("script", ".py"),
    "javascript": ("script", ".js"),
    "js": ("script", ".js"),
    "mjs": ("script", ".mjs"),
    "cjs": ("script", ".cjs"),
    "typescript": ("script", ".ts"),
    "ts": ("script", ".ts"),
    "jsx": ("component", ".jsx"),
    "tsx": ("component", ".tsx"),
    "html": ("page", ".html"),
    "htm": ("page", ".html"),
    "css": ("styles", ".css"),
    "scss": ("styles", ".scss"),
    "svg": ("graphic", ".svg"),
    "json": ("data", ".json"),
    "jsonc": ("data", ".json"),
    "yaml": ("config", ".yaml"),
    "yml": ("config", ".yaml"),
    "toml": ("config", ".toml"),
    "ini": ("config", ".ini"),
    "xml": ("data", ".xml"),
    "csv": ("data", ".csv"),
    "tsv": ("data", ".tsv"),
    "sql": ("query", ".sql"),
    "bash": ("script", ".sh"),
    "sh": ("script", ".sh"),
    "shell": ("script", ".sh"),
    "zsh": ("script", ".sh"),
    "powershell": ("script", ".ps1"),
    "ps1": ("script", ".ps1"),
    "bat": ("script", ".bat"),
    "batch": ("script", ".bat"),
    "cmd": ("script", ".bat"),
    "c": ("program", ".c"),
    "h": ("header", ".h"),
    "cpp": ("program", ".cpp"),
    "c++": ("program", ".cpp"),
    "cxx": ("program", ".cpp"),
    "hpp": ("header", ".hpp"),
    "csharp": ("program", ".cs"),
    "cs": ("program", ".cs"),
    "c#": ("program", ".cs"),
    "java": ("Main", ".java"),
    "kotlin": ("main", ".kt"),
    "kt": ("main", ".kt"),
    "go": ("main", ".go"),
    "golang": ("main", ".go"),
    "rust": ("main", ".rs"),
    "rs": ("main", ".rs"),
    "swift": ("main", ".swift"),
    "ruby": ("script", ".rb"),
    "rb": ("script", ".rb"),
    "php": ("script", ".php"),
    "lua": ("script", ".lua"),
    "r": ("script", ".r"),
    "perl": ("script", ".pl"),
    "pl": ("script", ".pl"),
    "markdown": ("response", ".md"),
    "md": ("response", ".md"),
    "text": ("response", ".txt"),
    "txt": ("response", ".txt"),
    "plaintext": ("response", ".txt"),
    "srt": ("subtitles", ".srt"),
    "vtt": ("subtitles", ".vtt"),
    "diff": ("changes", ".diff"),
    "patch": ("changes", ".patch"),
}

_EXPLICIT_TXT_EXT_RE = re.compile(
    r"(?:(?<!\w)\.txt\b|\btxt\s+file\b|\bplain\s+text\s+file\b)",
    re.IGNORECASE,
)


def _extract_standalone_code_block(text: str) -> Optional[Tuple[str, str]]:
    """
    If `text` consists strictly of a single fenced code/data block (no surrounding prose
    and no inner fence boundaries) with a recognized language tag, returns `(lang, inner_code)`.
    Otherwise returns None.
    """
    stripped = (text or "").strip()
    if not stripped:
        return None
    open_match = re.match(r"^(`{3,}|~{3,})([a-zA-Z0-9_+#.-]+)[ \t]*\r?\n", stripped)
    if not open_match:
        return None
    fence = open_match.group(1)
    fence_char = fence[0]
    fence_len = len(fence)
    lang = open_match.group(2).strip().lower()
    if lang not in _CODE_FENCE_LANG_EXT:
        return None

    rest = stripped[open_match.end():]
    close_match = re.search(
        rf"\r?\n[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$",
        rest,
    )
    if not close_match:
        return None

    inner = rest[:close_match.start()]
    # Ensure there is no intermediate closing fence (i.e. multiple code blocks in one response)
    inner_fence_re = re.compile(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", re.MULTILINE)
    if inner_fence_re.search(inner):
        return None

    return lang, inner


def _build_response_text_filename(
    prompt: str,
    videos: List[Dict[str, Any]],
    audio: List[Dict[str, Any]],
    actual_video_mode: Optional[str],
    extension: str = ".md",
) -> str:
    """Builds a safe ASCII filename (defaulting to .md) for attaching long or file-oriented responses."""
    ext = extension if extension.startswith(".") else f".{extension}"
    raw_label = ""
    if videos and isinstance(videos[0], dict):
        raw_label = str(videos[0].get("title") or videos[0].get("label") or videos[0].get("filename") or "")
    elif audio and isinstance(audio[0], dict):
        raw_label = str(audio[0].get("label") or audio[0].get("filename") or "")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_label).strip("_").lower()[:40]

    prompt_lower = (prompt or "").lower()
    wants_transcript = (
        actual_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY
        or any(word in prompt_lower for word in ("transcript", "transcribe", "transcription"))
    )
    if wants_transcript:
        return f"transcript_{slug}{ext}" if slug else f"transcript{ext}"
    if videos:
        return f"video_{slug}{ext}" if slug else f"video_response{ext}"
    if audio:
        return f"audio_{slug}{ext}" if slug else f"audio_response{ext}"
    return f"response{ext}"


def _prepare_response_file_attachment(
    clean_body: str,
    prompt: str,
    videos: List[Dict[str, Any]],
    audio: List[Dict[str, Any]],
    actual_video_mode: Optional[str],
    user_prompt: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Determines the attachment `(filename, file_content)` for an exported response:
    1. Honors an explicit `.txt` / plain text file request from the user.
    2. If the entire response is a single fenced code/data block (no surrounding prose)
       with a recognized language tag, unwraps the outer fence and uses the native
       extension (e.g., `script.py`, `data.json`, `page.html`, `subtitles.srt`).
    3. Otherwise defaults to Markdown (`.md`) so Discord renders headings, formatting,
       code blocks, and tables natively.
    """
    explicit_src = user_prompt if user_prompt is not None else prompt
    explicit_txt = bool(explicit_src and _EXPLICIT_TXT_EXT_RE.search(explicit_src))

    standalone = _extract_standalone_code_block(clean_body)
    if explicit_txt:
        content = standalone[1] if standalone and standalone[0] in ("text", "txt", "plaintext") else clean_body
        filename = _build_response_text_filename(prompt, videos, audio, actual_video_mode, extension=".txt")
        return filename, content

    if standalone is not None:
        lang, inner_code = standalone
        base_name, ext = _CODE_FENCE_LANG_EXT[lang]
        if ext in (".srt", ".vtt") and (videos or audio):
            filename = _build_response_text_filename(prompt, videos, audio, actual_video_mode, extension=ext)
        elif ext in (".md", ".txt") and (videos or audio):
            filename = _build_response_text_filename(prompt, videos, audio, actual_video_mode, extension=ext)
        else:
            filename = f"{base_name}{ext}"
        return filename, inner_code

    filename = _build_response_text_filename(prompt, videos, audio, actual_video_mode, extension=".md")
    return filename, clean_body


def _should_attach_response_file(
    discord_response: str,
    clean_body: str,
    long_threshold: int,
    prompt: str = "",
    routing_decision: Any = None,
) -> Tuple[bool, str]:
    """
    Determines whether a response should be attached as a file (.md / code / .txt).

    Returns (should_attach, reason) where reason is:
    - ""         : send inline (chunked across messages if > 2000 chars)
    - "length"   : response exceeds the configured long-output character threshold (default 4000)
    - "explicit" : user explicitly asked for a file / attachment
    - "task"     : decision model determined the task specifically benefits from an external file
                   (e.g., writing a full program/script or transcribing media) and output is substantial
    """
    if not long_threshold or long_threshold <= 0:
        return False, ""
    if len(discord_response) > long_threshold:
        return True, "length"
    if prompt_requests_file_output(prompt):
        return True, "explicit"
    if (
        routing_decision is not None
        and bool(getattr(routing_decision, "wants_file_output", False))
        and len(clean_body) >= FILE_OUTPUT_TASK_MIN_CHARS
    ):
        return True, "task"
    return False, ""


def _build_long_response_message(
    clean_body: str,
    filename: str,
    footer_lines: List[str],
    max_len: int = 2000,
    reason: str = "length",
) -> str:
    """
    Formats a concise <= max_len Discord reply summarizing an attached file output,
    including a safe preview snippet and all trailing -# footer lines.
    """
    if reason == "length":
        header = f"📄 Response is {len(clean_body):,} characters — full output attached as `{filename}`."
    else:
        header = f"📄 Output attached as `{filename}` ({len(clean_body):,} characters)."
    footer_block = "\n".join(line for line in footer_lines if line)
    suffix = f"\n{footer_block}" if footer_block else ""
    overhead = len(header) + len(suffix)
    available = max_len - overhead

    preview = ""
    if available > 40:
        target = min(450, available - 4)  # room for "\n\n" and optional closing fence
        snippet = clean_body[:target]
        if len(clean_body) > target:
            nl_cut = snippet.rfind("\n")
            ws_cut = max(snippet.rfind(" "), snippet.rfind("\t"))
            if nl_cut >= target // 2:
                snippet = snippet[:nl_cut]
            elif ws_cut >= target // 2:
                snippet = snippet[:ws_cut]
            snippet = snippet.rstrip() + "..."
        if snippet.count("```") % 2 == 1:
            fence_close = "\n```"
            if len(header) + 2 + len(snippet) + len(fence_close) + len(suffix) <= max_len:
                snippet += fence_close
            else:
                snippet = snippet[:max(0, max_len - len(header) - 2 - len(fence_close) - len(suffix) - 3)].rstrip() + "..." + fence_close
        candidate = f"\n\n{snippet}" if snippet else ""
        if len(header) + len(candidate) + len(suffix) <= max_len:
            preview = candidate

    msg = f"{header}{preview}{suffix}"
    if len(msg) > max_len:
        msg = f"{header}{suffix}"[:max_len]
    return msg


MAX_ROLE_MEMBERS_FOR_PING = 5


async def should_respond_to_message(bot: Any, message: discord.Message) -> bool:
    """
    Determines whether the bot should respond to an incoming message.

    Rules:
    - Never respond to messages sent by the bot itself or its webhooks.
    - Ignore @everyone and @here pings (unless the bot is explicitly mentioned directly).
    - Respond to direct user mentions (@BotName).
    - Respond to direct messages (DMs).
    - Respond when replying to a message sent by the bot or one of the bot's webhooks.
    - Respond to role pings (@RoleName) if the role is assigned to the bot
      and the role has less than 5 members.
    """
    if message.author == bot.user:
        return False

    # Never respond to messages sent by the bot's own webhooks
    if getattr(message, "webhook_id", None):
        if hasattr(bot, "is_bot_webhook_id") and await bot.is_bot_webhook_id(message.webhook_id, message.channel):
            return False

    # In direct messages (DMs), always respond
    if message.guild is None:
        return True

    # Check for explicit direct user mention (@BotName)
    if bot.user in message.mentions:
        return True
    if bot.user and hasattr(bot.user, "id") and isinstance(getattr(message, "content", None), str):
        if f"<@{bot.user.id}>" in message.content or f"<@!{bot.user.id}>" in message.content:
            return True

    # Check if this message is a reply to a message sent by the bot or the bot's webhooks
    if message.reference and getattr(message.reference, "message_id", None):
        ref_type = getattr(message.reference, "type", None)
        is_forward_ref = (
            ref_type == 1
            or getattr(ref_type, "value", None) == 1
            or str(ref_type).lower().endswith("forward")
        )
        if not is_forward_ref:
            ref_msg = getattr(message.reference, "resolved", None)
            if not isinstance(ref_msg, discord.Message):
                try:
                    ref_msg = await message.channel.fetch_message(message.reference.message_id)
                except Exception:
                    ref_msg = None

            if ref_msg:
                # 1. Did the bot send the referenced message directly?
                if (bot.user and ref_msg.author == bot.user) or (bot.user and getattr(ref_msg.author, "id", None) == bot.user.id):
                    print(f"Triggered by direct reply to bot's message ({ref_msg.id}) by {getattr(message.author, 'name', 'user')} in #{message.channel}")
                    return True

                # 2. Was the referenced message sent by one of our bot's webhooks?
                if getattr(ref_msg, "webhook_id", None):
                    if hasattr(bot, "is_bot_webhook_id") and await bot.is_bot_webhook_id(ref_msg.webhook_id, message.channel):
                        print(f"Triggered by reply to bot webhook message ({ref_msg.id}, webhook {ref_msg.webhook_id}) by {getattr(message.author, 'name', 'user')} in #{message.channel}")
                        return True

    # Check for role mentions
    if message.role_mentions:
        bot_member = message.guild.me
        if bot_member is None:
            bot_member = message.guild.get_member(bot.user.id)
        if bot_member is None:
            try:
                bot_member = await message.guild.fetch_member(bot.user.id)
            except Exception as e:
                print(f"Could not fetch bot member in guild {message.guild.id}: {e}")
                bot_member = None

        bot_roles = set(bot_member.roles) if bot_member else set()

        for role in message.role_mentions:
            # Ignore @everyone default role
            if role.is_default():
                continue

            # The role must be assigned to the bot
            if role not in bot_roles:
                continue

            # Only respond if the role has less than 5 members
            member_count = len(role.members) if hasattr(role, 'members') and role.members is not None else 1
            if member_count < MAX_ROLE_MEMBERS_FOR_PING:
                print(f"Triggered by role ping '@{role.name}' ({member_count} member(s) < {MAX_ROLE_MEMBERS_FOR_PING}) in #{message.channel}")
                return True
            else:
                print(f"Ignored role ping '@{role.name}': has {member_count} member(s) (must be < {MAX_ROLE_MEMBERS_FOR_PING})")

    return False


def _truncate_button_label(text: str, max_len: int = 80) -> str:
    """Truncates a Discord button label cleanly to stay within Discord's 80-char limit."""
    clean = str(text or "").strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1] + "…"


class VideoFallbackView(_BaseDiscordView):
    """
    Interactive Discord button view shown when Agentic Video Mode cannot run on the
    selected or fallback model. Never degrades silently to static full-video mode.
    """

    def __init__(
        self,
        bot: Any,
        channel: Any,
        author_id: int,
        status_msg: Any,
        prompt: str,
        history: List[Dict[str, str]],
        current_system_prompt: str,
        current_prompt_name: str,
        images: Optional[List[Dict[str, Any]]],
        audio: Optional[List[Dict[str, Any]]],
        videos: Optional[List[Dict[str, Any]]],
        routing_decision: Any,
        fallback_info: Dict[str, Any],
        pending_gemini_files: Optional[List[str]] = None,
        timeout: float = 120.0,
        reply_message: Any = None,
    ):
        if _BaseDiscordView is not object:
            try:
                super().__init__(timeout=timeout)
            except TypeError:
                super().__init__()
                self.timeout = timeout
        else:
            self.timeout = timeout
            self.children: List[Any] = []

        self.bot = bot
        self.channel = channel
        self.author_id = author_id
        self.status_msg = status_msg
        self.reply_message = reply_message
        self.prompt = prompt
        self.history = history
        self.current_system_prompt = current_system_prompt
        self.current_prompt_name = current_prompt_name
        self.images = images or []
        self.audio = audio or []
        self.videos = videos or []
        self.routing_decision = routing_decision
        self.fallback_info = dict(fallback_info or {})
        self.pending_gemini_files: List[str] = list(dict.fromkeys(f for f in (pending_gemini_files or []) if f))

        self.stage: str = str(self.fallback_info.get("stage") or "primary_unsupported")
        self.primary_model: str = str(self.fallback_info.get("primary_model") or getattr(bot, "gemini_model", ""))
        self.fallback_model: Optional[str] = self.fallback_info.get("fallback_model")
        self.fallback_supports_agentic: bool = bool(self.fallback_info.get("fallback_supports_agentic"))
        self.reason: str = str(self.fallback_info.get("reason") or "unavailable")
        self._resolved = False
        self.action_buttons: List[Dict[str, Any]] = []

        if not hasattr(self, "children") or self.children is None:
            self.children = []

        btn_cls = getattr(_DISCORD_UI, "Button", None) if _DISCORD_UI is not None else None
        style_enum = getattr(discord, "ButtonStyle", None)
        primary_style = getattr(style_enum, "primary", "primary")
        secondary_style = getattr(style_enum, "secondary", "secondary")
        danger_style = getattr(style_enum, "danger", "danger")

        def _add_button(label: str, custom_id: str, style: Any, callback: Any) -> None:
            truncated = _truncate_button_label(label)
            self.action_buttons.append({
                "label": truncated,
                "custom_id": custom_id,
                "style": style,
                "callback": callback,
            })
            if btn_cls is None:
                return
            try:
                btn = btn_cls(label=truncated, style=style, custom_id=custom_id)
                btn.callback = callback
                add_item_fn = getattr(self, "add_item", None)
                if callable(add_item_fn):
                    add_item_fn(btn)
                else:
                    self.children.append(btn)
            except Exception as exc:
                print(f"Warning: Could not attach Discord button '{truncated}': {exc}")

        if self.stage == "fallback_unsupported":
            fb_label = self.fallback_model or "fallback"
            _add_button(f"📝 Transcript Only ({fb_label})", "video_fb_transcript_only", primary_style, self.handle_transcript_only)
            _add_button(f"🎧 Audio Only ({fb_label})", "video_fb_audio_only", secondary_style, self.handle_audio_only)
            _add_button(f"🔄 Retry on {self.primary_model}", "video_fb_retry_primary", secondary_style, self.handle_retry_primary)
            _add_button("❌ Cancel", "video_fb_cancel", danger_style, self.handle_cancel)
        else:
            _add_button(f"📝 Transcript Only ({self.primary_model})", "video_fb_transcript_only", primary_style, self.handle_transcript_only)
            _add_button(f"🎧 Audio Only ({self.primary_model})", "video_fb_audio_only", secondary_style, self.handle_audio_only)
            if (
                self.fallback_supports_agentic
                and self.fallback_model
                and self.fallback_model.strip().lower() != self.primary_model.strip().lower()
            ):
                _add_button(
                    f"🎬 Agentic on {self.fallback_model}",
                    "video_fb_agentic_fallback",
                    secondary_style,
                    self.handle_agentic_fallback,
                )
            _add_button("❌ Cancel", "video_fb_cancel", danger_style, self.handle_cancel)

    def _disable_all_buttons(self) -> None:
        for child in getattr(self, "children", None) or []:
            try:
                child.disabled = True
            except Exception:
                pass
        for desc in self.action_buttons:
            desc["disabled"] = True

    async def _edit_status(self, content: str, view: Any = None) -> None:
        if not self.status_msg:
            return
        try:
            await self.status_msg.edit(content=content, view=view)
        except TypeError:
            await self.status_msg.edit(content=content)
        except Exception as exc:
            print(f"Error editing video fallback status message: {exc}")

    async def _send_ephemeral(self, interaction: Any, content: str) -> None:
        resp = getattr(interaction, "response", None)
        if resp is not None:
            is_done_fn = getattr(resp, "is_done", None)
            already_done = bool(is_done_fn()) if callable(is_done_fn) else False
            if not already_done:
                send_fn = getattr(resp, "send_message", None)
                if callable(send_fn):
                    try:
                        await send_fn(content, ephemeral=True)
                        return
                    except Exception:
                        pass
        followup = getattr(interaction, "followup", None)
        if followup is not None:
            send_fn = getattr(followup, "send", None)
            if callable(send_fn):
                try:
                    await send_fn(content, ephemeral=True)
                except Exception:
                    pass

    async def _defer_interaction(self, interaction: Any) -> None:
        resp = getattr(interaction, "response", None)
        if resp is None:
            return
        is_done_fn = getattr(resp, "is_done", None)
        if callable(is_done_fn) and is_done_fn():
            return
        defer_fn = getattr(resp, "defer", None)
        if callable(defer_fn):
            try:
                await defer_fn()
            except Exception:
                pass

    def _is_authorized(self, interaction: Any) -> bool:
        user = getattr(interaction, "user", None)
        if user is None:
            return False
        if getattr(user, "id", None) == self.author_id:
            return True
        perms = getattr(user, "guild_permissions", None)
        return getattr(perms, "administrator", False) is True

    async def _claim_interaction(self, interaction: Any, check_active_media: bool = False) -> bool:
        if not self._is_authorized(interaction):
            await self._send_ephemeral(
                interaction,
                "❌ Only the user who sent this request (or a server Administrator) can choose an option.",
            )
            return False
        if self._resolved:
            await self._send_ephemeral(interaction, "ℹ️ This video option has already been handled or timed out.")
            return False
        if check_active_media:
            if hasattr(self.bot, "get_budget_status"):
                budget = self.bot.get_budget_status()
                if budget.get("is_exceeded"):
                    await self._send_ephemeral(
                        interaction,
                        "💸 **API Budget Reached**: Daily or monthly spend limit has been reached. Video processing is paused until the budget resets.",
                    )
                    return False
            if self.author_id in self.bot._active_media_users:
                await self._send_ephemeral(
                    interaction,
                    "⏳ You already have an active audio/video request in progress. Please wait for it to finish.",
                )
                return False
            if len(self.bot._active_media_users) >= MAX_GLOBAL_CONCURRENT_MEDIA:
                await self._send_ephemeral(
                    interaction,
                    f"⏳ The bot is already processing the maximum of **{MAX_GLOBAL_CONCURRENT_MEDIA}** concurrent media requests. Please try again shortly.",
                )
                return False
        self._resolved = True
        self._disable_all_buttons()
        await self._defer_interaction(interaction)
        return True

    async def _run_followup_action(
        self,
        interaction: Any,
        target_model: str,
        target_fallback: Optional[str],
        video_mode: str,
        allow_fallback: bool,
        status_text: str,
        mark_fallback: bool = False,
        fallback_reason_override: Optional[str] = None,
    ) -> None:
        if not await self._claim_interaction(interaction, check_active_media=True):
            return

        self.bot._active_media_users.add(self.author_id)
        all_pending_files = list(self.pending_gemini_files)
        handed_off_to_new_view = False
        try:
            await self._edit_status(status_text, view=None)

            async def _update_status(text: str) -> None:
                await self._edit_status(text, view=None)

            resp_metadata: Dict[str, Any] = {}
            llm_response = await get_llm_response(
                self.prompt,
                self.current_system_prompt,
                thinking_enabled=self.bot.thinking_enabled,
                history=self.history,
                grounding=self.bot.grounding_mode,
                status_callback=_update_status,
                provider="GEMINI",
                model=target_model,
                images=self.images if self.images else None,
                audio=self.audio if self.audio else None,
                videos=self.videos if self.videos else None,
                video_mode=video_mode,
                allow_fallback=allow_fallback,
                metadata=resp_metadata,
                temperature=self.bot.temperature,
                fallback_model=target_fallback,
                timeout=self.bot.gemini_timeout,
                fallback_timeout=self.bot.gemini_fallback_timeout,
                routing_decision=self.routing_decision,
            )

            for fn in resp_metadata.get("pending_gemini_files") or []:
                if fn and fn not in all_pending_files:
                    all_pending_files.append(fn)

            if resp_metadata.get("agentic_fallback_required"):
                new_view = VideoFallbackView(
                    bot=self.bot,
                    channel=self.channel,
                    author_id=self.author_id,
                    status_msg=self.status_msg,
                    prompt=self.prompt,
                    history=self.history,
                    current_system_prompt=self.current_system_prompt,
                    current_prompt_name=self.current_prompt_name,
                    images=self.images,
                    audio=self.audio,
                    videos=self.videos,
                    routing_decision=self.routing_decision,
                    fallback_info=resp_metadata["agentic_fallback_required"],
                    pending_gemini_files=all_pending_files,
                    timeout=self.timeout or 120.0,
                    reply_message=self.reply_message,
                )
                handed_off_to_new_view = True
                await self._edit_status(llm_response or "⚠️ Agentic Video Mode unavailable.", view=new_view)
                return

            if mark_fallback:
                resp_metadata["fallback_used"] = True
                resp_metadata["primary_model"] = self.primary_model
                resp_metadata["fallback_model"] = target_model
                resp_metadata["model"] = target_model
                resp_metadata["fallback_reason"] = fallback_reason_override or self.reason
                api_calls = resp_metadata.get("api_calls")
                if isinstance(api_calls, list) and api_calls and isinstance(api_calls[-1], dict):
                    api_calls[-1]["fallback_used"] = True

            await self.bot._finalize_and_deliver_response(
                channel=self.channel,
                author_id=self.author_id,
                status_msg=self.status_msg,
                prompt=self.prompt,
                llm_response=llm_response,
                resp_metadata=resp_metadata,
                routing_decision=self.routing_decision,
                current_system_prompt=self.current_system_prompt,
                current_prompt_name=self.current_prompt_name,
                images=self.images,
                audio=self.audio,
                videos=self.videos,
                reply_message=self.reply_message,
            )
        except Exception as exc:
            print(f"Error in VideoFallbackView action: {exc}")
            await self._edit_status(f"⚠️ An unexpected error occurred: {exc}", view=None)
        finally:
            self.bot._active_media_users.discard(self.author_id)
            if not handed_off_to_new_view and all_pending_files:
                await self.bot._cleanup_gemini_files(all_pending_files)

    async def handle_transcript_only(self, interaction: Any) -> None:
        if self.stage == "fallback_unsupported" and self.fallback_model:
            await self._run_followup_action(
                interaction=interaction,
                target_model=self.fallback_model,
                target_fallback=None,
                video_mode=VIDEO_MODE_TRANSCRIPT_ONLY,
                allow_fallback=False,
                status_text=f"📝 **Processing video transcript only** using `{self.fallback_model}`...",
                mark_fallback=True,
                fallback_reason_override=f"{self.reason}; transcript-only",
            )
        else:
            await self._run_followup_action(
                interaction=interaction,
                target_model=self.primary_model,
                target_fallback=self.fallback_model,
                video_mode=VIDEO_MODE_TRANSCRIPT_ONLY,
                allow_fallback=True,
                status_text=f"📝 **Processing video transcript only** using `{self.primary_model}`...",
                mark_fallback=False,
            )

    async def handle_audio_only(self, interaction: Any) -> None:
        if self.stage == "fallback_unsupported" and self.fallback_model:
            await self._run_followup_action(
                interaction=interaction,
                target_model=self.fallback_model,
                target_fallback=None,
                video_mode=VIDEO_MODE_AUDIO_ONLY,
                allow_fallback=False,
                status_text=f"🎧 **Processing video audio only** using `{self.fallback_model}`...",
                mark_fallback=True,
                fallback_reason_override=f"{self.reason}; audio-only",
            )
        else:
            await self._run_followup_action(
                interaction=interaction,
                target_model=self.primary_model,
                target_fallback=self.fallback_model,
                video_mode=VIDEO_MODE_AUDIO_ONLY,
                allow_fallback=True,
                status_text=f"🎧 **Processing video audio only** using `{self.primary_model}`...",
                mark_fallback=False,
            )

    async def handle_retry_primary(self, interaction: Any) -> None:
        await self._run_followup_action(
            interaction=interaction,
            target_model=self.primary_model,
            target_fallback=self.fallback_model,
            video_mode=VIDEO_MODE_AGENTIC,
            allow_fallback=True,
            status_text=f"🔄 **Retrying video in Agentic Mode** on `{self.primary_model}`...",
            mark_fallback=False,
        )

    async def handle_agentic_fallback(self, interaction: Any) -> None:
        if not self.fallback_model:
            await self._send_ephemeral(interaction, "❌ No fallback model is configured.")
            return
        await self._run_followup_action(
            interaction=interaction,
            target_model=self.fallback_model,
            target_fallback=None,
            video_mode=VIDEO_MODE_AGENTIC,
            allow_fallback=False,
            status_text=f"🎬 **Processing video in Agentic Mode** on `{self.fallback_model}`...",
            mark_fallback=True,
            fallback_reason_override=self.reason,
        )

    async def handle_cancel(self, interaction: Any) -> None:
        if not await self._claim_interaction(interaction):
            return
        try:
            if self.pending_gemini_files:
                await self.bot._cleanup_gemini_files(self.pending_gemini_files)
            await self._edit_status("❌ Video processing canceled. No video quota was used.", view=None)
        except Exception as exc:
            print(f"Error canceling VideoFallbackView: {exc}")

    async def on_timeout(self) -> None:
        if self._resolved:
            return
        self._resolved = True
        self._disable_all_buttons()
        if self.pending_gemini_files:
            await self.bot._cleanup_gemini_files(self.pending_gemini_files)
        await self._edit_status(
            "⏱️ Video processing option timed out. No video quota was used.",
            view=None,
        )


class CachedMediaRewatchView(_BaseDiscordView):
    """
    Attaches a one-click '🔄 Re-watch Video' button to replies answered from cached video summary.
    Clicking removes the button, runs fresh video extraction/analysis, and edits the same reply in place.
    """

    def __init__(
        self,
        bot: Any,
        channel: Any,
        author_id: int,
        guild: Any,
        message: Any,
        referenced_message: Any,
        extra_curr_embeds: Optional[List[Any]],
        curr_media_info: Dict[str, Any],
        ref_media_info: Dict[str, Any],
        raw_prompt: str,
        base_prompt: str,
        history: List[Dict[str, str]],
        current_system_prompt: str,
        current_prompt_name: str,
        images: Optional[List[Dict[str, Any]]],
        routing_decision: Any,
        cached_video_keys: Optional[List[str]] = None,
        timeout: float = 300.0,
        reply_message: Any = None,
    ):
        if _BaseDiscordView is not object:
            try:
                super().__init__(timeout=timeout)
            except TypeError:
                super().__init__()
                self.timeout = timeout
        else:
            self.timeout = timeout
            self.children: List[Any] = []

        self.bot = bot
        self.channel = channel
        self.author_id = author_id
        self.guild = guild
        self.message = message
        self.referenced_message = referenced_message
        self.extra_curr_embeds = list(extra_curr_embeds or [])
        self.curr_media_info = curr_media_info
        self.ref_media_info = ref_media_info
        self.raw_prompt = raw_prompt or ""
        self.base_prompt = base_prompt or ""
        self.history = list(history or [])
        self.current_system_prompt = current_system_prompt
        self.current_prompt_name = current_prompt_name
        self.images = list(images or [])
        self.routing_decision = routing_decision
        self.cached_video_keys = list(cached_video_keys or [])
        self.reply_message = reply_message
        self.target_msg: Any = None
        self._resolved = False
        self.action_buttons: List[Dict[str, Any]] = []

        if not hasattr(self, "children") or self.children is None:
            self.children = []

        btn_cls = getattr(_DISCORD_UI, "Button", None) if _DISCORD_UI is not None else None
        style_enum = getattr(discord, "ButtonStyle", None)
        secondary_style = getattr(style_enum, "secondary", "secondary")
        label = _truncate_button_label("🔄 Re-watch Video")
        self.action_buttons.append({
            "label": label,
            "custom_id": "video_cache_rewatch",
            "style": secondary_style,
            "callback": self.handle_rewatch,
            "disabled": False,
        })
        if btn_cls is not None:
            try:
                btn = btn_cls(label=label, style=secondary_style, custom_id="video_cache_rewatch")
                btn.callback = self.handle_rewatch
                add_item_fn = getattr(self, "add_item", None)
                if callable(add_item_fn):
                    add_item_fn(btn)
                else:
                    self.children.append(btn)
            except Exception as exc:
                print(f"Warning: Could not attach Discord button '{label}': {exc}")

    def _disable_all_buttons(self) -> None:
        for child in getattr(self, "children", None) or []:
            try:
                child.disabled = True
            except Exception:
                pass
        for desc in self.action_buttons:
            desc["disabled"] = True

    async def _edit_target(self, content: Optional[str] = None, view: Any = None) -> None:
        if not self.target_msg:
            return
        try:
            if content is None:
                await self.target_msg.edit(view=view)
            else:
                await self.target_msg.edit(content=content, view=view)
        except TypeError:
            if content is not None:
                try:
                    await self.target_msg.edit(content=content)
                except Exception as exc:
                    print(f"Error editing rewatch target message: {exc}")
        except Exception as exc:
            print(f"Error editing rewatch target message: {exc}")

    async def _send_ephemeral(self, interaction: Any, content: str) -> None:
        resp = getattr(interaction, "response", None)
        if resp is not None:
            is_done_fn = getattr(resp, "is_done", None)
            already_done = bool(is_done_fn()) if callable(is_done_fn) else False
            if not already_done:
                send_fn = getattr(resp, "send_message", None)
                if callable(send_fn):
                    try:
                        await send_fn(content, ephemeral=True)
                        return
                    except Exception:
                        pass
        followup = getattr(interaction, "followup", None)
        if followup is not None:
            send_fn = getattr(followup, "send", None)
            if callable(send_fn):
                try:
                    await send_fn(content, ephemeral=True)
                except Exception:
                    pass

    async def _defer_interaction(self, interaction: Any) -> None:
        resp = getattr(interaction, "response", None)
        if resp is None:
            return
        is_done_fn = getattr(resp, "is_done", None)
        if callable(is_done_fn) and is_done_fn():
            return
        defer_fn = getattr(resp, "defer", None)
        if callable(defer_fn):
            try:
                await defer_fn()
            except Exception:
                pass

    def _is_authorized(self, interaction: Any) -> bool:
        user = getattr(interaction, "user", None)
        if user is None:
            return False
        if getattr(user, "id", None) == self.author_id:
            return True
        perms = getattr(user, "guild_permissions", None)
        return getattr(perms, "administrator", False) is True

    async def handle_rewatch(self, interaction: Any) -> None:
        if not self._is_authorized(interaction):
            await self._send_ephemeral(
                interaction,
                "❌ Only the user who sent this request (or a server Administrator) can re-watch this video.",
            )
            return
        if self._resolved:
            await self._send_ephemeral(
                interaction,
                "ℹ️ This video is already being re-watched or the option timed out.",
            )
            return

        clicker = getattr(interaction, "user", None)
        clicker_id = getattr(clicker, "id", self.author_id)

        if self.bot.llm_provider != "GEMINI":
            await self._send_ephemeral(
                interaction,
                f"⚠️ **Media Processing Unavailable**: Video processing requires **Google Gemini** (currently `{self.bot.llm_provider}`).",
            )
            return
        if self.bot.video_processing_mode == VIDEO_MODE_OFF:
            await self._send_ephemeral(
                interaction,
                "🚫 **Video Processing Disabled**: Video processing is currently turned off by an administrator.",
            )
            return
        allowed_media, role_err = self.bot.can_user_process_media(clicker, self.guild)
        if not allowed_media:
            await self._send_ephemeral(interaction, role_err or "🚫 You do not have permission to process video.")
            return
        budget = self.bot.get_budget_status()
        if budget.get("is_exceeded"):
            await self._send_ephemeral(
                interaction,
                "💸 **API Budget Reached**: Spend limit has been reached. Video processing is paused until the budget resets.",
            )
            return
        if clicker_id in self.bot._active_media_users:
            await self._send_ephemeral(
                interaction,
                "⏳ You already have an active audio/video request in progress. Please wait for it to finish.",
            )
            return
        if len(self.bot._active_media_users) >= MAX_GLOBAL_CONCURRENT_MEDIA:
            await self._send_ephemeral(
                interaction,
                f"⏳ The bot is already processing the maximum of **{MAX_GLOBAL_CONCURRENT_MEDIA}** concurrent audio/video requests. Please try again shortly.",
            )
            return
        cd_rem = self.bot.get_user_media_cooldown_remaining(clicker)
        if cd_rem > 0:
            await self._send_ephemeral(interaction, f"⏳ Please wait **{cd_rem}s** before sending another audio/video request.")
            return
        if self.bot.video_daily_limit <= 0:
            await self._send_ephemeral(interaction, "🚫 **Video Processing Disabled**: The daily video limit is set to **0** by an administrator.")
            return
        used_vid = self.bot.get_user_daily_media_usage(clicker_id, "video")
        if used_vid >= self.bot.video_daily_limit:
            await self._send_ephemeral(
                interaction,
                f"⏳ **Daily Video Limit Reached**: You have used **{used_vid}/{self.bot.video_daily_limit}** video requests today. Limits reset daily (failed attempts do not count).",
            )
            return

        self._resolved = True
        self._disable_all_buttons()
        await self._defer_interaction(interaction)

        effective_mode = self.bot.video_processing_mode
        budget_downgraded = False
        decision_downgraded = False
        if budget.get("is_warning") and effective_mode == VIDEO_MODE_AGENTIC:
            effective_mode = VIDEO_MODE_AUDIO_ONLY
            budget_downgraded = True
        if self.routing_decision is not None:
            effective_mode, decision_downgraded = resolve_downgraded_video_mode(
                effective_mode,
                getattr(self.routing_decision, "suggested_video_mode", None),
            )
        _, forced_mode = _prompt_requires_fresh_video_watch(self.raw_prompt, [])
        if forced_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
            next_mode, was_down = resolve_downgraded_video_mode(effective_mode, VIDEO_MODE_TRANSCRIPT_ONLY)
            if was_down:
                effective_mode = next_mode
                decision_downgraded = True

        if effective_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
            mode_note = "transcript-only"
        elif effective_mode == VIDEO_MODE_AUDIO_ONLY:
            mode_note = "audio-only"
        else:
            mode_note = "agentic"
        qualifiers: List[str] = []
        if budget_downgraded:
            qualifiers.append("budget saver")
        if decision_downgraded:
            qualifiers.append("auto-downgraded")
        if qualifiers:
            mode_note += f" ({', '.join(qualifiers)})"

        await self._edit_target(
            content=f"🎬 **Re-watching video ({mode_note})...** Checking duration and preparing media.",
            view=None,
        )

        self.bot._active_media_users.add(clicker_id)
        temp_gemini_files: List[str] = []
        resp_metadata: Dict[str, Any] = {}
        handed_off_to_view = False
        try:
            yt_metadata_fallbacks: List[Dict[str, Any]] = []
            audio, videos, temp_gemini_files, media_err = await self.bot._extract_audio_and_videos(
                message=self.message,
                referenced_message=self.referenced_message,
                curr_media_info=self.curr_media_info,
                ref_media_info=self.ref_media_info,
                want_audio=False,
                want_video=True,
                effective_video_mode=effective_mode,
                extra_curr_embeds=self.extra_curr_embeds,
                prompt_text=self.raw_prompt,
                metadata_fallbacks=yt_metadata_fallbacks,
            )
            if media_err:
                await self._edit_target(content=media_err, view=None)
                return

            metadata_fallback_info = yt_metadata_fallbacks[0] if (not videos and yt_metadata_fallbacks) else None
            if not videos and metadata_fallback_info is None:
                await self._edit_target(content="⚠️ Could not locate a video to re-watch.", view=None)
                return

            run_prompt = self.base_prompt.strip() or "Summarize this video and highlight its key points."
            if metadata_fallback_info is not None:
                run_prompt = _build_youtube_metadata_fallback_prompt(
                    base_prompt=run_prompt,
                    metadata_text=metadata_fallback_info["metadata_text"],
                    reason=metadata_fallback_info["reason"],
                    youtube_url=metadata_fallback_info["url"],
                )
                await self._edit_target(
                    content="📝 **Video restricted — summarizing from public YouTube metadata...**",
                    view=None,
                )
            else:
                await self._edit_target(
                    content=f"🎬 **Re-watching video ({mode_note})...** Please hold on, video processing can take a bit longer.",
                    view=None,
                )

            async def _update_status(text: str) -> None:
                await self._edit_target(content=text, view=None)

            llm_kwargs: Dict[str, Any] = {
                "thinking_enabled": self.bot.thinking_enabled,
                "history": self.history,
                "grounding": self.bot.grounding_mode,
                "status_callback": _update_status,
                "provider": self.bot.llm_provider,
                "model": self.bot.get_effective_media_model() if videos else (self.bot.gemini_model if self.bot.llm_provider == "GEMINI" else None),
                "images": self.images if self.images else None,
                "metadata": resp_metadata,
                "temperature": self.bot.temperature,
                "fallback_model": self.bot.gemini_fallback_model if self.bot.llm_provider == "GEMINI" else None,
                "timeout": self.bot.gemini_timeout if self.bot.llm_provider == "GEMINI" else None,
                "fallback_timeout": self.bot.gemini_fallback_timeout if self.bot.llm_provider == "GEMINI" else None,
                "routing_decision": self.routing_decision,
            }
            if videos:
                llm_kwargs["videos"] = videos
                llm_kwargs["video_mode"] = effective_mode
            if audio:
                llm_kwargs["audio"] = audio

            llm_response = await get_llm_response(run_prompt, self.current_system_prompt, **llm_kwargs)

            if resp_metadata.get("agentic_fallback_required"):
                pending_files: List[str] = []
                for fn in list(temp_gemini_files) + list(resp_metadata.get("pending_gemini_files") or []):
                    if fn and fn not in pending_files:
                        pending_files.append(fn)
                fb_view = VideoFallbackView(
                    bot=self.bot,
                    channel=self.channel,
                    author_id=clicker_id,
                    status_msg=self.target_msg,
                    prompt=run_prompt,
                    history=self.history,
                    current_system_prompt=self.current_system_prompt,
                    current_prompt_name=self.current_prompt_name,
                    images=self.images,
                    audio=audio,
                    videos=videos,
                    routing_decision=self.routing_decision,
                    fallback_info=resp_metadata["agentic_fallback_required"],
                    pending_gemini_files=pending_files,
                    reply_message=self.reply_message,
                )
                handed_off_to_view = True
                prompt_text = llm_response or "⚠️ Agentic Video Mode is unavailable for this request."
                await self._edit_target(content=prompt_text, view=fb_view)
                return

            finalize_videos = videos
            if (
                metadata_fallback_info is not None
                and isinstance(llm_response, str)
                and llm_response.strip()
                and not llm_response.strip().startswith("⚠️")
            ):
                llm_response = (
                    llm_response.rstrip()
                    + "\n\n"
                    + _format_youtube_metadata_fallback_footer(
                        metadata_fallback_info["reason"],
                        bool(self.bot.get_youtube_api_key()),
                    )
                )
                finalize_videos = []
            elif videos:
                yt_vid = next(
                    (
                        v for v in videos
                        if isinstance(v, dict)
                        and v.get("is_youtube")
                        and isinstance(v.get("youtube_meta"), dict)
                    ),
                    None,
                )
                if yt_vid is not None:
                    yt_meta = yt_vid["youtube_meta"]
                    is_age = bool(yt_meta.get("is_age_restricted"))
                    if _is_youtube_access_or_restriction_error(llm_response, is_age_restricted=is_age):
                        meta_text = format_youtube_public_metadata(yt_meta)
                        if meta_text:
                            fb_reason = "age_restricted" if is_age else "restricted"
                            await self._edit_target(
                                content="📝 **Video restricted by API — falling back to public YouTube metadata...**",
                                view=None,
                            )
                            fb_prompt = _build_youtube_metadata_fallback_prompt(
                                base_prompt=run_prompt,
                                metadata_text=meta_text,
                                reason=fb_reason,
                                youtube_url=yt_vid.get("uri") or yt_meta.get("canonical_url") or "",
                            )
                            fb_resp = await get_llm_response(
                                fb_prompt,
                                self.current_system_prompt,
                                thinking_enabled=self.bot.thinking_enabled,
                                history=self.history,
                                grounding=self.bot.grounding_mode,
                                status_callback=_update_status,
                                provider=self.bot.llm_provider,
                                model=self.bot.gemini_model if self.bot.llm_provider == "GEMINI" else None,
                                images=None,
                                metadata=resp_metadata,
                                temperature=self.bot.temperature,
                                fallback_model=self.bot.gemini_fallback_model if self.bot.llm_provider == "GEMINI" else None,
                                timeout=self.bot.gemini_timeout if self.bot.llm_provider == "GEMINI" else None,
                                fallback_timeout=self.bot.gemini_fallback_timeout if self.bot.llm_provider == "GEMINI" else None,
                                routing_decision=self.routing_decision,
                            )
                            if isinstance(fb_resp, str) and fb_resp.strip() and not fb_resp.strip().startswith("⚠️"):
                                llm_response = (
                                    fb_resp.rstrip()
                                    + "\n\n"
                                    + _format_youtube_metadata_fallback_footer(
                                        fb_reason,
                                        bool(self.bot.get_youtube_api_key()),
                                    )
                                )
                                finalize_videos = []

            await self.bot._finalize_and_deliver_response(
                channel=self.channel,
                author_id=clicker_id,
                status_msg=self.target_msg,
                prompt=run_prompt,
                llm_response=llm_response,
                resp_metadata=resp_metadata,
                routing_decision=self.routing_decision,
                current_system_prompt=self.current_system_prompt,
                current_prompt_name=self.current_prompt_name,
                images=self.images,
                audio=audio,
                videos=finalize_videos,
                budget_downgraded=budget_downgraded,
                used_cached_media=False,
                decision_downgraded=decision_downgraded,
                reply_message=self.reply_message,
                user_prompt=self.raw_prompt,
                edit_in_place_msg=self.target_msg,
            )
        except Exception as exc:
            print(f"Error in CachedMediaRewatchView action: {exc}")
            await self._edit_target(content=f"⚠️ An unexpected error occurred: {exc}", view=None)
        finally:
            self.bot._active_media_users.discard(clicker_id)
            if not handed_off_to_view:
                cleanup_list: List[str] = []
                for fn in list(temp_gemini_files) + list(resp_metadata.get("pending_gemini_files") or []):
                    if fn and fn not in cleanup_list:
                        cleanup_list.append(fn)
                if cleanup_list:
                    await self.bot._cleanup_gemini_files(cleanup_list)

    async def on_timeout(self) -> None:
        if self._resolved:
            return
        self._resolved = True
        self._disable_all_buttons()
        await self._edit_target(content=None, view=None)


class LLMBot(commands.Bot):
    """
    A Discord bot that uses slash commands to interact with a configured LLM.
    """
    MAX_ROLE_MEMBERS_FOR_PING = MAX_ROLE_MEMBERS_FOR_PING

    def __init__(self):
        """
        Initializes the bot. Operational settings are loaded from settings.json.
        """
        # Load persistent settings
        self.settings = self.load_settings()

        members_intent_val = self.settings.get("enable_members_intent", self.settings.get("server_members_intent", os.getenv("ENABLE_MEMBERS_INTENT", False)))
        if isinstance(members_intent_val, str):
            self.enable_members_intent = members_intent_val.lower() in ("true", "1", "yes")
        else:
            self.enable_members_intent = bool(members_intent_val)

        intents = discord.Intents.default()
        intents.messages = True
        intents.message_content = True
        intents.guilds = True
        if self.enable_members_intent:
            intents.members = True
        # The prefix is required but won't be used for slash commands.
        super().__init__(command_prefix="!", intents=intents)

        self._webhook_cache: Dict[int, discord.Webhook] = {}
        self._persona_webhook_cache: Dict[Tuple[int, str], discord.Webhook] = {}
        self._local_avatar_cdn_cache: Dict[str, str] = {}
        self._known_webhook_ids: Set[int] = set()
        self.raw_prompts: Dict[str, Any] = {}
        self.prompts: Dict[str, str] = {}
        self.prompt_profiles: Dict[str, Dict[str, Optional[str]]] = {}
        self.reload_prompts()

        self.banned_words = self.load_banned_words() # Load banned words
        
        self.system_prompt = self.settings.get("system_prompt", self.prompts.get("default", "You are a helpful assistant."))
        self.prompt_name = self.settings.get("prompt_name") or self.get_prompt_name(self.system_prompt)
        self.random_mode = self.settings.get("random_mode", False)
        self.thinking_enabled = self.settings.get("thinking_enabled", False)
        if "grounding_mode" in self.settings and self.settings["grounding_mode"] is not None:
            self.grounding_mode = normalize_grounding_mode(self.settings["grounding_mode"])
        else:
            self.grounding_mode = normalize_grounding_mode(self.settings.get("grounding_enabled", False))
        self.llm_provider = self.settings.get("llm_provider", os.getenv("LLM_PROVIDER", "LMSTUDIO")).upper()
        self.gemini_model = self.settings.get("gemini_model", os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
        self.gemini_decision_model = self.settings.get(
            "gemini_decision_model",
            self.settings.get("decision_model", os.getenv("GEMINI_DECISION_MODEL", DEFAULT_DECISION_MODEL))
        )
        self.gemini_fallback_model = self.settings.get("gemini_fallback_model", self.settings.get("fallback_model", os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")))
        self.gemini_image_model = self.settings.get(
            "gemini_image_model",
            os.getenv("GEMINI_IMAGE_MODEL", DEFAULT_GEMINI_IMAGE_MODEL)
        )
        raw_role_id = self.settings.get("image_gen_role_id")
        try:
            self.image_gen_role_id: Optional[int] = int(raw_role_id) if raw_role_id is not None and str(raw_role_id).strip() != "" else None
        except (TypeError, ValueError):
            self.image_gen_role_id = None
        raw_role_name = self.settings.get("image_gen_role_name")
        self.image_gen_role_name: Optional[str] = str(raw_role_name).strip() if raw_role_name and str(raw_role_name).strip() else None
        try:
            self.image_gen_daily_limit = max(0, int(self.settings.get("image_gen_daily_limit", os.getenv("IMAGE_GEN_DAILY_LIMIT", 5))))
        except (TypeError, ValueError):
            self.image_gen_daily_limit = 5
        self.image_gen_thinking_level = normalize_image_thinking_level(
            self.settings.get("image_gen_thinking_level", os.getenv("IMAGE_GEN_THINKING_LEVEL", DEFAULT_IMAGE_THINKING_LEVEL))
        )
        self.image_usage_file = "image_usage.json"
        self._active_image_gen_users: Set[int] = set()
        self._image_usage: Dict[str, Dict[str, int]] = self.load_image_usage()
        self.video_processing_mode = normalize_video_mode(
            self.settings.get("video_processing_mode", os.getenv("VIDEO_PROCESSING_MODE", VIDEO_MODE_AGENTIC))
        )
        try:
            self.video_local_max_duration = max(
                10, int(self.settings.get("video_local_max_duration", os.getenv("VIDEO_LOCAL_MAX_DURATION", DEFAULT_LOCAL_VIDEO_MAX_DURATION)))
            )
        except (TypeError, ValueError):
            self.video_local_max_duration = DEFAULT_LOCAL_VIDEO_MAX_DURATION
        try:
            self.video_external_max_duration = max(
                10, int(self.settings.get("video_external_max_duration", os.getenv("VIDEO_EXTERNAL_MAX_DURATION", DEFAULT_EXTERNAL_VIDEO_MAX_DURATION)))
            )
        except (TypeError, ValueError):
            self.video_external_max_duration = DEFAULT_EXTERNAL_VIDEO_MAX_DURATION
        try:
            self.audio_max_duration = max(
                10, int(self.settings.get("audio_max_duration", os.getenv("AUDIO_MAX_DURATION", DEFAULT_AUDIO_MAX_DURATION)))
            )
        except (TypeError, ValueError):
            self.audio_max_duration = DEFAULT_AUDIO_MAX_DURATION
        try:
            self.video_daily_limit = max(
                0, int(self.settings.get("video_daily_limit", os.getenv("VIDEO_DAILY_LIMIT", DEFAULT_VIDEO_DAILY_LIMIT)))
            )
        except (TypeError, ValueError):
            self.video_daily_limit = DEFAULT_VIDEO_DAILY_LIMIT
        try:
            self.audio_daily_limit = max(
                0, int(self.settings.get("audio_daily_limit", os.getenv("AUDIO_DAILY_LIMIT", DEFAULT_AUDIO_DAILY_LIMIT)))
            )
        except (TypeError, ValueError):
            self.audio_daily_limit = DEFAULT_AUDIO_DAILY_LIMIT
        self.media_usage_file = "media_usage.json"
        self._active_media_users: Set[int] = set()
        self._media_usage: Dict[str, Dict[str, Dict[str, int]]] = self.load_media_usage()
        self._processed_media_history: Dict[int, Dict[str, Dict[str, Any]]] = {}
        raw_vid_model = self.settings.get("gemini_video_model", os.getenv("GEMINI_VIDEO_MODEL"))
        if isinstance(raw_vid_model, str) and raw_vid_model.strip().lower() not in ("", "none", "null", "default", "auto"):
            self.gemini_video_model: Optional[str] = raw_vid_model.strip()
        else:
            self.gemini_video_model = None
        raw_vid_role_id = self.settings.get("video_role_id")
        try:
            self.video_role_id: Optional[int] = (
                int(raw_vid_role_id) if raw_vid_role_id is not None and str(raw_vid_role_id).strip() != "" else None
            )
        except (TypeError, ValueError):
            self.video_role_id = None
        raw_vid_role_name = self.settings.get("video_role_name")
        self.video_role_name: Optional[str] = (
            str(raw_vid_role_name).strip() if raw_vid_role_name and str(raw_vid_role_name).strip() else None
        )
        raw_yt_key = self.settings.get("youtube_api_key")
        self.youtube_api_key: str = (
            raw_yt_key.strip() if isinstance(raw_yt_key, str) and raw_yt_key.strip() else ""
        )
        try:
            self.video_cooldown_seconds = max(
                0,
                min(
                    3600,
                    int(self.settings.get("video_cooldown_seconds", os.getenv("VIDEO_COOLDOWN_SECONDS", DEFAULT_VIDEO_COOLDOWN_SECONDS))),
                ),
            )
        except (TypeError, ValueError):
            self.video_cooldown_seconds = DEFAULT_VIDEO_COOLDOWN_SECONDS
        try:
            self.daily_budget_usd = max(
                0.0,
                float(self.settings.get("daily_budget_usd", os.getenv("DAILY_BUDGET_USD", 0.0))),
            )
        except (TypeError, ValueError):
            self.daily_budget_usd = 0.0
        try:
            self.monthly_budget_usd = max(
                0.0,
                float(self.settings.get("monthly_budget_usd", os.getenv("MONTHLY_BUDGET_USD", 0.0))),
            )
        except (TypeError, ValueError):
            self.monthly_budget_usd = 0.0
        self.media_cache_file = "media_cache.json"
        self.media_cache_ttl = DEFAULT_MEDIA_CACHE_TTL_SECONDS
        self._media_cache: Dict[str, Dict[str, Any]] = self.load_media_cache()
        self.spend_usage_file = "spend_usage.json"
        self._spend_usage: Dict[str, Dict[str, float]] = self.load_spend_usage()
        self._last_media_request_ts: Dict[int, float] = {}
        self.gemini_timeout = float(self.settings.get("gemini_timeout", self.settings.get("timeout", os.getenv("GEMINI_TIMEOUT", 5.0))))
        self.gemini_fallback_timeout = float(self.settings.get("gemini_fallback_timeout", self.settings.get("fallback_timeout", os.getenv("GEMINI_FALLBACK_TIMEOUT", 30.0))))
        self.run_in_background = self.settings.get("run_in_background", os.getenv("RUN_IN_BACKGROUND", "false").lower() == "true")
        self.max_history = int(self.settings.get("max_history", os.getenv("MAX_HISTORY", 15)))
        self.temperature = float(self.settings.get("temperature", 0.7))
        try:
            raw_long_thresh = int(
                self.settings.get(
                    "long_response_file_threshold",
                    os.getenv("LONG_RESPONSE_FILE_THRESHOLD", DEFAULT_LONG_RESPONSE_FILE_THRESHOLD),
                )
            )
            self.long_response_file_threshold = 0 if raw_long_thresh <= 0 else max(500, min(20000, raw_long_thresh))
        except (TypeError, ValueError):
            self.long_response_file_threshold = DEFAULT_LONG_RESPONSE_FILE_THRESHOLD
        self.last_random_prompt = None # This doesn't need to be persisted
        self.last_random_prompt_name = None
        self.last_response_info = None # Information about the last response generated
        
        self.message_history = {}
        print(f"Bot initialized (Provider: {self.llm_provider}, Model: {self.gemini_model}, Decision: {self.gemini_decision_model}, Fallback: {self.gemini_fallback_model}, Grounding: {self.grounding_mode}, Timeout: {self.gemini_timeout}s, Fallback Timeout: {self.gemini_fallback_timeout}s, Temp: {self.temperature}, Prompt: {self.prompt_name}, Members Intent: {self.enable_members_intent}). Connecting to Discord...")

    @property
    def grounding_enabled(self) -> bool:
        """Backwards-compatible boolean view indicating whether any grounding mode is active."""
        return self.grounding_mode != GROUNDING_MODE_OFF

    @grounding_enabled.setter
    def grounding_enabled(self, value: Any) -> None:
        self.grounding_mode = normalize_grounding_mode(value)

    def reload_prompts(self):
        """Loads and parses system prompts and profile pictures from prompts.json."""
        raw = self.load_prompts()
        self.raw_prompts = raw if isinstance(raw, dict) else {}
        prompts = {}
        profiles = {}
        for name, value in self.raw_prompts.items():
            if isinstance(value, dict):
                prompt_text = value.get("prompt") or value.get("text") or value.get("system_prompt") or ""
                avatar_url = value.get("avatar_url") or value.get("pfp") or value.get("avatar") or value.get("profile_pic")
                username = value.get("username") or value.get("name") or value.get("display_name")
            else:
                prompt_text = str(value) if value is not None else ""
                avatar_url = None
                username = None

            prompts[name] = prompt_text
            profiles[name] = {
                "avatar_url": str(avatar_url).strip() if avatar_url and str(avatar_url).strip() else None,
                "username": str(username).strip() if username and str(username).strip() else None
            }
        self.prompts = prompts
        self.prompt_profiles = profiles

    def get_prompt_profile(self, prompt_name: Optional[str]) -> Dict[str, Optional[str]]:
        """Returns the profile info (avatar_url, username) for a given prompt name."""
        if prompt_name and prompt_name in self.prompt_profiles:
            return self.prompt_profiles[prompt_name]
        return {"avatar_url": None, "username": None}

    def get_prompt_name(self, prompt_text: str) -> str:
        """Returns the preset name matching prompt_text, or 'custom' if none match."""
        if not prompt_text:
            return "default"
        for name, text in self.prompts.items():
            if text.strip() == prompt_text.strip():
                return name
        return "custom"

    def load_prompts(self) -> dict:
        """Loads system prompts from the prompts.json file."""
        try:
            with open("prompts.json", "r") as f:
                return json.load(f)
        except FileNotFoundError:
            print("Error: prompts.json not found. Using default prompt only.")
            return {"default": "You are a helpful assistant."}
        except json.JSONDecodeError:
            print("Error: Could not decode prompts.json. Please check its format.")
            return {"default": "You are a helpful assistant."}

    async def get_webhook_for_channel(
        self,
        channel: discord.abc.Messageable,
        prompt_name: Optional[str] = None,
        avatar_bytes: Optional[bytes] = None
    ) -> Optional[Tuple[discord.Webhook, Optional[discord.Thread]]]:
        """Fetches or creates a webhook for sending messages in a given channel or thread."""
        thread = None
        target_channel = channel

        if isinstance(channel, discord.Thread):
            thread = channel
            target_channel = channel.parent
            if target_channel is None and hasattr(channel, "guild") and channel.guild:
                try:
                    target_channel = await channel.guild.fetch_channel(channel.parent_id)
                except Exception as e:
                    print(f"Could not fetch parent channel for thread {channel.name}: {e}")
                    return None

        # Check if channel supports webhooks
        if not hasattr(target_channel, "create_webhook") or not hasattr(target_channel, "webhooks"):
            return None

        # Check permissions if available
        if hasattr(target_channel, "guild") and target_channel.guild:
            guild = target_channel.guild
            me = getattr(guild, "me", None)
            if me is None and self.user:
                try:
                    me = guild.get_member(self.user.id)
                except Exception:
                    pass
            if me and hasattr(target_channel, "permissions_for"):
                try:
                    perms = target_channel.permissions_for(me)
                    if not getattr(perms, "manage_webhooks", True):
                        print(f"Bot lacks 'Manage Webhooks' permission in #{getattr(target_channel, 'name', target_channel.id)}.")
                        return None
                except Exception:
                    pass

        # If a specific persona with avatar_bytes is requested, check persona cache
        cache_key = (target_channel.id, prompt_name) if prompt_name and avatar_bytes else None
        if cache_key and cache_key in self._persona_webhook_cache:
            return self._persona_webhook_cache[cache_key], thread

        # Check general webhook cache if not a persona-specific request
        if not cache_key and target_channel.id in self._webhook_cache:
            return self._webhook_cache[target_channel.id], thread

        # Fetch existing webhooks
        existing_webhooks = []
        try:
            wh_call = getattr(target_channel, "webhooks", None)
            if callable(wh_call):
                res = wh_call()
                if inspect.isawaitable(res):
                    existing_webhooks = await res
                elif isinstance(res, (list, tuple)):
                    existing_webhooks = res
        except Exception as e:
            print(f"Could not fetch webhooks for #{getattr(target_channel, 'name', target_channel.id)}: {e}")
            return None

        bot_name = self.user.name if self.user else "LLM Bot"

        # Track existing webhooks owned by the bot or matching bot naming
        for w in existing_webhooks:
            if getattr(w, "id", None):
                if (self.user and getattr(w, "user", None) == self.user) or \
                   getattr(w, "name", "") in (f"{bot_name} Webhook", "LLM Assistant", "LLM Bot Webhook") or \
                   getattr(w, "name", "").startswith(f"{bot_name} - "):
                    self._known_webhook_ids.add(w.id)

        # If looking for a persona-specific webhook with avatar bytes
        if prompt_name and avatar_bytes:
            persona_wh_name = f"{bot_name} - {prompt_name}"
            for w in existing_webhooks:
                if getattr(w, "token", None) and getattr(w, "name", "") == persona_wh_name:
                    if cache_key:
                        self._persona_webhook_cache[cache_key] = w
                    if getattr(w, "id", None):
                        self._known_webhook_ids.add(w.id)
                    return w, thread

            # Create persona webhook with the avatar bytes
            try:
                wh = await target_channel.create_webhook(
                    name=persona_wh_name,
                    avatar=avatar_bytes,
                    reason=f"Webhook for persona {prompt_name}"
                )
                if cache_key:
                    self._persona_webhook_cache[cache_key] = wh
                if getattr(wh, "id", None):
                    self._known_webhook_ids.add(wh.id)
                return wh, thread
            except Exception as e:
                print(f"Could not create persona webhook '{persona_wh_name}' (will use general webhook): {e}")

        # Find existing general webhook
        wh = None
        for w in existing_webhooks:
            if getattr(w, "token", None):
                if self.user and getattr(w, "user", None) == self.user:
                    wh = w
                    break
                if getattr(w, "name", "") in (f"{bot_name} Webhook", "LLM Assistant", "LLM Bot Webhook"):
                    wh = w
                    break

        if not wh:
            try:
                wh = await target_channel.create_webhook(
                    name=f"{bot_name} Webhook",
                    reason="Webhook for dynamic system prompt profile avatars"
                )
            except Exception as e:
                print(f"Could not create webhook in #{getattr(target_channel, 'name', target_channel.id)}: {e}")
                return None

        self._webhook_cache[target_channel.id] = wh
        if getattr(wh, "id", None):
            self._known_webhook_ids.add(wh.id)
        return wh, thread

    async def send_via_webhook(
        self,
        channel: discord.abc.Messageable,
        content: str,
        username: Optional[str] = None,
        avatar_url: Optional[str] = None,
        prompt_name: Optional[str] = None,
        file_bytes: Optional[bytes] = None,
        filename: Optional[str] = None,
        view: Any = None,
        sent_messages: Optional[List[Any]] = None,
    ) -> bool:
        """Sends a response via webhook with optional custom avatar, username, file attachment, and view. Returns True if successful."""
        try:
            local_avatar_bytes = None
            local_file_path = None
            clean_avatar_url = None

            if avatar_url:
                avatar_str = str(avatar_url).strip()
                if avatar_str.startswith("http://") or avatar_str.startswith("https://"):
                    clean_avatar_url = avatar_str
                elif os.path.isfile(avatar_str):
                    local_file_path = avatar_str

            # Auto-detect image file in alternate profile pics/ if not explicitly given
            if not clean_avatar_url and not local_file_path and prompt_name:
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    candidate = os.path.join("alternate profile pics", f"{prompt_name}{ext}")
                    if os.path.isfile(candidate):
                        local_file_path = candidate
                        break

            # If local file, read bytes or use cached CDN url
            if local_file_path:
                if local_file_path in self._local_avatar_cdn_cache:
                    clean_avatar_url = self._local_avatar_cdn_cache[local_file_path]
                else:
                    try:
                        with open(local_file_path, "rb") as f:
                            local_avatar_bytes = f.read()
                    except Exception as e:
                        print(f"Could not read local avatar file '{local_file_path}': {e}")

            wh_info = await self.get_webhook_for_channel(
                channel,
                prompt_name=prompt_name if local_avatar_bytes else None,
                avatar_bytes=local_avatar_bytes
            )
            if not wh_info:
                return False

            webhook, thread = wh_info

            # If webhook was created with avatar, cache its permanent CDN URL
            if local_file_path and getattr(webhook, "avatar", None) and getattr(webhook.avatar, "url", None):
                self._local_avatar_cdn_cache[local_file_path] = webhook.avatar.url

            # Fall back to bot default avatar URL if no persona avatar is provided
            if not clean_avatar_url and not local_avatar_bytes:
                if self.user and hasattr(self.user, "display_avatar") and self.user.display_avatar:
                    clean_avatar_url = self.user.display_avatar.url

            # Chunk content into <= 2000 chars without breaking links or source lines
            parts = chunk_discord_message(content, max_len=2000) if content else [""]

            # Validate / sanitize username
            clean_username = username
            if clean_username:
                clean_username = clean_username.strip()[:80]
                if not clean_username or "clyde" in clean_username.lower():
                    clean_username = None

            sent_count = 0

            async def _send_parts(target_wh, av):
                nonlocal sent_count
                kwargs: Dict[str, Any] = {"wait": True}
                if clean_username:
                    kwargs["username"] = clean_username
                if av:
                    kwargs["avatar_url"] = av
                if thread:
                    kwargs["thread"] = thread

                for offset, part in enumerate(parts[sent_count:]):
                    part_idx = sent_count + offset
                    send_kwargs = dict(kwargs)
                    if file_bytes is not None and part_idx == 0:
                        send_kwargs["file"] = discord.File(
                            io.BytesIO(file_bytes),
                            filename=filename or "generated_image.png",
                        )
                    if view is not None and part_idx == len(parts) - 1:
                        send_kwargs["view"] = view
                    try:
                        sent_msg = await target_wh.send(content=part, **send_kwargs)
                    except TypeError:
                        if "view" in send_kwargs:
                            send_kwargs.pop("view", None)
                            sent_msg = await target_wh.send(content=part, **send_kwargs)
                        else:
                            raise
                    if sent_messages is not None and sent_msg is not None:
                        sent_messages.append(sent_msg)
                    sent_count += 1

            try:
                await _send_parts(webhook, clean_avatar_url)
                return True
            except discord.NotFound:
                # Webhook might have been deleted, invalidate cache and retry once
                target_id = getattr(channel.parent, "id", None) if isinstance(channel, discord.Thread) and getattr(channel, "parent", None) else getattr(channel, "id", None)
                if target_id:
                    self._webhook_cache.pop(target_id, None)
                    if prompt_name:
                        self._persona_webhook_cache.pop((target_id, prompt_name), None)
                wh_info = await self.get_webhook_for_channel(
                    channel,
                    prompt_name=prompt_name if local_avatar_bytes else None,
                    avatar_bytes=local_avatar_bytes
                )
                if not wh_info:
                    return False
                webhook, thread = wh_info
                await _send_parts(webhook, clean_avatar_url)
                return True
            except discord.HTTPException as e:
                # If a component view was requested and Discord rejected it (e.g. legacy non-app webhook),
                # let caller fall back to status_msg so the interactive button isn't silently dropped.
                if view is not None and sent_count == 0:
                    print(f"Webhook send with view failed ({e}); falling back to regular message.")
                    return False
                # If avatar_url was rejected (e.g. invalid URL, 404), retry without avatar_url
                if clean_avatar_url:
                    print(f"Webhook send failed with avatar '{clean_avatar_url}' ({e}). Retrying with default avatar...")
                    try:
                        await _send_parts(webhook, None)
                        return True
                    except Exception as retry_err:
                        print(f"Webhook retry without avatar also failed: {retry_err}")
                        return False
                print(f"Webhook send HTTPException: {e}")
                return False
        except Exception as e:
            print(f"Unexpected error in send_via_webhook: {e}")
            return False

    async def is_bot_webhook_id(self, webhook_id: int, channel: Optional[discord.abc.Messageable] = None) -> bool:
        """Checks if the given webhook_id belongs to this bot or was created for bot personas."""
        if not webhook_id:
            return False
        if webhook_id in self._known_webhook_ids:
            return True

        target_channel = channel
        if isinstance(channel, discord.Thread):
            target_channel = channel.parent
            if target_channel is None and hasattr(channel, "guild") and channel.guild:
                try:
                    target_channel = await channel.guild.fetch_channel(channel.parent_id)
                except Exception:
                    target_channel = None

        if target_channel and hasattr(target_channel, "webhooks"):
            try:
                wh_call = getattr(target_channel, "webhooks", None)
                webhooks = []
                if callable(wh_call):
                    res = wh_call()
                    if inspect.isawaitable(res):
                        webhooks = await res
                    elif isinstance(res, (list, tuple)):
                        webhooks = res

                bot_name = self.user.name if self.user else "LLM Bot"
                for w in webhooks:
                    is_our_webhook = False
                    if self.user and getattr(w, "user", None) == self.user:
                        is_our_webhook = True
                    elif getattr(w, "name", "") in (f"{bot_name} Webhook", "LLM Assistant", "LLM Bot Webhook") or getattr(w, "name", "").startswith(f"{bot_name} - "):
                        is_our_webhook = True

                    if is_our_webhook and getattr(w, "id", None):
                        self._known_webhook_ids.add(w.id)
                        if w.id == webhook_id:
                            return True
            except Exception as e:
                print(f"Error checking webhooks in channel {getattr(target_channel, 'id', target_channel)}: {e}")

        return False

    def load_banned_words(self) -> List[str]:
        """Loads banned words from the banned_words.json file."""
        try:
            with open("banned_words.json", "r") as f:
                words = json.load(f)
                # Ensure all words are lowercase for case-insensitive matching
                return [word.lower() for word in words]
        except FileNotFoundError:
            print("Warning: banned_words.json not found. No words will be banned.")
            return []
        except json.JSONDecodeError:
            print("Error: Could not decode banned_words.json. No words will be banned.")
            return []

    def load_settings(self) -> dict:
        """Loads settings from settings.json (falls back to settings.json.example)."""
        try:
            with open("settings.json", "r") as f:
                return json.load(f)
        except FileNotFoundError:
            try:
                with open("settings.json.example", "r") as f:
                    print("Notice: settings.json not found. Loaded defaults from settings.json.example.")
                    return json.load(f)
            except Exception:
                print("Warning: settings.json not found. Using defaults.")
                return {}
        except json.JSONDecodeError:
            print("Error: Could not decode settings.json. Using defaults.")
            return {}

    def save_settings(self):
        """Saves current settings to settings.json."""
        settings = {
            "system_prompt": self.system_prompt,
            "prompt_name": self.prompt_name,
            "random_mode": self.random_mode,
            "thinking_enabled": self.thinking_enabled,
            "grounding_mode": self.grounding_mode,
            "grounding_enabled": self.grounding_enabled,
            "llm_provider": self.llm_provider,
            "gemini_model": self.gemini_model,
            "gemini_decision_model": self.gemini_decision_model,
            "gemini_fallback_model": self.gemini_fallback_model,
            "gemini_image_model": self.gemini_image_model,
            "image_gen_role_id": self.image_gen_role_id,
            "image_gen_role_name": self.image_gen_role_name,
            "image_gen_daily_limit": self.image_gen_daily_limit,
            "image_gen_thinking_level": self.image_gen_thinking_level,
            "video_processing_mode": self.video_processing_mode,
            "video_local_max_duration": self.video_local_max_duration,
            "video_external_max_duration": self.video_external_max_duration,
            "audio_max_duration": self.audio_max_duration,
            "video_daily_limit": self.video_daily_limit,
            "audio_daily_limit": self.audio_daily_limit,
            "gemini_video_model": self.gemini_video_model,
            "video_role_id": self.video_role_id,
            "video_role_name": self.video_role_name,
            "youtube_api_key": self.youtube_api_key,
            "video_cooldown_seconds": self.video_cooldown_seconds,
            "daily_budget_usd": self.daily_budget_usd,
            "monthly_budget_usd": self.monthly_budget_usd,
            "gemini_timeout": self.gemini_timeout,
            "gemini_fallback_timeout": self.gemini_fallback_timeout,
            "enable_members_intent": self.enable_members_intent,
            "run_in_background": self.run_in_background,
            "max_history": self.max_history,
            "temperature": self.temperature,
            "long_response_file_threshold": self.long_response_file_threshold,
        }
        try:
            with open("settings.json", "w") as f:
                json.dump(settings, f, indent=4)
            print("Settings saved to settings.json")
        except Exception as e:
            print(f"Error saving settings: {e}")

    def get_youtube_api_key(self) -> str:
        """Returns the configured YouTube Data API v3 key (settings.json first, then YOUTUBE_API_KEY env var)."""
        raw_settings_key = getattr(self, "youtube_api_key", "")
        if isinstance(raw_settings_key, str) and raw_settings_key.strip():
            return raw_settings_key.strip()
        return os.getenv("YOUTUBE_API_KEY", "").strip()

    def get_youtube_api_key_source(self) -> Optional[str]:
        """Returns 'settings', 'env', or None without exposing the raw API key."""
        raw_settings_key = getattr(self, "youtube_api_key", "")
        if isinstance(raw_settings_key, str) and raw_settings_key.strip():
            return "settings"
        if os.getenv("YOUTUBE_API_KEY", "").strip():
            return "env"
        return None

    def _get_today_date_str(self) -> str:
        """Returns today's local date string (YYYY-MM-DD) for daily image quota tracking."""
        return datetime.now().strftime("%Y-%m-%d")

    def load_image_usage(self) -> Dict[str, Dict[str, int]]:
        """Loads persisted daily per-user image generation usage counts from disk."""
        try:
            with open(self.image_usage_file, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    cleaned: Dict[str, Dict[str, int]] = {}
                    for day_key, users in data.items():
                        if isinstance(day_key, str) and isinstance(users, dict):
                            cleaned[day_key] = {}
                            for uid, count in users.items():
                                try:
                                    cleaned[day_key][str(uid)] = max(0, int(count))
                                except (TypeError, ValueError):
                                    pass
                    return cleaned
        except FileNotFoundError:
            return {}
        except Exception as e:
            print(f"Error loading image usage file '{self.image_usage_file}': {e}")
        return {}

    def save_image_usage(self) -> None:
        """Prunes stale days and saves current daily per-user image usage counts to disk."""
        today = self._get_today_date_str()
        pruned = {today: self._image_usage.get(today, {})}
        self._image_usage = pruned
        try:
            with open(self.image_usage_file, "w") as f:
                json.dump(pruned, f, indent=4)
        except Exception as e:
            print(f"Error saving image usage file '{self.image_usage_file}': {e}")

    def get_user_daily_image_usage(self, user_id: int) -> int:
        """Returns how many images the user has successfully generated today."""
        today = self._get_today_date_str()
        day_map = self._image_usage.get(today, {})
        return int(day_map.get(str(user_id), 0))

    def record_user_image_generation(self, user_id: int) -> int:
        """Increments and persists the user's daily image generation count. Call ONLY after success."""
        today = self._get_today_date_str()
        day_map = self._image_usage.setdefault(today, {})
        uid = str(user_id)
        day_map[uid] = int(day_map.get(uid, 0)) + 1
        self.save_image_usage()
        return day_map[uid]

    def load_media_usage(self) -> Dict[str, Dict[str, Dict[str, int]]]:
        """Loads persisted daily per-user audio/video processing counts from disk."""
        try:
            with open(self.media_usage_file, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    cleaned: Dict[str, Dict[str, Dict[str, int]]] = {}
                    for day_key, users in data.items():
                        if isinstance(day_key, str) and isinstance(users, dict):
                            cleaned[day_key] = {}
                            for uid, counts in users.items():
                                if isinstance(counts, dict):
                                    entry: Dict[str, int] = {}
                                    for kind in ("video", "audio"):
                                        try:
                                            entry[kind] = max(0, int(counts.get(kind, 0)))
                                        except (TypeError, ValueError):
                                            entry[kind] = 0
                                    cleaned[day_key][str(uid)] = entry
                    return cleaned
        except FileNotFoundError:
            return {}
        except Exception as e:
            print(f"Error loading media usage file '{self.media_usage_file}': {e}")
        return {}

    def save_media_usage(self) -> None:
        """Prunes stale days and persists current daily per-user audio/video counts."""
        today = self._get_today_date_str()
        pruned = {today: self._media_usage.get(today, {})}
        self._media_usage = pruned
        try:
            with open(self.media_usage_file, "w") as f:
                json.dump(pruned, f, indent=4)
        except Exception as e:
            print(f"Error saving media usage file '{self.media_usage_file}': {e}")

    def get_user_daily_media_usage(self, user_id: int, kind: str) -> int:
        """Returns how many 'video' or 'audio' items the user has successfully processed today."""
        if kind not in ("video", "audio"):
            return 0
        today = self._get_today_date_str()
        day_map = self._media_usage.get(today, {})
        entry = day_map.get(str(user_id), {})
        if isinstance(entry, dict):
            return int(entry.get(kind, 0))
        return 0

    def record_user_media_usage(self, user_id: int, kind: str, count: int = 1) -> int:
        """Increments and persists daily 'video' or 'audio' usage. Call ONLY after successful delivery."""
        if kind not in ("video", "audio") or count <= 0:
            return self.get_user_daily_media_usage(user_id, kind)
        today = self._get_today_date_str()
        day_map = self._media_usage.setdefault(today, {})
        uid = str(user_id)
        entry = day_map.setdefault(uid, {"video": 0, "audio": 0})
        entry[kind] = int(entry.get(kind, 0)) + int(count)
        self.save_media_usage()
        return entry[kind]

    def record_processed_media(
        self,
        channel_id: int,
        items: List[Dict[str, Any]],
        kind: str,
        mode: Optional[str] = None,
    ) -> None:
        """Tracks recently processed media keys per channel to prevent conversation-train re-processing."""
        if not items:
            return
        ch_map = self._processed_media_history.setdefault(channel_id, {})
        for item in items:
            if not isinstance(item, dict):
                continue
            key = item.get("dedup_key")
            if not key or not isinstance(key, str):
                continue
            if key in ch_map:
                ch_map.pop(key, None)
            ch_map[key] = {
                "kind": kind,
                "label": item.get("label") or item.get("title") or item.get("filename") or item.get("uri") or kind,
                "mode": mode if kind == "video" else None,
                "duration_seconds": item.get("duration_seconds"),
            }
        while len(ch_map) > MAX_PROCESSED_MEDIA_PER_CHANNEL:
            oldest_key = next(iter(ch_map))
            ch_map.pop(oldest_key, None)

    def find_already_processed_media(self, channel_id: int, keys: List[str]) -> List[Dict[str, Any]]:
        """Returns metadata for any candidate dedup keys already processed in the given channel."""
        if not keys:
            return []
        ch_map = self._processed_media_history.get(channel_id)
        if not ch_map:
            return []
        found: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for key in keys:
            if key and key not in seen and key in ch_map:
                seen.add(key)
                found.append(dict(ch_map[key], dedup_key=key))
        return found

    def get_effective_media_model(self) -> str:
        """Returns the dedicated video/audio model if configured, else the active gemini_model."""
        if isinstance(self.gemini_video_model, str) and self.gemini_video_model.strip():
            return self.gemini_video_model.strip()
        return self.gemini_model

    def can_user_process_media(self, user: Any, guild: Any) -> Tuple[bool, Optional[str]]:
        """
        Checks whether a user is allowed to process audio or video.
        Open to Everyone by default (video_role_id is None). When a role is configured,
        requires that role or server Administrator privileges.
        """
        if self.video_role_id is None:
            return True, None
        perms = getattr(user, "guild_permissions", None)
        if perms and getattr(perms, "administrator", False) is True:
            return True, None
        if guild is None:
            return (
                False,
                "🚫 Audio and video processing is currently restricted to a server role or Administrator permissions.",
            )
        user_roles = getattr(user, "roles", None) or []
        if any(getattr(r, "id", None) == self.video_role_id for r in user_roles):
            return True, None
        role_obj = guild.get_role(self.video_role_id) if hasattr(guild, "get_role") else None
        role_label = (
            f"@{role_obj.name}"
            if role_obj is not None and getattr(role_obj, "name", None)
            else (f"@{self.video_role_name}" if self.video_role_name else f"Role ID {self.video_role_id}")
        )
        return (
            False,
            f"🚫 You don't have permission to process audio or video. You need the **{role_label}** role or server Administrator permissions.",
        )

    def _get_video_role_display(self, guild: Any = None) -> str:
        """Returns a human-readable summary of the allowed video/audio role."""
        if self.video_role_id is None:
            return "Everyone"
        if guild is not None and hasattr(guild, "get_role"):
            role_obj = guild.get_role(self.video_role_id)
            if role_obj is not None and getattr(role_obj, "name", None):
                return f"@{role_obj.name} (or Admin)"
        if self.video_role_name:
            return f"@{self.video_role_name} (or Admin)"
        return f"Role `{self.video_role_id}` (or Admin)"

    def get_user_media_cooldown_remaining(self, user: Any) -> int:
        """Returns remaining per-user media cooldown in whole seconds (Admins bypass)."""
        if self.video_cooldown_seconds <= 0:
            return 0
        perms = getattr(user, "guild_permissions", None)
        if perms and getattr(perms, "administrator", False) is True:
            return 0
        user_id = getattr(user, "id", None)
        if user_id is None:
            return 0
        last_ts = self._last_media_request_ts.get(user_id)
        if last_ts is None:
            return 0
        elapsed = time.monotonic() - last_ts
        remaining = self.video_cooldown_seconds - elapsed
        if remaining <= 0:
            return 0
        return max(1, int(remaining + 0.999))

    def record_user_media_cooldown(self, user_id: int) -> None:
        """Records the completion time of a successful media request for cooldown tracking."""
        self._last_media_request_ts[user_id] = time.monotonic()

    def load_media_cache(self) -> Dict[str, Dict[str, Any]]:
        """Loads non-expired cross-user/channel media summaries from disk."""
        now = time.time()
        try:
            with open(self.media_cache_file, "r") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cleaned: Dict[str, Dict[str, Any]] = {}
                for key, entry in data.items():
                    if not isinstance(key, str) or not isinstance(entry, dict):
                        continue
                    ts = entry.get("cached_at")
                    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
                        continue
                    if self.media_cache_ttl > 0 and (now - float(ts)) > self.media_cache_ttl:
                        continue
                    summary = entry.get("summary")
                    if not isinstance(summary, str) or not summary.strip():
                        continue
                    cleaned[key] = entry
                while len(cleaned) > MAX_MEDIA_CACHE_ENTRIES:
                    oldest_key = next(iter(cleaned))
                    cleaned.pop(oldest_key, None)
                return cleaned
        except FileNotFoundError:
            return {}
        except Exception as e:
            print(f"Error loading media cache file '{self.media_cache_file}': {e}")
        return {}

    def save_media_cache(self) -> None:
        """Prunes expired entries, caps size, and saves the media summary cache to disk."""
        now = time.time()
        pruned: Dict[str, Dict[str, Any]] = {}
        for key, entry in self._media_cache.items():
            if not isinstance(entry, dict):
                continue
            ts = entry.get("cached_at")
            if not isinstance(ts, (int, float)) or isinstance(ts, bool):
                continue
            if self.media_cache_ttl > 0 and (now - float(ts)) > self.media_cache_ttl:
                continue
            pruned[key] = entry
        while len(pruned) > MAX_MEDIA_CACHE_ENTRIES:
            oldest_key = next(iter(pruned))
            pruned.pop(oldest_key, None)
        self._media_cache = pruned
        try:
            with open(self.media_cache_file, "w") as f:
                json.dump(pruned, f, indent=2)
        except Exception as e:
            print(f"Error saving media cache file '{self.media_cache_file}': {e}")

    def get_cached_media_entries(self, keys: List[str]) -> List[Dict[str, Any]]:
        """Returns non-expired cached summary dicts matching the given dedup keys."""
        if not keys or not self._media_cache:
            return []
        now = time.time()
        found: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for key in keys:
            if not key or key in seen:
                continue
            entry = self._media_cache.get(key)
            if not isinstance(entry, dict):
                continue
            ts = entry.get("cached_at")
            if not isinstance(ts, (int, float)) or isinstance(ts, bool):
                continue
            if self.media_cache_ttl > 0 and (now - float(ts)) > self.media_cache_ttl:
                continue
            seen.add(key)
            found.append(dict(entry, dedup_key=key))
        return found

    def cache_media_result(
        self,
        items: List[Dict[str, Any]],
        kind: str,
        summary_text: str,
        prompt: str = "",
        mode: Optional[str] = None,
    ) -> None:
        """Caches full-item media analysis summaries by dedup_key (skips clipped windows)."""
        if not items or not _is_cacheable_media_response(summary_text):
            return
        clean_summary = summary_text.strip()
        if not clean_summary:
            return
        if len(clean_summary) > MAX_CACHED_SUMMARY_CHARS:
            clean_summary = clean_summary[: MAX_CACHED_SUMMARY_CHARS - 3] + "..."
        now = time.time()
        wrote = False
        for item in items:
            if not isinstance(item, dict):
                continue
            # Never poison full-video cache with a partial clipped window
            if item.get("clip_start_seconds") is not None:
                continue
            key = item.get("dedup_key")
            if not key or not isinstance(key, str):
                continue
            if key in self._media_cache:
                self._media_cache.pop(key, None)
            self._media_cache[key] = {
                "kind": kind,
                "label": item.get("label") or item.get("title") or item.get("filename") or item.get("uri") or kind,
                "mode": mode if kind == "video" else None,
                "duration_seconds": item.get("duration_seconds"),
                "summary": clean_summary,
                "prompt_snippet": (prompt or "")[:160],
                "cached_at": now,
            }
            wrote = True
        if wrote:
            self.save_media_cache()

    def clear_media_cache(self) -> int:
        """Clears the cross-user/channel media summary cache and returns entries removed."""
        count = len(self._media_cache)
        self._media_cache = {}
        self.save_media_cache()
        return count

    def _get_current_month_str(self) -> str:
        """Returns current local month string (YYYY-MM) for monthly USD budget tracking."""
        return datetime.now().strftime("%Y-%m")

    def load_spend_usage(self) -> Dict[str, Dict[str, float]]:
        """Loads persisted daily and monthly estimated USD spend totals from disk."""
        today = self._get_today_date_str()
        month = self._get_current_month_str()
        result: Dict[str, Dict[str, float]] = {"daily": {}, "monthly": {}}
        try:
            with open(self.spend_usage_file, "r") as f:
                data = json.load(f)
            if isinstance(data, dict):
                daily = data.get("daily")
                if isinstance(daily, dict) and today in daily:
                    try:
                        result["daily"][today] = max(0.0, float(daily[today]))
                    except (TypeError, ValueError):
                        pass
                monthly = data.get("monthly")
                if isinstance(monthly, dict) and month in monthly:
                    try:
                        result["monthly"][month] = max(0.0, float(monthly[month]))
                    except (TypeError, ValueError):
                        pass
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"Error loading spend usage file '{self.spend_usage_file}': {e}")
        return result

    def save_spend_usage(self) -> None:
        """Prunes stale dates and persists today's and this month's estimated USD spend."""
        today = self._get_today_date_str()
        month = self._get_current_month_str()
        pruned = {
            "daily": {today: float(self._spend_usage.get("daily", {}).get(today, 0.0))},
            "monthly": {month: float(self._spend_usage.get("monthly", {}).get(month, 0.0))},
        }
        self._spend_usage = pruned
        try:
            with open(self.spend_usage_file, "w") as f:
                json.dump(pruned, f, indent=2)
        except Exception as e:
            print(f"Error saving spend usage file '{self.spend_usage_file}': {e}")

    def get_spend_totals(self) -> Tuple[float, float]:
        """Returns (daily_spent_usd, monthly_spent_usd)."""
        today = self._get_today_date_str()
        month = self._get_current_month_str()
        daily_val = float(self._spend_usage.get("daily", {}).get(today, 0.0))
        monthly_val = float(self._spend_usage.get("monthly", {}).get(month, 0.0))
        return daily_val, monthly_val

    def record_api_spend(self, cost_usd: float) -> Tuple[float, float]:
        """Adds positive estimated USD API spend to daily and monthly totals and persists."""
        if not isinstance(cost_usd, (int, float)) or isinstance(cost_usd, bool) or cost_usd <= 0:
            return self.get_spend_totals()
        today = self._get_today_date_str()
        month = self._get_current_month_str()
        daily_map = self._spend_usage.setdefault("daily", {})
        monthly_map = self._spend_usage.setdefault("monthly", {})
        daily_map[today] = float(daily_map.get(today, 0.0)) + float(cost_usd)
        monthly_map[month] = float(monthly_map.get(month, 0.0)) + float(cost_usd)
        self.save_spend_usage()
        return daily_map[today], monthly_map[month]

    def reset_spend_usage(self, scope: str = "all") -> None:
        """Resets daily, monthly, or both estimated spend counters and persists."""
        today = self._get_today_date_str()
        month = self._get_current_month_str()
        if scope in ("daily", "all"):
            self._spend_usage.setdefault("daily", {})[today] = 0.0
        if scope in ("monthly", "all"):
            self._spend_usage.setdefault("monthly", {})[month] = 0.0
        self.save_spend_usage()

    def get_budget_status(self) -> Dict[str, Any]:
        """Evaluates current daily/monthly spend against configured USD budget caps."""
        daily_spent, monthly_spent = self.get_spend_totals()
        daily_limit = float(self.daily_budget_usd or 0.0)
        monthly_limit = float(self.monthly_budget_usd or 0.0)
        daily_ratio = (daily_spent / daily_limit) if daily_limit > 0 else 0.0
        monthly_ratio = (monthly_spent / monthly_limit) if monthly_limit > 0 else 0.0
        max_ratio = max(daily_ratio, monthly_ratio)
        return {
            "daily_spent": daily_spent,
            "monthly_spent": monthly_spent,
            "daily_limit": daily_limit,
            "monthly_limit": monthly_limit,
            "daily_ratio": daily_ratio,
            "monthly_ratio": monthly_ratio,
            "max_ratio": max_ratio,
            "is_warning": max_ratio >= 0.75,
            "is_exceeded": max_ratio >= 1.0,
        }

    async def _cleanup_gemini_files(self, file_names: List[str]) -> None:
        """Best-effort deletes temporary Gemini Files API uploads."""
        seen: Set[str] = set()
        for name in file_names or []:
            if not name or name in seen:
                continue
            seen.add(name)
            try:
                await delete_gemini_file(name)
            except Exception as exc:
                print(f"Warning: Could not delete Gemini file '{name}': {exc}")

    async def _extract_audio_and_videos(
        self,
        message: Any,
        referenced_message: Any,
        curr_media_info: Dict[str, Any],
        ref_media_info: Dict[str, Any],
        want_audio: bool,
        want_video: bool,
        effective_video_mode: str,
        extra_curr_embeds: Optional[List[Any]] = None,
        prompt_text: str = "",
        metadata_fallbacks: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], Optional[str]]:
        """
        Extracts and strictly validates audio and video inputs BEFORE calling Gemini.
        Zero subprocesses / zero ffmpeg for Raspberry Pi 3 hosts.
        Enforces file size caps, duration/clipping limits (fail-closed on live/private/unverifiable videos),
        and item caps. Frees raw bytes immediately after Files API upload.
        """
        audio_items: List[Dict[str, Any]] = []
        video_items: List[Dict[str, Any]] = []
        temp_gemini_files: List[str] = []

        async def _fail(err_msg: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], str]:
            if temp_gemini_files:
                await self._cleanup_gemini_files(temp_gemini_files)
            return [], [], [], err_msg

        def _collect_attachments(msg: Any) -> List[Any]:
            if msg is None:
                return []
            atts: List[Any] = []
            direct = getattr(msg, "attachments", None)
            if isinstance(direct, (list, tuple)):
                atts.extend(direct)
            for snap in _get_message_snapshots(msg):
                _, s_att, _ = _unpack_snapshot(snap)
                if isinstance(s_att, (list, tuple)):
                    atts.extend(s_att)
            return atts

        def _collect_snapshot_urls(msg: Any) -> Tuple[List[str], List[str], List[str]]:
            yt_u: List[str] = []
            vid_u: List[str] = []
            aud_u: List[str] = []
            if msg is None:
                return yt_u, vid_u, aud_u
            for snap in _get_message_snapshots(msg):
                s_cnt, s_att, s_emb = _unpack_snapshot(snap)
                s_info = _inspect_source_media(s_att, s_emb, s_cnt)
                yt_u.extend(s_info["youtube_urls"])
                vid_u.extend(s_info["video_urls"])
                aud_u.extend(s_info["audio_urls"])
            return yt_u, vid_u, aud_u

        def _validate_video_duration_and_clip(
            dur_sec: float,
            max_dur: int,
            label_desc: str,
        ) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
            clip = parse_timestamp_clip(prompt_text, total_duration=dur_sec)
            if effective_video_mode in (VIDEO_MODE_AUDIO_ONLY, VIDEO_MODE_TRANSCRIPT_ONLY) and clip is not None:
                clip_dur = clip[1] - clip[0]
                if clip_dur <= max_dur:
                    return clip, None
                return (
                    None,
                    f"⏳ **Clip Too Long**: The requested window `{format_duration(clip[0])}–{format_duration(clip[1])}` "
                    f"(`{format_duration(clip_dur)}`) on {label_desc} exceeds the configured limit of `{format_duration(max_dur)}`.",
                )
            if dur_sec > max_dur:
                tip = ""
                if effective_video_mode == VIDEO_MODE_AGENTIC and clip is not None and (clip[1] - clip[0]) <= max_dur:
                    tip = (
                        f"\n-# Tip: Switch to `audio_only` or `transcript_only` mode with `/videomode` to clip "
                        f"`{format_duration(clip[0])}–{format_duration(clip[1])}` from longer videos."
                    )
                return (
                    None,
                    f"⏳ **Video Too Long**: {label_desc} is `{format_duration(dur_sec)}`, which exceeds the "
                    f"configured limit of `{format_duration(max_dur)}`.{tip}",
                )
            return None, None

        async def _probe_and_prepare_local_video(
            raw_bytes: bytes,
            mime: str,
            fn: str,
            dur_hint: Optional[float],
            dedup_key: str,
            source_url: Optional[str] = None,
        ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
            dur_sec = await probe_local_media_duration(
                raw_bytes,
                filename=fn,
                mime_type=mime,
                attachment_duration=dur_hint,
            )
            item: Dict[str, Any] = {
                "data": raw_bytes,
                "mime_type": mime,
                "filename": fn,
                "label": fn,
                "is_youtube": False,
                "dedup_key": dedup_key,
                "max_duration_seconds": self.video_local_max_duration,
                "duration_seconds": dur_sec,
            }
            if source_url:
                item["source_url"] = source_url

            if dur_sec is None:
                try:
                    uploaded = await upload_gemini_file(raw_bytes, mime, display_name=fn)
                except Exception as up_err:
                    return None, f"⚠️ **Video Validation Failed**: Could not verify duration for `{fn}` ({up_err})."
                up_name = uploaded.get("name")
                if up_name:
                    temp_gemini_files.append(up_name)
                    item["gemini_file_name"] = up_name
                if uploaded.get("uri"):
                    item["gemini_file_uri"] = uploaded["uri"]
                    # Release raw bytes immediately on low-RAM hosts (e.g. Raspberry Pi 3)
                    item.pop("data", None)
                dur_sec = uploaded.get("video_duration_seconds")
                item["duration_seconds"] = dur_sec

            if dur_sec is None:
                return (
                    None,
                    f"⚠️ **Video Rejected**: Could not verify the duration of `{fn}`. "
                    "To protect API credits, videos with unknown duration are not processed.",
                )
            clip, clip_err = _validate_video_duration_and_clip(
                float(dur_sec),
                self.video_local_max_duration,
                f"`{fn}`",
            )
            if clip_err:
                return None, clip_err
            if clip is not None:
                item["clip_start_seconds"] = clip[0]
                item["clip_end_seconds"] = clip[1]
                item["clipped_duration_seconds"] = float(clip[1] - clip[0])

            return item, None

        # --- Video extraction (capped at MAX_VIDEOS_PER_REQUEST) ---
        if want_video:
            seen_yt_ids: Set[str] = set()
            seen_vid_urls: Set[str] = set()
            curr_snap_yt, curr_snap_vid, _ = _collect_snapshot_urls(message)
            ref_snap_yt, ref_snap_vid, _ = _collect_snapshot_urls(referenced_message)

            # 1. Local video attachments (current message first, then referenced)
            for msg_obj in (message, referenced_message):
                if len(video_items) >= MAX_VIDEOS_PER_REQUEST:
                    break
                for att in _collect_attachments(msg_obj):
                    if not is_video_attachment(att):
                        continue
                    data, ct, fn, dur_hint, att_id, err = await _fetch_media_from_attachment(att, MAX_VIDEO_FILE_SIZE)
                    if err or not data:
                        return await _fail(f"⚠️ **Video Error**: {err or f'Could not read `{fn}`.'}")
                    mime = infer_video_mime(ct, fn)
                    dedup_key = build_media_dedup_key("video", attachment_id=att_id, filename=fn, size=len(data))
                    item, v_err = await _probe_and_prepare_local_video(data, mime, fn, dur_hint, dedup_key)
                    if v_err or not item:
                        return await _fail(v_err or f"⚠️ Could not process video `{fn}`.")
                    video_items.append(item)
                    break

            # 2. YouTube URLs (current message first, then referenced)
            if len(video_items) < MAX_VIDEOS_PER_REQUEST:
                candidate_yt_urls = (
                    list(curr_media_info.get("youtube_urls") or [])
                    + curr_snap_yt
                    + list(ref_media_info.get("youtube_urls") or [])
                    + ref_snap_yt
                )
                for raw_yt in candidate_yt_urls:
                    yt_id = extract_youtube_video_id(raw_yt)
                    canon_url = canonicalize_youtube_url(raw_yt) or raw_yt
                    if not yt_id or yt_id in seen_yt_ids:
                        continue
                    seen_yt_ids.add(yt_id)
                    yt_key = self.get_youtube_api_key()
                    meta = (
                        await probe_youtube_metadata(canon_url, api_key=yt_key)
                        if yt_key
                        else await probe_youtube_metadata(canon_url)
                    )
                    if meta.get("is_unlisted") and not meta.get("is_private_or_unavailable"):
                        meta_text = format_youtube_public_metadata(meta)
                        if metadata_fallbacks is not None and meta_text:
                            metadata_fallbacks.append({
                                "meta": meta,
                                "reason": "unlisted",
                                "metadata_text": meta_text,
                                "url": canon_url,
                                "source_url": raw_yt,
                            })
                            break
                        return await _fail(
                            "🔒 **Unlisted YouTube Video**: Gemini can only process public YouTube videos directly (not private or unlisted videos)."
                        )
                    if meta.get("is_private_or_unavailable"):
                        u_reason = str(meta.get("unavailable_reason") or "").lower()
                        meta_text = format_youtube_public_metadata(meta)
                        if u_reason in ("age_restricted", "sign_in_required") and metadata_fallbacks is not None and meta_text:
                            metadata_fallbacks.append({
                                "meta": meta,
                                "reason": u_reason,
                                "metadata_text": meta_text,
                                "url": canon_url,
                                "source_url": raw_yt,
                            })
                            break
                        if u_reason == "age_restricted":
                            tip = (
                                " Add a free YouTube Data API v3 key in `/settings` → **Video & Audio** "
                                "(or `youtube_api_key` in `settings.json`) to read public metadata and attempt "
                                "processing or generate a metadata-based content warning."
                                if not yt_key
                                else ""
                            )
                            return await _fail(
                                f"🔞 **Age-Restricted YouTube Video**: YouTube requires signing in to confirm age for this video.{tip}"
                            )
                        if u_reason == "bot_check":
                            return await _fail(
                                "🤖 **YouTube Bot Check**: YouTube asked to sign in to confirm the bot isn't automated. "
                                "Add a free YouTube Data API v3 key in `/settings` → **Video & Audio** "
                                "(or `youtube_api_key` in `settings.json`) to avoid YouTube HTML bot checks."
                            )
                        if u_reason == "sign_in_required":
                            raw_err = str(meta.get("error") or "").strip()
                            reason_detail = f" ({raw_err})" if raw_err else ""
                            tip = (
                                " Add a free YouTube Data API v3 key in `/settings` → **Video & Audio** "
                                "(or `youtube_api_key` in `settings.json`) for public metadata fallback."
                                if not yt_key
                                else ""
                            )
                            return await _fail(
                                f"🔒 **Sign-In Required**: YouTube requires signing in to view this video{reason_detail}.{tip}"
                            )
                        return await _fail(
                            "⚠️ **YouTube Video Unavailable**: That video appears to be private, deleted, or unavailable."
                        )
                    if meta.get("is_live"):
                        return await _fail(
                            "🚫 **Live Stream Blocked**: Live YouTube streams cannot be processed to prevent runaway API costs."
                        )
                    dur_sec = meta.get("duration_seconds")
                    if dur_sec is None:
                        return await _fail(
                            "⚠️ **Video Rejected**: Could not verify the duration of this YouTube video. "
                            "To protect API credits, videos with unknown duration are not processed."
                        )
                    title_note = f"This YouTube video (`{meta['title']}`)" if meta.get("title") else "This YouTube video"
                    clip, clip_err = _validate_video_duration_and_clip(
                        float(dur_sec),
                        self.video_external_max_duration,
                        title_note,
                    )
                    if clip_err:
                        return await _fail(clip_err)
                    title = meta.get("title")
                    vid_entry: Dict[str, Any] = {
                        "uri": canon_url,
                        "source_url": raw_yt,
                        "is_youtube": True,
                        "youtube_id": yt_id,
                        "title": title,
                        "label": title or canon_url,
                        "mime_type": "video/mp4",
                        "duration_seconds": float(dur_sec),
                        "max_duration_seconds": self.video_external_max_duration,
                        "dedup_key": build_media_dedup_key("video", youtube_id=yt_id),
                        "youtube_meta": meta,
                    }
                    if clip is not None:
                        vid_entry["clip_start_seconds"] = clip[0]
                        vid_entry["clip_end_seconds"] = clip[1]
                        vid_entry["clipped_duration_seconds"] = float(clip[1] - clip[0])
                    video_items.append(vid_entry)
                    break

            # 3. Direct video URLs, HLS (.m3u8) streams, and playable social video embeds (current message first, then referenced)
            def _derive_video_filename(src_url: str, content_type: str) -> str:
                raw_name = os.path.basename(urllib.parse.urlparse(src_url).path or "")
                ext = os.path.splitext(raw_name)[1].lower()
                mime_guess = infer_video_mime(content_type, raw_name)
                if raw_name and ext and is_direct_video_url(f"https://example.com/{raw_name}"):
                    return raw_name
                base_name = raw_name or "video"
                return f"{base_name}{video_mime_to_extension(mime_guess)}"

            async def _prepare_hls_video(hls_url: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
                hls_meta = await probe_hls_playlist(hls_url)
                if hls_meta.get("error"):
                    return None, f"⚠️ **Video Error**: Could not inspect embedded video stream ({hls_meta['error']})."
                if hls_meta.get("is_live"):
                    return None, "🚫 **Live Stream Blocked**: Live video streams cannot be processed to prevent runaway API costs."
                dur_sec = hls_meta.get("duration_seconds")
                if dur_sec is None or float(dur_sec) <= 0:
                    return (
                        None,
                        "⚠️ **Video Rejected**: Could not verify the duration of this embedded video. "
                        "To protect API credits, videos with unknown duration are not processed.",
                    )
                clip, clip_err = _validate_video_duration_and_clip(
                    float(dur_sec),
                    self.video_local_max_duration,
                    "This embedded video",
                )
                if clip_err:
                    return None, clip_err

                dedup_key = build_media_dedup_key("video", url=hls_url)
                bsky_ids = parse_bluesky_video_url(hls_url)
                if bsky_ids is not None:
                    did, cid = bsky_ids
                    blob_url = await resolve_bluesky_blob_url(did, cid)
                    if blob_url:
                        bsky_fn = f"bluesky_{cid[:12]}.mp4"
                        try:
                            uploaded = await upload_gemini_file_from_url(
                                blob_url,
                                mime_type="video/mp4",
                                display_name=bsky_fn,
                                max_size=MAX_STREAMED_VIDEO_FILE_SIZE,
                                source_headers={"User-Agent": BROWSER_USER_AGENT},
                            )
                            up_name = uploaded.get("name")
                            if up_name:
                                temp_gemini_files.append(up_name)
                            if not uploaded.get("uri"):
                                return None, f"⚠️ **Video Error**: Gemini upload did not return a URI for `{bsky_fn}`."
                            item: Dict[str, Any] = {
                                "gemini_file_uri": uploaded["uri"],
                                "gemini_file_name": up_name,
                                "mime_type": uploaded.get("mime_type") or "video/mp4",
                                "filename": bsky_fn,
                                "label": f"Bluesky video ({format_duration(float(dur_sec))})",
                                "is_youtube": False,
                                "source_url": hls_url,
                                "dedup_key": dedup_key,
                                "duration_seconds": float(dur_sec),
                                "max_duration_seconds": self.video_local_max_duration,
                            }
                            if clip is not None:
                                item["clip_start_seconds"] = clip[0]
                                item["clip_end_seconds"] = clip[1]
                                item["clipped_duration_seconds"] = float(clip[1] - clip[0])
                            return item, None
                        except Exception as bsky_err:
                            if not hls_meta.get("is_fmp4"):
                                return None, f"⚠️ **Video Error**: Could not fetch Bluesky video ({bsky_err})."

                if hls_meta.get("is_fmp4") and not hls_meta.get("is_encrypted") and hls_meta.get("segment_urls"):
                    fmp4_bytes, dl_err = await download_fmp4_hls_bytes(hls_meta, max_size=MAX_VIDEO_FILE_SIZE)
                    if dl_err or not fmp4_bytes:
                        return None, f"⚠️ **Video Error**: {dl_err or 'Could not download fMP4 stream.'}"
                    return await _probe_and_prepare_local_video(
                        fmp4_bytes,
                        "video/mp4",
                        "embedded_video.mp4",
                        float(dur_sec),
                        dedup_key,
                        source_url=hls_url,
                    )

                return (
                    None,
                    "⚠️ **Unsupported HLS Video Stream**: This embedded video uses an encrypted or segmented "
                    "MPEG-TS stream that cannot be remuxed without ffmpeg (YouTube, Bluesky, fMP4 HLS, and "
                    "direct MP4/WebM embeds are supported).",
                )

            async def _prepare_streamed_large_video(
                vid_url: str,
                fetched_ct: str,
                fn: str,
                dedup_key: str,
            ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
                mime = infer_video_mime(fetched_ct, fn)
                try:
                    uploaded = await upload_gemini_file_from_url(
                        vid_url,
                        mime_type=mime,
                        display_name=fn,
                        max_size=MAX_STREAMED_VIDEO_FILE_SIZE,
                        source_headers={"User-Agent": BROWSER_USER_AGENT},
                    )
                except Exception as stream_err:
                    return None, f"⚠️ **Video Error**: Could not stream video `{fn}` ({stream_err})."
                up_name = uploaded.get("name")
                if up_name:
                    temp_gemini_files.append(up_name)
                dur_sec = uploaded.get("video_duration_seconds")
                if dur_sec is None:
                    return (
                        None,
                        f"⚠️ **Video Rejected**: Could not verify the duration of `{fn}`. "
                        "To protect API credits, videos with unknown duration are not processed.",
                    )
                clip, clip_err = _validate_video_duration_and_clip(
                    float(dur_sec),
                    self.video_local_max_duration,
                    f"`{fn}`",
                )
                if clip_err:
                    return None, clip_err
                if not uploaded.get("uri"):
                    return None, f"⚠️ **Video Error**: Gemini upload did not return a URI for `{fn}`."
                item: Dict[str, Any] = {
                    "gemini_file_uri": uploaded["uri"],
                    "gemini_file_name": up_name,
                    "mime_type": uploaded.get("mime_type") or mime,
                    "filename": fn,
                    "label": fn,
                    "is_youtube": False,
                    "source_url": vid_url,
                    "dedup_key": dedup_key,
                    "duration_seconds": float(dur_sec),
                    "max_duration_seconds": self.video_local_max_duration,
                }
                if clip is not None:
                    item["clip_start_seconds"] = clip[0]
                    item["clip_end_seconds"] = clip[1]
                    item["clipped_duration_seconds"] = float(clip[1] - clip[0])
                return item, None

            if len(video_items) < MAX_VIDEOS_PER_REQUEST:
                candidate_vid_urls = (
                    list(curr_media_info.get("video_urls") or [])
                    + curr_snap_vid
                    + list(ref_media_info.get("video_urls") or [])
                    + ref_snap_vid
                )
                for vid_url in candidate_vid_urls:
                    if not vid_url or vid_url in seen_vid_urls:
                        continue
                    seen_vid_urls.add(vid_url)
                    dedup_key = build_media_dedup_key("video", url=vid_url)
                    if is_hls_playlist_url(vid_url):
                        item, v_err = await _prepare_hls_video(vid_url)
                    else:
                        data, fetched_ct, err = await _fetch_media_bytes_from_url(
                            vid_url,
                            max_size=MAX_VIDEO_FILE_SIZE,
                            reject_non_video_html=True,
                        )
                        if err == "__HLS_PLAYLIST__":
                            item, v_err = await _prepare_hls_video(vid_url)
                        elif err == "__STREAM_LARGE_VIDEO__":
                            fn = _derive_video_filename(vid_url, fetched_ct)
                            item, v_err = await _prepare_streamed_large_video(vid_url, fetched_ct, fn, dedup_key)
                        elif err or not data:
                            return await _fail(f"⚠️ **Video Error**: {err or 'Could not download video URL.'}")
                        elif data[:64].lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"#EXTM3U"):
                            item, v_err = await _prepare_hls_video(vid_url)
                        else:
                            fn = _derive_video_filename(vid_url, fetched_ct)
                            mime = infer_video_mime(fetched_ct, fn)
                            item, v_err = await _probe_and_prepare_local_video(data, mime, fn, None, dedup_key, source_url=vid_url)
                    if v_err or not item:
                        return await _fail(v_err or "⚠️ Could not process video.")
                    video_items.append(item)
                    break

        # --- Audio extraction (capped at MAX_AUDIO_PER_REQUEST and cumulative audio_max_duration) ---
        if want_audio:
            cumulative_audio_dur = 0.0
            seen_aud_urls: Set[str] = set()
            _, _, curr_snap_aud = _collect_snapshot_urls(message)
            _, _, ref_snap_aud = _collect_snapshot_urls(referenced_message)

            def _apply_audio_clip(aud_entry: Dict[str, Any], dur_sec: Optional[float]) -> Optional[float]:
                if dur_sec is None:
                    return None
                clip = parse_timestamp_clip(prompt_text, total_duration=float(dur_sec))
                if clip is not None:
                    aud_entry["clip_start_seconds"] = clip[0]
                    aud_entry["clip_end_seconds"] = clip[1]
                    aud_entry["clipped_duration_seconds"] = float(clip[1] - clip[0])
                    return float(clip[1] - clip[0])
                return float(dur_sec)

            # 1. Local audio attachments / voice messages
            for msg_obj in (message, referenced_message):
                if len(audio_items) >= MAX_AUDIO_PER_REQUEST:
                    break
                for att in _collect_attachments(msg_obj):
                    if len(audio_items) >= MAX_AUDIO_PER_REQUEST:
                        break
                    if not is_audio_attachment(att):
                        continue
                    data, ct, fn, dur_hint, att_id, err = await _fetch_media_from_attachment(att, MAX_AUDIO_FILE_SIZE)
                    if err or not data:
                        return await _fail(f"⚠️ **Audio Error**: {err or f'Could not read `{fn}`.'}")
                    mime = infer_audio_mime(ct, fn)
                    dur_sec = await probe_local_media_duration(
                        data,
                        filename=fn,
                        mime_type=mime,
                        attachment_duration=dur_hint,
                    )
                    if dur_sec is None and len(data) > UNKNOWN_AUDIO_DURATION_MAX_BYTES:
                        return await _fail(
                            f"⚠️ **Audio Rejected**: Could not verify the duration of `{fn}` "
                            f"(larger than {UNKNOWN_AUDIO_DURATION_MAX_BYTES // (1024 * 1024)}MB). "
                            "To protect API credits, large audio files with unknown duration are not processed."
                        )
                    dedup_key = build_media_dedup_key("audio", attachment_id=att_id, filename=fn, size=len(data))
                    aud_entry: Dict[str, Any] = {
                        "data": data,
                        "mime_type": mime,
                        "filename": fn,
                        "label": fn,
                        "duration_seconds": dur_sec,
                        "max_duration_seconds": self.audio_max_duration,
                        "dedup_key": dedup_key,
                    }
                    effective_dur = _apply_audio_clip(aud_entry, dur_sec)
                    if effective_dur is not None:
                        if cumulative_audio_dur + effective_dur > self.audio_max_duration:
                            return await _fail(
                                f"⏳ **Audio Too Long**: `{fn}` brings total audio duration to "
                                f"`{format_duration(cumulative_audio_dur + effective_dur)}`, exceeding the configured "
                                f"limit of `{format_duration(self.audio_max_duration)}`."
                            )
                        cumulative_audio_dur += effective_dur
                    audio_items.append(aud_entry)

            # 2. Direct audio URLs
            if len(audio_items) < MAX_AUDIO_PER_REQUEST:
                candidate_aud_urls = (
                    list(curr_media_info.get("audio_urls") or [])
                    + curr_snap_aud
                    + list(ref_media_info.get("audio_urls") or [])
                    + ref_snap_aud
                )
                for aud_url in candidate_aud_urls:
                    if len(audio_items) >= MAX_AUDIO_PER_REQUEST:
                        break
                    if not aud_url or aud_url in seen_aud_urls:
                        continue
                    seen_aud_urls.add(aud_url)
                    data, fetched_ct, err = await _fetch_media_bytes_from_url(aud_url, max_size=MAX_AUDIO_FILE_SIZE)
                    if err or not data:
                        return await _fail(f"⚠️ **Audio Error**: {err or 'Could not download audio URL.'}")
                    fn = aud_url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1] or "audio.mp3"
                    mime = infer_audio_mime(fetched_ct, fn)
                    dur_sec = await probe_local_media_duration(data, filename=fn, mime_type=mime)
                    if dur_sec is None and len(data) > UNKNOWN_AUDIO_DURATION_MAX_BYTES:
                        return await _fail(
                            f"⚠️ **Audio Rejected**: Could not verify the duration of `{fn}` "
                            f"(larger than {UNKNOWN_AUDIO_DURATION_MAX_BYTES // (1024 * 1024)}MB). "
                            "To protect API credits, large audio files with unknown duration are not processed."
                        )
                    dedup_key = build_media_dedup_key("audio", url=aud_url)
                    aud_entry = {
                        "data": data,
                        "mime_type": mime,
                        "filename": fn,
                        "label": fn,
                        "source_url": aud_url,
                        "duration_seconds": dur_sec,
                        "max_duration_seconds": self.audio_max_duration,
                        "dedup_key": dedup_key,
                    }
                    effective_dur = _apply_audio_clip(aud_entry, dur_sec)
                    if effective_dur is not None:
                        if cumulative_audio_dur + effective_dur > self.audio_max_duration:
                            return await _fail(
                                f"⏳ **Audio Too Long**: `{fn}` brings total audio duration to "
                                f"`{format_duration(cumulative_audio_dur + effective_dur)}`, exceeding the configured "
                                f"limit of `{format_duration(self.audio_max_duration)}`."
                            )
                        cumulative_audio_dur += effective_dur
                    audio_items.append(aud_entry)

        return audio_items, video_items, temp_gemini_files, None

    async def _finalize_and_deliver_response(
        self,
        channel: Any,
        author_id: int,
        status_msg: Any,
        prompt: str,
        llm_response: Optional[str],
        resp_metadata: Dict[str, Any],
        routing_decision: Any,
        current_system_prompt: str,
        current_prompt_name: str,
        images: Optional[List[Dict[str, Any]]] = None,
        audio: Optional[List[Dict[str, Any]]] = None,
        videos: Optional[List[Dict[str, Any]]] = None,
        budget_downgraded: bool = False,
        used_cached_media: bool = False,
        decision_downgraded: bool = False,
        reply_message: Any = None,
        user_prompt: Optional[str] = None,
        rewatch_view: Any = None,
        edit_in_place_msg: Any = None,
    ) -> None:
        """
        Records usage/cost metadata, updates text-only conversation history, increments
        media quotas, cooldowns, summary cache, and dedup history on success only,
        appends footers, and delivers the reply (attaching a .md/code file for very long
        outputs or file-oriented tasks).
        """
        images = images or []
        audio = audio or []
        videos = videos or []

        if not llm_response:
            if status_msg:
                try:
                    await status_msg.edit(content="⚠️ No response was received from the model.", view=None)
                except TypeError:
                    await status_msg.edit(content="⚠️ No response was received from the model.")
            return

        api_calls = [
            dict(c)
            for c in (resp_metadata.get("api_calls") or [])
            if isinstance(c, dict)
        ]
        dec_records = getattr(routing_decision, "usage_records", None) if routing_decision is not None else None
        if dec_records and not any(c.get("stage") == "decision" for c in api_calls):
            api_calls = [dict(c) for c in dec_records if isinstance(c, dict)] + api_calls
        cost_summary = summarize_request_cost(api_calls)
        if cost_summary.get("total_cost", 0.0) > 0 and not cost_summary.get("is_local_only"):
            self.record_api_spend(cost_summary["total_cost"])

        actual_video_mode = resp_metadata.get("video_processing_mode") if videos else None
        video_dur_vals = [
            float(v["clipped_duration_seconds"])
            if isinstance(v.get("clipped_duration_seconds"), (int, float)) and not isinstance(v.get("clipped_duration_seconds"), bool)
            else float(v["duration_seconds"])
            for v in videos
            if isinstance(v, dict) and (
                (isinstance(v.get("clipped_duration_seconds"), (int, float)) and not isinstance(v.get("clipped_duration_seconds"), bool))
                or (isinstance(v.get("duration_seconds"), (int, float)) and not isinstance(v.get("duration_seconds"), bool))
            )
        ]
        audio_dur_vals = [
            float(a["clipped_duration_seconds"])
            if isinstance(a.get("clipped_duration_seconds"), (int, float)) and not isinstance(a.get("clipped_duration_seconds"), bool)
            else float(a["duration_seconds"])
            for a in audio
            if isinstance(a, dict) and (
                (isinstance(a.get("clipped_duration_seconds"), (int, float)) and not isinstance(a.get("clipped_duration_seconds"), bool))
                or (isinstance(a.get("duration_seconds"), (int, float)) and not isinstance(a.get("duration_seconds"), bool))
            )
        ]
        video_dur = sum(video_dur_vals) if video_dur_vals else None
        audio_dur = sum(audio_dur_vals) if audio_dur_vals else None

        # Record details for /info and /cost commands regarding this last response generated
        self.last_response_info = {
            "provider": resp_metadata.get("provider", self.llm_provider),
            "model": resp_metadata.get("model", self.gemini_model if self.llm_provider == "GEMINI" else "local-model"),
            "temperature": resp_metadata.get("temperature", self.temperature),
            "grounding_mode": self.grounding_mode,
            "grounding_resolved_mode": resp_metadata.get("grounding_resolved_mode", self.grounding_mode),
            "grounding_enabled": self.grounding_enabled,
            "grounding_used": resp_metadata.get("grounding_used", False),
            "system_prompt": current_system_prompt,
            "prompt_name": current_prompt_name,
            "random_mode": self.random_mode,
            "image_processing_used": bool(images and len(images) > 0),
            "audio_processing_used": bool(audio and len(audio) > 0),
            "video_processing_used": bool(videos and len(videos) > 0),
            "video_processing_mode": actual_video_mode,
            "video_duration_seconds": video_dur,
            "audio_duration_seconds": audio_dur,
            "fallback_used": resp_metadata.get("fallback_used", False),
            "fallback_model": resp_metadata.get("fallback_model"),
            "fallback_reason": resp_metadata.get("fallback_reason"),
            "primary_retries": resp_metadata.get("primary_retries", 0),
            "primary_model": resp_metadata.get("primary_model"),
            "decision_used": routing_decision is not None,
            "decision_model": resp_metadata.get("decision_model") or (routing_decision.decision_model_used if routing_decision else self.gemini_decision_model),
            "decision_provider": resp_metadata.get("decision_provider") or (routing_decision.decision_provider if routing_decision else None),
            "decision_fallback_used": resp_metadata.get("decision_fallback_used", routing_decision.decision_fallback_used if routing_decision else False),
            "decision_fallback_reason": resp_metadata.get("decision_fallback_reason") or (routing_decision.decision_fallback_reason if routing_decision else None),
            "decision_web_search": resp_metadata.get("decision_web_search", routing_decision.needs_web_search if routing_decision else None),
            "decision_image_processing": resp_metadata.get("decision_image_processing", routing_decision.needs_image_processing if routing_decision else None),
            "decision_audio_processing": resp_metadata.get("decision_audio_processing", getattr(routing_decision, "needs_audio_processing", None) if routing_decision else None),
            "decision_video_processing": resp_metadata.get("decision_video_processing", getattr(routing_decision, "needs_video_processing", None) if routing_decision else None),
            "decision_video_mode": resp_metadata.get("decision_video_mode", getattr(routing_decision, "suggested_video_mode", None) if routing_decision else None),
            "decision_file_output": resp_metadata.get("decision_file_output", getattr(routing_decision, "wants_file_output", None) if routing_decision else None),
            "google_search_queries": resp_metadata.get("google_search_queries"),
            "web_search_queries": resp_metadata.get("web_search_queries"),
            "web_search_pages_read": resp_metadata.get("web_search_pages_read", 0),
            "api_calls": api_calls,
            "cost_summary": cost_summary,
        }

        async def _edit_status_plain(content: str) -> None:
            if not status_msg:
                return
            try:
                await status_msg.edit(content=content, view=None)
            except TypeError:
                await status_msg.edit(content=content)

        # If this is an error reported from the LLM provider, show it directly without saving to history or quota
        if llm_response.startswith("⚠️"):
            print(f"Reporting LLM error to user: {llm_response}")
            await _edit_status_plain(llm_response)
            return

        # Check AI's response for banned words
        if self.contains_banned_word(llm_response):
            await _edit_status_plain("I'm sorry, the generated response contained inappropriate content and has been blocked.")
            print("Blocked an AI response due to a banned word.")
            return

        # Save strictly text-only placeholders to history (NEVER raw media bytes/URIs)
        channel_id = channel.id
        history = self.message_history.setdefault(channel_id, [])
        history_tags: List[str] = []
        if images:
            history_tags.append(f"[Attached {len(images)} image(s)]")
        if actual_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
            mode_tag = "transcript-only"
        elif actual_video_mode == VIDEO_MODE_AUDIO_ONLY:
            mode_tag = "audio-only"
        else:
            mode_tag = "agentic"
        for vid in videos:
            v_label = vid.get("label") or vid.get("title") or vid.get("filename") or "video"
            v_dur = vid.get("duration_seconds")
            dur_txt = f", {format_duration(v_dur)}" if isinstance(v_dur, (int, float)) and not isinstance(v_dur, bool) else ""
            cs = vid.get("clip_start_seconds")
            ce = vid.get("clip_end_seconds")
            clip_txt = f", clip {format_duration(cs)}–{format_duration(ce)}" if cs is not None and ce is not None else ""
            history_tags.append(f"[Processed video ({mode_tag}): {v_label}{dur_txt}{clip_txt}]")
        for aud in audio:
            a_label = aud.get("label") or aud.get("filename") or "audio"
            a_dur = aud.get("duration_seconds")
            dur_txt = f", {format_duration(a_dur)}" if isinstance(a_dur, (int, float)) and not isinstance(a_dur, bool) else ""
            cs = aud.get("clip_start_seconds")
            ce = aud.get("clip_end_seconds")
            clip_txt = f", clip {format_duration(cs)}–{format_duration(ce)}" if cs is not None and ce is not None else ""
            history_tags.append(f"[Processed audio: {a_label}{dur_txt}{clip_txt}]")
        history_prompt = prompt if not history_tags else (f"{prompt}\n" + "\n".join(history_tags) if prompt else "\n".join(history_tags))

        # Build footer lines before checking total output length
        clean_body = consolidate_source_citations(llm_response).strip()
        footer_lines: List[str] = []
        if (current_prompt_name and current_prompt_name.lower() != "default") or self.random_mode:
            random_suffix = " (random)" if self.random_mode else ""
            footer_lines.append(f"-# System prompt: {current_prompt_name}{random_suffix}")

        if resp_metadata.get("fallback_used"):
            used_fallback = resp_metadata.get("fallback_model") or self.gemini_fallback_model
            fb_reason = resp_metadata.get("fallback_reason")
            reason_suffix = f" ({fb_reason})" if fb_reason else ""
            footer_lines.append(f"-# Fallback model used: {used_fallback}{reason_suffix}")

        # Append video mode / clip / budget-saver / auto-downgraded / cached-summary footer (matches search_agent._BOT_FOOTER_LINE_RE)
        if videos:
            clip_suffix = ""
            for v in videos:
                cs = v.get("clip_start_seconds")
                ce = v.get("clip_end_seconds")
                if cs is not None and ce is not None:
                    clip_suffix = f" (clip {format_duration(cs)}–{format_duration(ce)})"
                    break
            qualifiers: List[str] = []
            if budget_downgraded:
                qualifiers.append("budget saver")
            if decision_downgraded:
                qualifiers.append("auto-downgraded")
            qual_suffix = f" ({', '.join(qualifiers)})" if qualifiers else ""
            if actual_video_mode == VIDEO_MODE_AUDIO_ONLY:
                base_label = "audio-only mode"
            elif actual_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
                base_label = "transcript-only mode"
            else:
                base_label = "agentic mode"
            if actual_video_mode in (VIDEO_MODE_AUDIO_ONLY, VIDEO_MODE_TRANSCRIPT_ONLY) or clip_suffix or budget_downgraded or decision_downgraded:
                footer_lines.append(f"-# Video processed: {base_label}{clip_suffix}{qual_suffix}")
        elif used_cached_media:
            footer_lines.append("-# Video context: cached summary")

        discord_response = "\n".join([clean_body] + footer_lines) if footer_lines else clean_body
        long_threshold = getattr(self, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_FILE_THRESHOLD)
        explicit_prompt_text = user_prompt if user_prompt is not None else prompt
        will_attach_file, attach_reason = _should_attach_response_file(
            discord_response=discord_response,
            clean_body=clean_body,
            long_threshold=long_threshold,
            prompt=explicit_prompt_text,
            routing_decision=routing_decision,
        )
        if will_attach_file:
            attachment_filename, attachment_text = _prepare_response_file_attachment(
                clean_body=clean_body,
                prompt=prompt,
                videos=videos,
                audio=audio,
                actual_video_mode=actual_video_mode,
                user_prompt=explicit_prompt_text,
            )
        else:
            attachment_filename, attachment_text = "", ""

        history.append({"role": "user", "content": history_prompt})
        if len(llm_response) > MAX_HISTORY_ASSISTANT_CHARS:
            if will_attach_file and attachment_filename:
                trunc_note = f"\n[...truncated in history; full {len(llm_response):,}-char output was attached as {attachment_filename}]"
            else:
                trunc_note = f"\n[...truncated in history; original length {len(llm_response):,} chars]"
            history_assistant_text = llm_response[:MAX_HISTORY_ASSISTANT_CHARS].rstrip() + trunc_note
        else:
            history_assistant_text = llm_response
        history.append({"role": "assistant", "content": history_assistant_text})

        # Keep the history to a manageable size
        if len(history) > self.max_history * 2:  # Each interaction is 2 messages
            self.message_history[channel_id] = history[-(self.max_history * 2):]

        # Record quota, cooldown, summary cache, and processed-media dedup history ONLY after successful non-error delivery
        cacheable_media_resp = _is_cacheable_media_response(llm_response)
        if videos or audio:
            self.record_user_media_cooldown(author_id)
        if videos:
            self.record_user_media_usage(author_id, "video", count=len(videos))
            if cacheable_media_resp:
                self.record_processed_media(channel_id, videos, kind="video", mode=actual_video_mode)
                self.cache_media_result(videos, kind="video", summary_text=llm_response, prompt=prompt, mode=actual_video_mode)
        if audio:
            self.record_user_media_usage(author_id, "audio", count=len(audio))
            if cacheable_media_resp:
                self.record_processed_media(channel_id, audio, kind="audio")
                self.cache_media_result(audio, kind="audio", summary_text=llm_response, prompt=prompt)

        # Determine profile picture and username for current prompt
        profile = self.get_prompt_profile(current_prompt_name)
        avatar_url = profile.get("avatar_url")
        webhook_username = profile.get("username")

        if not webhook_username and self.user:
            webhook_username = self.user.display_name or self.user.name

        if not avatar_url and self.user and hasattr(self.user, "display_avatar") and self.user.display_avatar:
            avatar_url = self.user.display_avatar.url

        async def _edit_msg(target_msg: Any, content: str, view: Any = None, attachments: Any = None) -> bool:
            if not target_msg:
                return False
            edit_kwargs: Dict[str, Any] = {"content": content, "view": view}
            if attachments is not None:
                edit_kwargs["attachments"] = attachments
            try:
                await target_msg.edit(**edit_kwargs)
                return True
            except TypeError:
                edit_kwargs.pop("view", None)
                if attachments is not None:
                    try:
                        await target_msg.edit(**edit_kwargs)
                        return True
                    except TypeError:
                        return False
                try:
                    await target_msg.edit(content=content)
                    return True
                except Exception as exc:
                    print(f"Error editing message: {exc}")
                    return False
            except Exception as exc:
                if attachments is not None:
                    print(f"Error editing message with attachments ({exc}); will send file separately.")
                    return False
                print(f"Error editing message: {exc}")
                return False

        if edit_in_place_msg is not None:
            if will_attach_file:
                attachment_bytes = clean_body.encode("utf-8")
                summary_content = _build_long_response_message(
                    clean_body,
                    attachment_filename,
                    footer_lines,
                    reason=attach_reason or "length",
                )
                out_file = discord.File(io.BytesIO(attachment_bytes), filename=attachment_filename)
                edited_with_file = await _edit_msg(
                    edit_in_place_msg,
                    summary_content,
                    view=None,
                    attachments=[out_file],
                )
                if not edited_with_file:
                    await _edit_msg(edit_in_place_msg, summary_content, view=None)
                    await channel.send(
                        file=discord.File(io.BytesIO(attachment_bytes), filename=attachment_filename),
                    )
                return
            if len(discord_response) > 2000:
                parts = chunk_discord_message(discord_response, max_len=2000)
                await _edit_msg(edit_in_place_msg, parts[0], view=None)
                for part in parts[1:]:
                    await channel.send(part)
            else:
                await _edit_msg(edit_in_place_msg, discord_response, view=None)
            return

        if will_attach_file:
            attachment_bytes = attachment_text.encode("utf-8")
            summary_content = _build_long_response_message(
                clean_body,
                attachment_filename,
                footer_lines,
                reason=attach_reason or "length",
            )
            wh_kwargs: Dict[str, Any] = {
                "channel": channel,
                "content": summary_content,
                "username": webhook_username,
                "avatar_url": avatar_url,
                "prompt_name": current_prompt_name,
                "file_bytes": attachment_bytes,
                "filename": attachment_filename,
            }
            wh_msgs: List[Any] = []
            if rewatch_view is not None:
                wh_kwargs["view"] = rewatch_view
                wh_kwargs["sent_messages"] = wh_msgs
            sent_via_webhook = await self.send_via_webhook(**wh_kwargs)
            if sent_via_webhook:
                if rewatch_view is not None and wh_msgs:
                    rewatch_view.target_msg = wh_msgs[-1]
            else:
                out_file = discord.File(io.BytesIO(attachment_bytes), filename=attachment_filename)
                reply_fn = getattr(reply_message, "reply", None) if reply_message is not None else None
                sent_obj = None
                if callable(reply_fn):
                    try:
                        r_kwargs: Dict[str, Any] = {"content": summary_content, "file": out_file, "mention_author": False}
                        if rewatch_view is not None:
                            r_kwargs["view"] = rewatch_view
                        try:
                            sent_obj = await reply_fn(**r_kwargs)
                        except TypeError:
                            r_kwargs.pop("view", None)
                            sent_obj = await reply_fn(**r_kwargs)
                    except Exception as reply_err:
                        print(f"Could not reply with text attachment; falling back to channel.send: {reply_err}")
                        c_kwargs: Dict[str, Any] = {
                            "content": summary_content,
                            "file": discord.File(io.BytesIO(attachment_bytes), filename=attachment_filename),
                        }
                        if rewatch_view is not None:
                            c_kwargs["view"] = rewatch_view
                        try:
                            sent_obj = await channel.send(**c_kwargs)
                        except TypeError:
                            c_kwargs.pop("view", None)
                            sent_obj = await channel.send(**c_kwargs)
                else:
                    c_kwargs = {"content": summary_content, "file": out_file}
                    if rewatch_view is not None:
                        c_kwargs["view"] = rewatch_view
                    try:
                        sent_obj = await channel.send(**c_kwargs)
                    except TypeError:
                        c_kwargs.pop("view", None)
                        sent_obj = await channel.send(**c_kwargs)
                if rewatch_view is not None and sent_obj is not None:
                    rewatch_view.target_msg = sent_obj
            if status_msg:
                try:
                    await status_msg.delete()
                except Exception:
                    pass
            return

        wh_kwargs = {
            "channel": channel,
            "content": discord_response,
            "username": webhook_username,
            "avatar_url": avatar_url,
            "prompt_name": current_prompt_name,
        }
        wh_msgs = []
        if rewatch_view is not None:
            wh_kwargs["view"] = rewatch_view
            wh_kwargs["sent_messages"] = wh_msgs
        sent_via_webhook = await self.send_via_webhook(**wh_kwargs)

        if sent_via_webhook:
            if rewatch_view is not None and wh_msgs:
                rewatch_view.target_msg = wh_msgs[-1]
            if status_msg:
                try:
                    await status_msg.delete()
                except Exception:
                    pass
        else:
            if status_msg:
                if len(discord_response) > 2000:
                    parts = chunk_discord_message(discord_response, max_len=2000)
                    await _edit_status_plain(parts[0])
                    for idx, part in enumerate(parts[1:], start=1):
                        if rewatch_view is not None and idx == len(parts) - 1:
                            try:
                                sent_obj = await channel.send(part, view=rewatch_view)
                            except TypeError:
                                sent_obj = await channel.send(part)
                            if sent_obj is not None:
                                rewatch_view.target_msg = sent_obj
                        else:
                            await channel.send(part)
                else:
                    if rewatch_view is not None:
                        await _edit_msg(status_msg, discord_response, view=rewatch_view)
                        rewatch_view.target_msg = status_msg
                    else:
                        await _edit_status_plain(discord_response)
            else:
                if len(discord_response) > 2000:
                    parts = chunk_discord_message(discord_response, max_len=2000)
                    for idx, part in enumerate(parts):
                        if rewatch_view is not None and idx == len(parts) - 1:
                            try:
                                sent_obj = await channel.send(part, view=rewatch_view)
                            except TypeError:
                                sent_obj = await channel.send(part)
                            if sent_obj is not None:
                                rewatch_view.target_msg = sent_obj
                        else:
                            await channel.send(part)
                else:
                    if rewatch_view is not None:
                        try:
                            sent_obj = await channel.send(discord_response, view=rewatch_view)
                        except TypeError:
                            sent_obj = await channel.send(discord_response)
                        if sent_obj is not None:
                            rewatch_view.target_msg = sent_obj
                    else:
                        await channel.send(discord_response)

    def can_user_generate_images(self, user: Any, guild: Any) -> Tuple[bool, Optional[str]]:
        """
        Checks whether a user is authorized to generate or edit images.
        Requires either server Administrator privileges or the configured image generation role.
        """
        if guild is None:
            return (
                False,
                "🚫 Image generation and editing are only available in servers for users with the required role or Administrator permissions.",
            )

        perms = getattr(user, "guild_permissions", None)
        if perms and getattr(perms, "administrator", False):
            return True, None

        if self.image_gen_role_id is not None:
            user_roles = getattr(user, "roles", None) or []
            if any(getattr(r, "id", None) == self.image_gen_role_id for r in user_roles):
                return True, None

            role_obj = guild.get_role(self.image_gen_role_id) if hasattr(guild, "get_role") else None
            role_label = (
                f"@{role_obj.name}"
                if role_obj is not None and getattr(role_obj, "name", None)
                else (f"@{self.image_gen_role_name}" if self.image_gen_role_name else f"Role ID {self.image_gen_role_id}")
            )
            return (
                False,
                f"🚫 You don't have permission to generate or edit images. You need the **{role_label}** role or server Administrator permissions.",
            )

        return (
            False,
            "🚫 Image generation and editing are currently restricted to server Administrators (an admin can configure an allowed role with `/imagerole`).",
        )

    def _get_image_role_display(self, guild: Any = None) -> str:
        """Returns a human-readable summary of the required image generation role."""
        if self.image_gen_role_id is None:
            return "Admins only *(not configured)*"
        if guild is not None and hasattr(guild, "get_role"):
            role_obj = guild.get_role(self.image_gen_role_id)
            if role_obj is not None and getattr(role_obj, "name", None):
                return f"@{role_obj.name} (or Admin)"
        if self.image_gen_role_name:
            return f"@{self.image_gen_role_name} (or Admin)"
        return f"Role `{self.image_gen_role_id}` (or Admin)"

    async def _extract_input_images_for_generation(
        self,
        message: discord.Message,
        referenced_message: Optional[discord.Message],
        curr_media_info: Dict[str, Any],
        ref_media_info: Dict[str, Any],
        already_refetched_current: bool = False,
        extra_curr_embeds: Optional[List[Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """
        Extracts up to MAX_IMAGE_GENERATION_INPUT_IMAGES (2) input images from the current
        and/or referenced message for image editing or combining.
        Rejects requests that provide more than 2 images.
        Returns (image_dicts_list, error_message_or_None).
        """
        extracted: List[Dict[str, Any]] = []

        if curr_media_info.get("has_media"):
            curr_attachments = getattr(message, "attachments", None)
            curr_embeds = getattr(message, "embeds", None)
            has_atts = isinstance(curr_attachments, (list, tuple)) and bool(curr_attachments)
            has_embs = (isinstance(curr_embeds, (list, tuple)) and bool(curr_embeds)) or bool(extra_curr_embeds)
            if not already_refetched_current and not has_atts and not has_embs and curr_media_info.get("urls"):
                await asyncio.sleep(EMBED_UNFURL_FALLBACK_DELAY)
                try:
                    message = await message.channel.fetch_message(message.id)
                except Exception as e:
                    print(f"Could not re-fetch message for embeds: {e}")

            curr_imgs = await _extract_images_from_message(message, extra_embeds=extra_curr_embeds)
            extracted.extend(curr_imgs)

        if referenced_message is not None and ref_media_info.get("has_media"):
            ref_imgs = await _extract_images_from_message(referenced_message)
            extracted.extend(ref_imgs)

        if len(extracted) > MAX_IMAGE_GENERATION_INPUT_IMAGES:
            return (
                [],
                f"⚠️ Image editing supports at most **{MAX_IMAGE_GENERATION_INPUT_IMAGES}** input images at a time "
                f"(found **{len(extracted)}**). Please submit at most {MAX_IMAGE_GENERATION_INPUT_IMAGES} images.",
            )

        return extracted, None

    def _resolve_pfp_target_users(
        self,
        prompt: str,
        author: Any,
        mentions: Optional[List[Any]] = None,
        referenced_message: Optional[Any] = None,
        guild: Optional[Any] = None,
    ) -> List[Any]:
        """
        Determines which Discord user(s)' profile pictures should be fetched when a prompt
        asks to edit/combine profile pictures (e.g., 'my pfp', '@Alice's pfp', 'their pfp', 'your pfp').
        """
        text = prompt or ""
        asks_own = bool(re.search(
            r"\b(?:my|our)\s+(?:current\s+|discord\s+)?(?:pfps?|p\.f\.p\.?s?|profile\s+(?:pics?|pictures?|photos?|images?)|avatars?)\b",
            text,
            re.IGNORECASE,
        ))
        asks_bot = bool(re.search(
            r"\byour\s+(?:current\s+|discord\s+)?(?:pfps?|p\.f\.p\.?s?|profile\s+(?:pics?|pictures?|photos?|images?)|avatars?)\b",
            text,
            re.IGNORECASE,
        ))
        asks_other_pronoun = bool(re.search(
            r"\b(?:their|his|her|that)\s+(?:current\s+|discord\s+)?(?:pfps?|p\.f\.p\.?s?|profile\s+(?:pics?|pictures?|photos?|images?)|avatars?)\b",
            text,
            re.IGNORECASE,
        ))

        bot_id = getattr(self.user, "id", None) if self.user else None
        mentioned_users: List[Any] = []
        seen_ids = set()

        def _add_unique(u: Any, target_list: List[Any]):
            if u is None:
                return
            uid = getattr(u, "id", None)
            key = uid if uid is not None else id(u)
            if key not in seen_ids:
                seen_ids.add(key)
                target_list.append(u)

        # Collect non-bot mentioned users from message.mentions
        if isinstance(mentions, (list, tuple)):
            for m_user in mentions:
                m_id = getattr(m_user, "id", None)
                if bot_id is not None and m_id == bot_id:
                    continue
                _add_unique(m_user, mentioned_users)

        # Also resolve raw <@12345> mentions in prompt (e.g. from /imagine)
        for m in re.finditer(r"<@!?(\d+)>", text):
            uid = int(m.group(1))
            if bot_id is not None and uid == bot_id:
                continue
            if uid in seen_ids:
                continue
            resolved = None
            if guild is not None and hasattr(guild, "get_member"):
                resolved = guild.get_member(uid)
            if resolved is None and hasattr(self, "get_user"):
                resolved = self.get_user(uid)
            if resolved is not None:
                _add_unique(resolved, mentioned_users)

        targets: List[Any] = []
        target_ids = set()

        def _append_target(u: Any):
            if u is None:
                return
            uid = getattr(u, "id", None)
            key = uid if uid is not None else id(u)
            if key not in target_ids:
                target_ids.add(key)
                targets.append(u)

        if asks_own:
            _append_target(author)

        for m_user in mentioned_users:
            _append_target(m_user)

        if asks_bot and self.user is not None:
            _append_target(self.user)

        if referenced_message is not None:
            ref_author = getattr(referenced_message, "author", None)
            if ref_author is not None and asks_other_pronoun:
                _append_target(ref_author)

        if not targets and author is not None:
            _append_target(author)

        return targets

    async def _fetch_pfp_images_for_prompt(
        self,
        prompt: str,
        author: Any,
        mentions: Optional[List[Any]] = None,
        referenced_message: Optional[Any] = None,
        guild: Optional[Any] = None,
        existing_count: int = 0,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """
        Resolves and downloads profile picture(s) referenced by a PFP edit prompt.
        Enforces MAX_IMAGE_GENERATION_INPUT_IMAGES across existing + PFP images.
        """
        target_users = self._resolve_pfp_target_users(
            prompt=prompt,
            author=author,
            mentions=mentions,
            referenced_message=referenced_message,
            guild=guild,
        )
        total_expected = existing_count + len(target_users)
        if total_expected > MAX_IMAGE_GENERATION_INPUT_IMAGES:
            return (
                [],
                f"⚠️ Image editing supports at most **{MAX_IMAGE_GENERATION_INPUT_IMAGES}** input images at a time "
                f"(found **{total_expected}**). Please submit at most {MAX_IMAGE_GENERATION_INPUT_IMAGES} images.",
            )

        pfp_images: List[Dict[str, Any]] = []
        for target in target_users:
            img = await _fetch_user_avatar_image(target)
            if img is None:
                t_name = getattr(target, "display_name", None) or getattr(target, "name", None) or "that user"
                return [], f"⚠️ Could not fetch the profile picture for **{t_name}**."
            pfp_images.append(img)

        return pfp_images, None

    async def _run_image_generation_request(
        self,
        user: Any,
        guild: Any,
        prompt: str,
        input_image: Optional[Dict[str, Any]] = None,
        input_images: Optional[List[Dict[str, Any]]] = None,
        transparent_background: bool = False,
        status_callback: Optional[Any] = None,
        deliver_callback: Optional[Any] = None,
        routing_decision: Optional[RoutingDecision] = None,
        input_image_resolver: Optional[Any] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Shared image generation/editing pipeline enforcing:
        - Required role or server admin privileges
        - Per-user concurrency guard (no queuing multiple generations at once)
        - Bot-tracked daily per-user quota (never consumed on failure)
        - Up to 2 input images maximum (never conversation history)
        - Hard 1K max resolution cap and configurable thinking level (default: minimal)
        - Optional transparent PNG background support (Nano Banana 3)

        Returns (succeeded, error_message_if_failed).
        """
        allowed, deny_reason = self.can_user_generate_images(user, guild)
        if not allowed:
            return False, deny_reason

        if self.image_gen_daily_limit <= 0:
            return False, "🚫 Image generation is currently disabled (daily limit is set to 0)."

        user_id = getattr(user, "id", None)
        if user_id is None:
            return False, "⚠️ Could not identify user for image generation quota tracking."

        if user_id in self._active_image_gen_users:
            return (
                False,
                "⏳ You already have an image generation or edit in progress. Please wait for it to finish before starting another one.",
            )

        used_today = self.get_user_daily_image_usage(user_id)
        if used_today >= self.image_gen_daily_limit:
            return (
                False,
                f"🚫 You have reached your daily image generation limit (**{used_today}/{self.image_gen_daily_limit}**). Your quota resets tomorrow.",
            )

        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return False, "⚠️ Please provide a prompt describing the image you want to generate or edit."

        if self.contains_banned_word(clean_prompt):
            return False, "I'm sorry, but your message contains inappropriate language and cannot be processed."

        self._active_image_gen_users.add(user_id)
        try:
            resolved_input_images: List[Dict[str, Any]] = []
            if input_images:
                resolved_input_images.extend(input_images)
            if input_image is not None:
                resolved_input_images.append(input_image)

            if input_image_resolver is not None:
                resolved, resolve_err = await input_image_resolver()
                if resolve_err:
                    return False, resolve_err
                if isinstance(resolved, (list, tuple)):
                    resolved_input_images = list(resolved)
                elif resolved is not None:
                    resolved_input_images = [resolved]

            if len(resolved_input_images) > MAX_IMAGE_GENERATION_INPUT_IMAGES:
                return (
                    False,
                    f"⚠️ Image editing supports at most **{MAX_IMAGE_GENERATION_INPUT_IMAGES}** input images at a time "
                    f"(found **{len(resolved_input_images)}**). Please submit at most {MAX_IMAGE_GENERATION_INPUT_IMAGES} images.",
                )

            # Strip extracted image URLs from prompt if present
            extracted_urls = {
                re.sub(r'[.,;:!?)]+$', '', str(img["source_url"]))
                for img in resolved_input_images
                if isinstance(img, dict) and img.get("source_url")
            }
            if extracted_urls:
                remaining_words = [
                    w for w in clean_prompt.split()
                    if re.sub(r'[.,;:!?)]+$', '', w) not in extracted_urls
                ]
                if remaining_words:
                    clean_prompt = " ".join(remaining_words).strip()

            # Replace raw Discord mention IDs for fetched PFP owners and label input images for clarity
            pfp_labeled = [
                (idx, img) for idx, img in enumerate(resolved_input_images, 1)
                if isinstance(img, dict) and img.get("pfp_owner")
            ]
            if pfp_labeled:
                for _, img in pfp_labeled:
                    owner_id = img.get("pfp_owner_id")
                    owner_name = img.get("pfp_owner")
                    if owner_id is not None and owner_name:
                        clean_prompt = clean_prompt.replace(f"<@!{owner_id}>", str(owner_name)).replace(f"<@{owner_id}>", str(owner_name))

                if len(resolved_input_images) == 1:
                    owner_name = pfp_labeled[0][1]["pfp_owner"]
                    ref_note = f"[Reference: The provided image is {owner_name}'s current Discord profile picture (pfp).]"
                else:
                    label_bits = []
                    for idx, img in enumerate(resolved_input_images, 1):
                        if isinstance(img, dict) and img.get("pfp_owner"):
                            label_bits.append(f"Image {idx} is {img['pfp_owner']}'s Discord profile picture (pfp)")
                        else:
                            label_bits.append(f"Image {idx} is an attached image")
                    ref_note = f"[Reference: {'; '.join(label_bits)}.]"
                clean_prompt = f"{ref_note}\n\n{clean_prompt}"

            wants_transparent = bool(transparent_background or prompt_requests_transparency(clean_prompt))
            has_input_images = len(resolved_input_images) > 0
            action_verb = "Editing" if has_input_images else "Generating"
            trans_note = " (transparent PNG)" if wants_transparent else ""
            if status_callback is not None:
                try:
                    await status_callback(f"🎨 **{action_verb} image...**{trans_note} Please wait.")
                except Exception as e:
                    print(f"Error updating image generation status: {e}")

            result = await generate_gemini_image(
                prompt=clean_prompt,
                input_images=resolved_input_images if has_input_images else None,
                model_name=self.gemini_image_model,
                thinking_level=self.image_gen_thinking_level,
                image_size=MAX_IMAGE_GENERATION_SIZE,
                transparent_background=wants_transparent,
            )

            if not result.success or not result.image_bytes:
                return False, result.error or "⚠️ **Image Generation Failed**: No image was returned."

            ext = ".png"
            mime_lower = (result.mime_type or "image/png").lower()
            if "jpeg" in mime_lower or "jpg" in mime_lower:
                ext = ".jpg"
            elif "webp" in mime_lower:
                ext = ".webp"
            out_filename = f"{'edited' if has_input_images else 'generated'}_image{ext}"

            caption_parts: List[str] = []
            if result.text and not self.contains_banned_word(result.text):
                caption_parts.append(result.text.strip())

            next_used = used_today + 1
            meta_bits = [result.image_size, f"{result.thinking_level} thinking"]
            if wants_transparent:
                meta_bits.append("transparent PNG")
            footer_line = (
                f"-# Image: `{result.model_used}` ({', '.join(meta_bits)}) "
                f"• Daily quota: {next_used}/{self.image_gen_daily_limit}"
            )
            caption_parts.append(footer_line)
            caption_text = "\n\n".join(caption_parts)

            if deliver_callback is not None:
                delivered = await deliver_callback(caption_text, result.image_bytes, out_filename)
                if not delivered:
                    return False, "⚠️ Failed to upload the generated image to Discord. Your daily quota was not used."

            # Record quota usage ONLY after generation and delivery succeed
            self.record_user_image_generation(user_id)

            api_calls = [
                dict(c)
                for c in (getattr(routing_decision, "usage_records", None) or [])
                if isinstance(c, dict)
            ]
            api_calls.append(
                build_api_call_record(
                    stage="image_generation",
                    provider="GEMINI",
                    model=result.model_used or self.gemini_image_model,
                    usage=getattr(result, "usage", None),
                    image_generated=True,
                    image_size=result.image_size,
                    input_image_count=len(resolved_input_images),
                )
            )
            cost_summary = summarize_request_cost(api_calls)
            if cost_summary.get("total_cost", 0.0) > 0 and not cost_summary.get("is_local_only"):
                self.record_api_spend(cost_summary["total_cost"])

            self.last_response_info = {
                "provider": "GEMINI",
                "model": result.model_used or self.gemini_image_model,
                "temperature": self.temperature,
                "grounding_mode": self.grounding_mode,
                "grounding_resolved_mode": self.grounding_mode,
                "grounding_enabled": self.grounding_enabled,
                "grounding_used": False,
                "system_prompt": self.system_prompt,
                "prompt_name": self.prompt_name,
                "random_mode": self.random_mode,
                "image_processing_used": has_input_images,
                "image_generation_used": True,
                "image_generation_mode": "edit" if has_input_images else "generate",
                "image_generation_input_count": len(resolved_input_images),
                "image_generation_size": result.image_size,
                "image_generation_thinking_level": result.thinking_level,
                "image_generation_transparent": wants_transparent,
                "fallback_used": False,
                "decision_used": routing_decision is not None,
                "decision_model": routing_decision.decision_model_used if routing_decision else self.gemini_decision_model,
                "decision_provider": routing_decision.decision_provider if routing_decision else None,
                "decision_fallback_used": routing_decision.decision_fallback_used if routing_decision else False,
                "decision_fallback_reason": routing_decision.decision_fallback_reason if routing_decision else None,
                "decision_web_search": routing_decision.needs_web_search if routing_decision else False,
                "decision_image_processing": routing_decision.needs_image_processing if routing_decision else has_input_images,
                "decision_image_generation": True,
                "api_calls": api_calls,
                "cost_summary": cost_summary,
            }

            return True, None
        finally:
            self._active_image_gen_users.discard(user_id)

    def contains_banned_word(self, text: str) -> bool:
        """Checks if the given text contains any banned words (case-insensitive)."""
        if not self.banned_words:
            return False
        # Use regex to check for whole words to avoid partial matches (e.g., 'assist' in 'assistant')
        for word in self.banned_words:
            if re.search(r'\b' + re.escape(word) + r'\b', text.lower()):
                return True
        return False

    async def setup_hook(self):
        """Syncs slash commands when the bot logs in."""
        await self.tree.sync()
        print("Slash commands have been synced.")

    async def on_ready(self):
        """Called when the bot has successfully connected to Discord."""
        print(f'Logged in as {self.user.name} (ID: {self.user.id})')
        print('Bot is ready to receive commands and messages.')
        print('------')

    async def should_respond(self, message: discord.Message) -> bool:
        """Determines whether the bot should respond to an incoming message."""
        return await should_respond_to_message(self, message)

    async def on_message(self, message: discord.Message):
        """Handles direct and role mentions to the bot."""
        if message.author == self.user:
            return

        # Never respond to incoming messages sent by the bot's own webhooks
        if getattr(message, "webhook_id", None) and await self.is_bot_webhook_id(message.webhook_id, message.channel):
            return

        if await self.should_respond(message):
            status_msg = None
            embed_wait_task = None
            try:
                raw_prompt = message.content.replace(f'<@!{self.user.id}>', '').replace(f'<@{self.user.id}>', '')
                for role in message.role_mentions:
                    raw_prompt = raw_prompt.replace(f'<@&{role.id}>', '')
                raw_prompt = raw_prompt.replace('@everyone', '').replace('@here', '').strip()

                curr_embeds_raw = getattr(message, "embeds", None)
                has_curr_embeds = isinstance(curr_embeds_raw, (list, tuple)) and bool(curr_embeds_raw)
                needs_embed_unfurl_wait = (not has_curr_embeds) and _message_has_unsuppressed_urls(message)
                extra_curr_embeds: List[Any] = []
                already_refetched_current = False

                if needs_embed_unfurl_wait:
                    is_ready_fn = getattr(self, "is_ready", None)
                    wait_for_fn = getattr(self, "wait_for", None)
                    if callable(is_ready_fn) and is_ready_fn() is True and callable(wait_for_fn):
                        def _embed_edit_check(payload: Any) -> bool:
                            return (
                                getattr(payload, "message_id", None) == message.id
                                and isinstance(getattr(payload, "data", None), dict)
                                and bool(payload.data.get("embeds"))
                            )

                        embed_wait_task = asyncio.create_task(
                            wait_for_fn(
                                "raw_message_edit",
                                check=_embed_edit_check,
                                timeout=EMBED_UNFURL_WAIT_TIMEOUT,
                            )
                        )

                curr_media_info = _inspect_message_media(message)
                forwarded_caption = _extract_forwarded_text_from_message(message)
                curr_embed_text = _extract_embed_text_from_message(message)

                # Inspect referenced message metadata (without downloading images yet)
                referenced_message = None
                clean_ref_content = ""
                ref_embed_text = ""
                ref_media_info = _inspect_message_media(None)
                if message.reference and getattr(message.reference, "message_id", None):
                    ref_type = getattr(message.reference, "type", None)
                    is_forward_ref = (
                        ref_type == 1
                        or getattr(ref_type, "value", None) == 1
                        or str(ref_type).lower().endswith("forward")
                    )

                    if not is_forward_ref:
                        try:
                            resolved_ref = getattr(message.reference, "resolved", None)
                            ref_from_resolved = isinstance(resolved_ref, discord.Message)
                            referenced_message = resolved_ref if ref_from_resolved else await message.channel.fetch_message(message.reference.message_id)

                            if referenced_message is not None and ref_from_resolved:
                                ref_embeds_raw = getattr(referenced_message, "embeds", None)
                                has_ref_embeds = isinstance(ref_embeds_raw, (list, tuple)) and bool(ref_embeds_raw)
                                if not has_ref_embeds and _message_has_unsuppressed_urls(referenced_message):
                                    fetch_fn = getattr(message.channel, "fetch_message", None)
                                    if callable(fetch_fn):
                                        try:
                                            res = fetch_fn(message.reference.message_id)
                                            if inspect.isawaitable(res):
                                                refetched_ref = await res
                                                if refetched_ref is not None:
                                                    referenced_message = refetched_ref
                                        except Exception as ref_err:
                                            print(f"Could not re-fetch referenced message for embeds: {ref_err}")

                            if referenced_message is not None:
                                ref_media_info = _inspect_message_media(referenced_message)
                                raw_ref_content = getattr(referenced_message, "content", None)
                                clean_ref_content = raw_ref_content.strip() if isinstance(raw_ref_content, str) else ""
                                # Strip footer subtexts from bot responses (e.g., -# System prompt: ..., -# Fallback model used: ..., -# Video processed: ..., -# Video context: ...)
                                clean_ref_content = re.sub(r'(?m)^-#\s*(?:System prompt|Fallback model used|Video processed|Video context):.*$', '', clean_ref_content).strip()

                                # If referenced message is a forwarded message, its caption/text may be inside its snapshots
                                if not clean_ref_content:
                                    clean_ref_content = _extract_forwarded_text_from_message(referenced_message)

                                ref_embed_text = _extract_embed_text_from_message(referenced_message)
                        except discord.NotFound:
                            print("Referenced message not found (it might have been deleted).")
                            referenced_message = None
                        except Exception as e:
                            print(f"Error fetching referenced message: {e}")
                            referenced_message = None

                # Send early status reply so the user gets instant visual feedback
                early_status = (
                    "⏳ Analyzing request..."
                    if (self.grounding_enabled or bool(curr_media_info["has_media"] or ref_media_info["has_media"]))
                    else "⏳ Generating response..."
                )
                status_msg = await message.reply(early_status, mention_author=False)

                # Wait briefly for Discord to unfurl link embeds on the current message before routing
                if needs_embed_unfurl_wait:
                    curr_embeds_now = getattr(message, "embeds", None)
                    if not (isinstance(curr_embeds_now, (list, tuple)) and curr_embeds_now):
                        raw_event_embeds = None
                        if embed_wait_task is not None:
                            try:
                                payload = await embed_wait_task
                                payload_data = getattr(payload, "data", None)
                                if isinstance(payload_data, dict) and isinstance(payload_data.get("embeds"), list):
                                    raw_event_embeds = payload_data["embeds"]
                            except asyncio.TimeoutError:
                                pass
                            except Exception as wait_err:
                                print(f"Error waiting for embed unfurl event: {wait_err}")
                        else:
                            await asyncio.sleep(EMBED_UNFURL_FALLBACK_DELAY)

                        fetch_fn = getattr(message.channel, "fetch_message", None)
                        if callable(fetch_fn):
                            try:
                                res = fetch_fn(message.id)
                                if inspect.isawaitable(res):
                                    refetched_msg = await res
                                    if refetched_msg is not None:
                                        message = refetched_msg
                            except Exception as e:
                                print(f"Could not re-fetch message for embeds: {e}")
                        already_refetched_current = True

                        refetched_embeds = getattr(message, "embeds", None)
                        if not (isinstance(refetched_embeds, (list, tuple)) and refetched_embeds) and raw_event_embeds:
                            from_dict = getattr(getattr(discord, "Embed", None), "from_dict", None)
                            for raw_emb in raw_event_embeds:
                                if isinstance(raw_emb, dict) and callable(from_dict):
                                    try:
                                        extra_curr_embeds.append(from_dict(raw_emb))
                                        continue
                                    except Exception:
                                        pass
                                extra_curr_embeds.append(raw_emb)
                    elif embed_wait_task is not None and not embed_wait_task.done():
                        embed_wait_task.cancel()

                    curr_media_info = _inspect_message_media(message, extra_embeds=extra_curr_embeds)
                    curr_embed_text = _extract_embed_text_from_message(message, extra_embeds=extra_curr_embeds)

                channel_id = message.channel.id
                all_v_keys = list(curr_media_info.get("video_keys") or []) + list(ref_media_info.get("video_keys") or [])
                all_a_keys = list(curr_media_info.get("audio_keys") or []) + list(ref_media_info.get("audio_keys") or [])
                already_proc_videos = self.find_already_processed_media(channel_id, all_v_keys)
                already_proc_audio = self.find_already_processed_media(channel_id, all_a_keys)

                cached_videos = self.get_cached_media_entries(all_v_keys)
                cached_audio = self.get_cached_media_entries(all_a_keys)
                if cached_videos:
                    cached_v_map = {e["dedup_key"]: e for e in cached_videos if e.get("dedup_key")}
                    seen_v_keys: Set[str] = set()
                    for entry in already_proc_videos:
                        ek = entry.get("dedup_key")
                        if ek:
                            seen_v_keys.add(ek)
                            if ek in cached_v_map and not entry.get("summary") and cached_v_map[ek].get("summary"):
                                entry["summary"] = cached_v_map[ek]["summary"]
                    for ek, c_entry in cached_v_map.items():
                        if ek not in seen_v_keys:
                            already_proc_videos.append(dict(c_entry))
                            seen_v_keys.add(ek)
                if cached_audio:
                    cached_a_map = {e["dedup_key"]: e for e in cached_audio if e.get("dedup_key")}
                    seen_a_keys: Set[str] = set()
                    for entry in already_proc_audio:
                        ek = entry.get("dedup_key")
                        if ek:
                            seen_a_keys.add(ek)
                            if ek in cached_a_map and not entry.get("summary") and cached_a_map[ek].get("summary"):
                                entry["summary"] = cached_a_map[ek]["summary"]
                    for ek, c_entry in cached_a_map.items():
                        if ek not in seen_a_keys:
                            already_proc_audio.append(dict(c_entry))
                            seen_a_keys.add(ek)

                media_context = {
                    "has_any_media_candidates": bool(curr_media_info["has_media"] or ref_media_info["has_media"]),
                    "has_image_candidates": bool(curr_media_info.get("has_image_media") or ref_media_info.get("has_image_media")),
                    "has_audio_candidates": bool(curr_media_info.get("has_audio_media") or ref_media_info.get("has_audio_media")),
                    "has_video_candidates": bool(curr_media_info.get("has_video_media") or ref_media_info.get("has_video_media")),
                    "already_processed_videos": already_proc_videos,
                    "already_processed_audio": already_proc_audio,
                    "current_message": curr_media_info,
                    "referenced_message": ref_media_info,
                    "has_current_urls": bool(curr_media_info["urls"]),
                    "prompt_is_empty": not bool(raw_prompt.strip()),
                }

                if not raw_prompt and not forwarded_caption and not curr_embed_text and not ref_embed_text and not media_context["has_any_media_candidates"]:
                    await status_msg.edit(content="You mentioned me, but didn't ask anything or provide an image! How can I help?")
                    return

                if curr_embed_text or ref_embed_text:
                    embed_chars = len(curr_embed_text) + len(ref_embed_text)
                    print(f"Extracted {embed_chars} char(s) of embed text (current={len(curr_embed_text)}, referenced={len(ref_embed_text)})")

                # Assemble decision prompt from reply context, forwarded caption, embed text, and user prompt
                decision_parts: List[str] = []
                if referenced_message is not None:
                    ref_ctx = _format_reply_context(
                        ref_author_name=referenced_message.author.name,
                        clean_ref_content=clean_ref_content,
                        ref_embed_text=ref_embed_text,
                    )
                    if ref_ctx:
                        decision_parts.append(ref_ctx)
                if forwarded_caption:
                    decision_parts.append(f"[Forwarded text: \"{forwarded_caption}\"]")
                if curr_embed_text:
                    decision_parts.append(f"[Embedded content in message:\n{curr_embed_text}]")
                if raw_prompt:
                    decision_parts.append(raw_prompt)
                decision_prompt = "\n\n".join(decision_parts)

                # Check user's prompt for banned words before calling decision model
                if decision_prompt and self.contains_banned_word(decision_prompt):
                    await status_msg.edit(content="I'm sorry, but your message contains inappropriate language and cannot be processed.")
                    print(f"Rejected prompt from {message.author.name} due to banned word.")
                    return

                if channel_id not in self.message_history:
                    self.message_history[channel_id] = []
                history = self.message_history[channel_id]

                routing_decision = await decide_message_routing(
                    prompt=decision_prompt,
                    history=history,
                    media_context=media_context,
                    allow_web_search=self.grounding_enabled,
                    allow_image_generation=True,
                    allow_audio=True,
                    allow_video=(self.video_processing_mode != VIDEO_MODE_OFF),
                    configured_video_mode=self.video_processing_mode,
                    allow_file_output=(getattr(self, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_FILE_THRESHOLD) > 0),
                    decision_model=self.gemini_decision_model,
                    fallback_model=self.gemini_fallback_model,
                    active_provider=self.llm_provider,
                    active_model=self.gemini_model if self.llm_provider == "GEMINI" else None,
                    timeout=self.gemini_timeout,
                    fallback_timeout=self.gemini_fallback_timeout,
                    thinking_enabled=self.thinking_enabled,
                )

                # Route image generation / editing requests directly through the dedicated image pipeline
                if routing_decision is not None and getattr(routing_decision, "needs_image_generation", False):
                    img_gen_prompt = raw_prompt
                    if referenced_message is not None and clean_ref_content:
                        ref_urls_only = re.findall(r'https?://[^\s<>"\'`]+', clean_ref_content)
                        is_ref_just_urls = bool(ref_urls_only) and all(
                            re.sub(r'[.,;:!?)]+$', '', w) in ref_urls_only
                            for w in clean_ref_content.split()
                        )
                        if not is_ref_just_urls:
                            img_gen_prompt = f"{clean_ref_content}\n\n{img_gen_prompt}".strip() if img_gen_prompt else clean_ref_content
                    if forwarded_caption:
                        img_gen_prompt = f"{forwarded_caption}\n\n{img_gen_prompt}".strip() if img_gen_prompt else forwarded_caption

                    async def _update_img_status(text: str):
                        if status_msg:
                            await status_msg.edit(content=text)

                    wants_pfp = bool(
                        getattr(routing_decision, "wants_user_pfp", False)
                        or prompt_requests_pfp_edit(img_gen_prompt)
                    )

                    async def _resolve_msg_input_image():
                        extracted_imgs: List[Dict[str, Any]] = []
                        if media_context["has_any_media_candidates"]:
                            extracted_imgs, ext_err = await self._extract_input_images_for_generation(
                                message=message,
                                referenced_message=referenced_message,
                                curr_media_info=curr_media_info,
                                ref_media_info=ref_media_info,
                                already_refetched_current=already_refetched_current,
                                extra_curr_embeds=extra_curr_embeds,
                            )
                            if ext_err:
                                return [], ext_err

                        if wants_pfp:
                            pfp_imgs, pfp_err = await self._fetch_pfp_images_for_prompt(
                                prompt=img_gen_prompt,
                                author=message.author,
                                mentions=getattr(message, "mentions", None),
                                referenced_message=referenced_message,
                                guild=getattr(message, "guild", None),
                                existing_count=len(extracted_imgs),
                            )
                            if pfp_err:
                                return [], pfp_err
                            extracted_imgs.extend(pfp_imgs)

                        return extracted_imgs, None

                    async def _deliver_msg_image(caption_text: str, img_bytes: bytes, out_filename: str) -> bool:
                        profile = self.get_prompt_profile(self.prompt_name)
                        avatar_url = profile.get("avatar_url")
                        webhook_username = profile.get("username")
                        if not webhook_username and self.user:
                            webhook_username = self.user.display_name or self.user.name
                        if not avatar_url and self.user and hasattr(self.user, "display_avatar") and self.user.display_avatar:
                            avatar_url = self.user.display_avatar.url

                        sent_wh = await self.send_via_webhook(
                            channel=message.channel,
                            content=caption_text,
                            username=webhook_username,
                            avatar_url=avatar_url,
                            prompt_name=self.prompt_name,
                            file_bytes=img_bytes,
                            filename=out_filename,
                        )
                        if sent_wh:
                            if status_msg:
                                try:
                                    await status_msg.delete()
                                except Exception:
                                    pass
                            return True
                        try:
                            await message.channel.send(
                                content=caption_text,
                                file=discord.File(io.BytesIO(img_bytes), filename=out_filename),
                            )
                            if status_msg:
                                try:
                                    await status_msg.delete()
                                except Exception:
                                    pass
                            return True
                        except Exception as send_err:
                            print(f"Error sending generated image to channel: {send_err}")
                            return False

                    ok, err_msg = await self._run_image_generation_request(
                        user=message.author,
                        guild=getattr(message, "guild", None),
                        prompt=img_gen_prompt,
                        transparent_background=bool(getattr(routing_decision, "wants_transparent_background", False)),
                        status_callback=_update_img_status,
                        deliver_callback=_deliver_msg_image,
                        routing_decision=routing_decision,
                        input_image_resolver=_resolve_msg_input_image,
                    )
                    if not ok and err_msg:
                        await status_msg.edit(content=err_msg)
                    return

                curr_v_keys = list(curr_media_info.get("video_keys") or [])
                curr_a_keys = list(curr_media_info.get("audio_keys") or [])
                has_unprocessed_curr_video = bool(curr_media_info.get("has_video_media")) and not bool(
                    self.find_already_processed_media(channel_id, curr_v_keys)
                    or self.get_cached_media_entries(curr_v_keys)
                )
                has_unprocessed_curr_audio = bool(curr_media_info.get("has_audio_media")) and not bool(
                    self.find_already_processed_media(channel_id, curr_a_keys)
                    or self.get_cached_media_entries(curr_a_keys)
                )

                raw_words = [re.sub(r'[.,;:!?)]+$', '', w) for w in raw_prompt.split()]
                vid_url_set = {
                    re.sub(r'[.,;:!?)]+$', '', u)
                    for u in (list(curr_media_info.get("video_urls") or []))
                    if u
                }
                vid_page_urls = list(curr_media_info.get("video_embed_page_urls") or [])
                aud_url_set = {
                    re.sub(r'[.,;:!?)]+$', '', u)
                    for u in (list(curr_media_info.get("audio_urls") or []))
                    if u
                }
                bare_video_prompt = (not raw_words) or all(
                    is_youtube_url(w) or w in vid_url_set or _url_matches_video_embed_page(w, vid_page_urls)
                    for w in raw_words
                )
                bare_audio_prompt = (not raw_words) or all(w in aud_url_set for w in raw_words)

                force_fresh_video = False
                forced_video_mode: Optional[str] = None
                if self.video_processing_mode == VIDEO_MODE_OFF or not media_context["has_video_candidates"]:
                    should_process_video = False
                else:
                    force_fresh_video, forced_video_mode = _prompt_requires_fresh_video_watch(raw_prompt, cached_videos)
                    if routing_decision is not None:
                        should_process_video = bool(getattr(routing_decision, "needs_video_processing", False))
                        if bare_video_prompt and not forwarded_caption and has_unprocessed_curr_video:
                            should_process_video = True
                    else:
                        # Decision failed: fail-closed for referenced or already-processed video
                        should_process_video = has_unprocessed_curr_video
                    if not should_process_video and not bare_video_prompt and force_fresh_video:
                        should_process_video = True

                if not media_context["has_audio_candidates"]:
                    should_process_audio = False
                elif routing_decision is not None:
                    should_process_audio = bool(getattr(routing_decision, "needs_audio_processing", False))
                    if bare_audio_prompt and not forwarded_caption and has_unprocessed_curr_audio:
                        should_process_audio = True
                else:
                    # Decision failed: fail-closed for referenced or already-processed audio
                    should_process_audio = has_unprocessed_curr_audio

                if routing_decision is not None:
                    should_process_images = bool(
                        routing_decision.needs_image_processing and media_context["has_image_candidates"]
                    )
                    # Safety guard: if user sent a bare mention with image attachments, media embeds, or replied image media
                    # (and NOT a pure video/audio/YouTube message), always process images
                    if (
                        not raw_prompt
                        and not forwarded_caption
                        and not should_process_video
                        and not should_process_audio
                        and not curr_media_info.get("has_video_media")
                        and not curr_media_info.get("has_audio_media")
                        and (
                            curr_media_info["image_attachments"]
                            or curr_media_info["embeds"]
                            or curr_media_info["snapshot_media"]["has_media"]
                            or ref_media_info.get("has_image_media")
                        )
                    ):
                        should_process_images = True
                else:
                    should_process_images = bool(media_context["has_image_candidates"])

                effective_video_mode = self.video_processing_mode
                budget_downgraded = False
                decision_downgraded = False
                used_cached_media = False

                # Pre-flight anti-abuse checks BEFORE downloading/uploading any audio or video
                if should_process_video or should_process_audio:
                    if self.llm_provider != "GEMINI":
                        await status_msg.edit(
                            content=(
                                f"⚠️ **Media Processing Unavailable**: Audio and video processing requires the "
                                f"**Google Gemini** provider (currently using `{self.llm_provider}`). "
                                f"An administrator can switch providers with `/provider Gemini`."
                            )
                        )
                        return
                    allowed_media, role_err = self.can_user_process_media(message.author, getattr(message, "guild", None))
                    if not allowed_media:
                        await status_msg.edit(content=role_err or "🚫 You do not have permission to process audio or video.")
                        return
                    budget = self.get_budget_status()
                    if budget["is_exceeded"]:
                        cap_bits: List[str] = []
                        if budget["daily_limit"] > 0:
                            cap_bits.append(f"daily `{format_usd(budget['daily_spent'])}/{format_usd(budget['daily_limit'])}`")
                        if budget["monthly_limit"] > 0:
                            cap_bits.append(f"monthly `{format_usd(budget['monthly_spent'])}/{format_usd(budget['monthly_limit'])}`")
                        cap_txt = f" ({', '.join(cap_bits)})" if cap_bits else ""
                        await status_msg.edit(
                            content=(
                                f"💸 **API Budget Reached**: Spend limit has been reached{cap_txt}. "
                                f"Audio and video processing is paused until the budget resets (an administrator can adjust or reset it with `/budget`)."
                            )
                        )
                        return
                    if should_process_video and budget["is_warning"] and effective_video_mode == VIDEO_MODE_AGENTIC:
                        effective_video_mode = VIDEO_MODE_AUDIO_ONLY
                        budget_downgraded = True
                    if should_process_video and routing_decision is not None:
                        effective_video_mode, decision_downgraded = resolve_downgraded_video_mode(
                            effective_video_mode,
                            getattr(routing_decision, "suggested_video_mode", None),
                        )
                    if should_process_video and forced_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
                        next_mode, was_down = resolve_downgraded_video_mode(
                            effective_video_mode,
                            VIDEO_MODE_TRANSCRIPT_ONLY,
                        )
                        if was_down:
                            effective_video_mode = next_mode
                            decision_downgraded = True
                    elif (
                        should_process_video
                        and forced_video_mode == VIDEO_MODE_AGENTIC
                        and self.video_processing_mode == VIDEO_MODE_AGENTIC
                        and not budget_downgraded
                    ):
                        effective_video_mode = VIDEO_MODE_AGENTIC
                        decision_downgraded = False
                    if message.author.id in self._active_media_users:
                        await status_msg.edit(
                            content="⏳ You already have an active audio/video request in progress. Please wait for it to finish."
                        )
                        return
                    if len(self._active_media_users) >= MAX_GLOBAL_CONCURRENT_MEDIA:
                        await status_msg.edit(
                            content=(
                                f"⏳ The bot is already processing the maximum of **{MAX_GLOBAL_CONCURRENT_MEDIA}** "
                                f"concurrent audio/video requests. Please try again shortly."
                            )
                        )
                        return
                    cd_rem = self.get_user_media_cooldown_remaining(message.author)
                    if cd_rem > 0:
                        await status_msg.edit(
                            content=f"⏳ Please wait **{cd_rem}s** before sending another audio/video request."
                        )
                        return
                    if should_process_video:
                        if self.video_daily_limit <= 0:
                            await status_msg.edit(
                                content="🚫 **Video Processing Disabled**: The daily video limit is set to **0** by an administrator."
                            )
                            return
                        used_vid = self.get_user_daily_media_usage(message.author.id, "video")
                        if used_vid >= self.video_daily_limit:
                            await status_msg.edit(
                                content=(
                                    f"⏳ **Daily Video Limit Reached**: You have used **{used_vid}/{self.video_daily_limit}** "
                                    f"video requests today. Limits reset daily (failed attempts do not count)."
                                )
                            )
                            return
                    if should_process_audio:
                        if self.audio_daily_limit <= 0:
                            await status_msg.edit(
                                content="🚫 **Audio Processing Disabled**: The daily audio limit is set to **0** by an administrator."
                            )
                            return
                        used_aud = self.get_user_daily_media_usage(message.author.id, "audio")
                        if used_aud >= self.audio_daily_limit:
                            await status_msg.edit(
                                content=(
                                    f"⏳ **Daily Audio Limit Reached**: You have used **{used_aud}/{self.audio_daily_limit}** "
                                    f"audio requests today. Limits reset daily (failed attempts do not count)."
                                )
                            )
                            return

                images: List[Dict[str, Any]] = []
                audio: List[Dict[str, Any]] = []
                videos: List[Dict[str, Any]] = []
                yt_metadata_fallbacks: List[Dict[str, Any]] = []
                metadata_fallback_info: Optional[Dict[str, Any]] = None
                ref_images: List[Dict[str, Any]] = []
                temp_gemini_files: List[str] = []
                handed_off_to_view = False
                media_guard_active = False
                resp_metadata: Dict[str, Any] = {}
                is_only_media_link = False
                prompt = raw_prompt

                if should_process_video or should_process_audio:
                    self._active_media_users.add(message.author.id)
                    media_guard_active = True

                try:
                    if should_process_video or should_process_audio:
                        if should_process_video:
                            if effective_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
                                mode_note = "transcript-only"
                            elif effective_video_mode == VIDEO_MODE_AUDIO_ONLY:
                                mode_note = "audio-only"
                            else:
                                mode_note = "agentic"
                            qualifiers: List[str] = []
                            if budget_downgraded:
                                qualifiers.append("budget saver")
                            if decision_downgraded:
                                qualifiers.append("auto-downgraded")
                            if qualifiers:
                                mode_note += f" ({', '.join(qualifiers)})"
                            await status_msg.edit(content=f"🎬 **Processing video ({mode_note})...** Checking duration and preparing media.")
                        else:
                            await status_msg.edit(content="🎧 **Processing audio...** Checking duration and preparing clip.")

                        audio, videos, temp_gemini_files, media_err = await self._extract_audio_and_videos(
                            message=message,
                            referenced_message=referenced_message,
                            curr_media_info=curr_media_info,
                            ref_media_info=ref_media_info,
                            want_audio=should_process_audio,
                            want_video=should_process_video,
                            effective_video_mode=effective_video_mode,
                            extra_curr_embeds=extra_curr_embeds,
                            prompt_text=raw_prompt,
                            metadata_fallbacks=yt_metadata_fallbacks,
                        )
                        if media_err:
                            await status_msg.edit(content=media_err)
                            return

                        if not videos and yt_metadata_fallbacks:
                            metadata_fallback_info = yt_metadata_fallbacks[0]
                            remaining = [
                                w for w in prompt.split()
                                if not is_youtube_url(re.sub(r'[.,;:!?)]+$', '', w))
                            ]
                            if not remaining:
                                prompt = ""

                        if videos:
                            extracted_vid_urls = {
                                re.sub(r'[.,;:!?)]+$', '', v.get("source_url", ""))
                                for v in videos if v.get("source_url")
                            }
                            vid_page_urls_strip = list(curr_media_info.get("video_embed_page_urls") or [])
                            remaining = [
                                w for w in prompt.split()
                                if (
                                    re.sub(r'[.,;:!?)]+$', '', w) not in extracted_vid_urls
                                    and not _url_matches_video_embed_page(re.sub(r'[.,;:!?)]+$', '', w), vid_page_urls_strip)
                                    and not (any(v.get("is_youtube") for v in videos) and is_youtube_url(re.sub(r'[.,;:!?)]+$', '', w)))
                                )
                            ]
                            if not remaining:
                                prompt = ""

                        if audio:
                            extracted_aud_urls = {
                                re.sub(r'[.,;:!?)]+$', '', a.get("source_url", ""))
                                for a in audio if a.get("source_url")
                            }
                            if extracted_aud_urls:
                                remaining = [
                                    w for w in prompt.split()
                                    if re.sub(r'[.,;:!?)]+$', '', w) not in extracted_aud_urls
                                ]
                                if not remaining:
                                    prompt = ""

                    if should_process_images:
                        if not should_process_video and not should_process_audio:
                            await status_msg.edit(content="🖼️ **Processing image(s)...** Please wait, image analysis can take a moment.")

                        skip_yt_thumbs = bool(should_process_video or media_context["has_video_candidates"])
                        extract_img_kwargs: Dict[str, Any] = {}
                        if skip_yt_thumbs:
                            extract_img_kwargs["skip_youtube_thumbnails"] = True
                        if referenced_message is not None and ref_media_info["has_media"]:
                            ref_images = await _extract_images_from_message(
                                referenced_message,
                                **extract_img_kwargs,
                            )
                            if ref_images:
                                images.extend(ref_images)
                                print(f"Extracted {len(ref_images)} image(s) from referenced message by {referenced_message.author.name}")

                            ref_urls = [img.get("source_url") for img in ref_images if img.get("source_url")]
                            ref_found_urls = re.findall(r'https?://[^\s<>"\'`]+', clean_ref_content)
                            is_only_media_link = clean_ref_content in ref_urls or (
                                bool(ref_found_urls) and all(
                                    re.sub(r'[.,;:!?)]+$', '', w) in ref_urls
                                    for w in clean_ref_content.split()
                                )
                            )

                        # If current message has URLs but no attachments or embeds yet (and wasn't already refetched), wait briefly for Discord to unfurl embeds
                        curr_attachments = getattr(message, "attachments", None)
                        curr_embeds = getattr(message, "embeds", None)
                        has_atts = isinstance(curr_attachments, (list, tuple)) and bool(curr_attachments)
                        has_embs = (isinstance(curr_embeds, (list, tuple)) and bool(curr_embeds)) or bool(extra_curr_embeds)
                        if not already_refetched_current and not has_atts and not has_embs and curr_media_info["urls"]:
                            await asyncio.sleep(EMBED_UNFURL_FALLBACK_DELAY)
                            try:
                                message = await message.channel.fetch_message(message.id)
                            except Exception as e:
                                print(f"Could not re-fetch message for embeds: {e}")

                        # Extract images from current message
                        current_images = await _extract_images_from_message(
                            message,
                            extra_embeds=extra_curr_embeds,
                            **extract_img_kwargs,
                        )
                        if current_images:
                            for img in current_images:
                                if len(images) < MAX_IMAGES:
                                    images.append(img)
                            print(f"Extracted {len(current_images)} image(s) from current message by {message.author.name}")

                            # If prompt was solely the media URL(s) that were extracted as images, clear it
                            extracted_urls = {
                                re.sub(r'[.,;:!?)]+$', '', img.get("source_url", ""))
                                for img in current_images if img.get("source_url")
                            }
                            words = prompt.split()
                            remaining_words = [w for w in words if re.sub(r'[.,;:!?)]+$', '', w) not in extracted_urls]
                            if not remaining_words:
                                prompt = ""

                    # If prompt is solely URL(s) and we already extracted structured embed text for it, clear the bare URL
                    if curr_embed_text and _is_urls_only_text(prompt):
                        prompt = ""

                    user_question = prompt.strip()

                    # Assemble final prompt with reply context, forwarded caption, embedded text, and cached media summaries
                    prompt_parts: List[str] = []
                    if referenced_message is not None:
                        context_str = _format_reply_context(
                            ref_author_name=referenced_message.author.name,
                            clean_ref_content=clean_ref_content,
                            ref_embed_text=ref_embed_text,
                            is_only_media_link=is_only_media_link,
                            has_ref_images=bool(ref_images),
                        )
                        if context_str:
                            prompt_parts.append(context_str)
                            if clean_ref_content and not is_only_media_link:
                                print(f"Added reply context from {referenced_message.author.name}")

                    if forwarded_caption:
                        prompt_parts.append(f"[Forwarded text: \"{forwarded_caption}\"]")

                    if curr_embed_text:
                        prompt_parts.append(f"[Embedded content in message:\n{curr_embed_text}]")

                    prompt_parts_without_cache = list(prompt_parts)
                    original_user_question = user_question
                    used_cached_video = False
                    cached_default_instruction: Optional[str] = None
                    if self.video_processing_mode != VIDEO_MODE_OFF and not should_process_video and not videos and cached_videos:
                        injected_video_cache = False
                        for cv in cached_videos:
                            c_sum = cv.get("summary")
                            if not isinstance(c_sum, str) or not c_sum.strip():
                                continue
                            c_lbl = cv.get("label") or cv.get("dedup_key") or "video"
                            c_mode = cv.get("mode") or "analyzed"
                            c_dur = cv.get("duration_seconds")
                            dur_str = format_duration(c_dur) if isinstance(c_dur, (int, float)) and not isinstance(c_dur, bool) else "unknown duration"
                            prompt_parts.append(
                                f"[Cached summary from earlier analysis of video \"{c_lbl}\" ({c_mode}, {dur_str}):\n{c_sum.strip()}]"
                            )
                            used_cached_media = True
                            injected_video_cache = True
                            used_cached_video = True
                        if injected_video_cache:
                            prompt_parts.append(
                                "[Note: You only have this cached summary, not the full video. "
                                "Answer strictly from this summary and conversation history without inventing unseen details; "
                                "if the requested details aren't in the summary, say so and mention the 🔄 Re-watch Video button below.]"
                            )
                            q_words = [re.sub(r'[.,;:!?)]+$', '', w) for w in user_question.split()]
                            if not q_words or all(is_youtube_url(w) or w in vid_url_set for w in q_words):
                                user_question = ""
                                cached_default_instruction = "Answer or summarize based on the cached video analysis above."

                    if not should_process_audio and not audio and cached_audio:
                        injected_audio_cache = False
                        for ca in cached_audio:
                            c_sum = ca.get("summary")
                            if not isinstance(c_sum, str) or not c_sum.strip():
                                continue
                            c_lbl = ca.get("label") or ca.get("dedup_key") or "audio"
                            c_dur = ca.get("duration_seconds")
                            dur_str = format_duration(c_dur) if isinstance(c_dur, (int, float)) and not isinstance(c_dur, bool) else "unknown duration"
                            prompt_parts.append(
                                f"[Cached summary from earlier analysis of audio \"{c_lbl}\" ({dur_str}):\n{c_sum.strip()}]"
                            )
                            used_cached_media = True
                            injected_audio_cache = True
                        if injected_audio_cache:
                            q_words = [re.sub(r'[.,;:!?)]+$', '', w) for w in user_question.split()]
                            if not q_words or all(w in aud_url_set for w in q_words):
                                user_question = ""
                                if cached_default_instruction is None:
                                    cached_default_instruction = "Answer or summarize based on the cached audio analysis above."

                    if user_question:
                        prompt_parts.append(user_question)
                    elif cached_default_instruction:
                        prompt_parts.append(cached_default_instruction)
                    elif curr_embed_text or ref_embed_text:
                        default_embed_instruction = (
                            "Describe the image and respond to or summarize the embedded content above."
                            if images
                            else (
                                "Summarize this video and highlight its key points."
                                if videos
                                else "Respond to or summarize the embedded content above."
                            )
                        )
                        prompt_parts.append(default_embed_instruction)
                    elif forwarded_caption:
                        prompt_parts.append("Describe this image and comment on the forwarded message.")

                    clean_rewatch_q_words = [
                        w for w in original_user_question.split()
                        if (
                            re.sub(r'[.,;:!?)]+$', '', w) not in vid_url_set
                            and not _url_matches_video_embed_page(re.sub(r'[.,;:!?)]+$', '', w), vid_page_urls)
                            and not is_youtube_url(re.sub(r'[.,;:!?)]+$', '', w))
                        )
                    ]
                    rewatch_question = original_user_question.strip() if clean_rewatch_q_words else ""
                    rewatch_prompt_parts = list(prompt_parts_without_cache)
                    if rewatch_question:
                        rewatch_prompt_parts.append(rewatch_question)
                    elif curr_embed_text or ref_embed_text:
                        rewatch_prompt_parts.append("Summarize this video and highlight its key points.")
                    base_prompt_without_cache = "\n\n".join(rewatch_prompt_parts)

                    prompt = "\n\n".join(prompt_parts)

                    if metadata_fallback_info is not None:
                        prompt = _build_youtube_metadata_fallback_prompt(
                            base_prompt=prompt,
                            metadata_text=metadata_fallback_info["metadata_text"],
                            reason=metadata_fallback_info["reason"],
                            youtube_url=metadata_fallback_info["url"],
                        )

                    if not prompt and not images and not audio and not videos:
                        if self.video_processing_mode == VIDEO_MODE_OFF and (
                            curr_media_info.get("has_video_media") or ref_media_info.get("has_video_media")
                        ):
                            await status_msg.edit(
                                content="🚫 **Video Processing Disabled**: Video processing is currently turned off by an administrator."
                            )
                        else:
                            await status_msg.edit(content="You mentioned me, but didn't ask anything or provide an image! How can I help?")
                        return
                    elif not prompt and videos:
                        prompt = "Summarize this video and highlight its key points."
                    elif not prompt and audio:
                        prompt = "Transcribe or summarize this audio clip and respond to its contents."
                    elif not prompt and images:
                        prompt = "Describe this image in detail and tell me what you observe."

                    # Check final assembled prompt for banned words
                    if self.contains_banned_word(prompt):
                        await status_msg.edit(content="I'm sorry, but your message contains inappropriate language and cannot be processed.")
                        print(f"Rejected prompt from {message.author.name} due to banned word.")
                        return

                    # Update status with media details
                    if videos:
                        if effective_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
                            mode_label = "transcript-only"
                        elif effective_video_mode == VIDEO_MODE_AUDIO_ONLY:
                            mode_label = "audio-only"
                        else:
                            mode_label = "agentic"
                        await status_msg.edit(content=f"🎬 **Analyzing video ({mode_label})...** Please hold on, video processing can take a bit longer.")
                    elif metadata_fallback_info is not None:
                        await status_msg.edit(content="📝 **Video restricted — summarizing from public YouTube metadata...**")
                    elif audio:
                        aud_text = "audio clip" if len(audio) == 1 else f"{len(audio)} audio clips"
                        await status_msg.edit(content=f"🎧 **Analyzing {aud_text}...** Please hold on.")
                    elif images:
                        img_text = "image" if len(images) == 1 else f"{len(images)} images"
                        await status_msg.edit(content=f"🖼️ **Analyzing {img_text}...** Please hold on, vision models may take a bit longer to process.")
                    elif not (routing_decision and routing_decision.needs_web_search):
                        await status_msg.edit(content="⏳ Generating response...")

                    async def update_status(text: str):
                        if status_msg:
                            try:
                                await status_msg.edit(content=text)
                            except Exception as e:
                                print(f"Error editing status message: {e}")

                    prompt_log = prompt if len(prompt) <= 100 else f"{prompt[:100]}..."
                    media_logs: List[str] = []
                    if images:
                        media_logs.append(f"{len(images)} image(s)")
                    if audio:
                        media_logs.append(f"{len(audio)} audio")
                    if videos:
                        media_logs.append(f"{len(videos)} video(s)")
                    media_suffix = f" [with {', '.join(media_logs)}]" if media_logs else ""
                    print(f"Received prompt from {message.author.name}: '{prompt_log}'{media_suffix}")

                    current_system_prompt = self.system_prompt
                    current_prompt_name = self.prompt_name
                    if self.random_mode:
                        available_prompts = list(self.prompts.items())
                        if available_prompts:
                            chosen_name, chosen_prompt = random.choice(available_prompts)
                            self.last_random_prompt = chosen_prompt
                            self.last_random_prompt_name = chosen_name
                            current_system_prompt = chosen_prompt
                            current_prompt_name = chosen_name
                            print(f"Random mode ON. Using prompt '{chosen_name}': {chosen_prompt[:60]}...")
                        else:
                            print("Random mode ON, but no prompts are available. Using default.")

                    llm_kwargs: Dict[str, Any] = {
                        "thinking_enabled": self.thinking_enabled,
                        "history": history,
                        "grounding": self.grounding_mode,
                        "status_callback": update_status,
                        "provider": self.llm_provider,
                        "model": self.gemini_model if self.llm_provider == "GEMINI" else None,
                        "images": images if images else None,
                        "metadata": resp_metadata,
                        "temperature": self.temperature,
                        "fallback_model": self.gemini_fallback_model if self.llm_provider == "GEMINI" else None,
                        "timeout": self.gemini_timeout if self.llm_provider == "GEMINI" else None,
                        "fallback_timeout": self.gemini_fallback_timeout if self.llm_provider == "GEMINI" else None,
                        "routing_decision": routing_decision,
                    }
                    if audio or videos:
                        llm_kwargs["model"] = self.get_effective_media_model()
                        llm_kwargs["audio"] = audio if audio else None
                        llm_kwargs["videos"] = videos if videos else None
                        llm_kwargs["video_mode"] = effective_video_mode if videos else None

                    llm_response = await get_llm_response(
                        prompt,
                        current_system_prompt,
                        **llm_kwargs,
                    )

                    if resp_metadata.get("agentic_fallback_required"):
                        pending_files: List[str] = []
                        for fn in list(temp_gemini_files) + list(resp_metadata.get("pending_gemini_files") or []):
                            if fn and fn not in pending_files:
                                pending_files.append(fn)
                        view = VideoFallbackView(
                            bot=self,
                            channel=message.channel,
                            author_id=message.author.id,
                            status_msg=status_msg,
                            prompt=prompt,
                            history=history,
                            current_system_prompt=current_system_prompt,
                            current_prompt_name=current_prompt_name,
                            images=images,
                            audio=audio,
                            videos=videos,
                            routing_decision=routing_decision,
                            fallback_info=resp_metadata["agentic_fallback_required"],
                            pending_gemini_files=pending_files,
                            reply_message=message,
                        )
                        handed_off_to_view = True
                        prompt_text = llm_response or "⚠️ Agentic Video Mode is unavailable for this request."
                        try:
                            await status_msg.edit(content=prompt_text, view=view)
                        except TypeError:
                            await status_msg.edit(content=prompt_text)
                        return

                    finalize_videos = videos
                    if (
                        metadata_fallback_info is not None
                        and isinstance(llm_response, str)
                        and llm_response.strip()
                        and not llm_response.strip().startswith("⚠️")
                    ):
                        llm_response = (
                            llm_response.rstrip()
                            + "\n\n"
                            + _format_youtube_metadata_fallback_footer(
                                metadata_fallback_info["reason"],
                                bool(self.get_youtube_api_key()),
                            )
                        )
                        finalize_videos = []
                    elif videos:
                        yt_vid = next(
                            (
                                v for v in videos
                                if isinstance(v, dict)
                                and v.get("is_youtube")
                                and isinstance(v.get("youtube_meta"), dict)
                            ),
                            None,
                        )
                        if yt_vid is not None:
                            yt_meta = yt_vid["youtube_meta"]
                            is_age = bool(yt_meta.get("is_age_restricted"))
                            if _is_youtube_access_or_restriction_error(llm_response, is_age_restricted=is_age):
                                meta_text = format_youtube_public_metadata(yt_meta)
                                if meta_text:
                                    fb_reason = "age_restricted" if is_age else "restricted"
                                    await status_msg.edit(
                                        content="📝 **Video restricted by API — falling back to public YouTube metadata...**"
                                    )
                                    fb_prompt = _build_youtube_metadata_fallback_prompt(
                                        base_prompt=prompt,
                                        metadata_text=meta_text,
                                        reason=fb_reason,
                                        youtube_url=yt_vid.get("uri") or yt_meta.get("canonical_url") or "",
                                    )
                                    fb_kwargs: Dict[str, Any] = {
                                        "thinking_enabled": self.thinking_enabled,
                                        "history": history,
                                        "grounding": self.grounding_mode,
                                        "status_callback": update_status,
                                        "provider": self.llm_provider,
                                        "model": self.gemini_model if self.llm_provider == "GEMINI" else None,
                                        "images": None,
                                        "metadata": resp_metadata,
                                        "temperature": self.temperature,
                                        "fallback_model": self.gemini_fallback_model if self.llm_provider == "GEMINI" else None,
                                        "timeout": self.gemini_timeout if self.llm_provider == "GEMINI" else None,
                                        "fallback_timeout": self.gemini_fallback_timeout if self.llm_provider == "GEMINI" else None,
                                        "routing_decision": routing_decision,
                                    }
                                    fb_resp = await get_llm_response(
                                        fb_prompt,
                                        current_system_prompt,
                                        **fb_kwargs,
                                    )
                                    if isinstance(fb_resp, str) and fb_resp.strip() and not fb_resp.strip().startswith("⚠️"):
                                        llm_response = (
                                            fb_resp.rstrip()
                                            + "\n\n"
                                            + _format_youtube_metadata_fallback_footer(
                                                fb_reason,
                                                bool(self.get_youtube_api_key()),
                                            )
                                        )
                                        finalize_videos = []

                    rewatch_view = None
                    if (
                        used_cached_video
                        and not finalize_videos
                        and self.video_processing_mode != VIDEO_MODE_OFF
                        and self.llm_provider == "GEMINI"
                        and media_context["has_video_candidates"]
                    ):
                        rewatch_view = CachedMediaRewatchView(
                            bot=self,
                            channel=message.channel,
                            author_id=message.author.id,
                            guild=getattr(message, "guild", None),
                            message=message,
                            referenced_message=referenced_message,
                            extra_curr_embeds=extra_curr_embeds,
                            curr_media_info=curr_media_info,
                            ref_media_info=ref_media_info,
                            raw_prompt=raw_prompt,
                            base_prompt=base_prompt_without_cache,
                            history=history,
                            current_system_prompt=current_system_prompt,
                            current_prompt_name=current_prompt_name,
                            images=images,
                            routing_decision=routing_decision,
                            cached_video_keys=all_v_keys,
                            reply_message=message,
                        )

                    await self._finalize_and_deliver_response(
                        channel=message.channel,
                        author_id=message.author.id,
                        status_msg=status_msg,
                        prompt=prompt,
                        llm_response=llm_response,
                        resp_metadata=resp_metadata,
                        routing_decision=routing_decision,
                        current_system_prompt=current_system_prompt,
                        current_prompt_name=current_prompt_name,
                        images=images,
                        audio=audio,
                        videos=finalize_videos,
                        budget_downgraded=budget_downgraded,
                        used_cached_media=used_cached_media,
                        decision_downgraded=decision_downgraded,
                        reply_message=message,
                        user_prompt=raw_prompt,
                        rewatch_view=rewatch_view,
                    )
                finally:
                    if media_guard_active:
                        self._active_media_users.discard(message.author.id)
                    if not handed_off_to_view:
                        cleanup_list: List[str] = []
                        for fn in list(temp_gemini_files) + list(resp_metadata.get("pending_gemini_files") or []):
                            if fn and fn not in cleanup_list:
                                cleanup_list.append(fn)
                        if cleanup_list:
                            await self._cleanup_gemini_files(cleanup_list)

            except Exception as e:
                print(f"An error occurred while processing a message: {e}")
                if status_msg:
                    try:
                        await status_msg.edit(content=f"⚠️ An unexpected error occurred: {e}")
                    except Exception:
                        pass
                else:
                    await message.channel.send(f"⚠️ An unexpected error occurred: {e}")
            finally:
                if embed_wait_task is not None and not embed_wait_task.done():
                    embed_wait_task.cancel()
                    try:
                        await embed_wait_task
                    except (asyncio.CancelledError, Exception):
                        pass

# --- Slash Commands ---
# (The rest of the slash commands remain the same)

@app_commands.command(name="setprompt", description="Sets the system prompt for the bot. This disables random mode.")
@app_commands.describe(name="Choose a preset or type your own custom prompt.")
async def setprompt(interaction: discord.Interaction, name: str):
    bot = interaction.client
    
    response_parts = []
    if bot.random_mode:
        bot.random_mode = False
        response_parts.append("🎲 Random prompt mode has been **disabled**.")

    if name in bot.prompts:
        bot.system_prompt = bot.prompts[name]
        bot.prompt_name = name
        response_parts.append(f"System prompt changed to **{name}**.")
    else:
        bot.system_prompt = name
        bot.prompt_name = "custom"
        response_parts.append(f"Custom system prompt has been set.")
    
    bot.save_settings()
    
    await interaction.response.send_message("\n".join(response_parts), ephemeral=True)


@setprompt.autocomplete('name')
async def setprompt_autocomplete(interaction: discord.Interaction, current: str) -> List[app_commands.Choice[str]]:
    bot = interaction.client
    choices = [
        app_commands.Choice(name=prompt_name, value=prompt_name)
        for prompt_name in bot.prompts if current.lower() in prompt_name.lower()
    ]
    return choices[:25]

def _format_video_audio_info(bot: Any, guild: Any) -> str:
    media_model = bot.get_effective_media_model()
    media_override = " *(override)*" if getattr(bot, "gemini_video_model", None) else ""
    media_agentic = "✅" if model_supports_agentic_video(media_model) else "❌"
    fb_agentic = "✅" if model_supports_agentic_video(bot.gemini_fallback_model) else "❌"
    role_str = bot._get_video_role_display(guild)
    cache_cnt = len(getattr(bot, "_media_cache", {}) or {})
    budget = bot.get_budget_status()
    budget_bits: List[str] = []
    if budget["daily_limit"] > 0:
        budget_bits.append(f"Daily `{format_usd(budget['daily_spent'])}/{format_usd(budget['daily_limit'])}`")
    if budget["monthly_limit"] > 0:
        budget_bits.append(f"Monthly `{format_usd(budget['monthly_spent'])}/{format_usd(budget['monthly_limit'])}`")
    budget_str = " | ".join(budget_bits) if budget_bits else "Unlimited"
    if budget["is_exceeded"]:
        budget_str += " *(paused)*"
    elif budget["is_warning"]:
        budget_str += " *(saver)*"
    return (
        f"Mode: `{format_video_mode(bot.video_processing_mode)}` | "
        f"Media Model: `{media_model}`{media_override} (Agentic: {media_agentic} / Fallback: {fb_agentic})\n"
        f"Max Duration — Local: `{format_duration(bot.video_local_max_duration)}` | "
        f"External: `{format_duration(bot.video_external_max_duration)}` | "
        f"Audio: `{format_duration(bot.audio_max_duration)}`\n"
        f"Role: {role_str} | Daily Limits — Video: `{bot.video_daily_limit}/user` | Audio: `{bot.audio_daily_limit}/user` | Cooldown: `{bot.video_cooldown_seconds}s`\n"
        f"Cache: `{cache_cnt}` cached | Budget: {budget_str} | YouTube API: {'✅' if bot.get_youtube_api_key() else '⚪'}"
    )


@app_commands.command(name="info", description="Shows details about the last generated response and bot configuration.")
async def info_command(interaction: discord.Interaction):
    bot = interaction.client
    info = bot.last_response_info

    embed = discord.Embed(
        title="ℹ️ Response & Bot Information",
        color=discord.Color.blue()
    )

    if info:
        provider_val = info.get("provider", "UNKNOWN")
        provider_name = "Google Gemini" if provider_val == "GEMINI" else "LM Studio"
        model_val = info.get("model", "N/A")
        temp_val = info.get("temperature", bot.temperature)
        g_mode = normalize_grounding_mode(info.get("grounding_mode", info.get("grounding_enabled", False)))
        grounding_on = format_grounding_mode(g_mode)
        if g_mode == GROUNDING_MODE_GOOGLE and info.get("grounding_resolved_mode") == GROUNDING_MODE_WEBSEARCH:
            grounding_on = f"{grounding_on} *(fallback: Bot Web Search)*"
        grounding_used = "Yes" if info.get("grounding_used") else "No"
        random_on = "Enabled" if info.get("random_mode") else "Disabled"
        image_used = "Yes" if info.get("image_processing_used") else "No"
        sys_prompt = info.get("system_prompt", "N/A")
        prompt_name = info.get("prompt_name") or bot.get_prompt_name(sys_prompt)
        if info.get("fallback_used"):
            fb_reason = info.get("fallback_reason")
            fallback_used_str = f"**Yes** *({fb_reason})*" if fb_reason else "**Yes**"
        else:
            p_retries = info.get("primary_retries", 0) or 0
            if p_retries > 0:
                unit = "retry" if p_retries == 1 else "retries"
                fallback_used_str = f"**No** *(recovered after {p_retries} {unit})*"
            else:
                fallback_used_str = "**No**"

        embed.description = "Information for the **last response generated**:"
        embed.add_field(name="🤖 LLM Provider", value=f"**{provider_name}** (`{provider_val}`)", inline=True)
        embed.add_field(name="🧠 Model", value=f"`{model_val}`", inline=True)
        embed.add_field(name="🌡️ Temperature", value=f"`{temp_val}`", inline=True)
        embed.add_field(name="🎲 Random Mode", value=f"**{random_on}**", inline=True)
        embed.add_field(name="🌍 Grounding Setting", value=f"**{grounding_on}**", inline=True)
        embed.add_field(name="🔍 Grounding Used", value=f"**{grounding_used}**", inline=True)
        embed.add_field(name="🖼️ Image Processing Used", value=f"**{image_used}**", inline=True)
        vid_used_flag = bool(info.get("video_processing_used"))
        aud_used_flag = bool(info.get("audio_processing_used"))
        if vid_used_flag or aud_used_flag:
            av_bits: List[str] = []
            if vid_used_flag:
                v_mode = info.get("video_processing_mode")
                v_mode_lbl = format_video_mode(v_mode) if v_mode else "Yes"
                v_dur = info.get("video_duration_seconds")
                v_dur_txt = f", {format_duration(v_dur)}" if isinstance(v_dur, (int, float)) and not isinstance(v_dur, bool) else ""
                av_bits.append(f"Video (**{v_mode_lbl}**{v_dur_txt})")
            if aud_used_flag:
                a_dur = info.get("audio_duration_seconds")
                a_dur_txt = f" ({format_duration(a_dur)})" if isinstance(a_dur, (int, float)) and not isinstance(a_dur, bool) else ""
                av_bits.append(f"Audio (**Yes**{a_dur_txt})")
            av_used_str = " | ".join(av_bits)
        else:
            av_used_str = "**No**"
        embed.add_field(name="🎬 Audio/Video Processing Used", value=av_used_str, inline=True)
        dec_model = info.get("decision_model") or bot.gemini_decision_model
        if info.get("decision_fallback_used"):
            dec_fb_reason = info.get("decision_fallback_reason")
            dec_fb_suffix = f" *(fallback: {dec_fb_reason})*" if dec_fb_reason else " (fallback)"
        else:
            dec_fb_suffix = ""
        embed.add_field(name="🧭 Decision Model", value=f"`{dec_model}`{dec_fb_suffix}", inline=True)
        dec_ws = info.get("decision_web_search")
        dec_img = info.get("decision_image_processing")
        dec_vid = info.get("decision_video_processing")
        dec_vid_mode = info.get("decision_video_mode")
        dec_aud = info.get("decision_audio_processing")
        dec_file = info.get("decision_file_output")
        if dec_ws is not None or dec_img is not None or dec_vid is not None or dec_aud is not None or dec_file is not None:
            ws_label = "Yes" if dec_ws else "No"
            img_label = "Yes" if dec_img else "No"
            routing_str = f"Search: **{ws_label}** | Images: **{img_label}**"
            if dec_vid is not None:
                if dec_vid and dec_vid_mode:
                    routing_str += f" | Video: **Yes** (`{dec_vid_mode}`)"
                else:
                    routing_str += f" | Video: **{'Yes' if dec_vid else 'No'}**"
            if dec_aud is not None:
                routing_str += f" | Audio: **{'Yes' if dec_aud else 'No'}**"
            if dec_file:
                routing_str += " | File: **Yes**"
            embed.add_field(name="🧭 Decision Routing", value=routing_str, inline=True)
        if provider_val == "GEMINI":
            fb_model = info.get("fallback_model") or bot.gemini_fallback_model
            embed.add_field(name="🛡️ Fallback Model", value=f"`{fb_model}`", inline=True)
            embed.add_field(name="🔄 Fallback Used", value=fallback_used_str, inline=True)
            embed.add_field(name="⏱️ Timeout", value=f"Primary TTFT: `{bot.gemini_timeout}s` | Fallback: `{bot.gemini_fallback_timeout}s`", inline=True)

        long_thresh = getattr(bot, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_FILE_THRESHOLD)
        long_file_str = f"Attach `.md`/code if `>{long_thresh:,}` chars or file task" if long_thresh > 0 else "Disabled (split messages)"
        embed.add_field(name="📄 Long Output File", value=long_file_str, inline=True)

        img_role_str = bot._get_image_role_display(getattr(interaction, "guild", None))
        embed.add_field(
            name="🎨 Image Generation",
            value=(
                f"Model: `{bot.gemini_image_model}` | Max: `{MAX_IMAGE_GENERATION_SIZE}` | "
                f"Thinking: `{bot.image_gen_thinking_level}`\n"
                f"Role: {img_role_str} | Daily Limit: `{bot.image_gen_daily_limit}/user`"
            ),
            inline=False,
        )

        embed.add_field(
            name="🎬 Video & Audio",
            value=_format_video_audio_info(bot, getattr(interaction, "guild", None)),
            inline=False,
        )

        prompt_display = sys_prompt if len(sys_prompt) <= 1000 else sys_prompt[:997] + "..."
        embed.add_field(name=f"📝 System Prompt ({prompt_name})", value=f"```{prompt_display}```", inline=False)
    else:
        # Fallback if no response has been generated yet since the bot started
        provider_val = bot.llm_provider
        provider_name = "Google Gemini" if provider_val == "GEMINI" else "LM Studio"
        model_val = bot.gemini_model if provider_val == "GEMINI" else "local-model"
        temp_val = bot.temperature
        grounding_on = format_grounding_mode(bot.grounding_mode)
        random_on = "Enabled" if bot.random_mode else "Disabled"
        sys_prompt = bot.system_prompt
        prompt_name = bot.prompt_name or bot.get_prompt_name(sys_prompt)

        embed.description = "*(No responses have been generated yet since the bot started. Showing current configuration)*"
        embed.add_field(name="🤖 LLM Provider", value=f"**{provider_name}** (`{provider_val}`)", inline=True)
        embed.add_field(name="🧠 Model", value=f"`{model_val}`", inline=True)
        embed.add_field(name="🌡️ Temperature", value=f"`{temp_val}`", inline=True)
        embed.add_field(name="🎲 Random Mode", value=f"**{random_on}**", inline=True)
        embed.add_field(name="🌍 Grounding Setting", value=f"**{grounding_on}**", inline=True)
        embed.add_field(name="🔍 Grounding Used", value="*N/A (No responses yet)*", inline=True)
        embed.add_field(name="🖼️ Image Processing Used", value="*N/A (No responses yet)*", inline=True)
        embed.add_field(name="🎬 Audio/Video Processing Used", value="*N/A (No responses yet)*", inline=True)
        embed.add_field(name="🧭 Decision Model", value=f"`{bot.gemini_decision_model}`", inline=True)
        if provider_val == "GEMINI":
            embed.add_field(name="🛡️ Fallback Model", value=f"`{bot.gemini_fallback_model}`", inline=True)
            embed.add_field(name="🔄 Fallback Used", value="*N/A (No responses yet)*", inline=True)
            embed.add_field(name="⏱️ Timeout", value=f"Primary TTFT: `{bot.gemini_timeout}s` | Fallback: `{bot.gemini_fallback_timeout}s`", inline=True)

        long_thresh = getattr(bot, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_FILE_THRESHOLD)
        long_file_str = f"Attach `.md`/code if `>{long_thresh:,}` chars or file task" if long_thresh > 0 else "Disabled (split messages)"
        embed.add_field(name="📄 Long Output File", value=long_file_str, inline=True)

        img_role_str = bot._get_image_role_display(getattr(interaction, "guild", None))
        embed.add_field(
            name="🎨 Image Generation",
            value=(
                f"Model: `{bot.gemini_image_model}` | Max: `{MAX_IMAGE_GENERATION_SIZE}` | "
                f"Thinking: `{bot.image_gen_thinking_level}`\n"
                f"Role: {img_role_str} | Daily Limit: `{bot.image_gen_daily_limit}/user`"
            ),
            inline=False,
        )

        embed.add_field(
            name="🎬 Video & Audio",
            value=_format_video_audio_info(bot, getattr(interaction, "guild", None)),
            inline=False,
        )

        prompt_display = sys_prompt if len(sys_prompt) <= 1000 else sys_prompt[:997] + "..."
        embed.add_field(name=f"📝 System Prompt ({prompt_name})", value=f"```{prompt_display}```", inline=False)

    await interaction.response.send_message(embed=embed, ephemeral=True)


def build_cost_embed(info: Optional[Dict[str, Any]]) -> discord.Embed:
    """Builds a Discord Embed displaying the zero-overhead itemized API cost breakdown for a response."""
    embed = discord.Embed(
        title="💰 Last Request API Cost",
        color=discord.Color.gold()
    )
    embed.set_footer(
        text="Calculated locally from API usage metadata (0 extra calls/latency) • Paid Tier standard rates"
    )

    if not info:
        embed.description = "*(No responses have been generated yet since the bot started.)*"
        return embed

    summary = info.get("cost_summary")
    api_calls = info.get("api_calls") or []
    if not summary and not api_calls:
        embed.description = "*(No token usage metadata was recorded for the last response.)*"
        return embed

    if not summary:
        summary = summarize_request_cost(api_calls)

    inp = summary["input"]
    out = summary["output"]
    vid_modes = inp.get("video_processing_modes") or []
    effective_vid_mode = info.get("video_processing_mode") or (vid_modes[0] if vid_modes else None)
    has_video_media = bool(
        info.get("video_processing_used")
        or inp.get("input_video_count", 0) > 0
        or inp.get("video_tokens", 0) > 0
    )
    has_audio_media = bool(
        info.get("audio_processing_used")
        or inp.get("input_audio_count", 0) > 0
        or inp.get("audio_tokens", 0) > 0
    )
    has_av_media = has_video_media or has_audio_media
    is_agentic_video = has_video_media and effective_vid_mode == VIDEO_MODE_AGENTIC

    is_img_gen = bool(info.get("image_generation_used") or summary["image_generation"]["used"])
    if is_img_gen:
        req_kind = "Image Edit" if info.get("image_generation_mode") == "edit" else "Image Generation"
    elif has_video_media:
        if effective_vid_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
            req_kind = "Video Analysis (Transcript-Only)"
        elif effective_vid_mode == VIDEO_MODE_AUDIO_ONLY:
            req_kind = "Video Analysis (Audio-Only)"
        else:
            req_kind = "Video Analysis (Agentic)"
    elif has_audio_media:
        req_kind = "Audio Analysis"
    else:
        req_kind = "Chat Response"

    model_val = info.get("model", "N/A")
    model_str = f"`{model_val}`"
    if info.get("fallback_used"):
        model_str += " *(fallback)*"

    total_no_gnd = summary.get("total_cost_without_grounding")
    if total_no_gnd is None:
        total_no_gnd = max(0.0, summary["total_cost"] - summary["grounding"].get("google_cost", 0.0))

    total_suffix = ""
    if summary.get("has_estimates"):
        total_suffix += " *(est.)*"
    if summary.get("is_local_only"):
        total_suffix += " (local)"

    total_str = f"{format_usd(summary['total_cost'])}{total_suffix}"
    total_no_gnd_str = f"{format_usd(total_no_gnd)}{total_suffix}"

    if summary["grounding"].get("google_used"):
        desc_lines = [
            f"**Estimated Total (with grounding): {total_str}**",
            f"**Estimated Total (without grounding): {total_no_gnd_str}** *(if within free grounding quota)*",
        ]
    else:
        desc_lines = [f"**Estimated Total: {total_str}**"]
    desc_lines.extend([
        f"Request: **{req_kind}** • Model: {model_str}",
        f"Total Tokens: `{summary['total_tokens']:,}`",
    ])
    if summary.get("unknown_models"):
        unknown_list = ", ".join(f"`{m}`" for m in summary["unknown_models"])
        desc_lines.append(f"⚠️ Unknown pricing rate for {unknown_list} — total is partial.")
    elif not summary.get("has_usage_data") and not summary.get("is_local_only"):
        desc_lines.append("ℹ️ Provider did not return token counts for this request.")
    embed.description = "\n".join(desc_lines)

    # 1. Decision Model
    dec = summary["decision"]
    if dec["call_count"] > 0:
        dec_models_str = ", ".join(f"`{m}`" for m in dec["models"]) or "`unknown`"
        if dec.get("fallback_used") or info.get("decision_fallback_used"):
            dec_models_str += " *(fallback)*"
        if dec.get("has_unknown_rate"):
            dec_cost_str = "Unknown rate"
        elif dec.get("provider") and dec["provider"] != "GEMINI":
            dec_cost_str = "$0.00 (local)"
        else:
            dec_cost_str = format_usd(dec["cost"])
        tok_bits = [f"{dec['input_tokens']:,} in"]
        if dec["output_tokens"] > 0 or dec["thoughts_tokens"] > 0:
            tok_bits.append(f"{dec['output_tokens']:,} out")
        if dec["thoughts_tokens"] > 0:
            tok_bits.append(f"{dec['thoughts_tokens']:,} thinking")
        dec_value = f"{dec_models_str}\nTokens: {', '.join(tok_bits)} — **{dec_cost_str}**"
    else:
        not_used_note = " *(`/imagine`)*" if (is_img_gen and info.get("decision_used") is False) else ""
        dec_value = f"Not used{not_used_note} — **$0.00**"
    embed.add_field(name="🧭 Decision Model", value=dec_value[:1024], inline=False)

    # 2. Input (Prompt & Images / Media)
    inp_lines: List[str] = []
    if inp["input_image_count"] > 0 and not inp["has_modality_split"] and inp["text_tokens"] > 0:
        img_label = "image" if inp["input_image_count"] == 1 else "images"
        inp_lines.append(
            f"Text + {inp['input_image_count']} {img_label} (combined): `{inp['text_tokens']:,}` tok — {format_usd(inp['text_cost'])}"
        )
    else:
        if inp["text_tokens"] > 0 or inp["total_tokens"] == 0:
            inp_lines.append(f"Text Input: `{inp['text_tokens']:,}` tok — {format_usd(inp['text_cost'])}")
        if inp["image_tokens"] > 0:
            img_cnt_note = f" ({inp['input_image_count']} img)" if inp["input_image_count"] > 0 else ""
            inp_lines.append(f"Image Input{img_cnt_note}: `{inp['image_tokens']:,}` tok — {format_usd(inp['image_cost'])}")
    vid_tok = inp.get("video_tokens", 0)
    aud_tok = inp.get("audio_tokens", 0)
    if vid_tok > 0:
        vid_cnt = inp.get("input_video_count", 0)
        v_meta_bits: List[str] = []
        if vid_cnt > 0:
            v_meta_bits.append(f"{vid_cnt} video{'s' if vid_cnt != 1 else ''}")
        if effective_vid_mode:
            v_meta_bits.append(effective_vid_mode)
        v_dur = info.get("video_duration_seconds")
        if isinstance(v_dur, (int, float)) and not isinstance(v_dur, bool) and v_dur > 0:
            v_meta_bits.append(format_duration(v_dur))
        v_note = f" ({', '.join(v_meta_bits)})" if v_meta_bits else ""
        inp_lines.append(f"Video Input{v_note}: `{vid_tok:,}` tok — {format_usd(inp.get('video_cost', 0.0))}")
    if aud_tok > 0:
        aud_cnt = inp.get("input_audio_count", 0)
        a_meta_bits: List[str] = []
        if aud_cnt > 0:
            a_meta_bits.append(f"{aud_cnt} clip{'s' if aud_cnt != 1 else ''}")
        a_dur = info.get("audio_duration_seconds")
        if isinstance(a_dur, (int, float)) and not isinstance(a_dur, bool) and a_dur > 0:
            a_meta_bits.append(format_duration(a_dur))
        a_note = f" ({', '.join(a_meta_bits)})" if a_meta_bits else ""
        inp_lines.append(f"Audio Input{a_note}: `{aud_tok:,}` tok — {format_usd(inp.get('audio_cost', 0.0))}")
    if vid_tok == 0 and aud_tok == 0 and inp["other_media_tokens"] > 0:
        inp_lines.append(f"Audio/Video Input: `{inp['other_media_tokens']:,}` tok — {format_usd(inp['other_media_cost'])}")
    if inp["cached_tokens"] > 0:
        inp_lines.append(f"Cached Input: `{inp['cached_tokens']:,}` tok — {format_usd(inp['cached_cost'])}")
    if inp["tool_use_tokens"] > 0:
        tu_label = "Agentic Video / Tool-use Input" if is_agentic_video else "Tool-use Prompt"
        inp_lines.append(f"{tu_label}: `{inp['tool_use_tokens']:,}` tok — {format_usd(inp['tool_use_cost'])}")
    inp_subtotal_str = format_usd(inp["total_cost"])
    if len(inp_lines) > 1:
        inp_lines.append(f"Subtotal: **{inp_subtotal_str}**")
    else:
        inp_lines[0] = inp_lines[0].replace(f"— {inp_subtotal_str}", f"— **{inp_subtotal_str}**")
    inp_field_name = "📥 Input (Prompt & Media)" if has_av_media else "📥 Input (Prompt & Images)"
    embed.add_field(name=inp_field_name, value="\n".join(inp_lines)[:1024], inline=False)

    # 3. Output Response
    out_lines = [f"Text Output: `{out['text_tokens']:,}` tok — {format_usd(out['text_cost'])}"]
    if out["thoughts_tokens"] > 0:
        nav_note = " *(incl. video navigation)*" if is_agentic_video else ""
        out_lines.append(f"Thinking Output{nav_note}: `{out['thoughts_tokens']:,}` tok — {format_usd(out['thoughts_cost'])}")
    out_subtotal_str = format_usd(out["total_cost"])
    if len(out_lines) > 1:
        out_lines.append(f"Subtotal: **{out_subtotal_str}**")
    else:
        out_lines[0] = out_lines[0].replace(f"— {out_subtotal_str}", f"— **{out_subtotal_str}**")
    embed.add_field(name="📤 Output Response", value="\n".join(out_lines)[:1024], inline=False)

    # 4. Image Generation
    img_gen = summary["image_generation"]
    if img_gen["used"]:
        ig_model = ", ".join(f"`{m}`" for m in img_gen["models"]) or f"`{model_val}`"
        ig_meta = [img_gen["image_size"] or info.get("image_generation_size") or "1K"]
        if info.get("image_generation_thinking_level"):
            ig_meta.append(f"{info['image_generation_thinking_level']} thinking")
        if info.get("image_generation_transparent"):
            ig_meta.append("transparent PNG")
        est_suffix = " *(est.)*" if img_gen["is_estimated"] else ""
        ig_lines = [
            f"{ig_model} ({', '.join(ig_meta)})",
            f"Generated Image Output: `{img_gen['output_image_tokens']:,}` tok{est_suffix} — {format_usd(img_gen['output_image_cost'])}",
            f"Total Image-Gen Call (incl. input/text/thinking): **{format_usd(img_gen['full_call_cost'])}**",
        ]
        ig_value = "\n".join(ig_lines)
    else:
        ig_value = "Not used — **$0.00**"
    embed.add_field(name="🎨 Image Generation", value=ig_value[:1024], inline=False)

    # 5. Grounding & Web Search
    gnd = summary["grounding"]
    if gnd["google_used"]:
        if gnd["google_billing_mode"] == "per_query":
            units = gnd["google_units"]
            q_word = "query" if units == 1 else "queries"
            rate_each = gnd["google_rate_per_1k"] / 1000.0
            gnd_value = (
                f"Google Search Grounding: `{units}` {q_word} × `{format_usd(rate_each)}` — **{format_usd(gnd['google_cost'])}**\n"
                f"-# Note: 5,000 free queries/mo shared on Gemini 3+ Paid Tier"
            )
        elif gnd["google_billing_mode"] == "per_prompt":
            rate_each = gnd["google_rate_per_1k"] / 1000.0
            gnd_value = (
                f"Google Search Grounding: `1` grounded prompt × `{format_usd(rate_each)}` — **{format_usd(gnd['google_cost'])}**\n"
                f"-# Note: 1,500 RPD free allowance on Gemini 2.5/2.0"
            )
        else:
            gnd_value = f"Google Search Grounding: Used — **{format_usd(gnd['google_cost'])}**"
    elif gnd["search_agent_calls"] > 0 or (
        info.get("grounding_used") and info.get("grounding_resolved_mode") == GROUNDING_MODE_WEBSEARCH
    ):
        sa = summary["search_agent"]
        ws_queries = info.get("web_search_queries") or []
        pages_read = info.get("web_search_pages_read") or 0
        ws_meta_bits: List[str] = []
        if ws_queries:
            ws_meta_bits.append(f"{len(ws_queries)} search{'es' if len(ws_queries) != 1 else ''}")
        if pages_read:
            ws_meta_bits.append(f"{pages_read} page{'s' if pages_read != 1 else ''} read")
        ws_meta_str = f" ({', '.join(ws_meta_bits)})" if ws_meta_bits else ""
        lines = [f"DuckDuckGo + Jina Search API{ws_meta_str}: **$0.00**"]
        if sa["call_count"] > 0:
            c_word = "call" if sa["call_count"] == 1 else "calls"
            lines.append(
                f"Search Agent LLM Steps ({sa['call_count']} {c_word}): "
                f"`{sa['input_tokens']:,}` in / `{sa['output_tokens']:,}` out — **{format_usd(sa['cost'])}**"
            )
        lines.append("-# Retrieved page context tokens in final answer are included in Input above")
        gnd_value = "\n".join(lines)
    else:
        gnd_value = "Not used — **$0.00**"
    embed.add_field(name="🌍 Grounding & Web Search", value=gnd_value[:1024], inline=False)

    return embed


@app_commands.command(name="cost", description="Shows the estimated API cost breakdown for the last generated response.")
async def cost_command(interaction: discord.Interaction):
    bot = interaction.client
    embed = build_cost_embed(getattr(bot, "last_response_info", None))
    await interaction.response.send_message(embed=embed, ephemeral=True)

@app_commands.command(name="random", description="Toggle random system prompts for each reply.")
@app_commands.describe(enabled="Set to 'True' to enable, 'False' to disable.")
async def random_command(interaction: discord.Interaction, enabled: bool):
    bot = interaction.client
    bot.random_mode = enabled
    bot.save_settings()
    if enabled:
        bot.last_random_prompt = None
        await interaction.response.send_message("✅ Random prompt mode has been **enabled**.", ephemeral=True)
    else:
        await interaction.response.send_message("❌ Random prompt mode has been **disabled**.", ephemeral=True)

@app_commands.command(name="think", description="Toggle whether the bot shows its thought process (LM Studio only).")
@app_commands.describe(enabled="Set to 'True' to enable, 'False' to disable.")
async def think_command(interaction: discord.Interaction, enabled: bool):
    bot = interaction.client
    bot.thinking_enabled = enabled
    bot.save_settings()
    if enabled:
        await interaction.response.send_message("🤔 Thinking mode has been **enabled**. The bot will now show its thought process.", ephemeral=True)
    else:
        await interaction.response.send_message("✅ Thinking mode has been **disabled**.", ephemeral=True)

@app_commands.command(name="grounding", description="Select the web grounding mode.")
@app_commands.describe(mode="Choose how the bot accesses web information.")
@app_commands.choices(mode=[
    app_commands.Choice(name="Google Built-in Grounding (Gemini)", value=GROUNDING_MODE_GOOGLE),
    app_commands.Choice(name="Bot Web Search (DuckDuckGo + Jina)", value=GROUNDING_MODE_WEBSEARCH),
    app_commands.Choice(name="Off (No Web Access)", value=GROUNDING_MODE_OFF),
])
async def grounding_command(interaction: discord.Interaction, mode: app_commands.Choice[str]):
    bot = interaction.client
    selected_mode = normalize_grounding_mode(mode.value if hasattr(mode, "value") else mode)
    bot.grounding_mode = selected_mode
    bot.save_settings()

    if selected_mode == GROUNDING_MODE_GOOGLE:
        msg = "🌐 Grounding mode set to **Google Built-in Grounding** (Gemini native Google Search, gated by the decision model)."
        if bot.llm_provider != "GEMINI":
            msg += "\nℹ️ *Note: Active provider is `LMSTUDIO`, so requests will automatically fall back to **Bot Web Search (DuckDuckGo + Jina)** until switched to Gemini.*"
        await interaction.response.send_message(msg, ephemeral=True)
    elif selected_mode == GROUNDING_MODE_WEBSEARCH:
        await interaction.response.send_message("🔍 Grounding mode set to **Bot Web Search (DuckDuckGo + Jina)**.", ephemeral=True)
    else:
        await interaction.response.send_message("✅ Grounding mode set to **Off (No Web Access)**.", ephemeral=True)

POPULAR_GEMINI_MODELS = [
    # Gemini 4 family
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    # Gemini 3 family
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    # Emergency backup (only pre-Gemini-3 default option)
    "gemini-2.5-flash-lite",
]

POPULAR_GEMINI_IMAGE_MODELS = [
    "gemini-nano-banana-3",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
]

@app_commands.command(name="provider", description="Switch the LLM provider between LM Studio and Gemini (Admin only).")
@app_commands.describe(name="Select the LLM provider.")
@app_commands.choices(name=[
    app_commands.Choice(name="LM Studio (Local)", value="LMSTUDIO"),
    app_commands.Choice(name="Google Gemini (Cloud)", value="GEMINI")
])
@app_commands.default_permissions(administrator=True)
async def provider_command(interaction: discord.Interaction, name: app_commands.Choice[str]):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    bot.llm_provider = name.value
    bot.save_settings()
    
    if name.value == "GEMINI":
        await interaction.response.send_message(f"✅ LLM provider switched to **Google Gemini** (Model: `{bot.gemini_model}`).", ephemeral=True)
    else:
        await interaction.response.send_message("✅ LLM provider switched to **LM Studio** (Local Server).", ephemeral=True)

@app_commands.command(name="source", description="Alias for /provider (Admin only).")
@app_commands.describe(name="Select the LLM provider.")
@app_commands.choices(name=[
    app_commands.Choice(name="LM Studio (Local)", value="LMSTUDIO"),
    app_commands.Choice(name="Google Gemini (Cloud)", value="GEMINI")
])
@app_commands.default_permissions(administrator=True)
async def source_command(interaction: discord.Interaction, name: app_commands.Choice[str]):
    await provider_command(interaction, name)

@app_commands.command(name="model", description="Change the active LLM model (Admin only).")
@app_commands.describe(name="Choose a preset model or enter a custom model name.")
@app_commands.default_permissions(administrator=True)
async def model_command(interaction: discord.Interaction, name: str):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    model_name = name.strip()
    if not model_name:
        await interaction.response.send_message(f"Current Gemini model: `{bot.gemini_model}` (Active Provider: `{bot.llm_provider}`).", ephemeral=True)
        return

    bot.gemini_model = model_name
    bot.save_settings()
    await interaction.response.send_message(f"✅ Model updated to **{model_name}** (Active provider: `{bot.llm_provider}`).", ephemeral=True)

@model_command.autocomplete('name')
async def model_command_autocomplete(interaction: discord.Interaction, current: str) -> List[app_commands.Choice[str]]:
    choices = [
        app_commands.Choice(name=m, value=m)
        for m in POPULAR_GEMINI_MODELS
        if current.lower() in m.lower()
    ]
    if current and not any(c.value == current for c in choices):
        choices.insert(0, app_commands.Choice(name=f"Custom: {current}", value=current))
    return choices[:25]

@app_commands.command(name="listprompts", description="Lists all available preset prompts.")
async def list_prompts(interaction: discord.Interaction):
    bot = interaction.client
    if not bot.prompts:
        await interaction.response.send_message("No predefined prompts found.", ephemeral=True)
        return
    embed = discord.Embed(title="Available System Prompts", color=discord.Color.blue())
    for name, content in bot.prompts.items():
        profile = bot.get_prompt_profile(name)
        pfp_info = " (🖼️ custom avatar)" if profile.get("avatar_url") else ""
        embed.add_field(name=f"{name}{pfp_info}", value=f"```{content[:100]}...```", inline=False)
    await interaction.response.send_message(embed=embed, ephemeral=True)

@app_commands.command(name="reloadprompts", description="Reloads system prompts and profile pictures from prompts.json.")
async def reload_prompts_command(interaction: discord.Interaction):
    bot = interaction.client
    bot.reload_prompts()
    count = len(bot.prompts)
    pfp_count = sum(1 for p in bot.prompt_profiles.values() if p.get("avatar_url"))
    await interaction.response.send_message(
        f"✅ Successfully reloaded {count} system prompts ({pfp_count} with custom profile pictures) from `prompts.json`.",
        ephemeral=True
    )

@app_commands.command(name="temp", description="Set the model temperature between 0.0 and 2.0 (Admin only).")
@app_commands.describe(value="Temperature value between 0.0 and 2.0. Default is 0.7.")
@app_commands.default_permissions(administrator=True)
async def temp_command(interaction: discord.Interaction, value: float):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    if value < 0.0 or value > 2.0:
        await interaction.response.send_message("❌ Temperature must be between 0.0 and 2.0.", ephemeral=True)
        return

    bot = interaction.client
    bot.temperature = round(value, 2)
    bot.save_settings()
    await interaction.response.send_message(f"✅ Temperature updated to **{bot.temperature}**.", ephemeral=True)

@app_commands.command(name="fallbackmodel", description="Change the Gemini fallback model (Admin only).")
@app_commands.describe(name="Choose a preset model or enter a custom model name.")
@app_commands.default_permissions(administrator=True)
async def fallback_model_command(interaction: discord.Interaction, name: str):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    model_name = name.strip()
    if not model_name:
        await interaction.response.send_message(f"Current Gemini fallback model: `{bot.gemini_fallback_model}`.", ephemeral=True)
        return

    bot.gemini_fallback_model = model_name
    bot.save_settings()
    await interaction.response.send_message(f"✅ Fallback model updated to **{model_name}**.", ephemeral=True)

@fallback_model_command.autocomplete('name')
async def fallback_model_command_autocomplete(interaction: discord.Interaction, current: str) -> List[app_commands.Choice[str]]:
    choices = [
        app_commands.Choice(name=m, value=m)
        for m in POPULAR_GEMINI_MODELS
        if current.lower() in m.lower()
    ]
    if current and not any(c.value == current for c in choices):
        choices.insert(0, app_commands.Choice(name=f"Custom: {current}", value=current))
    return choices[:25]

@app_commands.command(name="decisionmodel", description="Change the Gemini decision routing model (Admin only).")
@app_commands.describe(name="Choose a preset model or enter a custom decision model name.")
@app_commands.default_permissions(administrator=True)
async def decision_model_command(interaction: discord.Interaction, name: str):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    model_name = name.strip()
    if not model_name:
        await interaction.response.send_message(f"Current Gemini decision model: `{bot.gemini_decision_model}`.", ephemeral=True)
        return

    bot.gemini_decision_model = model_name
    bot.save_settings()
    await interaction.response.send_message(f"✅ Decision model updated to **{model_name}**.", ephemeral=True)

@decision_model_command.autocomplete('name')
async def decision_model_command_autocomplete(interaction: discord.Interaction, current: str) -> List[app_commands.Choice[str]]:
    candidates = [DEFAULT_DECISION_MODEL] + [m for m in POPULAR_GEMINI_MODELS if m != DEFAULT_DECISION_MODEL]
    choices = [
        app_commands.Choice(name=m, value=m)
        for m in candidates
        if current.lower() in m.lower()
    ]
    if current and not any(c.value == current for c in choices):
        choices.insert(0, app_commands.Choice(name=f"Custom: {current}", value=current))
    return choices[:25]

@app_commands.command(name="timeout", description="Set the Gemini TTFT and fallback request timeouts in seconds (Admin only).")
@app_commands.describe(
    seconds="Primary model Time-To-First-Token (TTFT) timeout in seconds (1.0 - 300.0).",
    fallback_seconds="Optional fallback model timeout in seconds (1.0 - 300.0)."
)
@app_commands.default_permissions(administrator=True)
async def timeout_command(interaction: discord.Interaction, seconds: float, fallback_seconds: Optional[float] = None):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    if seconds < 1.0 or seconds > 300.0:
        await interaction.response.send_message("❌ Timeout must be between 1.0 and 300.0 seconds.", ephemeral=True)
        return

    bot = interaction.client
    bot.gemini_timeout = round(seconds, 1)
    msg = f"✅ Gemini primary TTFT timeout updated to **{bot.gemini_timeout}s**."

    if fallback_seconds is not None:
        if fallback_seconds < 1.0 or fallback_seconds > 300.0:
            await interaction.response.send_message("❌ Fallback timeout must be between 1.0 and 300.0 seconds.", ephemeral=True)
            return
        bot.gemini_fallback_timeout = round(fallback_seconds, 1)
        msg += f" Fallback timeout updated to **{bot.gemini_fallback_timeout}s**."

    bot.save_settings()
    await interaction.response.send_message(msg, ephemeral=True)

@app_commands.command(name="fallbacktimeout", description="Set the Gemini fallback model request timeout in seconds (Admin only).")
@app_commands.describe(seconds="Timeout in seconds for the fallback Gemini model (1.0 - 300.0).")
@app_commands.default_permissions(administrator=True)
async def fallback_timeout_command(interaction: discord.Interaction, seconds: float):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    if seconds < 1.0 or seconds > 300.0:
        await interaction.response.send_message("❌ Timeout must be between 1.0 and 300.0 seconds.", ephemeral=True)
        return

    bot = interaction.client
    bot.gemini_fallback_timeout = round(seconds, 1)
    bot.save_settings()
    await interaction.response.send_message(f"✅ Gemini fallback timeout updated to **{bot.gemini_fallback_timeout}s**.", ephemeral=True)


@app_commands.command(name="imagemodel", description="Change the Gemini image generation/editing model (Admin only).")
@app_commands.describe(name="Choose a preset image model or enter a custom model name.")
@app_commands.default_permissions(administrator=True)
async def image_model_command(interaction: discord.Interaction, name: str):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    model_name = name.strip()
    if not model_name:
        await interaction.response.send_message(f"Current Gemini image generation model: `{bot.gemini_image_model}`.", ephemeral=True)
        return

    bot.gemini_image_model = model_name
    bot.save_settings()
    await interaction.response.send_message(f"✅ Image generation model updated to **{model_name}**.", ephemeral=True)


@image_model_command.autocomplete('name')
async def image_model_command_autocomplete(interaction: discord.Interaction, current: str) -> List[app_commands.Choice[str]]:
    choices = [
        app_commands.Choice(name=m, value=m)
        for m in POPULAR_GEMINI_IMAGE_MODELS
        if current.lower() in m.lower()
    ]
    if current and not any(c.value == current for c in choices):
        choices.insert(0, app_commands.Choice(name=f"Custom: {current}", value=current))
    return choices[:25]


@app_commands.command(name="imagerole", description="Set or clear the role required for image generation/editing (Admin only).")
@app_commands.describe(
    role="Discord role allowed to generate/edit images (Server Admins are always allowed).",
    clear="Set to True to clear the role (restricting image generation to Admins only).",
)
@app_commands.default_permissions(administrator=True)
async def image_role_command(
    interaction: discord.Interaction,
    role: Optional[discord.Role] = None,
    clear: bool = False,
):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if clear:
        bot.image_gen_role_id = None
        bot.image_gen_role_name = None
        bot.save_settings()
        await interaction.response.send_message(
            "✅ Required image generation role cleared. Only server Administrators can generate/edit images.",
            ephemeral=True,
        )
        return

    if role is None:
        current_role = bot._get_image_role_display(getattr(interaction, "guild", None))
        await interaction.response.send_message(
            f"Current image generation permission setting: **{current_role}**.",
            ephemeral=True,
        )
        return

    bot.image_gen_role_id = role.id
    bot.image_gen_role_name = role.name
    bot.save_settings()
    await interaction.response.send_message(
        f"✅ Users with the **@{role.name}** role (or server Administrators) can now generate and edit images.",
        ephemeral=True,
    )


@app_commands.command(name="imagelimit", description="Set the per-user daily image generation limit (Admin only).")
@app_commands.describe(limit="Maximum successful image generations/edits per user per day (0 - 100).")
@app_commands.default_permissions(administrator=True)
async def image_limit_command(interaction: discord.Interaction, limit: int):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    if limit < 0 or limit > 100:
        await interaction.response.send_message("❌ Daily image limit must be between 0 and 100.", ephemeral=True)
        return

    bot = interaction.client
    bot.image_gen_daily_limit = limit
    bot.save_settings()
    if limit == 0:
        await interaction.response.send_message("✅ Daily image limit set to **0** (image generation disabled).", ephemeral=True)
    else:
        await interaction.response.send_message(
            f"✅ Daily image generation limit updated to **{limit}** per user per day (failed generations do not count).",
            ephemeral=True,
        )


@app_commands.command(name="imagethinking", description="Set the thinking level for image generation/editing (Admin only).")
@app_commands.describe(level="Thinking level for image generation models (default: minimal).")
@app_commands.choices(level=[
    app_commands.Choice(name="Minimal (Default - Fast)", value="minimal"),
    app_commands.Choice(name="Medium (Balanced)", value="medium"),
    app_commands.Choice(name="High (Complex layouts)", value="high"),
])
@app_commands.default_permissions(administrator=True)
async def image_thinking_command(interaction: discord.Interaction, level: app_commands.Choice[str]):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    selected = normalize_image_thinking_level(level.value if hasattr(level, "value") else level)
    bot.image_gen_thinking_level = selected
    bot.save_settings()
    await interaction.response.send_message(
        f"✅ Image generation thinking level updated to **{selected}**.",
        ephemeral=True,
    )


@app_commands.command(name="imagine", description="Generate or edit an image (requires allowed role or Admin).")
@app_commands.describe(
    prompt="Describe the image to generate or the edits/combination to apply.",
    transparent="Generate a transparent / partially transparent RGBA PNG (Nano Banana 3).",
    image="Optional first input image to edit or combine.",
    image2="Optional second input image to combine (at most 2 input images).",
)
async def imagine_command(
    interaction: discord.Interaction,
    prompt: str,
    transparent: bool = False,
    image: Optional[discord.Attachment] = None,
    image2: Optional[discord.Attachment] = None,
):
    bot = interaction.client

    # Early checks before deferring publicly so denials/quota errors can be clean ephemeral replies
    allowed, deny_reason = bot.can_user_generate_images(interaction.user, getattr(interaction, "guild", None))
    if not allowed:
        await interaction.response.send_message(deny_reason, ephemeral=True)
        return

    if bot.image_gen_daily_limit <= 0:
        await interaction.response.send_message("🚫 Image generation is currently disabled (daily limit is set to 0).", ephemeral=True)
        return

    user_id = getattr(interaction.user, "id", None)
    if user_id in bot._active_image_gen_users:
        await interaction.response.send_message(
            "⏳ You already have an image generation or edit in progress. Please wait for it to finish before starting another one.",
            ephemeral=True,
        )
        return

    used_today = bot.get_user_daily_image_usage(user_id) if user_id is not None else 0
    if used_today >= bot.image_gen_daily_limit:
        await interaction.response.send_message(
            f"🚫 You have reached your daily image generation limit (**{used_today}/{bot.image_gen_daily_limit}**). Your quota resets tomorrow.",
            ephemeral=True,
        )
        return

    attachments_in = [att for att in (image, image2) if att is not None]
    for att in attachments_in:
        if not _is_image_attachment(att):
            await interaction.response.send_message(
                "⚠️ One of the attached files is not a supported image format (PNG, JPEG, WEBP, or GIF).",
                ephemeral=True,
            )
            return

    await interaction.response.defer(thinking=True)

    async def _resolve_attachments():
        resolved_list: List[Dict[str, Any]] = []
        for att in attachments_in:
            if getattr(att, "size", 0) and att.size > MAX_IMAGE_SIZE:
                return [], "⚠️ An attached image exceeds the 20MB maximum file size."
            fetched = await _fetch_image_from_attachment(att)
            if not fetched:
                return [], "⚠️ Could not read one of the attached images."
            resolved_list.append(fetched)
        if prompt_requests_pfp_edit(prompt):
            pfp_imgs, pfp_err = await bot._fetch_pfp_images_for_prompt(
                prompt=prompt,
                author=interaction.user,
                mentions=None,
                referenced_message=None,
                guild=getattr(interaction, "guild", None),
                existing_count=len(resolved_list),
            )
            if pfp_err:
                return [], pfp_err
            resolved_list.extend(pfp_imgs)
        return resolved_list, None

    async def _deliver_interaction_image(caption_text: str, img_bytes: bytes, out_filename: str) -> bool:
        try:
            await interaction.followup.send(
                content=caption_text,
                file=discord.File(io.BytesIO(img_bytes), filename=out_filename),
            )
            return True
        except Exception as send_err:
            print(f"Error sending /imagine result: {send_err}")
            return False

    ok, err_msg = await bot._run_image_generation_request(
        user=interaction.user,
        guild=getattr(interaction, "guild", None),
        prompt=prompt,
        transparent_background=bool(transparent),
        deliver_callback=_deliver_interaction_image,
        input_image_resolver=_resolve_attachments,
    )
    if not ok and err_msg:
        await interaction.followup.send(content=err_msg, ephemeral=True)

@app_commands.command(name="videomode", description="Set how the bot processes video inputs (Admin only).")
@app_commands.describe(mode="Video processing mode (full static video is never used).")
@app_commands.choices(mode=[
    app_commands.Choice(name="Agentic Mode (Default - Smart Video)", value=VIDEO_MODE_AGENTIC),
    app_commands.Choice(name="Audio Only (Cost Saver)", value=VIDEO_MODE_AUDIO_ONLY),
    app_commands.Choice(name="Transcript Only (Ultra Cost Saver)", value=VIDEO_MODE_TRANSCRIPT_ONLY),
    app_commands.Choice(name="Off (Disabled)", value=VIDEO_MODE_OFF),
])
@app_commands.default_permissions(administrator=True)
async def video_mode_command(interaction: discord.Interaction, mode: app_commands.Choice[str]):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    raw_val = mode.value if hasattr(mode, "value") else mode
    selected = normalize_video_mode(raw_val)
    bot.video_processing_mode = selected
    bot.save_settings()

    effective_model = bot.get_effective_media_model()
    msg = f"✅ Video processing mode updated to **{format_video_mode(selected)}** (`{selected}`)."
    if selected == VIDEO_MODE_AGENTIC and not model_supports_agentic_video(effective_model):
        msg += (
            f"\n⚠️ Note: Active media model `{effective_model}` does **not** support Agentic Video Mode. "
            "When a video is sent, users will be prompted to use **Transcript Only** or **Audio Only** (or switch with `/videomodel` to a supported model like `gemini-4-hydrogen` / `gemini-3.5-flash-lite`)."
        )
    elif selected == VIDEO_MODE_TRANSCRIPT_ONLY:
        msg += "\nOnly the video transcript (`contentLayers: [\"TRANSCRIPT\"]`) will be processed, billed as text tokens. Timestamp clipping is also supported."
    elif selected == VIDEO_MODE_OFF:
        msg += "\nVideo inputs will be skipped/rejected. Standalone audio files remain available."
    await interaction.response.send_message(msg, ephemeral=True)


@app_commands.command(name="videomodel", description="View or set a dedicated Gemini model override for audio/video requests (Admin only).")
@app_commands.describe(model="Gemini model for audio/video (use 'default' to follow /model).")
@app_commands.default_permissions(administrator=True)
async def video_model_command(interaction: discord.Interaction, model: Optional[str] = None):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if model is None or not model.strip():
        eff = bot.get_effective_media_model()
        agentic_flag = "✅" if model_supports_agentic_video(eff) else "❌"
        override_note = f"override: `{bot.gemini_video_model}`" if bot.gemini_video_model else f"default (follows `/model`: `{bot.gemini_model}`)"
        await interaction.response.send_message(
            f"Current audio/video model: **`{eff}`** ({override_note})\n"
            f"- Agentic Video support: {agentic_flag}\n"
            f"-# Use `/videomodel default` to follow the active chat model.",
            ephemeral=True,
        )
        return

    clean = model.strip()
    if clean.lower() in ("default", "auto", "clear", "none"):
        bot.gemini_video_model = None
        bot.save_settings()
        eff = bot.get_effective_media_model()
        agentic_flag = "✅" if model_supports_agentic_video(eff) else "❌"
        await interaction.response.send_message(
            f"✅ Dedicated audio/video model cleared. Now following active `/model` (`{eff}`, Agentic: {agentic_flag}).",
            ephemeral=True,
        )
        return

    bot.gemini_video_model = clean
    bot.save_settings()
    agentic_flag = "✅" if model_supports_agentic_video(clean) else "❌"
    msg = (
        f"✅ Dedicated audio/video model set to **`{clean}`** (Agentic Video support: {agentic_flag}).\n"
        f"-# Regular chat messages continue using `{bot.gemini_model}`."
    )
    if bot.video_processing_mode == VIDEO_MODE_AGENTIC and not model_supports_agentic_video(clean):
        msg += (
            f"\n⚠️ Note: `{clean}` does **not** support Agentic Video Mode. "
            "Users will be prompted to use **Transcript Only** or **Audio Only** unless you switch `/videomode`."
        )
    await interaction.response.send_message(msg, ephemeral=True)


@video_model_command.autocomplete("model")
async def video_model_autocomplete(interaction: discord.Interaction, current: str) -> List[app_commands.Choice[str]]:
    needle = (current or "").lower()
    candidates = ["default"] + list(POPULAR_GEMINI_VIDEO_MODELS)
    choices: List[app_commands.Choice[str]] = []
    for name in candidates:
        if needle in name.lower():
            label = "default (follow /model)" if name == "default" else name
            choices.append(app_commands.Choice(name=label, value=name))
    return choices[:25]


@app_commands.command(name="videoduration", description="View or set maximum duration limits for local videos, external videos, and audio (Admin only).")
@app_commands.describe(
    local_seconds="Max duration for uploaded/direct videos in seconds (10 - 3600).",
    external_seconds="Max duration for YouTube videos in seconds (10 - 7200).",
    audio_seconds="Max total duration for audio clips/voice messages in seconds (10 - 3600).",
)
@app_commands.default_permissions(administrator=True)
async def video_duration_command(
    interaction: discord.Interaction,
    local_seconds: Optional[int] = None,
    external_seconds: Optional[int] = None,
    audio_seconds: Optional[int] = None,
):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if local_seconds is None and external_seconds is None and audio_seconds is None:
        await interaction.response.send_message(
            f"Current max media durations:\n"
            f"- Local/direct videos: `{format_duration(bot.video_local_max_duration)}` (`{bot.video_local_max_duration}s`)\n"
            f"- External (YouTube) videos: `{format_duration(bot.video_external_max_duration)}` (`{bot.video_external_max_duration}s`)\n"
            f"- Audio clips (total/request): `{format_duration(bot.audio_max_duration)}` (`{bot.audio_max_duration}s`)",
            ephemeral=True,
        )
        return

    updates: List[str] = []
    if local_seconds is not None:
        if local_seconds < 10 or local_seconds > 3600:
            await interaction.response.send_message("❌ `local_seconds` must be between 10 and 3600.", ephemeral=True)
            return
        bot.video_local_max_duration = local_seconds
        updates.append(f"Local videos: `{format_duration(local_seconds)}` (`{local_seconds}s`)")

    if external_seconds is not None:
        if external_seconds < 10 or external_seconds > 7200:
            await interaction.response.send_message("❌ `external_seconds` must be between 10 and 7200.", ephemeral=True)
            return
        bot.video_external_max_duration = external_seconds
        updates.append(f"External (YouTube) videos: `{format_duration(external_seconds)}` (`{external_seconds}s`)")

    if audio_seconds is not None:
        if audio_seconds < 10 or audio_seconds > 3600:
            await interaction.response.send_message("❌ `audio_seconds` must be between 10 and 3600.", ephemeral=True)
            return
        bot.audio_max_duration = audio_seconds
        updates.append(f"Audio clips: `{format_duration(audio_seconds)}` (`{audio_seconds}s`)")

    bot.save_settings()
    await interaction.response.send_message(
        "✅ Media duration limits updated:\n" + "\n".join(f"- {u}" for u in updates),
        ephemeral=True,
    )


@app_commands.command(name="videolimit", description="View or set daily per-user video/audio limits and cooldown (Admin only).")
@app_commands.describe(
    video_daily="Max successful video requests per user per day (0 - 100; 0 disables).",
    audio_daily="Max successful audio requests per user per day (0 - 200; 0 disables).",
    cooldown_seconds="Per-user cooldown between audio/video requests in seconds (0 - 3600; 0 disables; Admins bypass).",
)
@app_commands.default_permissions(administrator=True)
async def video_limit_command(
    interaction: discord.Interaction,
    video_daily: Optional[int] = None,
    audio_daily: Optional[int] = None,
    cooldown_seconds: Optional[int] = None,
):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if video_daily is None and audio_daily is None and cooldown_seconds is None:
        await interaction.response.send_message(
            f"Current daily per-user limits & cooldown:\n"
            f"- Video: `{bot.video_daily_limit}/user`{' (disabled)' if bot.video_daily_limit == 0 else ''}\n"
            f"- Audio: `{bot.audio_daily_limit}/user`{' (disabled)' if bot.audio_daily_limit == 0 else ''}\n"
            f"- Cooldown: `{bot.video_cooldown_seconds}s`{' (disabled)' if bot.video_cooldown_seconds == 0 else ' (Admins bypass)'}\n"
            f"-# Failed attempts do not count toward quota or cooldown.",
            ephemeral=True,
        )
        return

    updates: List[str] = []
    if video_daily is not None:
        if video_daily < 0 or video_daily > 100:
            await interaction.response.send_message("❌ `video_daily` must be between 0 and 100.", ephemeral=True)
            return
        bot.video_daily_limit = video_daily
        updates.append(f"Video: `{video_daily}/user`{' (disabled)' if video_daily == 0 else ''}")

    if audio_daily is not None:
        if audio_daily < 0 or audio_daily > 200:
            await interaction.response.send_message("❌ `audio_daily` must be between 0 and 200.", ephemeral=True)
            return
        bot.audio_daily_limit = audio_daily
        updates.append(f"Audio: `{audio_daily}/user`{' (disabled)' if audio_daily == 0 else ''}")

    if cooldown_seconds is not None:
        if cooldown_seconds < 0 or cooldown_seconds > 3600:
            await interaction.response.send_message("❌ `cooldown_seconds` must be between 0 and 3600.", ephemeral=True)
            return
        bot.video_cooldown_seconds = cooldown_seconds
        updates.append(f"Cooldown: `{cooldown_seconds}s`{' (disabled)' if cooldown_seconds == 0 else ' (Admins bypass)'}")

    bot.save_settings()
    await interaction.response.send_message(
        "✅ Media limits updated (failed attempts do not count):\n" + "\n".join(f"- {u}" for u in updates),
        ephemeral=True,
    )


@app_commands.command(name="videorole", description="View, set, or clear the role required for audio/video processing (Admin only).")
@app_commands.describe(
    role="Role allowed to process audio and video (Admins always allowed).",
    clear="Set True to allow Everyone again.",
)
@app_commands.default_permissions(administrator=True)
async def video_role_command(
    interaction: discord.Interaction,
    role: Optional[discord.Role] = None,
    clear: bool = False,
):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if clear:
        bot.video_role_id = None
        bot.video_role_name = None
        bot.save_settings()
        await interaction.response.send_message(
            "✅ Audio/video role restriction cleared. Processing is now open to **Everyone**.",
            ephemeral=True,
        )
        return

    if role is None:
        current = bot._get_video_role_display(getattr(interaction, "guild", None))
        await interaction.response.send_message(
            f"Current audio/video access role: **{current}**\n"
            f"-# Pass `role` to restrict access, or `clear:True` to allow Everyone.",
            ephemeral=True,
        )
        return

    bot.video_role_id = role.id
    bot.video_role_name = role.name
    bot.save_settings()
    await interaction.response.send_message(
        f"✅ Audio/video processing is now restricted to **@{role.name}** (and server Administrators).",
        ephemeral=True,
    )


@app_commands.command(name="budget", description="View, configure, or reset daily/monthly API USD spend circuit breakers (Admin only).")
@app_commands.describe(
    daily_usd="Daily estimated spend cap in USD (0 - 1000; 0 disables).",
    monthly_usd="Monthly estimated spend cap in USD (0 - 10000; 0 disables).",
    reset="Set True to reset tracked daily and monthly spend counters to $0.00.",
)
@app_commands.default_permissions(administrator=True)
async def budget_command(
    interaction: discord.Interaction,
    daily_usd: Optional[float] = None,
    monthly_usd: Optional[float] = None,
    reset: bool = False,
):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    notes: List[str] = []

    if daily_usd is not None:
        if daily_usd < 0.0 or daily_usd > 1000.0:
            await interaction.response.send_message("❌ `daily_usd` must be between 0 and 1000.", ephemeral=True)
            return
        bot.daily_budget_usd = float(daily_usd)
        notes.append(f"Daily cap set to `{format_usd(bot.daily_budget_usd)}`" if bot.daily_budget_usd > 0 else "Daily cap disabled")

    if monthly_usd is not None:
        if monthly_usd < 0.0 or monthly_usd > 10000.0:
            await interaction.response.send_message("❌ `monthly_usd` must be between 0 and 10000.", ephemeral=True)
            return
        bot.monthly_budget_usd = float(monthly_usd)
        notes.append(f"Monthly cap set to `{format_usd(bot.monthly_budget_usd)}`" if bot.monthly_budget_usd > 0 else "Monthly cap disabled")

    if daily_usd is not None or monthly_usd is not None:
        bot.save_settings()

    if reset:
        bot.reset_spend_usage("all")
        notes.append("Spend counters reset to `$0.00`")

    status = bot.get_budget_status()
    daily_txt = (
        f"`{format_usd(status['daily_spent'])}` / `{format_usd(status['daily_limit'])}` ({status['daily_ratio'] * 100:.0f}%)"
        if status["daily_limit"] > 0
        else f"`{format_usd(status['daily_spent'])}` (unlimited)"
    )
    monthly_txt = (
        f"`{format_usd(status['monthly_spent'])}` / `{format_usd(status['monthly_limit'])}` ({status['monthly_ratio'] * 100:.0f}%)"
        if status["monthly_limit"] > 0
        else f"`{format_usd(status['monthly_spent'])}` (unlimited)"
    )
    if status["is_exceeded"]:
        state_txt = "🔴 Paused (`>= 100%` — audio/video blocked)"
    elif status["is_warning"]:
        state_txt = "🟡 Saver Mode (`>= 75%` — agentic downgraded to `audio_only`)"
    else:
        state_txt = "🟢 Normal"

    header = ("✅ " + "; ".join(notes) + ".\n\n") if notes else ""
    await interaction.response.send_message(
        f"{header}**API Spend Budget Status** ({state_txt})\n"
        f"- Daily: {daily_txt}\n"
        f"- Monthly: {monthly_txt}\n"
        f"-# At 75%, `agentic` video auto-downgrades to `audio_only`. At 100%, audio/video requests pause.",
        ephemeral=True,
    )


@app_commands.command(name="videocache", description="View or clear the cross-user/channel media summary cache (Admin only).")
@app_commands.describe(clear="Set True to clear all cached video/audio summaries.")
@app_commands.default_permissions(administrator=True)
async def video_cache_command(interaction: discord.Interaction, clear: bool = False):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if clear:
        removed = bot.clear_media_cache()
        await interaction.response.send_message(
            f"✅ Cleared **{removed}** cached media summary {'entry' if removed == 1 else 'entries'}.",
            ephemeral=True,
        )
        return

    ttl_hours = (getattr(bot, "media_cache_ttl", DEFAULT_MEDIA_CACHE_TTL_SECONDS) or 0) / 3600.0
    count = len(getattr(bot, "_media_cache", {}) or {})
    await interaction.response.send_message(
        f"Media summary cache status:\n"
        f"- Cached entries: `{count}` / `{MAX_MEDIA_CACHE_ENTRIES}`\n"
        f"- Entry TTL: `{ttl_hours:g}h`\n"
        f"-# Clipped sub-window requests are not stored in the full-video cache. Pass `clear:True` to wipe.",
        ephemeral=True,
    )


@app_commands.command(name="longoutput", description="View or set the character limit for attaching long replies as .md/code files (Admin only).")
@app_commands.describe(threshold="Character count above which replies attach as a file (500 - 20000; 0 disables).")
@app_commands.default_permissions(administrator=True)
async def long_output_command(interaction: discord.Interaction, threshold: Optional[int] = None):
    if interaction.guild and not interaction.user.guild_permissions.administrator:
        await interaction.response.send_message("❌ You do not have permission to use this command (Administrator required).", ephemeral=True)
        return

    bot = interaction.client
    if threshold is None:
        curr = getattr(bot, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_FILE_THRESHOLD)
        if curr > 0:
            await interaction.response.send_message(
                f"Current long-output attachment threshold: **`>{curr:,}` characters** (attaches `.md` by default, native code/data files for standalone code blocks, or `.txt` when explicitly requested; also triggers for file-oriented tasks like programs/transcripts).\n"
                f"-# Pass `threshold:0` to disable file attachments and split replies into multiple messages instead.",
                ephemeral=True,
            )
        else:
            await interaction.response.send_message(
                "Long-output file attachments are currently **disabled** (`0`). Long replies are split across multiple messages.",
                ephemeral=True,
            )
        return

    if threshold != 0 and (threshold < 500 or threshold > 20000):
        await interaction.response.send_message(
            "❌ `threshold` must be `0` (to disable) or between `500` and `20000` characters.",
            ephemeral=True,
        )
        return

    bot.long_response_file_threshold = threshold
    bot.save_settings()
    if threshold == 0:
        await interaction.response.send_message(
            "✅ Long-output file attachments **disabled**. Replies over 2,000 characters will be split across messages.",
            ephemeral=True,
        )
    else:
        await interaction.response.send_message(
            f"✅ Replies exceeding **`{threshold:,}` characters** (or file-oriented tasks like programs/transcripts) will now be attached as a `.md`/code file with a short inline preview.",
            ephemeral=True,
        )


@app_commands.command(name="settings", description="Opens an interactive settings menu to view and configure bot options.")
@app_commands.describe(category="Optional settings tab to open directly.")
@app_commands.choices(category=[
    app_commands.Choice(name=label, value=value)
    for label, value in SETTINGS_CATEGORY_CHOICES
])
async def settings_command(
    interaction: discord.Interaction,
    category: Optional[app_commands.Choice[str]] = None,
):
    bot = interaction.client
    raw_cat = category.value if hasattr(category, "value") else category
    menu = SettingsMenuView(
        bot=bot,
        owner_id=getattr(getattr(interaction, "user", None), "id", 0),
        guild=getattr(interaction, "guild", None),
        initial_category=normalize_settings_category(raw_cat),
        is_admin=is_interaction_admin(interaction),
        origin_interaction=interaction,
        popular_models=POPULAR_GEMINI_MODELS,
        popular_image_models=POPULAR_GEMINI_IMAGE_MODELS,
        popular_video_models=POPULAR_GEMINI_VIDEO_MODELS,
    )
    embed, view = menu.render()
    await interaction.response.send_message(embed=embed, view=view, ephemeral=True)


@app_commands.command(name="help", description="Shows the list of available commands.")
async def help_command(interaction: discord.Interaction):
    embed = discord.Embed(title="Bot Commands", description="Here are the available slash commands:", color=discord.Color.green())
    embed.add_field(name="/settings [category]", value="Opens an interactive settings menu (dropdowns, role pickers, buttons & modals) to browse and configure bot options.", inline=False)
    embed.add_field(name="/provider [LM Studio|Gemini]", value="Switches the active LLM provider (Admin only). Alias: `/source`.", inline=False)
    embed.add_field(name="/model [name]", value="Changes the active model name (Admin only).", inline=False)
    embed.add_field(name="/decisionmodel [name]", value=f"Changes the Gemini decision routing model (Admin only). Default: `{DEFAULT_DECISION_MODEL}`.", inline=False)
    embed.add_field(name="/fallbackmodel [name]", value="Changes the Gemini fallback model (Admin only). Default: `gemini-2.5-flash-lite`.", inline=False)
    embed.add_field(name="/imagemodel [name]", value=f"Changes the Gemini image generation/editing model (Admin only). Default: `{DEFAULT_GEMINI_IMAGE_MODEL}`.", inline=False)
    embed.add_field(name="/imagerole [role] [clear]", value="Sets or clears the required role for image generation/editing (Admin only).", inline=False)
    embed.add_field(name="/imagelimit [0-100]", value="Sets the per-user daily image generation limit (Admin only). Failed attempts don't count.", inline=False)
    embed.add_field(name="/imagethinking [minimal|medium|high]", value="Sets the thinking level for image generation (Admin only). Default: `minimal`.", inline=False)
    embed.add_field(name="/imagine [prompt] [transparent] [image] [image2]", value="Generates, edits, or combines images (1K max, optional transparent PNG, up to 2 input images).", inline=False)
    embed.add_field(name="/videomode, /videomodel, /videoduration, /videocache", value="Admin controls for video mode (`agentic` / `audio_only` / `transcript_only` / `off`; decision model may auto-downgrade), dedicated media model, max durations (clipping supported), and summary cache.", inline=False)
    embed.add_field(name="/videolimit, /videorole, /budget", value="Admin controls for daily A/V quotas & cooldown, optional role restriction, and daily/monthly USD spend circuit breakers.", inline=False)
    embed.add_field(name="/longoutput [chars]", value="Sets character threshold for attaching long replies (and file-oriented tasks) as `.md`/code files (Admin only; default `4000`, `0` disables).", inline=False)
    embed.add_field(name="/timeout, /fallbacktimeout", value="Sets primary TTFT and fallback Gemini timeouts in seconds (Admin only).", inline=False)
    embed.add_field(name="/temp [0.0 - 2.0]", value="Sets the model temperature between 0.0 and 2.0 (Admin only). Default is 0.7.", inline=False)
    embed.add_field(name="/setprompt [name|custom]", value="Sets the bot's system prompt. This disables random mode.", inline=False)
    embed.add_field(name="/info", value="Displays details about the last response generated and active configuration.", inline=False)
    embed.add_field(name="/cost", value="Shows the estimated API cost breakdown for the last generated response.", inline=False)
    embed.add_field(name="/random [True|False]", value="Toggles using a random prompt for each reply.", inline=False)
    embed.add_field(name="/think [True|False]", value="Toggles whether the bot shows its thought process (LM Studio only).", inline=False)
    embed.add_field(name="/grounding [mode]", value="Sets web grounding mode: Google Built-in, Bot Web Search (DuckDuckGo + Jina), or Off.", inline=False)
    embed.add_field(name="/listprompts, /reloadprompts", value="Lists preset prompts or reloads prompts and profile pictures from prompts.json.", inline=False)
    embed.add_field(name="/clearhistory", value="Clears the conversation history for this channel.", inline=False)
    embed.add_field(name="/help", value="Shows this help message.", inline=False)
    embed.add_field(name="Mention the bot (@BotName)", value="Ask a question, share images/audio/video/YouTube clips, or ask to generate/edit an image.", inline=False)
    await interaction.response.send_message(embed=embed, ephemeral=True)

@app_commands.command(name="clearhistory", description="Clears the conversation history for this channel.")
async def clear_history(interaction: discord.Interaction):
    bot = interaction.client
    channel_id = interaction.channel_id
    had_history = channel_id in bot.message_history
    if had_history:
        bot.message_history[channel_id] = []
    if hasattr(bot, "_processed_media_history"):
        had_media = bot._processed_media_history.pop(channel_id, None) is not None
    else:
        had_media = False
    if had_history or had_media:
        await interaction.response.send_message("Conversation history for this channel has been cleared.", ephemeral=True)
    else:
        await interaction.response.send_message("There is no history to clear for this channel.", ephemeral=True)

async def setup(bot: commands.Bot):
    """Adds the slash commands to the bot's command tree."""
    bot.tree.add_command(settings_command)
    bot.tree.add_command(provider_command)
    bot.tree.add_command(source_command)
    bot.tree.add_command(model_command)
    bot.tree.add_command(decision_model_command)
    bot.tree.add_command(fallback_model_command)
    bot.tree.add_command(image_model_command)
    bot.tree.add_command(image_role_command)
    bot.tree.add_command(image_limit_command)
    bot.tree.add_command(image_thinking_command)
    bot.tree.add_command(imagine_command)
    bot.tree.add_command(video_mode_command)
    bot.tree.add_command(video_model_command)
    bot.tree.add_command(video_duration_command)
    bot.tree.add_command(video_limit_command)
    bot.tree.add_command(video_role_command)
    bot.tree.add_command(budget_command)
    bot.tree.add_command(video_cache_command)
    bot.tree.add_command(long_output_command)
    bot.tree.add_command(timeout_command)
    bot.tree.add_command(fallback_timeout_command)
    bot.tree.add_command(temp_command)
    bot.tree.add_command(setprompt)
    bot.tree.add_command(info_command)
    bot.tree.add_command(cost_command)
    bot.tree.add_command(list_prompts)
    bot.tree.add_command(reload_prompts_command)
    bot.tree.add_command(help_command)
    bot.tree.add_command(random_command)
    bot.tree.add_command(think_command)
    bot.tree.add_command(grounding_command)
    bot.tree.add_command(clear_history)


