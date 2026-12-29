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
)
from llm_client_gemini import (
    generate_gemini_image,
    DEFAULT_GEMINI_IMAGE_MODEL,
    MAX_IMAGE_GENERATION_SIZE,
    MAX_IMAGE_GENERATION_INPUT_IMAGES,
    DEFAULT_IMAGE_THINKING_LEVEL,
    VALID_IMAGE_THINKING_LEVELS,
    normalize_image_thinking_level,
)
from search_agent import consolidate_source_citations
from pricing import build_api_call_record, format_usd, summarize_request_cost
from datetime import datetime, timezone
import io
import json
import inspect
from typing import List, Dict, Optional, Any, Tuple, Set
import random
import re
import os
import aiohttp

# The maximum number of messages to keep in the history for each channel.
# This is set via the MAX_HISTORY environment variable.
MAX_HISTORY = int(os.getenv("MAX_HISTORY", 20))

SUPPORTED_IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp', '.gif')
MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20MB limit
MAX_IMAGES = 5
MAX_EMBED_TEXT_CHARS = 6000
EMBED_UNFURL_WAIT_TIMEOUT = 2.0
EMBED_UNFURL_FALLBACK_DELAY = 0.8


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


async def _extract_images_from_source(
    attachments: Optional[List[Any]],
    embeds: Optional[List[Any]],
    content: Optional[str],
    seen_urls: set,
    current_images: List[Dict[str, Any]],
    max_images: int = MAX_IMAGES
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
            urls_to_try: List[str] = []
            for key in ("image", "thumbnail", "video"):
                media_obj = _get_attr_or_key(embed, key)
                if media_obj is None:
                    continue
                proxy_url = _get_attr_or_key(media_obj, "proxy_url")
                direct_url = _get_attr_or_key(media_obj, "url")
                if isinstance(proxy_url, str) and proxy_url:
                    urls_to_try.append(proxy_url)
                if isinstance(direct_url, str) and direct_url and direct_url != proxy_url:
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
            )

    return images


def _inspect_source_media(
    attachments: Any,
    embeds: Any,
    content: Any
) -> Dict[str, Any]:
    """Inspects attachments, embeds, and content URLs without downloading any media."""
    image_attachments: List[str] = []
    embed_descriptions: List[str] = []
    urls: List[str] = []
    seen_urls: Set[str] = set()

    if isinstance(attachments, (list, tuple)):
        for att in attachments:
            if isinstance(att, dict):
                ct = att.get("content_type") or ""
                fn = att.get("filename") or ""
                size = att.get("size") or 0
            else:
                ct = getattr(att, "content_type", "")
                fn = getattr(att, "filename", "")
                size = getattr(att, "size", 0)
            ct = ct if isinstance(ct, str) else ""
            fn = fn if isinstance(fn, str) else ""
            is_img = ct.startswith("image/") or fn.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
            size_ok = not isinstance(size, (int, float)) or size <= MAX_IMAGE_SIZE
            if is_img and size_ok:
                label = fn or "image"
                if ct:
                    label = f"{label} ({ct})"
                image_attachments.append(label)

    if isinstance(embeds, (list, tuple)):
        for emb in embeds:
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
            if has_media:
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
            if clean_u and clean_u not in seen_urls:
                seen_urls.add(clean_u)
                urls.append(clean_u)

    return {
        "image_attachments": image_attachments,
        "embeds": embed_descriptions,
        "urls": urls,
    }


def _inspect_message_media(msg: Any, extra_embeds: Optional[List[Any]] = None) -> Dict[str, Any]:
    """
    Collects lightweight metadata about potential images/media in a Discord message
    (attachments, embeds, URLs, and forwarded snapshots) without network downloads.
    """
    if msg is None:
        return {
            "image_attachments": [],
            "embeds": [],
            "urls": [],
            "snapshot_media": {"has_media": False, "attachments": 0, "embeds": 0, "urls": 0},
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
    snap_emb_count = 0
    snap_url_count = 0
    for snapshot in _get_message_snapshots(msg):
        s_cnt, s_att, s_emb = _unpack_snapshot(snapshot)
        snap_info = _inspect_source_media(s_att, s_emb, s_cnt)
        snap_att_count += len(snap_info["image_attachments"])
        snap_emb_count += len(snap_info["embeds"])
        snap_url_count += len(snap_info["urls"])

    snap_has_media = (snap_att_count + snap_emb_count + snap_url_count) > 0
    has_media = bool(
        direct["image_attachments"]
        or direct["embeds"]
        or direct["urls"]
        or snap_has_media
    )

    return {
        "image_attachments": direct["image_attachments"],
        "embeds": direct["embeds"],
        "urls": direct["urls"],
        "snapshot_media": {
            "has_media": snap_has_media,
            "attachments": snap_att_count,
            "embeds": snap_emb_count,
            "urls": snap_url_count,
        },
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
        self.gemini_timeout = float(self.settings.get("gemini_timeout", self.settings.get("timeout", os.getenv("GEMINI_TIMEOUT", 5.0))))
        self.gemini_fallback_timeout = float(self.settings.get("gemini_fallback_timeout", self.settings.get("fallback_timeout", os.getenv("GEMINI_FALLBACK_TIMEOUT", 30.0))))
        self.run_in_background = self.settings.get("run_in_background", os.getenv("RUN_IN_BACKGROUND", "false").lower() == "true")
        self.max_history = int(self.settings.get("max_history", os.getenv("MAX_HISTORY", 15)))
        self.temperature = float(self.settings.get("temperature", 0.7))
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
    ) -> bool:
        """Sends a response via webhook with optional custom avatar, username, and file attachment. Returns True if successful."""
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
                    await target_wh.send(content=part, **send_kwargs)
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
            "gemini_timeout": self.gemini_timeout,
            "gemini_fallback_timeout": self.gemini_fallback_timeout,
            "enable_members_intent": self.enable_members_intent,
            "run_in_background": self.run_in_background,
            "max_history": self.max_history,
            "temperature": self.temperature
        }
        try:
            with open("settings.json", "w") as f:
                json.dump(settings, f, indent=4)
            print("Settings saved to settings.json")
        except Exception as e:
            print(f"Error saving settings: {e}")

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
                                # Strip footer subtexts from bot responses (e.g., -# System prompt: ... or -# Fallback model used: ...)
                                clean_ref_content = re.sub(r'(?m)^-#\s*(?:System prompt|Fallback model used):.*$', '', clean_ref_content).strip()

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

                media_context = {
                    "has_any_media_candidates": bool(curr_media_info["has_media"] or ref_media_info["has_media"]),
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

                channel_id = message.channel.id
                if channel_id not in self.message_history:
                    self.message_history[channel_id] = []
                history = self.message_history[channel_id]

                routing_decision = await decide_message_routing(
                    prompt=decision_prompt,
                    history=history,
                    media_context=media_context,
                    allow_web_search=self.grounding_enabled,
                    allow_image_generation=True,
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

                if routing_decision is not None:
                    should_process_images = bool(
                        routing_decision.needs_image_processing and media_context["has_any_media_candidates"]
                    )
                    # Safety guard: if user sent a bare mention with image attachments, media embeds, or replied media, always process images
                    if not raw_prompt and not forwarded_caption and (
                        curr_media_info["image_attachments"]
                        or curr_media_info["embeds"]
                        or curr_media_info["snapshot_media"]["has_media"]
                        or ref_media_info["has_media"]
                    ):
                        should_process_images = True
                else:
                    should_process_images = bool(media_context["has_any_media_candidates"])

                images: List[Dict[str, Any]] = []
                ref_images: List[Dict[str, Any]] = []
                is_only_media_link = False
                prompt = raw_prompt

                if should_process_images:
                    await status_msg.edit(content="🖼️ **Processing image(s)...** Please wait, image analysis can take a moment.")

                    if referenced_message is not None and ref_media_info["has_media"]:
                        ref_images = await _extract_images_from_message(referenced_message)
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
                    current_images = await _extract_images_from_message(message, extra_embeds=extra_curr_embeds)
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

                # Assemble final prompt with reply context, forwarded caption, and embedded text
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

                if user_question:
                    prompt_parts.append(user_question)
                elif curr_embed_text or ref_embed_text:
                    default_embed_instruction = (
                        "Describe the image and respond to or summarize the embedded content above."
                        if images
                        else "Respond to or summarize the embedded content above."
                    )
                    prompt_parts.append(default_embed_instruction)
                elif forwarded_caption:
                    prompt_parts.append("Describe this image and comment on the forwarded message.")

                prompt = "\n\n".join(prompt_parts)

                if not prompt and not images:
                    await status_msg.edit(content="You mentioned me, but didn't ask anything or provide an image! How can I help?")
                    return
                elif not prompt and images:
                    prompt = "Describe this image in detail and tell me what you observe."

                # Check final assembled prompt for banned words
                if self.contains_banned_word(prompt):
                    await status_msg.edit(content="I'm sorry, but your message contains inappropriate language and cannot be processed.")
                    print(f"Rejected prompt from {message.author.name} due to banned word.")
                    return

                # Update status with image count details if images were extracted
                if images:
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
                image_log = f" [with {len(images)} image(s)]" if images else ""
                print(f"Received prompt from {message.author.name}: '{prompt_log}'{image_log}")
                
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

                resp_metadata = {}
                llm_response = await get_llm_response(
                    prompt,
                    current_system_prompt,
                    thinking_enabled=self.thinking_enabled,
                    history=history,
                    grounding=self.grounding_mode,
                    status_callback=update_status,
                    provider=self.llm_provider,
                    model=self.gemini_model if self.llm_provider == "GEMINI" else None,
                    images=images if images else None,
                    metadata=resp_metadata,
                    temperature=self.temperature,
                    fallback_model=self.gemini_fallback_model if self.llm_provider == "GEMINI" else None,
                    timeout=self.gemini_timeout if self.llm_provider == "GEMINI" else None,
                    fallback_timeout=self.gemini_fallback_timeout if self.llm_provider == "GEMINI" else None,
                    routing_decision=routing_decision
                )

                if llm_response:
                    api_calls = [
                        dict(c)
                        for c in (resp_metadata.get("api_calls") or [])
                        if isinstance(c, dict)
                    ]
                    dec_records = getattr(routing_decision, "usage_records", None) if routing_decision is not None else None
                    if dec_records and not any(c.get("stage") == "decision" for c in api_calls):
                        api_calls = [dict(c) for c in dec_records if isinstance(c, dict)] + api_calls
                    cost_summary = summarize_request_cost(api_calls)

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
                        "google_search_queries": resp_metadata.get("google_search_queries"),
                        "web_search_queries": resp_metadata.get("web_search_queries"),
                        "web_search_pages_read": resp_metadata.get("web_search_pages_read", 0),
                        "api_calls": api_calls,
                        "cost_summary": cost_summary,
                    }

                    # If this is an error reported from the LLM provider, show it directly without saving to history
                    if llm_response.startswith("⚠️"):
                        print(f"Reporting LLM error to user: {llm_response}")
                        await status_msg.edit(content=llm_response)
                        return

                    # Check AI's response for banned words
                    if self.contains_banned_word(llm_response):
                        await status_msg.edit(content="I'm sorry, the generated response contained inappropriate content and has been blocked.")
                        print("Blocked an AI response due to a banned word.")
                        return
                    
                    # Add the user's prompt and the AI's response to the history
                    history_prompt = prompt
                    if images:
                        history_prompt = f"{prompt}\n[Attached {len(images)} image(s)]"

                    history.append({"role": "user", "content": history_prompt})
                    history.append({"role": "assistant", "content": llm_response})
                    
                    # Keep the history to a manageable size
                    if len(history) > self.max_history * 2: # Each interaction is 2 messages
                        self.message_history[channel_id] = history[-(self.max_history * 2):]

                    # Append notice if system prompt was altered from default or random mode is on
                    discord_response = consolidate_source_citations(llm_response)
                    if (current_prompt_name and current_prompt_name.lower() != "default") or self.random_mode:
                        random_suffix = " (random)" if self.random_mode else ""
                        discord_response = f"{discord_response.rstrip()}\n-# System prompt: {current_prompt_name}{random_suffix}"

                    # Append notice if fallback model was used
                    if resp_metadata.get("fallback_used"):
                        used_fallback = resp_metadata.get("fallback_model") or self.gemini_fallback_model
                        fb_reason = resp_metadata.get("fallback_reason")
                        reason_suffix = f" ({fb_reason})" if fb_reason else ""
                        discord_response = f"{discord_response.rstrip()}\n-# Fallback model used: {used_fallback}{reason_suffix}"

                    # Determine profile picture and username for current prompt
                    profile = self.get_prompt_profile(current_prompt_name)
                    avatar_url = profile.get("avatar_url")
                    webhook_username = profile.get("username")

                    if not webhook_username and self.user:
                        webhook_username = self.user.display_name or self.user.name

                    if not avatar_url and self.user and hasattr(self.user, "display_avatar") and self.user.display_avatar:
                        avatar_url = self.user.display_avatar.url

                    sent_via_webhook = await self.send_via_webhook(
                        channel=message.channel,
                        content=discord_response,
                        username=webhook_username,
                        avatar_url=avatar_url,
                        prompt_name=current_prompt_name
                    )

                    if sent_via_webhook:
                        if status_msg:
                            try:
                                await status_msg.delete()
                            except Exception:
                                pass
                    else:
                        if status_msg:
                            if len(discord_response) > 2000:
                                parts = chunk_discord_message(discord_response, max_len=2000)
                                await status_msg.edit(content=parts[0])
                                for part in parts[1:]:
                                    await message.channel.send(part)
                            else:
                                await status_msg.edit(content=discord_response)
                        else:
                            if len(discord_response) > 2000:
                                parts = chunk_discord_message(discord_response, max_len=2000)
                                for part in parts:
                                    await message.channel.send(part)
                            else:
                                await message.channel.send(discord_response)
                else:
                    await status_msg.edit(content="⚠️ No response was received from the model.")
            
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
        dec_model = info.get("decision_model") or bot.gemini_decision_model
        if info.get("decision_fallback_used"):
            dec_fb_reason = info.get("decision_fallback_reason")
            dec_fb_suffix = f" *(fallback: {dec_fb_reason})*" if dec_fb_reason else " (fallback)"
        else:
            dec_fb_suffix = ""
        embed.add_field(name="🧭 Decision Model", value=f"`{dec_model}`{dec_fb_suffix}", inline=True)
        dec_ws = info.get("decision_web_search")
        dec_img = info.get("decision_image_processing")
        if dec_ws is not None or dec_img is not None:
            ws_label = "Yes" if dec_ws else "No"
            img_label = "Yes" if dec_img else "No"
            embed.add_field(name="🧭 Decision Routing", value=f"Search: **{ws_label}** | Images: **{img_label}**", inline=True)
        if provider_val == "GEMINI":
            fb_model = info.get("fallback_model") or bot.gemini_fallback_model
            embed.add_field(name="🛡️ Fallback Model", value=f"`{fb_model}`", inline=True)
            embed.add_field(name="🔄 Fallback Used", value=fallback_used_str, inline=True)
            embed.add_field(name="⏱️ Timeout", value=f"Primary TTFT: `{bot.gemini_timeout}s` | Fallback: `{bot.gemini_fallback_timeout}s`", inline=True)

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
        embed.add_field(name="🧭 Decision Model", value=f"`{bot.gemini_decision_model}`", inline=True)
        if provider_val == "GEMINI":
            embed.add_field(name="🛡️ Fallback Model", value=f"`{bot.gemini_fallback_model}`", inline=True)
            embed.add_field(name="🔄 Fallback Used", value="*N/A (No responses yet)*", inline=True)
            embed.add_field(name="⏱️ Timeout", value=f"Primary TTFT: `{bot.gemini_timeout}s` | Fallback: `{bot.gemini_fallback_timeout}s`", inline=True)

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

    is_img_gen = bool(info.get("image_generation_used") or summary["image_generation"]["used"])
    if is_img_gen:
        req_kind = "Image Edit" if info.get("image_generation_mode") == "edit" else "Image Generation"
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

    # 2. Input (Prompt & Images)
    inp = summary["input"]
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
    if inp["other_media_tokens"] > 0:
        inp_lines.append(f"Audio/Video Input: `{inp['other_media_tokens']:,}` tok — {format_usd(inp['other_media_cost'])}")
    if inp["cached_tokens"] > 0:
        inp_lines.append(f"Cached Input: `{inp['cached_tokens']:,}` tok — {format_usd(inp['cached_cost'])}")
    if inp["tool_use_tokens"] > 0:
        inp_lines.append(f"Tool-use Prompt: `{inp['tool_use_tokens']:,}` tok — {format_usd(inp['tool_use_cost'])}")
    inp_subtotal_str = format_usd(inp["total_cost"])
    if len(inp_lines) > 1:
        inp_lines.append(f"Subtotal: **{inp_subtotal_str}**")
    else:
        inp_lines[0] = inp_lines[0].replace(f"— {inp_subtotal_str}", f"— **{inp_subtotal_str}**")
    embed.add_field(name="📥 Input (Prompt & Images)", value="\n".join(inp_lines)[:1024], inline=False)

    # 3. Output Response
    out = summary["output"]
    out_lines = [f"Text Output: `{out['text_tokens']:,}` tok — {format_usd(out['text_cost'])}"]
    if out["thoughts_tokens"] > 0:
        out_lines.append(f"Thinking Output: `{out['thoughts_tokens']:,}` tok — {format_usd(out['thoughts_cost'])}")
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

@app_commands.command(name="help", description="Shows the list of available commands.")
async def help_command(interaction: discord.Interaction):
    embed = discord.Embed(title="Bot Commands", description="Here are the available slash commands:", color=discord.Color.green())
    embed.add_field(name="/provider [LM Studio|Gemini]", value="Switches the active LLM provider (Admin only). Alias: `/source`.", inline=False)
    embed.add_field(name="/model [name]", value="Changes the active model name (Admin only).", inline=False)
    embed.add_field(name="/decisionmodel [name]", value=f"Changes the Gemini decision routing model (Admin only). Default: `{DEFAULT_DECISION_MODEL}`.", inline=False)
    embed.add_field(name="/fallbackmodel [name]", value="Changes the Gemini fallback model (Admin only). Default: `gemini-2.5-flash-lite`.", inline=False)
    embed.add_field(name="/imagemodel [name]", value=f"Changes the Gemini image generation/editing model (Admin only). Default: `{DEFAULT_GEMINI_IMAGE_MODEL}`.", inline=False)
    embed.add_field(name="/imagerole [role] [clear]", value="Sets or clears the required role for image generation/editing (Admin only).", inline=False)
    embed.add_field(name="/imagelimit [0-100]", value="Sets the per-user daily image generation limit (Admin only). Failed attempts don't count.", inline=False)
    embed.add_field(name="/imagethinking [minimal|medium|high]", value="Sets the thinking level for image generation (Admin only). Default: `minimal`.", inline=False)
    embed.add_field(name="/imagine [prompt] [transparent] [image] [image2]", value="Generates, edits, or combines images (1K max, optional transparent PNG, up to 2 input images).", inline=False)
    embed.add_field(name="/timeout [seconds] [fallback_seconds]", value="Sets the primary TTFT and optional fallback Gemini timeouts in seconds (Admin only).", inline=False)
    embed.add_field(name="/fallbacktimeout [seconds]", value="Sets the fallback Gemini model timeout in seconds (Admin only).", inline=False)
    embed.add_field(name="/temp [0.0 - 2.0]", value="Sets the model temperature between 0.0 and 2.0 (Admin only). Default is 0.7.", inline=False)
    embed.add_field(name="/setprompt [name|custom]", value="Sets the bot's system prompt. This disables random mode.", inline=False)
    embed.add_field(name="/info", value="Displays details about the last response generated and active configuration.", inline=False)
    embed.add_field(name="/cost", value="Shows the estimated API cost breakdown for the last generated response.", inline=False)
    embed.add_field(name="/random [True|False]", value="Toggles using a random prompt for each reply.", inline=False)
    embed.add_field(name="/think [True|False]", value="Toggles whether the bot shows its thought process (LM Studio only).", inline=False)
    embed.add_field(name="/grounding [mode]", value="Sets web grounding mode: Google Built-in, Bot Web Search (DuckDuckGo + Jina), or Off.", inline=False)
    embed.add_field(name="/listprompts", value="Lists all available preset prompts.", inline=False)
    embed.add_field(name="/reloadprompts", value="Reloads system prompts and profile pictures from prompts.json.", inline=False)
    embed.add_field(name="/clearhistory", value="Clears the conversation history for this channel.", inline=False)
    embed.add_field(name="/help", value="Shows this help message.", inline=False)
    embed.add_field(name="Mention the bot (@BotName)", value="Ask a question, or ask to generate/edit an image (including transparent PNGs).", inline=False)
    await interaction.response.send_message(embed=embed, ephemeral=True)

@app_commands.command(name="clearhistory", description="Clears the conversation history for this channel.")
async def clear_history(interaction: discord.Interaction):
    bot = interaction.client
    channel_id = interaction.channel_id
    if channel_id in bot.message_history:
        bot.message_history[channel_id] = []
        await interaction.response.send_message("Conversation history for this channel has been cleared.", ephemeral=True)
    else:
        await interaction.response.send_message("There is no history to clear for this channel.", ephemeral=True)

async def setup(bot: commands.Bot):
    """Adds the slash commands to the bot's command tree."""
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


