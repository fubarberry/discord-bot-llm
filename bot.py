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
from decision_agent import decide_message_routing, RoutingDecision, DEFAULT_DECISION_MODEL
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
    if len(current_images) < max_images and embeds:
        for embed in embeds:
            urls_to_try = []
            if getattr(embed, "image", None):
                if getattr(embed.image, "proxy_url", None):
                    urls_to_try.append(embed.image.proxy_url)
                if getattr(embed.image, "url", None) and embed.image.url != embed.image.proxy_url:
                    urls_to_try.append(embed.image.url)
            if getattr(embed, "thumbnail", None):
                if getattr(embed.thumbnail, "proxy_url", None):
                    urls_to_try.append(embed.thumbnail.proxy_url)
                if getattr(embed.thumbnail, "url", None) and embed.thumbnail.url != embed.thumbnail.proxy_url:
                    urls_to_try.append(embed.thumbnail.url)
            if getattr(embed, "video", None):
                if getattr(embed.video, "proxy_url", None):
                    urls_to_try.append(embed.video.proxy_url)
                if getattr(embed.video, "url", None) and embed.video.url != embed.video.proxy_url:
                    urls_to_try.append(embed.video.url)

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


async def _extract_images_from_message(msg: discord.Message) -> List[Dict[str, Any]]:
    """Extracts images from message attachments, embeds, direct media URLs, and forwarded message snapshots."""
    images: List[Dict[str, Any]] = []
    seen_urls = set()

    # 1. Extract from the direct message
    await _extract_images_from_source(
        attachments=getattr(msg, "attachments", None),
        embeds=getattr(msg, "embeds", None),
        content=getattr(msg, "content", None),
        seen_urls=seen_urls,
        current_images=images,
        max_images=MAX_IMAGES,
    )

    # 2. Extract from forwarded message snapshots (Discord Message Forwarding)
    if len(images) < MAX_IMAGES:
        snapshots = getattr(msg, "message_snapshots", None) or getattr(msg, "snapshots", None) or []
        for snapshot in snapshots:
            if len(images) >= MAX_IMAGES:
                break
            snap_attachments = getattr(snapshot, "attachments", None)
            snap_embeds = getattr(snapshot, "embeds", None)
            snap_content = getattr(snapshot, "content", None)
            if isinstance(snapshot, dict):
                inner_msg = snapshot.get("message", snapshot)
                snap_attachments = snap_attachments or inner_msg.get("attachments")
                snap_embeds = snap_embeds or inner_msg.get("embeds")
                snap_content = snap_content or inner_msg.get("content")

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
            if isinstance(emb, dict):
                has_media = any(emb.get(k) for k in ("image", "thumbnail", "video"))
                title = emb.get("title") or emb.get("type") or "media embed"
            else:
                img_obj = getattr(emb, "image", None)
                thumb_obj = getattr(emb, "thumbnail", None)
                vid_obj = getattr(emb, "video", None)
                has_media = any(
                    isinstance(getattr(obj, "url", None), str) or isinstance(getattr(obj, "proxy_url", None), str)
                    for obj in (img_obj, thumb_obj, vid_obj)
                    if obj is not None
                )
                title = getattr(emb, "title", None) or getattr(emb, "type", None) or "media embed"
            if has_media:
                embed_descriptions.append(str(title) if isinstance(title, str) else "media embed")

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


def _inspect_message_media(msg: Any) -> Dict[str, Any]:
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

    direct = _inspect_source_media(
        attachments=getattr(msg, "attachments", None),
        embeds=getattr(msg, "embeds", None),
        content=getattr(msg, "content", None),
    )

    raw_snaps = getattr(msg, "message_snapshots", None)
    if not isinstance(raw_snaps, (list, tuple)):
        raw_snaps = getattr(msg, "snapshots", None)
    snapshots = raw_snaps if isinstance(raw_snaps, (list, tuple)) else []

    snap_att_count = 0
    snap_emb_count = 0
    snap_url_count = 0
    for snapshot in snapshots:
        if isinstance(snapshot, dict):
            inner_msg = snapshot.get("message", snapshot)
            s_att = inner_msg.get("attachments")
            s_emb = inner_msg.get("embeds")
            s_cnt = inner_msg.get("content")
        else:
            s_att = getattr(snapshot, "attachments", None)
            s_emb = getattr(snapshot, "embeds", None)
            s_cnt = getattr(snapshot, "content", None)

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
    if not content or len(content) <= max_len:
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
        prompt_name: Optional[str] = None
    ) -> bool:
        """Sends a response via webhook with optional custom avatar and username. Returns True if successful."""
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
            parts = chunk_discord_message(content, max_len=2000)

            # Validate / sanitize username
            clean_username = username
            if clean_username:
                clean_username = clean_username.strip()[:80]
                if not clean_username or "clyde" in clean_username.lower():
                    clean_username = None

            async def _send_parts(target_wh, av):
                kwargs = {}
                if clean_username:
                    kwargs["username"] = clean_username
                if av:
                    kwargs["avatar_url"] = av
                if thread:
                    kwargs["thread"] = thread

                for part in parts:
                    await target_wh.send(content=part, **kwargs)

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
            try:
                raw_prompt = message.content.replace(f'<@!{self.user.id}>', '').replace(f'<@{self.user.id}>', '')
                for role in message.role_mentions:
                    raw_prompt = raw_prompt.replace(f'<@&{role.id}>', '')
                raw_prompt = raw_prompt.replace('@everyone', '').replace('@here', '').strip()

                curr_media_info = _inspect_message_media(message)

                # Extract any forwarded text caption from current message snapshots
                raw_curr_snaps = getattr(message, "message_snapshots", None)
                if not isinstance(raw_curr_snaps, (list, tuple)):
                    raw_curr_snaps = getattr(message, "snapshots", None)
                curr_snapshots = raw_curr_snaps if isinstance(raw_curr_snaps, (list, tuple)) else []
                forwarded_caption = ""
                if curr_snapshots:
                    curr_texts = []
                    for s in curr_snapshots:
                        c = getattr(s, "content", "") if hasattr(s, "content") else str(s.get("content", ""))
                        if c and c.strip():
                            curr_texts.append(c.strip())
                    forwarded_caption = " ".join(curr_texts)

                # Inspect referenced message metadata (without downloading images yet)
                referenced_message = None
                clean_ref_content = ""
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
                            referenced_message = getattr(message.reference, "resolved", None)
                            if not isinstance(referenced_message, discord.Message):
                                referenced_message = await message.channel.fetch_message(message.reference.message_id)

                            if referenced_message is not None:
                                ref_media_info = _inspect_message_media(referenced_message)
                                clean_ref_content = referenced_message.content.strip() if referenced_message.content else ""
                                # Strip footer subtexts from bot responses (e.g., -# System prompt: ... or -# Fallback model used: ...)
                                clean_ref_content = re.sub(r'(?m)^-#\s*(?:System prompt|Fallback model used):.*$', '', clean_ref_content).strip()

                                # If referenced message is a forwarded message, its caption/text may be inside its snapshots
                                if not clean_ref_content:
                                    raw_ref_snaps = getattr(referenced_message, "message_snapshots", None)
                                    if not isinstance(raw_ref_snaps, (list, tuple)):
                                        raw_ref_snaps = getattr(referenced_message, "snapshots", None)
                                    ref_snapshots = raw_ref_snaps if isinstance(raw_ref_snaps, (list, tuple)) else []
                                    ref_texts = []
                                    for s in ref_snapshots:
                                        c = getattr(s, "content", "") if hasattr(s, "content") else str(s.get("content", ""))
                                        if c and c.strip():
                                            ref_texts.append(c.strip())
                                    clean_ref_content = " ".join(ref_texts)
                        except discord.NotFound:
                            print("Referenced message not found (it might have been deleted).")
                            referenced_message = None
                        except Exception as e:
                            print(f"Error fetching referenced message: {e}")
                            referenced_message = None

                media_context = {
                    "has_any_media_candidates": bool(curr_media_info["has_media"] or ref_media_info["has_media"]),
                    "current_message": curr_media_info,
                    "referenced_message": ref_media_info,
                    "has_current_urls": bool(curr_media_info["urls"]),
                    "prompt_is_empty": not bool(raw_prompt.strip()),
                }

                # Send early status reply so the user gets instant visual feedback
                early_status = (
                    "⏳ Analyzing request..."
                    if (self.grounding_enabled or media_context["has_any_media_candidates"])
                    else "⏳ Generating response..."
                )
                status_msg = await message.reply(early_status, mention_author=False)

                if not raw_prompt and not forwarded_caption and not media_context["has_any_media_candidates"]:
                    await status_msg.edit(content="You mentioned me, but didn't ask anything or provide an image! How can I help?")
                    return

                # Assemble decision prompt from reply context, forwarded caption, and user prompt
                decision_prompt = raw_prompt
                if referenced_message is not None and clean_ref_content:
                    decision_prompt = (
                        f"[Context: Replying to a message by {referenced_message.author.name}: \"{clean_ref_content}\"]\n\n"
                        f"{decision_prompt}"
                    )
                if forwarded_caption:
                    decision_prompt = (
                        f"[Forwarded text: \"{forwarded_caption}\"]\n\n{decision_prompt}"
                        if decision_prompt
                        else f"[Forwarded text: \"{forwarded_caption}\"]"
                    )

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
                    decision_model=self.gemini_decision_model,
                    fallback_model=self.gemini_fallback_model,
                    active_provider=self.llm_provider,
                    active_model=self.gemini_model if self.llm_provider == "GEMINI" else None,
                    timeout=self.gemini_timeout,
                    fallback_timeout=self.gemini_fallback_timeout,
                    thinking_enabled=self.thinking_enabled,
                )

                if routing_decision is not None:
                    should_process_images = bool(
                        routing_decision.needs_image_processing and media_context["has_any_media_candidates"]
                    )
                    # Safety guard: if user uploaded image attachment(s) with no text, always process images
                    if not raw_prompt and not forwarded_caption and curr_media_info["image_attachments"]:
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

                    # If current message has URLs but no attachments or embeds yet, wait briefly for Discord to unfurl embeds
                    curr_attachments = getattr(message, "attachments", None)
                    curr_embeds = getattr(message, "embeds", None)
                    has_atts = isinstance(curr_attachments, (list, tuple)) and bool(curr_attachments)
                    has_embs = isinstance(curr_embeds, (list, tuple)) and bool(curr_embeds)
                    if not has_atts and not has_embs and curr_media_info["urls"]:
                        await asyncio.sleep(0.8)
                        try:
                            message = await message.channel.fetch_message(message.id)
                        except Exception as e:
                            print(f"Could not re-fetch message for embeds: {e}")

                    # Extract images from current message
                    current_images = await _extract_images_from_message(message)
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

                # Assemble final prompt with reply context and forwarded caption
                if referenced_message is not None:
                    if clean_ref_content and not is_only_media_link:
                        context_str = f"[Context: Replying to a message by {referenced_message.author.name}: \"{clean_ref_content}\"]\n\n"
                        prompt = context_str + prompt
                        print(f"Added reply context from {referenced_message.author.name}")
                    elif ref_images:
                        context_str = f"[Context: Replying to an image posted by {referenced_message.author.name}]\n\n"
                        prompt = context_str + prompt

                if forwarded_caption:
                    if prompt:
                        prompt = f"[Forwarded text: \"{forwarded_caption}\"]\n\n{prompt}"
                    else:
                        prompt = f"[Forwarded text: \"{forwarded_caption}\"]\n\nDescribe this image and comment on the forwarded message."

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
                    # Record details for /info command regarding this last response generated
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
                        "decision_model": resp_metadata.get("decision_model") or (routing_decision.decision_model_used if routing_decision else self.gemini_decision_model),
                        "decision_provider": resp_metadata.get("decision_provider") or (routing_decision.decision_provider if routing_decision else None),
                        "decision_fallback_used": resp_metadata.get("decision_fallback_used", routing_decision.decision_fallback_used if routing_decision else False),
                        "decision_fallback_reason": resp_metadata.get("decision_fallback_reason") or (routing_decision.decision_fallback_reason if routing_decision else None),
                        "decision_web_search": resp_metadata.get("decision_web_search", routing_decision.needs_web_search if routing_decision else None),
                        "decision_image_processing": resp_metadata.get("decision_image_processing", routing_decision.needs_image_processing if routing_decision else None),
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
                    discord_response = llm_response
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

        prompt_display = sys_prompt if len(sys_prompt) <= 1000 else sys_prompt[:997] + "..."
        embed.add_field(name=f"📝 System Prompt ({prompt_name})", value=f"```{prompt_display}```", inline=False)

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
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro"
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

@app_commands.command(name="help", description="Shows the list of available commands.")
async def help_command(interaction: discord.Interaction):
    embed = discord.Embed(title="Bot Commands", description="Here are the available slash commands:", color=discord.Color.green())
    embed.add_field(name="/provider [LM Studio|Gemini]", value="Switches the active LLM provider (Admin only). Alias: `/source`.", inline=False)
    embed.add_field(name="/model [name]", value="Changes the active model name (Admin only).", inline=False)
    embed.add_field(name="/decisionmodel [name]", value=f"Changes the Gemini decision routing model (Admin only). Default: `{DEFAULT_DECISION_MODEL}`.", inline=False)
    embed.add_field(name="/fallbackmodel [name]", value="Changes the Gemini fallback model (Admin only). Default: `gemini-2.5-flash-lite`.", inline=False)
    embed.add_field(name="/timeout [seconds] [fallback_seconds]", value="Sets the primary TTFT and optional fallback Gemini timeouts in seconds (Admin only).", inline=False)
    embed.add_field(name="/fallbacktimeout [seconds]", value="Sets the fallback Gemini model timeout in seconds (Admin only).", inline=False)
    embed.add_field(name="/temp [0.0 - 2.0]", value="Sets the model temperature between 0.0 and 2.0 (Admin only). Default is 0.7.", inline=False)
    embed.add_field(name="/setprompt [name|custom]", value="Sets the bot's system prompt. This disables random mode.", inline=False)
    embed.add_field(name="/info", value="Displays details about the last response generated and active configuration.", inline=False)
    embed.add_field(name="/random [True|False]", value="Toggles using a random prompt for each reply.", inline=False)
    embed.add_field(name="/think [True|False]", value="Toggles whether the bot shows its thought process (LM Studio only).", inline=False)
    embed.add_field(name="/grounding [mode]", value="Sets web grounding mode: Google Built-in, Bot Web Search (DuckDuckGo + Jina), or Off.", inline=False)
    embed.add_field(name="/listprompts", value="Lists all available preset prompts.", inline=False)
    embed.add_field(name="/reloadprompts", value="Reloads system prompts and profile pictures from prompts.json.", inline=False)
    embed.add_field(name="/clearhistory", value="Clears the conversation history for this channel.", inline=False)
    embed.add_field(name="/help", value="Shows this help message.", inline=False)
    embed.add_field(name="Mention the bot (@BotName)", value="Ask the bot a question directly by mentioning it.", inline=False)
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
    bot.tree.add_command(timeout_command)
    bot.tree.add_command(fallback_timeout_command)
    bot.tree.add_command(temp_command)
    bot.tree.add_command(setprompt)
    bot.tree.add_command(info_command)
    bot.tree.add_command(list_prompts)
    bot.tree.add_command(reload_prompts_command)
    bot.tree.add_command(help_command)
    bot.tree.add_command(random_command)
    bot.tree.add_command(think_command)
    bot.tree.add_command(grounding_command)
    bot.tree.add_command(clear_history)


