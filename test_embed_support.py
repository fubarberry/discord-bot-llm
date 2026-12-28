# test_embed_support.py
import asyncio
import sys
import types
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

# Install lightweight stdlib-only stubs for optional third-party packages if not installed
try:
    import discord  # noqa: F401
except ImportError:
    discord_mod = types.ModuleType("discord")
    ext_mod = types.ModuleType("discord.ext")
    commands_mod = types.ModuleType("discord.ext.commands")
    app_commands_mod = types.ModuleType("discord.app_commands")

    class _FakeIntents:
        def __init__(self):
            self.messages = False
            self.message_content = False
            self.guilds = False
            self.members = False

        @classmethod
        def default(cls):
            return cls()

    class _FakeColor:
        @staticmethod
        def blue():
            return 0x3498DB

        @staticmethod
        def green():
            return 0x2ECC71

    class _FakeField:
        def __init__(self, name, value, inline=False):
            self.name = name
            self.value = value
            self.inline = inline

    class _FakeEmbedProxy:
        def __init__(self, data=None):
            if isinstance(data, dict):
                for k, v in data.items():
                    setattr(self, k, v)

        def __getattr__(self, name):
            return None

    class _FakeEmbed:
        def __init__(self, title="", description="", color=None):
            self.title = title
            self.description = description
            self.color = color
            self.fields = []
            self.author = None
            self.footer = None
            self.provider = None
            self.url = None
            self.timestamp = None
            self.image = None
            self.thumbnail = None
            self.video = None
            self.type = None

        def add_field(self, name, value, inline=False):
            self.fields.append(_FakeField(name, value, inline))

        @classmethod
        def from_dict(cls, data):
            if not isinstance(data, dict):
                return cls()
            emb = cls(
                title=data.get("title") or "",
                description=data.get("description") or "",
                color=data.get("color"),
            )
            emb.url = data.get("url")
            emb.timestamp = data.get("timestamp")
            emb.type = data.get("type")
            for key in ("author", "footer", "provider", "image", "thumbnail", "video"):
                val = data.get(key)
                if isinstance(val, dict):
                    setattr(emb, key, _FakeEmbedProxy(val))
            for f in data.get("fields") or []:
                if isinstance(f, dict):
                    emb.add_field(f.get("name", ""), f.get("value", ""), f.get("inline", False))
            return emb

    class _FakeMessage:
        message_snapshots = []

        def _update(self, data):
            pass

    class _FakeCommandTree:
        def __init__(self):
            self._commands = []

        def add_command(self, cmd):
            self._commands.append(cmd)

        def get_commands(self):
            return list(self._commands)

        async def sync(self):
            return []

    class _FakeBot:
        def __init__(self, command_prefix="!", intents=None):
            self.command_prefix = command_prefix
            self.intents = intents or _FakeIntents.default()
            self.tree = _FakeCommandTree()
            self._user = None

        @property
        def user(self):
            return self._user

    class _FakeAppCommand:
        def __init__(self, callback, name, description=""):
            self.callback = callback
            self.name = name
            self.description = description
            self.default_permissions = None

        def autocomplete(self, param_name):
            def _dec(fn):
                return fn
            return _dec

    def _command(name, description=""):
        def _dec(fn):
            return _FakeAppCommand(fn, name=name, description=description)
        return _dec

    def _passthrough(*args, **kwargs):
        def _dec(fn_or_cmd):
            if args and isinstance(fn_or_cmd, _FakeAppCommand) and "administrator" in kwargs:
                perms = MagicMock()
                perms.administrator = kwargs["administrator"]
                fn_or_cmd.default_permissions = perms
            return fn_or_cmd
        return _dec

    def _default_permissions(**kwargs):
        def _dec(fn_or_cmd):
            perms = MagicMock()
            perms.administrator = kwargs.get("administrator", False)
            fn_or_cmd.default_permissions = perms
            return fn_or_cmd
        return _dec

    class _FakeChoice:
        def __init__(self, name, value):
            self.name = name
            self.value = value

        def __class_getitem__(cls, item):
            return cls

    class _FakeNotFound(Exception):
        pass

    class _FakeHTTPException(Exception):
        pass

    discord_mod.Intents = _FakeIntents
    discord_mod.Color = _FakeColor
    discord_mod.Embed = _FakeEmbed
    discord_mod.Message = _FakeMessage
    discord_mod.Interaction = MagicMock
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.Webhook = type("Webhook", (), {})
    discord_mod.Role = type("Role", (), {})
    discord_mod.Attachment = type("Attachment", (), {})
    discord_mod.Asset = type("Asset", (), {})
    discord_mod.File = MagicMock
    discord_mod.NotFound = _FakeNotFound
    discord_mod.HTTPException = _FakeHTTPException
    discord_mod.abc = MagicMock()
    discord_mod.app_commands = app_commands_mod
    discord_mod.ext = ext_mod

    commands_mod.Bot = _FakeBot
    ext_mod.commands = commands_mod

    app_commands_mod.command = _command
    app_commands_mod.describe = _passthrough
    app_commands_mod.choices = _passthrough
    app_commands_mod.default_permissions = _default_permissions
    app_commands_mod.Choice = _FakeChoice

    sys.modules["discord"] = discord_mod
    sys.modules["discord.ext"] = ext_mod
    sys.modules["discord.ext.commands"] = commands_mod
    sys.modules["discord.app_commands"] = app_commands_mod
    import discord  # noqa: F401

for mod in [
    "aiohttp", "google", "google.genai", "google.genai.types", "dotenv",
    "ddgs", "duckduckgo_search"
]:
    if mod not in sys.modules:
        try:
            __import__(mod)
        except ImportError:
            sys.modules[mod] = MagicMock()

from bot import (
    LLMBot,
    MAX_EMBED_TEXT_CHARS,
    _extract_embed_text_from_message,
    _extract_forwarded_text_from_message,
    _extract_images_from_message,
    _format_single_embed_text,
    _inspect_message_media,
    _is_urls_only_text,
    _message_has_unsuppressed_urls,
)
from decision_agent import RoutingDecision


TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _sample_tweet_embed_dict(include_image=True):
    data = {
        "type": "rich",
        "provider": {"name": "FxTwitter"},
        "author": {"name": "NASA (@NASA)"},
        "description": "Webb just captured a breathtaking new view of the Pillars of Creation!",
        "fields": [
            {"name": "Quoting SpaceTelescope (@NASAWebb)", "value": "New infrared details revealed."}
        ],
        "footer": {"text": "X • 1.2K Likes • 340 Retweets"},
        "timestamp": "2026-12-28T18:30:00+00:00",
        "url": "https://x.com/NASA/status/1234567890",
    }
    if include_image:
        data["image"] = {
            "url": "https://pbs.twimg.com/media/pillars.jpg",
            "proxy_url": "https://images-ext-1.discordapp.net/external/pillars.jpg",
        }
    return data


def _make_bot(banned_words=None):
    with patch.object(LLMBot, "load_settings", return_value={
        "llm_provider": "GEMINI",
        "gemini_model": "gemini-4-hydrogen",
        "grounding_enabled": True,
        "gemini_decision_model": "gemini-decision-1",
        "gemini_fallback_model": "gemini-2.5-flash-lite",
    }), patch.object(LLMBot, "load_prompts", return_value={"default": "You are a helpful assistant."}), \
       patch.object(LLMBot, "load_banned_words", return_value=list(banned_words or [])):
        return LLMBot()


def _make_message(
    msg_id,
    content,
    bot_user,
    author_name="Bob",
    embeds=None,
    attachments=None,
    reference=None,
    snapshots=None,
):
    status_msg = AsyncMock()
    status_msg.edit = AsyncMock()
    status_msg.delete = AsyncMock()

    msg = MagicMock()
    msg.id = msg_id
    msg.author = MagicMock(id=555)
    msg.author.name = author_name
    msg.guild = MagicMock()
    msg.mentions = [bot_user]
    msg.role_mentions = []
    msg.content = content
    msg.attachments = list(attachments or [])
    msg.embeds = list(embeds or [])
    msg.message_snapshots = list(snapshots or [])
    msg.reference = reference
    msg.webhook_id = None
    msg.flags = MagicMock()
    msg.flags.suppress_embeds = False
    msg.channel = MagicMock(id=999)
    msg.reply = AsyncMock(return_value=status_msg)
    return msg, status_msg


class TestEmbedFormattingHelpers(unittest.TestCase):

    def test_tweet_embed_extraction_object_and_dict(self):
        raw_dict = _sample_tweet_embed_dict(include_image=True)
        embed_obj = discord.Embed.from_dict(raw_dict)

        for candidate in (embed_obj, raw_dict):
            text = _format_single_embed_text(candidate)
            self.assertIn("[Embed (FxTwitter)]", text)
            self.assertIn("Author: NASA (@NASA)", text)
            self.assertIn("Description: Webb just captured a breathtaking new view of the Pillars of Creation!", text)
            self.assertIn("Quoting SpaceTelescope (@NASAWebb): New infrared details revealed.", text)
            self.assertIn("Footer: X • 1.2K Likes • 340 Retweets", text)
            self.assertIn("Timestamp: 2026-12-28T18:30:00+00:00", text)
            self.assertIn("URL: https://x.com/NASA/status/1234567890", text)

    def test_timestamp_datetime_formatting(self):
        emb = discord.Embed.from_dict({
            "description": "Hello world",
            "timestamp": datetime(2026, 12, 28, 10, 0, tzinfo=timezone(timedelta(hours=-8))).isoformat(),
        })
        # Also test direct datetime object assignment (real discord.Embed behavior)
        emb.timestamp = datetime(2026, 12, 28, 10, 0, tzinfo=timezone(timedelta(hours=-8)))
        text_aware = _format_single_embed_text(emb)
        self.assertIn("Timestamp: 2026-12-28 18:00 UTC", text_aware)

        emb.timestamp = datetime(2026, 12, 28, 10, 15)
        text_naive = _format_single_embed_text(emb)
        self.assertIn("Timestamp: 2026-12-28 10:15", text_naive)

    def test_multi_photo_tweet_dedupes_and_skips_image_only_embeds(self):
        emb1 = discord.Embed.from_dict(_sample_tweet_embed_dict(include_image=True))
        emb2 = discord.Embed.from_dict({
            "type": "rich",
            "provider": {"name": "FxTwitter"},
            "url": "https://x.com/NASA/status/1234567890",
            "image": {"url": "https://pbs.twimg.com/media/photo2.jpg"},
        })
        emb_dup = discord.Embed.from_dict(_sample_tweet_embed_dict(include_image=True))

        msg = MagicMock()
        msg.embeds = [emb1, emb2, emb_dup]
        msg.message_snapshots = []

        extracted = _extract_embed_text_from_message(msg)
        self.assertEqual(extracted.count("[Embed (FxTwitter)]"), 1)
        self.assertIn("Webb just captured", extracted)

    def test_pure_image_and_gifv_embeds_return_empty_string(self):
        img_embed = discord.Embed.from_dict({
            "type": "image",
            "url": "https://cdn.example.com/pic.png",
            "image": {"url": "https://cdn.example.com/pic.png"},
        })
        gifv_embed = discord.Embed.from_dict({
            "type": "gifv",
            "provider": {"name": "Tenor"},
            "url": "https://tenor.com/view/cat-12345",
            "video": {"url": "https://media.tenor.com/cat.mp4"},
            "thumbnail": {"url": "https://media.tenor.com/cat.png"},
        })
        self.assertEqual(_format_single_embed_text(img_embed), "")
        self.assertEqual(_format_single_embed_text(gifv_embed), "")

    def test_bot_rich_embed_zero_width_spacer_and_truncation(self):
        rich_embed = discord.Embed.from_dict({
            "title": "Server Status",
            "description": "\u200b",
            "fields": [
                {"name": "\u200b", "value": "   \u200b  "},
                {"name": "Uptime", "value": "99.99%"},
                {"name": "Notes", "value": "Line 1\nLine 2"},
                {"name": "Header Only", "value": "\u200b"},
                {"name": "\u200b", "value": "Value Only"},
            ],
            "footer": {"text": "StatusBot v2"},
        })
        text = _format_single_embed_text(rich_embed)
        self.assertIn("Title: Server Status", text)
        self.assertNotIn("Description:", text)
        self.assertIn("Uptime: 99.99%", text)
        self.assertIn("Notes:\nLine 1\nLine 2", text)
        self.assertIn("Header Only", text)
        self.assertIn("Value Only", text)
        self.assertIn("Footer: StatusBot v2", text)

        long_embed = discord.Embed.from_dict({
            "title": "Huge Embed",
            "description": "A" * (MAX_EMBED_TEXT_CHARS + 500),
        })
        msg = MagicMock()
        msg.embeds = [long_embed]
        msg.message_snapshots = []
        truncated = _extract_embed_text_from_message(msg)
        self.assertTrue(truncated.endswith("\n...[embed text truncated]"))
        self.assertEqual(
            len(truncated),
            MAX_EMBED_TEXT_CHARS + len("\n...[embed text truncated]"),
        )

    def test_title_matching_author_is_not_duplicated(self):
        emb = discord.Embed.from_dict({
            "author": {"name": "Alice"},
            "title": "Alice",
            "description": "Some tweet text",
        })
        text = _format_single_embed_text(emb)
        self.assertIn("Author: Alice", text)
        self.assertNotIn("Title: Alice", text)

    def test_message_has_unsuppressed_urls(self):
        m_normal = MagicMock(content="Check https://fxtwitter.com/user/status/1", flags=MagicMock(suppress_embeds=False))
        self.assertTrue(_message_has_unsuppressed_urls(m_normal))

        m_wrapped = MagicMock(content="No preview <https://fxtwitter.com/user/status/1>", flags=MagicMock(suppress_embeds=False))
        self.assertFalse(_message_has_unsuppressed_urls(m_wrapped))

        m_mixed = MagicMock(
            content="<https://one.example> and https://two.example",
            flags=MagicMock(suppress_embeds=False),
        )
        self.assertTrue(_message_has_unsuppressed_urls(m_mixed))

        m_suppressed = MagicMock(content="Check https://fxtwitter.com/user/status/1", flags=MagicMock(suppress_embeds=True))
        self.assertFalse(_message_has_unsuppressed_urls(m_suppressed))

        # MagicMock flags.suppress_embeds is NOT True; must still return True
        m_mock_flags = MagicMock()
        m_mock_flags.content = "Check https://example.com"
        self.assertTrue(_message_has_unsuppressed_urls(m_mock_flags))

        self.assertFalse(_message_has_unsuppressed_urls(None))
        self.assertFalse(_message_has_unsuppressed_urls(MagicMock(content="No links here")))

    def test_is_urls_only_text(self):
        self.assertTrue(_is_urls_only_text("https://fxtwitter.com/a/status/1"))
        self.assertTrue(_is_urls_only_text("<https://fxtwitter.com/a/status/1> https://example.com/2!"))
        self.assertFalse(_is_urls_only_text("Explain https://fxtwitter.com/a/status/1"))
        self.assertFalse(_is_urls_only_text(""))

    def test_inspect_message_media_uses_author_label_for_tweet_embed(self):
        emb = discord.Embed.from_dict(_sample_tweet_embed_dict(include_image=True))
        msg = MagicMock()
        msg.attachments = []
        msg.embeds = [emb]
        msg.content = ""
        msg.message_snapshots = []

        info = _inspect_message_media(msg)
        self.assertEqual(info["embeds"], ["NASA (@NASA)"])

    def test_forwarded_text_unwraps_nested_message_dict(self):
        msg = MagicMock()
        msg.message_snapshots = [
            {"message": {"content": "Forwarded caption from dict", "attachments": [], "embeds": []}}
        ]
        self.assertEqual(_extract_forwarded_text_from_message(msg), "Forwarded caption from dict")


class TestEmbedSupportInOnMessage(unittest.IsolatedAsyncioTestCase):

    async def test_extract_images_from_dict_embed(self):
        msg = MagicMock()
        msg.attachments = []
        msg.embeds = [_sample_tweet_embed_dict(include_image=True)]
        msg.content = ""
        msg.message_snapshots = []

        fake_img = {"data": TINY_PNG, "mime_type": "image/jpeg", "filename": "embed_image"}
        with patch("bot._fetch_image_from_url", new=AsyncMock(return_value=fake_img)) as mock_fetch:
            imgs = await _extract_images_from_message(msg)
        self.assertEqual(len(imgs), 1)
        mock_fetch.assert_called_once_with("https://images-ext-1.discordapp.net/external/pillars.jpg")

    async def test_reply_to_tweet_embed_with_text_and_image(self):
        bot = _make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        tweet_embed = discord.Embed.from_dict(_sample_tweet_embed_dict(include_image=True))

        ref_msg = MagicMock()
        ref_msg.id = 700
        ref_msg.author = MagicMock(id=999)
        ref_msg.author.name = "Alice"
        ref_msg.content = "https://fxtwitter.com/NASA/status/1234567890"
        ref_msg.attachments = []
        ref_msg.embeds = [tweet_embed]
        ref_msg.message_snapshots = []

        ref = MagicMock(message_id=700, type=0, resolved=None)
        msg, _ = _make_message(701, "<@12345> what do you think about this?", bot_user, reference=ref)
        msg.channel.fetch_message = AsyncMock(return_value=ref_msg)

        decision = RoutingDecision(needs_web_search=False, needs_image_processing=True)
        extracted_img = [{"data": TINY_PNG, "mime_type": "image/jpeg", "filename": "embed_image"}]

        async def _fake_extract(target_msg, extra_embeds=None):
            return extracted_img if target_msg is ref_msg else []

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)) as mock_decide, \
             patch("bot._extract_images_from_message", side_effect=_fake_extract), \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Amazing photo and announcement!")) as mock_llm:
            await bot.on_message(msg)

        dec_prompt = mock_decide.call_args.kwargs["prompt"]
        dec_media = mock_decide.call_args.kwargs["media_context"]
        self.assertIn("Webb just captured a breathtaking new view", dec_prompt)
        self.assertIn("NASA (@NASA)", dec_prompt)
        self.assertEqual(dec_media["referenced_message"]["embeds"], ["NASA (@NASA)"])

        llm_prompt = mock_llm.call_args[0][0]
        self.assertIn("Webb just captured a breathtaking new view", llm_prompt)
        self.assertIn("Quoting SpaceTelescope (@NASAWebb): New infrared details revealed.", llm_prompt)
        self.assertIn("what do you think about this?", llm_prompt)
        self.assertEqual(mock_llm.call_args.kwargs["images"], extracted_img)

        # Verify embed text is stored in channel history for follow-ups
        history_entry = bot.message_history[999][0]["content"]
        self.assertIn("Webb just captured a breathtaking new view", history_entry)

    async def test_reply_to_text_only_embed_skips_image_extraction(self):
        bot = _make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        rich_embed = discord.Embed.from_dict({
            "title": "Patch Notes",
            "description": "Fixed crash on startup.",
            "fields": [{"name": "Version", "value": "2.4.1"}],
        })

        ref_msg = MagicMock()
        ref_msg.id = 800
        ref_msg.author = MagicMock(id=999)
        ref_msg.author.name = "ReleaseBot"
        ref_msg.content = ""
        ref_msg.attachments = []
        ref_msg.embeds = [rich_embed]
        ref_msg.message_snapshots = []

        ref = MagicMock(message_id=800, type=0, resolved=None)
        msg, _ = _make_message(801, "<@12345> what changed in this update?", bot_user, reference=ref)
        msg.channel.fetch_message = AsyncMock(return_value=ref_msg)

        decision = RoutingDecision(needs_web_search=False, needs_image_processing=False)

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot._extract_images_from_message", new=AsyncMock()) as mock_extract, \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Startup crash fixed in 2.4.1.")) as mock_llm:
            await bot.on_message(msg)

        mock_extract.assert_not_called()
        self.assertIsNone(mock_llm.call_args.kwargs["images"])
        llm_prompt = mock_llm.call_args[0][0]
        self.assertIn("Title: Patch Notes", llm_prompt)
        self.assertIn("Description: Fixed crash on startup.", llm_prompt)
        self.assertIn("Version: 2.4.1", llm_prompt)

    async def test_unfurl_fallback_refetches_once_before_decision(self):
        bot = _make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        tweet_embed = discord.Embed.from_dict(_sample_tweet_embed_dict(include_image=True))

        msg, _ = _make_message(
            900,
            "<@12345> summarize this https://fxtwitter.com/NASA/status/1234567890",
            bot_user,
            embeds=[],
        )
        refetched_msg, _ = _make_message(
            900,
            "<@12345> summarize this https://fxtwitter.com/NASA/status/1234567890",
            bot_user,
            embeds=[tweet_embed],
        )
        msg.channel.fetch_message = AsyncMock(return_value=refetched_msg)

        decision = RoutingDecision(needs_web_search=False, needs_image_processing=True)
        extracted_img = [{"data": TINY_PNG, "mime_type": "image/jpeg", "filename": "embed_image"}]

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.asyncio.sleep", new=AsyncMock()) as mock_sleep, \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)) as mock_decide, \
             patch("bot._extract_images_from_message", new=AsyncMock(return_value=extracted_img)), \
             patch("bot.get_llm_response", new=AsyncMock(return_value="NASA shared a new Webb image.")) as mock_llm:
            await bot.on_message(msg)

        mock_sleep.assert_called_once()
        msg.channel.fetch_message.assert_called_once_with(900)
        self.assertIn("Webb just captured a breathtaking new view", mock_decide.call_args.kwargs["prompt"])
        self.assertIn("Webb just captured a breathtaking new view", mock_llm.call_args[0][0])

    async def test_unfurl_raw_message_edit_fallback_when_fetch_fails(self):
        bot = _make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        raw_embed = _sample_tweet_embed_dict(include_image=False)

        msg, _ = _make_message(
            910,
            "<@12345> read this https://fxtwitter.com/NASA/status/1234567890",
            bot_user,
            embeds=[],
        )
        msg.channel.fetch_message = AsyncMock(side_effect=Exception("403 Missing Read Message History"))

        payload = MagicMock()
        payload.message_id = 910
        payload.data = {"embeds": [raw_embed]}

        async def fake_wait_for(event, check=None, timeout=None):
            self.assertEqual(event, "raw_message_edit")
            self.assertTrue(check(payload))
            return payload

        bot.is_ready = MagicMock(return_value=True)
        bot.wait_for = fake_wait_for

        decision = RoutingDecision(needs_web_search=False, needs_image_processing=False)

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)) as mock_decide, \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Summary here.")) as mock_llm:
            await bot.on_message(msg)

        self.assertIn("Webb just captured a breathtaking new view", mock_decide.call_args.kwargs["prompt"])
        self.assertIn("Webb just captured a breathtaking new view", mock_llm.call_args[0][0])

    async def test_bare_tweet_link_and_bare_reply_to_embed(self):
        bot = _make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        tweet_embed = discord.Embed.from_dict(_sample_tweet_embed_dict(include_image=False))

        # 1. Bare tweet link in current message
        msg1, status1 = _make_message(
            920,
            "<@12345> https://fxtwitter.com/NASA/status/1234567890",
            bot_user,
            embeds=[tweet_embed],
        )
        decision = RoutingDecision(needs_web_search=False, needs_image_processing=False)

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Summary of tweet.")) as mock_llm:
            await bot.on_message(msg1)

        prompt1 = mock_llm.call_args[0][0]
        self.assertIn("Webb just captured a breathtaking new view", prompt1)
        self.assertIn("Respond to or summarize the embedded content above.", prompt1)
        self.assertNotIn("https://fxtwitter.com/NASA/status/1234567890", prompt1)

        # 2. Bare @Bot reply to text-only embed
        ref_msg = MagicMock()
        ref_msg.id = 921
        ref_msg.author = MagicMock(id=999)
        ref_msg.author.name = "Alice"
        ref_msg.content = ""
        ref_msg.attachments = []
        ref_msg.embeds = [tweet_embed]
        ref_msg.message_snapshots = []

        ref = MagicMock(message_id=921, type=0, resolved=None)
        msg2, _ = _make_message(922, "<@12345>", bot_user, reference=ref)
        msg2.channel.fetch_message = AsyncMock(return_value=ref_msg)

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Summary of replied tweet.")) as mock_llm2:
            await bot.on_message(msg2)

        prompt2 = mock_llm2.call_args[0][0]
        self.assertIn("Webb just captured a breathtaking new view", prompt2)
        self.assertIn("Respond to or summarize the embedded content above.", prompt2)

    async def test_forwarded_embed_direct_and_reply(self):
        bot = _make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        raw_tweet = _sample_tweet_embed_dict(include_image=False)

        # Direct forward using dict snapshot
        fwd_dict_snap = {"message": {"content": "Check this", "attachments": [], "embeds": [raw_tweet]}}
        fwd_ref = MagicMock(message_id=930, type=1)
        msg_direct, _ = _make_message(931, "<@12345> thoughts?", bot_user, reference=fwd_ref, snapshots=[fwd_dict_snap])
        msg_direct.channel.fetch_message = AsyncMock()

        decision = RoutingDecision(needs_web_search=False, needs_image_processing=False)

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Cool forwarded tweet!")) as mock_llm1:
            await bot.on_message(msg_direct)

        msg_direct.channel.fetch_message.assert_not_called()
        p1 = mock_llm1.call_args[0][0]
        self.assertIn('Forwarded text: "Check this"', p1)
        self.assertIn("Webb just captured a breathtaking new view", p1)

        # Reply to a forwarded message object containing an embed
        snap_obj = MagicMock()
        snap_obj.content = "Forwarded caption"
        snap_obj.attachments = []
        snap_obj.embeds = [discord.Embed.from_dict(raw_tweet)]

        ref_msg = MagicMock()
        ref_msg.id = 940
        ref_msg.author = MagicMock(id=999)
        ref_msg.author.name = "Forwarder"
        ref_msg.content = ""
        ref_msg.attachments = []
        ref_msg.embeds = []
        ref_msg.message_snapshots = [snap_obj]

        reply_ref = MagicMock(message_id=940, type=0, resolved=None)
        msg_reply, _ = _make_message(941, "<@12345> explain", bot_user, reference=reply_ref)
        msg_reply.channel.fetch_message = AsyncMock(return_value=ref_msg)

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Explained!")) as mock_llm2:
            await bot.on_message(msg_reply)

        p2 = mock_llm2.call_args[0][0]
        self.assertIn('Replying to a message by Forwarder: "Forwarded caption"', p2)
        self.assertIn("Webb just captured a breathtaking new view", p2)

    async def test_banned_word_in_embed_text_is_blocked(self):
        bot = _make_bot(banned_words=["forbiddenword"])
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)
        bad_embed = discord.Embed.from_dict({
            "author": {"name": "Someone"},
            "description": "This post contains forbiddenword inside the embed.",
        })
        msg, status_msg = _make_message(950, "<@12345> summarize this", bot_user, embeds=[bad_embed])

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch("bot.decide_message_routing", new=AsyncMock()) as mock_decide, \
             patch("bot.get_llm_response", new=AsyncMock()) as mock_llm:
            await bot.on_message(msg)

        mock_decide.assert_not_called()
        mock_llm.assert_not_called()
        edit_contents = [c.kwargs.get("content", "") for c in status_msg.edit.call_args_list]
        self.assertTrue(any("inappropriate language" in c for c in edit_contents))


if __name__ == "__main__":
    unittest.main()
