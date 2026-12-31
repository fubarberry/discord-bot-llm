# test_decision_model.py
import asyncio
import os
import sys
import types
import unittest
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

for mod in [
    "aiohttp", "google", "google.genai", "google.genai.types", "dotenv",
    "ddgs", "duckduckgo_search"
]:
    if mod not in sys.modules:
        try:
            __import__(mod)
        except ImportError:
            sys.modules[mod] = MagicMock()

import decision_agent
from decision_agent import (
    DEFAULT_DECISION_MODEL,
    RoutingDecision,
    decide_message_routing,
    format_media_context_summary,
    parse_routing_decision,
)
import llm_client
from llm_client import (
    GROUNDING_MODE_GOOGLE,
    GROUNDING_MODE_OFF,
    GROUNDING_MODE_WEBSEARCH,
    format_grounding_mode,
    normalize_grounding_mode,
)
import llm_client_gemini
from search_agent import run_search_augmented_generation
import bot as bot_module
from bot import LLMBot, chunk_discord_message, decision_model_command, grounding_command, info_command, setup


class TestDecisionParsingAndFormatting(unittest.TestCase):

    def test_parse_valid_json(self):
        raw = '{"web_search": true, "search_query": "latest nvidia gpu specs", "image_processing": false}'
        d = parse_routing_decision(raw, allow_web_search=True, has_media=True)
        self.assertTrue(d.needs_web_search)
        self.assertEqual(d.search_query, "latest nvidia gpu specs")
        self.assertFalse(d.needs_image_processing)

    def test_parse_markdown_fenced_json_and_null_string(self):
        raw = '```json\n{"web_search": true, "search_query": "null", "image_processing": true}\n```'
        d = parse_routing_decision(raw, allow_web_search=True, has_media=True)
        self.assertTrue(d.needs_web_search)
        self.assertIsNone(d.search_query)
        self.assertTrue(d.needs_image_processing)

    def test_parse_aliases_and_invariants(self):
        raw = '{"needs_web_search": "true", "query": "weather in Austin", "vision": "yes"}'
        # When allow_web_search=False and has_media=False, both must be clamped to False
        d = parse_routing_decision(raw, allow_web_search=False, has_media=False)
        self.assertFalse(d.needs_web_search)
        self.assertIsNone(d.search_query)
        self.assertFalse(d.needs_image_processing)

    def test_parse_regex_fallback(self):
        raw = "SEARCH: current bitcoin price\nIMAGE_PROCESSING: false"
        d = parse_routing_decision(raw, allow_web_search=True, has_media=True)
        self.assertTrue(d.needs_web_search)
        self.assertEqual(d.search_query, "current bitcoin price")
        self.assertFalse(d.needs_image_processing)

        # Unparseable output should safely preserve image processing if media exists
        d2 = parse_routing_decision("gibberish response", allow_web_search=True, has_media=True)
        self.assertFalse(d2.needs_web_search)
        self.assertTrue(d2.needs_image_processing)

    def test_format_media_context_summary(self):
        summary = format_media_context_summary({
            "has_any_media_candidates": True,
            "current_message": {
                "image_attachments": ["photo.png (image/png)"],
                "embeds": [],
                "urls": [],
                "snapshot_media": {"has_media": False, "attachments": 0, "embeds": 0, "urls": 0},
            },
            "referenced_message": {
                "image_attachments": [],
                "embeds": ["News Preview"],
                "urls": ["https://example.com/news"],
                "snapshot_media": {"has_media": False, "attachments": 0, "embeds": 0, "urls": 0},
            },
            "prompt_is_empty": False,
        })
        self.assertIn("photo.png (image/png)", summary)
        self.assertIn("News Preview", summary)
        self.assertIn("https://example.com/news", summary)


class TestDecideMessageRouting(unittest.IsolatedAsyncioTestCase):

    async def test_uses_gemini_decision_1_even_when_active_provider_is_lmstudio(self):
        captured_calls = []

        async def mock_gemini(**kwargs):
            captured_calls.append(kwargs)
            return '{"web_search": true, "search_query": "python 3.14 release date", "image_processing": false}'

        async def mock_lmstudio(**kwargs):
            raise AssertionError("LM Studio should not be called when Gemini succeeds")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            decision = await decide_message_routing(
                prompt="When was Python 3.14 released?",
                history=[],
                media_context={"has_any_media_candidates": False},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="LMSTUDIO",
                active_model="local-model",
                timeout=5.0,
                fallback_timeout=20.0,
                query_gemini_fn=mock_gemini,
                query_lmstudio_fn=mock_lmstudio,
            )

        self.assertIsNotNone(decision)
        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["model_name"], "gemini-decision-1")
        self.assertEqual(captured_calls[0]["temperature"], 0.0)
        self.assertEqual(captured_calls[0]["max_retries"], 0)
        self.assertEqual(captured_calls[0]["fallback_model"], "gemini-2.5-flash-lite")
        self.assertTrue(decision.needs_web_search)
        self.assertEqual(decision.search_query, "python 3.14 release date")
        self.assertFalse(decision.needs_image_processing)
        self.assertEqual(decision.decision_provider, "GEMINI")
        self.assertEqual(decision.decision_model_used, "gemini-decision-1")
        self.assertFalse(decision.decision_fallback_used)

    async def test_falls_back_to_gemini_fallback_model_on_404_error(self):
        models_called = []

        async def mock_gemini(**kwargs):
            models_called.append(kwargs["model_name"])
            if kwargs["model_name"] == "gemini-decision-1":
                return "⚠️ **Gemini API Error (Model Not Found)**: Model 'gemini-decision-1' was not found."
            return '{"web_search": false, "search_query": null, "image_processing": true}'

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            decision = await decide_message_routing(
                prompt="Describe this screenshot",
                media_context={"has_any_media_candidates": True},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="GEMINI",
                query_gemini_fn=mock_gemini,
            )

        self.assertIsNotNone(decision)
        self.assertEqual(models_called, ["gemini-decision-1", "gemini-2.5-flash-lite"])
        self.assertFalse(decision.needs_web_search)
        self.assertTrue(decision.needs_image_processing)
        self.assertEqual(decision.decision_model_used, "gemini-2.5-flash-lite")
        self.assertTrue(decision.decision_fallback_used)
        self.assertEqual(decision.decision_fallback_reason, "404 model not found")

    async def test_falls_back_to_lmstudio_when_no_gemini_api_key(self):
        lms_calls = []

        async def mock_lmstudio(**kwargs):
            lms_calls.append(kwargs)
            return '{"web_search": true, "search_query": "weather in seattle", "image_processing": false}'

        env_without_key = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        with patch.dict(os.environ, env_without_key, clear=True):
            decision = await decide_message_routing(
                prompt="What's the weather in Seattle?",
                media_context={"has_any_media_candidates": False},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="LMSTUDIO",
                active_model="my-local-model",
                query_lmstudio_fn=mock_lmstudio,
            )

        self.assertIsNotNone(decision)
        self.assertEqual(len(lms_calls), 1)
        self.assertEqual(lms_calls[0]["temperature"], 0.0)
        self.assertFalse(lms_calls[0]["thinking_enabled"])
        self.assertEqual(decision.decision_provider, "LMSTUDIO")
        self.assertEqual(decision.decision_model_used, "my-local-model")
        self.assertTrue(decision.decision_fallback_used)
        self.assertEqual(decision.decision_fallback_reason, "GEMINI_API_KEY missing")
        self.assertTrue(decision.needs_web_search)
        self.assertEqual(decision.search_query, "weather in seattle")

    async def test_decision_fallback_reason_400_and_info_display(self):
        async def mock_gemini(**kwargs):
            if kwargs["model_name"] == "gemini-decision-1":
                return "⚠️ **Gemini API Error**: 400 INVALID_ARGUMENT: Developer instruction is not enabled"
            return '{"web_search": false, "search_query": null, "image_processing": false}'

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            decision = await decide_message_routing(
                prompt="Hi there",
                media_context={"has_any_media_candidates": False},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="GEMINI",
                query_gemini_fn=mock_gemini,
            )

        self.assertIsNotNone(decision)
        self.assertTrue(decision.decision_fallback_used)
        self.assertEqual(
            decision.decision_fallback_reason,
            "400 INVALID_ARGUMENT: Developer instruction is not enabled"
        )

        with patch.object(LLMBot, "load_settings", return_value={"llm_provider": "GEMINI"}), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot = LLMBot()

        bot.last_response_info = {
            "provider": "GEMINI",
            "model": "gemini-4-hydrogen",
            "temperature": 0.7,
            "grounding_mode": "google",
            "grounding_enabled": True,
            "grounding_used": False,
            "system_prompt": "Helpful.",
            "prompt_name": "default",
            "random_mode": False,
            "image_processing_used": False,
            "decision_model": decision.decision_model_used,
            "decision_fallback_used": decision.decision_fallback_used,
            "decision_fallback_reason": decision.decision_fallback_reason,
            "decision_web_search": False,
            "decision_image_processing": False,
        }
        interaction = MagicMock()
        interaction.client = bot
        interaction.response.send_message = AsyncMock()
        await info_command.callback(interaction)
        embed = interaction.response.send_message.call_args[1]["embed"]
        fields = {f.name: f.value for f in embed.fields}
        self.assertEqual(
            fields["🧭 Decision Model"],
            "`gemini-2.5-flash-lite` *(fallback: 400 INVALID_ARGUMENT: Developer instruction is not enabled)*"
        )

    async def test_short_circuits_when_no_web_search_and_no_media(self):
        called = False

        async def mock_gemini(**kwargs):
            nonlocal called
            called = True
            return "{}"

        decision = await decide_message_routing(
            prompt="Tell me a joke",
            media_context={"has_any_media_candidates": False},
            allow_web_search=False,
            query_gemini_fn=mock_gemini,
        )

        self.assertFalse(called)
        self.assertIsNotNone(decision)
        self.assertFalse(decision.needs_web_search)
        self.assertFalse(decision.needs_image_processing)

    async def test_returns_none_when_all_providers_fail(self):
        async def failing_gemini(**kwargs):
            return "⚠️ **Gemini API Error**: Unavailable"

        async def failing_lmstudio(**kwargs):
            return "⚠️ **LM Studio Connection Error**: Refused"

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            decision = await decide_message_routing(
                prompt="Hello?",
                media_context={"has_any_media_candidates": True},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="LMSTUDIO",
                query_gemini_fn=failing_gemini,
                query_lmstudio_fn=failing_lmstudio,
            )

        self.assertIsNone(decision)


class TestSearchAgentAndLLMClientIntegration(unittest.IsolatedAsyncioTestCase):

    async def test_search_agent_skips_step1_when_routing_decision_has_query(self):
        llm_calls = []

        async def mock_query_llm(p, s, h=None, imgs=None):
            llm_calls.append((p, s))
            if "research assistant gathering information" in s:
                return "READY"
            return "Synthesized answer with pre-decided search."

        decision = RoutingDecision(
            needs_web_search=True,
            search_query="latest python 3.14 features",
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )

        fake_results = [
            {"title": "Python 3.14", "href": "https://docs.python.org/3.14/", "body": "New features."}
        ]
        with patch("search_agent.search_duckduckgo", new=AsyncMock(return_value=fake_results)) as mock_ddg:
            res = await run_search_augmented_generation(
                prompt="What is new in Python 3.14?",
                system_prompt="You are helpful.",
                history=[],
                query_llm_fn=mock_query_llm,
                max_search_steps=2,
                routing_decision=decision,
            )

        mock_ddg.assert_called_once_with("latest python 3.14 features", max_results=5)
        # No "AI decision router" call was made to the main LLM
        self.assertFalse(any("AI decision router" in s for _, s in llm_calls))
        self.assertIn("Synthesized answer", res)

    async def test_search_agent_inspects_image_when_web_search_true_but_query_none(self):
        llm_calls = []

        async def mock_query_llm(p, s, h=None, imgs=None):
            llm_calls.append((p, s, imgs))
            if "analyzing an image provided by the user" in s.lower():
                return "SEARCH: NASA confirms water on Mars"
            if "research assistant gathering information" in s:
                return "READY"
            return "Fact check: NASA did confirm evidence of liquid water."

        decision = RoutingDecision(
            needs_web_search=True,
            search_query=None,
            needs_image_processing=True,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        imgs = [{"data": b"fakeimg", "mime_type": "image/png"}]
        fake_results = [{"title": "NASA", "href": "https://nasa.gov/mars", "body": "Water confirmed."}]

        with patch("search_agent.search_duckduckgo", new=AsyncMock(return_value=fake_results)) as mock_ddg:
            res = await run_search_augmented_generation(
                prompt="is this real?",
                system_prompt="You are helpful.",
                history=[],
                query_llm_fn=mock_query_llm,
                max_search_steps=2,
                images=imgs,
                routing_decision=decision,
            )

        mock_ddg.assert_called_once_with("NASA confirms water on Mars", max_results=5)
        self.assertTrue(any("analyzing an image provided by the user" in s.lower() for _, s, _ in llm_calls))
        self.assertIn("NASA", res)

    async def test_llm_client_skips_search_agent_when_decision_says_no_search(self):
        decision = RoutingDecision(
            needs_web_search=False,
            search_query=None,
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        meta = {}
        with patch("llm_client.query_llm", new=AsyncMock(return_value="Direct reply.")) as mock_q, \
             patch("llm_client.run_search_augmented_generation", new=AsyncMock()) as mock_rag:
            res = await llm_client.get_llm_response(
                prompt="Tell me a joke",
                system_prompt="Assistant",
                grounding=True,
                provider="GEMINI",
                model="gemini-2.0-flash",
                metadata=meta,
                routing_decision=decision,
            )

        self.assertEqual(res, "Direct reply.")
        mock_rag.assert_not_called()
        mock_q.assert_called_once()
        self.assertFalse(meta.get("grounding_used"))
        self.assertEqual(meta.get("decision_model"), "gemini-decision-1")
        self.assertFalse(meta.get("decision_web_search"))


class TestBotImageGatingAndCommands(unittest.IsolatedAsyncioTestCase):

    def _make_bot(self):
        with patch.object(LLMBot, "load_settings", return_value={
            "llm_provider": "LMSTUDIO",
            "grounding_enabled": True,
            "gemini_decision_model": "gemini-decision-1",
            "gemini_fallback_model": "gemini-2.5-flash-lite",
        }), patch.object(LLMBot, "load_prompts", return_value={"default": "You are a helpful assistant."}), \
           patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot = LLMBot()
        return bot

    async def test_on_message_skips_image_extraction_when_decision_false(self):
        bot = self._make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)

        ref_att = MagicMock()
        ref_att.content_type = "image/png"
        ref_att.filename = "meme.png"
        ref_att.size = 100

        ref_msg = MagicMock()
        ref_msg.id = 777
        ref_msg.author = MagicMock(id=999, name="Alice")
        ref_msg.content = "Check out this meme I posted earlier"
        ref_msg.attachments = [ref_att]
        ref_msg.embeds = []
        ref_msg.message_snapshots = []

        ref = MagicMock()
        ref.message_id = 777
        ref.type = 0
        ref.resolved = ref_msg

        status_msg = AsyncMock()
        msg = MagicMock()
        msg.id = 888
        msg.author = MagicMock(id=555, name="Bob")
        msg.guild = MagicMock()
        msg.mentions = [bot_user]
        msg.role_mentions = []
        msg.content = "<@12345> what time is it in Tokyo?"
        msg.attachments = []
        msg.embeds = []
        msg.message_snapshots = []
        msg.reference = ref
        msg.webhook_id = None
        msg.channel = MagicMock(id=999)
        msg.channel.fetch_message = AsyncMock(return_value=ref_msg)
        msg.reply = AsyncMock(return_value=status_msg)

        decision = RoutingDecision(
            needs_web_search=True,
            search_query="current time in Tokyo",
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)) as mock_decide, \
             patch("bot._extract_images_from_message", new=AsyncMock()) as mock_extract, \
             patch("bot.get_llm_response", new=AsyncMock(return_value="It is 9:00 AM in Tokyo.")) as mock_llm:
            await bot.on_message(msg)

        mock_decide.assert_called_once()
        dec_media = mock_decide.call_args.kwargs["media_context"]
        self.assertTrue(dec_media["has_any_media_candidates"])
        self.assertEqual(dec_media["referenced_message"]["image_attachments"], ["meme.png (image/png)"])
        mock_extract.assert_not_called()
        mock_llm.assert_called_once()
        self.assertIsNone(mock_llm.call_args.kwargs["images"])
        self.assertEqual(mock_llm.call_args.kwargs["routing_decision"], decision)
        self.assertFalse(bot.last_response_info["image_processing_used"])
        self.assertFalse(bot.last_response_info["decision_image_processing"])
        self.assertTrue(bot.last_response_info["decision_web_search"])

    async def test_on_message_extracts_images_when_decision_true(self):
        bot = self._make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)

        img_att = MagicMock()
        img_att.content_type = "image/png"
        img_att.filename = "chart.png"
        img_att.size = 200

        status_msg = AsyncMock()
        msg = MagicMock()
        msg.id = 889
        msg.author = MagicMock(id=555, name="Bob")
        msg.guild = MagicMock()
        msg.mentions = [bot_user]
        msg.role_mentions = []
        msg.content = "<@12345> what does this chart show?"
        msg.attachments = [img_att]
        msg.embeds = []
        msg.message_snapshots = []
        msg.reference = None
        msg.webhook_id = None
        msg.channel = MagicMock(id=999)
        msg.reply = AsyncMock(return_value=status_msg)

        decision = RoutingDecision(
            needs_web_search=False,
            search_query=None,
            needs_image_processing=True,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        extracted = [{"data": b"pngdata", "mime_type": "image/png", "filename": "chart.png"}]

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot._extract_images_from_message", new=AsyncMock(return_value=extracted)) as mock_extract, \
             patch("bot.get_llm_response", new=AsyncMock(return_value="The chart shows growth.")) as mock_llm:
            await bot.on_message(msg)

        mock_extract.assert_called_once()
        mock_llm.assert_called_once()
        self.assertEqual(mock_llm.call_args.kwargs["images"], extracted)
        self.assertTrue(bot.last_response_info["image_processing_used"])

    async def test_on_message_bare_image_attachment_processes_even_if_decision_false(self):
        bot = self._make_bot()
        bot_user = MagicMock(id=12345, name="TestBot", display_name="TestBot", display_avatar=None)

        img_att = MagicMock()
        img_att.content_type = "image/jpeg"
        img_att.filename = "photo.jpg"
        img_att.size = 300

        status_msg = AsyncMock()
        msg = MagicMock()
        msg.id = 890
        msg.author = MagicMock(id=555, name="Bob")
        msg.guild = MagicMock()
        msg.mentions = [bot_user]
        msg.role_mentions = []
        msg.content = "<@12345>"
        msg.attachments = [img_att]
        msg.embeds = []
        msg.message_snapshots = []
        msg.reference = None
        msg.webhook_id = None
        msg.channel = MagicMock(id=999)
        msg.reply = AsyncMock(return_value=status_msg)

        decision = RoutingDecision(
            needs_web_search=False,
            search_query=None,
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        extracted = [{"data": b"jpgdata", "mime_type": "image/jpeg", "filename": "photo.jpg"}]

        with patch.object(LLMBot, "user", new_callable=PropertyMock, return_value=bot_user), \
             patch.object(bot, "send_via_webhook", new=AsyncMock(return_value=False)), \
             patch("bot.decide_message_routing", new=AsyncMock(return_value=decision)), \
             patch("bot._extract_images_from_message", new=AsyncMock(return_value=extracted)) as mock_extract, \
             patch("bot.get_llm_response", new=AsyncMock(return_value="Nice photo!")) as mock_llm:
            await bot.on_message(msg)

        mock_extract.assert_called_once()
        self.assertEqual(mock_llm.call_args.kwargs["images"], extracted)
        self.assertIn("Describe this image in detail", mock_llm.call_args[0][0])

    async def test_decision_model_settings_command_and_info(self):
        bot = self._make_bot()
        self.assertEqual(bot.gemini_decision_model, DEFAULT_DECISION_MODEL)

        await setup(bot)
        registered = {c.name: c for c in bot.tree.get_commands()}
        self.assertIn("decisionmodel", registered)

        interaction = MagicMock()
        interaction.client = bot
        interaction.guild = None
        interaction.response.send_message = AsyncMock()

        saved_data = {}
        with patch("builtins.open", MagicMock()), \
             patch("json.dump", side_effect=lambda obj, f, **kw: saved_data.update(obj)):
            await decision_model_command.callback(interaction, "gemini-decision-2")

        self.assertEqual(bot.gemini_decision_model, "gemini-decision-2")
        self.assertEqual(saved_data.get("gemini_decision_model"), "gemini-decision-2")
        interaction.response.send_message.assert_called_with(
            "✅ Decision model updated to **gemini-decision-2**.", ephemeral=True
        )

        # Verify /info includes decision model and routing fields
        bot.last_response_info = {
            "provider": "GEMINI",
            "model": "gemini-2.0-flash",
            "temperature": 0.7,
            "grounding_enabled": True,
            "grounding_used": False,
            "system_prompt": "Helpful.",
            "prompt_name": "default",
            "random_mode": False,
            "image_processing_used": False,
            "decision_model": "gemini-decision-1",
            "decision_fallback_used": False,
            "decision_web_search": False,
            "decision_image_processing": False,
        }
        interaction.response.send_message.reset_mock()
        await info_command.callback(interaction)
        embed = interaction.response.send_message.call_args[1]["embed"]
        fields = {f.name: f.value for f in embed.fields}
        self.assertEqual(fields["🧭 Decision Model"], "`gemini-decision-1`")
        self.assertEqual(fields["🧭 Decision Routing"], "Search: **No** | Images: **No**")


class TestGroundingModes(unittest.IsolatedAsyncioTestCase):

    def test_normalize_and_format_grounding_mode(self):
        self.assertEqual(normalize_grounding_mode(True), GROUNDING_MODE_WEBSEARCH)
        self.assertEqual(normalize_grounding_mode(False), GROUNDING_MODE_OFF)
        self.assertEqual(normalize_grounding_mode(None), GROUNDING_MODE_OFF)
        self.assertEqual(normalize_grounding_mode("google"), GROUNDING_MODE_GOOGLE)
        self.assertEqual(normalize_grounding_mode("built-in"), GROUNDING_MODE_GOOGLE)
        self.assertEqual(normalize_grounding_mode("websearch"), GROUNDING_MODE_WEBSEARCH)
        self.assertEqual(normalize_grounding_mode("duckduckgo"), GROUNDING_MODE_WEBSEARCH)
        self.assertEqual(normalize_grounding_mode("off"), GROUNDING_MODE_OFF)
        self.assertEqual(normalize_grounding_mode("unknown"), GROUNDING_MODE_OFF)

        self.assertEqual(format_grounding_mode("google"), "Google Built-in Grounding")
        self.assertEqual(format_grounding_mode("websearch"), "Bot Web Search (DuckDuckGo + Jina)")
        self.assertEqual(format_grounding_mode("off"), "Off (No Web Access)")

    async def test_gemini_native_google_search_attaches_tool_and_formats_citations(self):
        chunk1 = MagicMock()
        chunk1.web = MagicMock(uri="https://weather.com/austin", title="Weather.com - Austin")
        chunk2 = MagicMock()
        chunk2.web = MagicMock(uri="https://www.noaa.gov/forecast", title="")

        grounding_meta = MagicMock()
        grounding_meta.web_search_queries = ["austin weather"]
        grounding_meta.grounding_chunks = [chunk1, chunk2]

        candidate = MagicMock()
        candidate.grounding_metadata = grounding_meta

        fake_response = MagicMock()
        fake_response.text = "Today's weather in Austin is sunny."
        fake_response.candidates = [candidate]

        fake_chat = MagicMock()
        fake_chat.send_message_stream = None
        fake_chat.send_message = AsyncMock(return_value=fake_response)

        fake_client = MagicMock()
        fake_client.aio = MagicMock()
        fake_client.aio.chats = MagicMock()
        fake_client.aio.chats.create = MagicMock(return_value=fake_chat)

        captured_config = {}
        fake_types = MagicMock()
        fake_types.GoogleSearch.return_value = "GOOGLE_SEARCH_OBJ"
        fake_types.Tool.return_value = "GOOGLE_TOOL_OBJ"

        def _capture_config(**kwargs):
            captured_config.update(kwargs)
            return kwargs

        fake_types.GenerateContentConfig.side_effect = _capture_config

        meta = {}
        with patch("llm_client_gemini.types", fake_types):
            res = await llm_client_gemini._execute_gemini_request(
                client=fake_client,
                model_name="gemini-2.5-flash",
                prompt="What is the weather in Austin?",
                system_prompt="You are helpful.",
                history=[],
                images=None,
                temperature=0.7,
                timeout=10.0,
                use_google_search=True,
                metadata=meta,
            )

        fake_types.GoogleSearch.assert_called_once()
        fake_types.Tool.assert_called_once_with(google_search="GOOGLE_SEARCH_OBJ")
        self.assertEqual(captured_config.get("tools"), ["GOOGLE_TOOL_OBJ"])
        self.assertTrue(meta.get("grounding_used"))
        self.assertEqual(meta.get("grounding_method"), "google")
        self.assertEqual(meta.get("google_search_queries"), ["austin weather"])
        self.assertIn("-# Source: [Weather.com - Austin](<https://weather.com/austin>)", res)
        self.assertIn("-# Source: [noaa.gov](<https://www.noaa.gov/forecast>)", res)

    async def test_google_mode_decision_true_uses_native_google_search(self):
        decision = RoutingDecision(
            needs_web_search=True,
            search_query="latest spacex launch",
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        meta = {}
        with patch("llm_client.query_llm", new=AsyncMock(return_value="SpaceX launched today.")) as mock_q, \
             patch("llm_client.run_search_augmented_generation", new=AsyncMock()) as mock_rag:
            res = await llm_client.get_llm_response(
                prompt="When did SpaceX last launch?",
                system_prompt="Assistant",
                grounding="google",
                provider="GEMINI",
                model="gemini-2.5-flash",
                metadata=meta,
                routing_decision=decision,
            )

        self.assertEqual(res, "SpaceX launched today.")
        mock_rag.assert_not_called()
        mock_q.assert_called_once()
        self.assertTrue(mock_q.call_args.kwargs["use_google_search"])
        self.assertEqual(meta.get("grounding_mode"), "google")
        self.assertEqual(meta.get("grounding_resolved_mode"), "google")

    async def test_google_mode_decision_false_omits_google_search_tool(self):
        decision = RoutingDecision(
            needs_web_search=False,
            search_query=None,
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        meta = {}
        with patch("llm_client.query_llm", new=AsyncMock(return_value="Here is a joke.")) as mock_q, \
             patch("llm_client.run_search_augmented_generation", new=AsyncMock()) as mock_rag:
            res = await llm_client.get_llm_response(
                prompt="Tell me a joke",
                system_prompt="Assistant",
                grounding="google",
                provider="GEMINI",
                model="gemini-2.5-flash",
                metadata=meta,
                routing_decision=decision,
            )

        self.assertEqual(res, "Here is a joke.")
        mock_rag.assert_not_called()
        mock_q.assert_called_once()
        self.assertFalse(mock_q.call_args.kwargs["use_google_search"])
        self.assertFalse(meta.get("grounding_used"))

    async def test_google_mode_on_lmstudio_falls_back_to_websearch(self):
        decision = RoutingDecision(
            needs_web_search=True,
            search_query="test query",
            needs_image_processing=False,
            decision_model_used="gemini-decision-1",
            decision_provider="GEMINI",
        )
        meta = {}
        with patch("llm_client.run_search_augmented_generation", new=AsyncMock(return_value="Web search result.")) as mock_rag, \
             patch("llm_client.query_llm", new=AsyncMock()) as mock_q:
            res = await llm_client.get_llm_response(
                prompt="Search something",
                system_prompt="Assistant",
                grounding="google",
                provider="LMSTUDIO",
                metadata=meta,
                routing_decision=decision,
            )

        self.assertEqual(res, "Web search result.")
        mock_rag.assert_called_once()
        mock_q.assert_not_called()
        self.assertEqual(meta.get("grounding_mode"), "google")
        self.assertEqual(meta.get("grounding_resolved_mode"), "websearch")

    async def test_off_mode_disables_all_web_access(self):
        decision = RoutingDecision(
            needs_web_search=True,
            search_query="should not run",
            needs_image_processing=False,
        )
        meta = {}
        with patch("llm_client.query_llm", new=AsyncMock(return_value="Offline answer.")) as mock_q, \
             patch("llm_client.run_search_augmented_generation", new=AsyncMock()) as mock_rag:
            res = await llm_client.get_llm_response(
                prompt="Hello",
                system_prompt="Assistant",
                grounding="off",
                provider="GEMINI",
                model="gemini-2.5-flash",
                metadata=meta,
                routing_decision=decision,
            )

        self.assertEqual(res, "Offline answer.")
        mock_rag.assert_not_called()
        mock_q.assert_called_once()
        self.assertFalse(mock_q.call_args.kwargs.get("use_google_search", False))
        self.assertFalse(meta.get("grounding_enabled"))

    async def test_grounding_command_modes_legacy_migration_and_websearch_removed(self):
        # Legacy settings migration: grounding_enabled=True -> websearch, False -> off
        with patch.object(LLMBot, "load_settings", return_value={"grounding_enabled": True, "llm_provider": "LMSTUDIO"}), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot_true = LLMBot()
            self.assertEqual(bot_true.grounding_mode, GROUNDING_MODE_WEBSEARCH)
            self.assertTrue(bot_true.grounding_enabled)

        with patch.object(LLMBot, "load_settings", return_value={"grounding_enabled": False, "llm_provider": "LMSTUDIO"}), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot_false = LLMBot()
            self.assertEqual(bot_false.grounding_mode, GROUNDING_MODE_OFF)
            self.assertFalse(bot_false.grounding_enabled)

        # Setup command tree: /grounding present, /websearch removed
        await setup(bot_false)
        registered = {c.name: c for c in bot_false.tree.get_commands()}
        self.assertIn("grounding", registered)
        self.assertNotIn("websearch", registered)

        interaction = MagicMock()
        interaction.client = bot_false
        interaction.response.send_message = AsyncMock()

        saved_data = {}
        with patch("builtins.open", MagicMock()), \
             patch("json.dump", side_effect=lambda obj, f, **kw: saved_data.update(obj)):
            # Select google while on LMSTUDIO -> includes fallback note
            choice_google = bot_module.app_commands.Choice(name="Google Built-in Grounding (Gemini)", value="google")
            await grounding_command.callback(interaction, choice_google)
            self.assertEqual(bot_false.grounding_mode, "google")
            self.assertEqual(saved_data.get("grounding_mode"), "google")
            self.assertTrue(saved_data.get("grounding_enabled"))
            msg_google = interaction.response.send_message.call_args[0][0]
            self.assertIn("Google Built-in Grounding", msg_google)
            self.assertIn("LMSTUDIO", msg_google)

            # Select websearch
            choice_ws = bot_module.app_commands.Choice(name="Bot Web Search (DuckDuckGo + Jina)", value="websearch")
            await grounding_command.callback(interaction, choice_ws)
            self.assertEqual(bot_false.grounding_mode, "websearch")
            self.assertEqual(saved_data.get("grounding_mode"), "websearch")

            # Select off
            choice_off = bot_module.app_commands.Choice(name="Off (No Web Access)", value="off")
            await grounding_command.callback(interaction, choice_off)
            self.assertEqual(bot_false.grounding_mode, "off")
            self.assertFalse(bot_false.grounding_enabled)
            self.assertEqual(saved_data.get("grounding_mode"), "off")

        # Verify /info displays grounding mode name
        bot_false.last_response_info = {
            "provider": "LMSTUDIO",
            "model": "local-model",
            "temperature": 0.7,
            "grounding_mode": "google",
            "grounding_resolved_mode": "websearch",
            "grounding_enabled": True,
            "grounding_used": True,
            "system_prompt": "Helpful.",
            "prompt_name": "default",
            "random_mode": False,
            "image_processing_used": False,
        }
        interaction.response.send_message.reset_mock()
        await info_command.callback(interaction)
        embed = interaction.response.send_message.call_args[1]["embed"]
        fields = {f.name: f.value for f in embed.fields}
        self.assertEqual(
            fields["🌍 Grounding Setting"],
            "**Google Built-in Grounding *(fallback: Bot Web Search)***"
        )

    async def test_info_displays_fallback_reason_and_retry_recovery(self):
        with patch.object(LLMBot, "load_settings", return_value={"llm_provider": "GEMINI"}), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot = LLMBot()

        interaction = MagicMock()
        interaction.client = bot
        interaction.response.send_message = AsyncMock()

        # Case 1: Fallback used with reason
        bot.last_response_info = {
            "provider": "GEMINI",
            "model": "gemini-2.5-flash-lite",
            "temperature": 0.7,
            "grounding_mode": "off",
            "grounding_enabled": False,
            "grounding_used": False,
            "system_prompt": "Helpful.",
            "prompt_name": "default",
            "random_mode": False,
            "image_processing_used": False,
            "fallback_used": True,
            "fallback_model": "gemini-2.5-flash-lite",
            "fallback_reason": "503 unavailable after 2 retries",
            "primary_retries": 2,
        }
        await info_command.callback(interaction)
        embed1 = interaction.response.send_message.call_args[1]["embed"]
        fields1 = {f.name: f.value for f in embed1.fields}
        self.assertEqual(fields1["🔄 Fallback Used"], "**Yes** *(503 unavailable after 2 retries)*")
        self.assertIn("Primary TTFT:", fields1["⏱️ Timeout"])

        # Case 2: Primary recovered after 1 retry
        interaction.response.send_message.reset_mock()
        bot.last_response_info["fallback_used"] = False
        bot.last_response_info["fallback_reason"] = None
        bot.last_response_info["primary_retries"] = 1
        await info_command.callback(interaction)
        embed2 = interaction.response.send_message.call_args[1]["embed"]
        fields2 = {f.name: f.value for f in embed2.fields}
        self.assertEqual(fields2["🔄 Fallback Used"], "**No** *(recovered after 1 retry)*")


class TestDiscordMessageChunking(unittest.IsolatedAsyncioTestCase):

    def test_short_message_unchanged(self):
        msg = "Hello world!\n\n-# Source: [Example](<https://example.com>)"
        self.assertEqual(chunk_discord_message(msg, max_len=2000), [msg])

    def test_keeps_source_block_intact_on_boundary(self):
        body = "Here is the detailed answer. " * 62  # ~1798 chars
        s1 = "-# Source: [Site One](<https://vertexaisearch.cloud.google.com/grounding-api-redirect/" + ("a" * 350) + ">)"
        s2 = "-# Source: [Site Two](<https://vertexaisearch.cloud.google.com/grounding-api-redirect/" + ("b" * 350) + ">)"
        s3 = "-# Source: [Site Three](<https://vertexaisearch.cloud.google.com/grounding-api-redirect/" + ("c" * 350) + ">)"
        full = f"{body.strip()}\n\n{s1}\n{s2}\n{s3}"

        parts = chunk_discord_message(full, max_len=2000)
        self.assertEqual(len(parts), 2)
        for p in parts:
            self.assertLessEqual(len(p), 2000)
        self.assertNotIn("-# Source:", parts[0])
        self.assertIn(s1, parts[1])
        self.assertIn(s2, parts[1])
        self.assertIn(s3, parts[1])

    def test_splits_between_long_source_lines_without_breaking_links(self):
        body = "Short summary.\n\n"
        sources = [
            f"-# Source: [Site {i}](<https://vertexaisearch.cloud.google.com/grounding-api-redirect/{chr(97+i) * 420}>)"
            for i in range(5)
        ]
        full = body + "\n".join(sources)

        parts = chunk_discord_message(full, max_len=2000)
        self.assertGreaterEqual(len(parts), 2)
        for p in parts:
            self.assertLessEqual(len(p), 2000)
        joined = "\n".join(parts)
        for src in sources:
            # Every single source line must appear intact inside a single chunk
            self.assertTrue(any(src in p for p in parts), f"Source broken across chunks: {src[:60]}")
            self.assertIn(src, joined)

    def test_does_not_split_inline_markdown_link(self):
        prefix = ("word " * 395).strip()  # ~1974 chars
        link = "[Wikipedia - Python Programming](<https://en.wikipedia.org/wiki/Python_(programming_language)>)"
        full = f"{prefix} {link} and more text after."

        parts = chunk_discord_message(full, max_len=2000)
        self.assertEqual(len(parts), 2)
        for p in parts:
            self.assertLessEqual(len(p), 2000)
        self.assertIn(link, parts[1])

    def test_hard_splits_unbreakable_token(self):
        long_token = "A" * 4500
        parts = chunk_discord_message(long_token, max_len=2000)
        self.assertEqual([len(p) for p in parts], [2000, 2000, 500])

    async def test_send_via_webhook_uses_smart_chunking(self):
        with patch.object(LLMBot, "load_settings", return_value={"llm_provider": "GEMINI"}), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot = LLMBot()

        webhook = MagicMock()
        webhook.send = AsyncMock()
        bot.get_webhook_for_channel = AsyncMock(return_value=(webhook, None))

        body = "Answer line. " * 145  # ~1885 chars
        source_line = "-# Source: [Long Google Source](<https://vertexaisearch.cloud.google.com/grounding-api-redirect/" + ("x" * 260) + ">)"
        content = f"{body.strip()}\n\n{source_line}"

        channel = MagicMock()
        ok = await bot.send_via_webhook(channel=channel, content=content, username="Bot", avatar_url="https://example.com/a.png")
        self.assertTrue(ok)
        self.assertEqual(webhook.send.call_count, 2)
        sent_chunks = [c.kwargs["content"] for c in webhook.send.call_args_list]
        self.assertTrue(all(len(c) <= 2000 for c in sent_chunks))
        self.assertTrue(all(c.kwargs.get("wait") is True for c in webhook.send.call_args_list))
        self.assertIn(source_line, sent_chunks[1])

    async def test_send_via_webhook_waits_per_chunk_to_preserve_order_with_sources_last(self):
        with patch.object(LLMBot, "load_settings", return_value={"llm_provider": "GEMINI"}), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot = LLMBot()

        webhook = MagicMock()
        webhook.send = AsyncMock()
        bot.get_webhook_for_channel = AsyncMock(return_value=(webhook, None))

        part_one = ("First two thirds of the summary. " * 55).strip()  # ~1815 chars
        part_two = ("Final third of the summary. " * 32).strip()       # ~896 chars
        sources = "\n".join(
            f"-# Source: [Site {i}](<https://vertexaisearch.cloud.google.com/grounding-api-redirect/{chr(97+i) * 320}>)"
            for i in range(4)
        )
        content = f"{part_one}\n\n{part_two}\n\n{sources}\n-# System prompt: american"

        channel = MagicMock()
        ok = await bot.send_via_webhook(channel=channel, content=content, username="Bot", avatar_url="https://example.com/a.png")
        self.assertTrue(ok)
        self.assertEqual(webhook.send.call_count, 3)

        calls = webhook.send.call_args_list
        self.assertTrue(all(c.kwargs.get("wait") is True for c in calls))
        sent_chunks = [c.kwargs["content"] for c in calls]
        self.assertIn("First two thirds of the summary.", sent_chunks[0])
        self.assertNotIn("-# Source:", sent_chunks[0])
        self.assertIn("Final third of the summary.", sent_chunks[1])
        self.assertNotIn("-# Source:", sent_chunks[1])
        self.assertTrue(sent_chunks[2].startswith("-# Source:"))
        self.assertIn("-# System prompt: american", sent_chunks[2])

    def test_mid_response_sources_are_consolidated_to_end_before_chunking(self):
        first_part = ("First section of the summary. " * 60).strip()  # ~1800 chars
        mid_sources = (
            "-# Source: [Site One](<https://example.com/one>)\n"
            "-# Source: [Site Two](<https://example.com/two>)"
        )
        final_part = ("Final section of the summary. " * 30).strip()  # ~900 chars
        content = f"{first_part}\n\n{mid_sources}\n\n{final_part}\n\n-# System prompt: american"

        parts = chunk_discord_message(content, max_len=2000)
        self.assertEqual(len(parts), 2)
        self.assertNotIn("-# Source:", parts[0])
        self.assertIn("Final section of the summary.", parts[1])
        # Sources must appear AFTER the final section and ABOVE the system prompt footer
        final_idx = parts[1].index("Final section of the summary.")
        src1_idx = parts[1].index("-# Source: [Site One](<https://example.com/one>)")
        src2_idx = parts[1].index("-# Source: [Site Two](<https://example.com/two>)")
        footer_idx = parts[1].index("-# System prompt: american")
        self.assertLess(final_idx, src1_idx)
        self.assertLess(src1_idx, src2_idx)
        self.assertLess(src2_idx, footer_idx)

    def test_code_block_source_example_not_moved(self):
        content = (
            "Here is how citations look:\n"
            "```markdown\n"
            "-# Source: [Example](<https://example.com>)\n"
            "```\n"
            "And here is the rest of the explanation."
        )
        parts = chunk_discord_message(content, max_len=2000)
        self.assertEqual(parts, [content])


class TestGeminiDecisionsAPI(unittest.IsolatedAsyncioTestCase):

    def test_is_gemini_decisions_api_model(self):
        self.assertTrue(llm_client_gemini.is_gemini_decisions_api_model("gemini-decision-1"))
        self.assertTrue(llm_client_gemini.is_gemini_decisions_api_model("models/gemini-decision-1"))
        self.assertTrue(llm_client_gemini.is_gemini_decisions_api_model("  GEMINI-DECISION-1-preview "))
        self.assertFalse(llm_client_gemini.is_gemini_decisions_api_model("gemini-2.5-flash-lite"))
        self.assertFalse(llm_client_gemini.is_gemini_decisions_api_model("gemini-3.5-flash-lite"))
        self.assertFalse(llm_client_gemini.is_gemini_decisions_api_model(None))

    def test_parse_decisions_api_response_answers_and_results(self):
        resp_answers = {
            "answers": {
                "web_search": {"type": "noul", "noul": 0.92, "confidence": 0.92},
                "image_processing": {"type": "noul", "noul": 0.08, "confidence": 0.92},
            },
            "usage": {"total_input_tokens": 50, "total_output_tokens": 0},
        }
        d = decision_agent.parse_decisions_api_response(resp_answers, allow_web_search=True, has_media=True)
        self.assertTrue(d.needs_web_search)
        self.assertIsNone(d.search_query)
        self.assertFalse(d.needs_image_processing)

        # Also support `results` + `probability` shape and enforce invariants
        resp_results = {
            "results": {
                "web_search": {"probability": 0.85},
                "image_processing": {"probability": 0.95},
            }
        }
        d2 = decision_agent.parse_decisions_api_response(resp_results, allow_web_search=False, has_media=False)
        self.assertFalse(d2.needs_web_search)
        self.assertFalse(d2.needs_image_processing)

        # Missing image_processing answer with media present should default safely to True
        d3 = decision_agent.parse_decisions_api_response({"answers": {}}, allow_web_search=True, has_media=True)
        self.assertFalse(d3.needs_web_search)
        self.assertTrue(d3.needs_image_processing)

    async def test_decide_message_routing_uses_decisions_api_for_gemini_decision_1(self):
        captured = {}

        async def mock_decisions_api(input_text, questions, model_name, timeout=None):
            captured["input_text"] = input_text
            captured["questions"] = questions
            captured["model_name"] = model_name
            captured["timeout"] = timeout
            return {
                "answers": {
                    "web_search": {"type": "noul", "noul": 0.96, "confidence": 0.96},
                    "image_processing": {"type": "noul", "noul": 0.88, "confidence": 0.88},
                }
            }

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
             patch("decision_agent.get_gemini_decisions_response", side_effect=mock_decisions_api):
            decision = await decide_message_routing(
                prompt="Is this news headline real?",
                history=[{"role": "user", "content": "Look at this"}],
                media_context={
                    "has_any_media_candidates": True,
                    "current_message": {"image_attachments": ["headline.png (image/png)"]},
                },
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="GEMINI",
                active_model="gemini-3.5-flash-lite",
                timeout=5.0,
            )

        self.assertIsNotNone(decision)
        self.assertEqual(captured["model_name"], "gemini-decision-1")
        self.assertEqual(captured["timeout"], 5.0)
        self.assertIn("web_search", captured["questions"])
        self.assertIn("image_processing", captured["questions"])
        self.assertEqual(captured["questions"]["web_search"]["type"], "noul")
        self.assertEqual(captured["questions"]["image_processing"]["type"], "noul")
        self.assertTrue(decision.needs_web_search)
        self.assertIsNone(decision.search_query)
        self.assertTrue(decision.needs_image_processing)
        self.assertEqual(decision.decision_provider, "GEMINI")
        self.assertEqual(decision.decision_model_used, "gemini-decision-1")
        self.assertFalse(decision.decision_fallback_used)

    async def test_decisions_api_error_falls_back_to_fallback_model(self):
        async def failing_decisions_api(**kwargs):
            return "⚠️ **Gemini API Error (Timeout)**: The request to model `gemini-decision-1` timed out after 5.0s."

        fallback_calls = []

        async def mock_gemini_fallback(**kwargs):
            fallback_calls.append(kwargs["model_name"])
            return '{"web_search": false, "search_query": null, "image_processing": false}'

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            decision = await decide_message_routing(
                prompt="Hello!",
                media_context={"has_any_media_candidates": False},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="GEMINI",
                active_model="gemini-3.5-flash-lite",
                query_gemini_decision_fn=failing_decisions_api,
                query_gemini_fn=mock_gemini_fallback,
            )

        self.assertIsNotNone(decision)
        self.assertEqual(fallback_calls, ["gemini-2.5-flash-lite"])
        self.assertTrue(decision.decision_fallback_used)
        self.assertEqual(decision.decision_model_used, "gemini-2.5-flash-lite")
        self.assertEqual(decision.decision_fallback_reason, "timeout after 5.0s")

    async def test_get_gemini_decisions_response_http_request_and_error(self):
        captured_post = {}

        class _FakeResponse:
            def __init__(self, status, body):
                self.status = status
                self._body = body

            async def text(self):
                return self._body

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        class _FakeSession:
            def __init__(self, response):
                self._response = response

            def post(self, url, headers=None, json=None):
                captured_post["url"] = url
                captured_post["headers"] = headers
                captured_post["json"] = json
                return self._response

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

        ok_resp = _FakeResponse(200, '{"answers": {"web_search": {"type": "noul", "noul": 0.91}}}')
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-api-key"}), \
             patch.object(llm_client_gemini.aiohttp, "ClientSession", return_value=_FakeSession(ok_resp)):
            res = await llm_client_gemini.get_gemini_decisions_response(
                input_text="What is the weather today?",
                questions={"web_search": {"type": "noul", "instructions": "Needs web search?"}},
                model_name="gemini-decision-1",
                timeout=5.0,
            )

        self.assertIsInstance(res, dict)
        self.assertEqual(captured_post["url"], "https://generativelanguage.googleapis.com/v1beta/decisions")
        self.assertEqual(captured_post["headers"]["x-goog-api-key"], "test-api-key")
        self.assertEqual(captured_post["json"]["model"], "gemini-decision-1")
        self.assertEqual(res["answers"]["web_search"]["noul"], 0.91)

        err_resp = _FakeResponse(404, '{"error": {"code": 404, "message": "Model not found", "status": "NOT_FOUND"}}')
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-api-key"}), \
             patch.object(llm_client_gemini.aiohttp, "ClientSession", return_value=_FakeSession(err_resp)):
            err_res = await llm_client_gemini.get_gemini_decisions_response(
                input_text="Hello",
                questions={"web_search": {"type": "noul", "instructions": "Needs web search?"}},
                model_name="gemini-decision-1",
                timeout=5.0,
            )

        self.assertIsInstance(err_res, str)
        self.assertTrue(err_res.startswith("⚠️"))
        self.assertIn("Model Not Found", err_res)

    async def test_file_output_decision_routing_and_explicit_request_detection(self):
        # Explicit natural-language file request regex: positives & non-false-positives
        self.assertTrue(decision_agent.prompt_requests_file_output("put this in a text file"))
        self.assertTrue(decision_agent.prompt_requests_file_output("put this in a markdown file"))
        self.assertTrue(decision_agent.prompt_requests_file_output("Export the transcript as a .txt file"))
        self.assertTrue(decision_agent.prompt_requests_file_output("Export this guide as a .md file"))
        self.assertTrue(decision_agent.prompt_requests_file_output("send this config as a .json file"))
        self.assertTrue(decision_agent.prompt_requests_file_output("attach it as a file please"))
        self.assertTrue(decision_agent.prompt_requests_file_output("give me your answer as a txt file"))
        self.assertFalse(decision_agent.prompt_requests_file_output("how do I write to a text file in Python?"))
        self.assertFalse(decision_agent.prompt_requests_file_output("explain the history of Rome in detail"))
        self.assertFalse(decision_agent.prompt_requests_file_output("what is a .txt file?"))
        self.assertFalse(decision_agent.prompt_requests_file_output("what is a .md file?"))

        # JSON + regex fallback parsing and allow_file_output invariant
        d_json = parse_routing_decision(
            '{"web_search": false, "image_processing": false, "file_output": true}',
            allow_web_search=False,
            allow_file_output=True,
        )
        self.assertTrue(d_json.wants_file_output)
        d_disallowed = parse_routing_decision(
            '{"web_search": false, "image_processing": false, "file_output": true}',
            allow_web_search=False,
            allow_file_output=False,
        )
        self.assertFalse(d_disallowed.wants_file_output)
        d_regex = parse_routing_decision(
            "NO_SEARCH\nFILE_OUTPUT: yes",
            allow_web_search=False,
            allow_file_output=True,
        )
        self.assertTrue(d_regex.wants_file_output)

        # Decisions API conservative threshold (default 0.65): borderline 0.58 stays False, 0.78 is True
        d_borderline = decision_agent.parse_decisions_api_response(
            {"answers": {"file_output": {"type": "noul", "noul": 0.58}}},
            allow_web_search=False,
            allow_image_generation=False,
            allow_file_output=True,
        )
        self.assertFalse(d_borderline.wants_file_output)
        d_confident = decision_agent.parse_decisions_api_response(
            {"answers": {"file_output": {"type": "noul", "noul": 0.78}}},
            allow_web_search=False,
            allow_image_generation=False,
            allow_file_output=True,
        )
        self.assertTrue(d_confident.wants_file_output)
        d_disabled = decision_agent.parse_decisions_api_response(
            {"answers": {"file_output": {"type": "noul", "noul": 0.99}}},
            allow_web_search=False,
            allow_image_generation=False,
            allow_file_output=False,
        )
        self.assertFalse(d_disabled.wants_file_output)

        # decide_message_routing includes file_output question only when allow_file_output=True
        captured = {}

        async def _fake_dec(input_text, questions, model_name, timeout=None):
            captured["questions"] = dict(questions)
            return {"answers": {"file_output": {"type": "noul", "noul": 0.1}}}

        res_off = await decide_message_routing(
            prompt="write a python program",
            allow_web_search=True,
            allow_file_output=False,
            query_gemini_decision_fn=_fake_dec,
        )
        self.assertNotIn("file_output", captured["questions"])
        self.assertFalse(res_off.wants_file_output)

        # Explicit request fallback triggers wants_file_output even if model scored low
        res_explicit = await decide_message_routing(
            prompt="put this list in a text file",
            allow_web_search=False,
            allow_file_output=True,
            query_gemini_decision_fn=_fake_dec,
        )
        self.assertIn("file_output", captured["questions"])
        self.assertTrue(res_explicit.wants_file_output)

        # Replied-to context asking for a text file must NOT trigger explicit fallback on current user's casual reply
        res_reply = await decide_message_routing(
            prompt='[Context: Replying to a message by Alice: "put this in a text file"]\n\nlol thanks',
            allow_web_search=False,
            allow_file_output=True,
            query_gemini_decision_fn=_fake_dec,
        )
        self.assertFalse(res_reply.wants_file_output)


if __name__ == "__main__":
    unittest.main()
