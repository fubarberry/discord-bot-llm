# test_cost_command.py
import asyncio
import base64
import json
import os
import sys
import types
import unittest
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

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

        @staticmethod
        def gold():
            return 0xF1C40F

    class _FakeField:
        def __init__(self, name, value, inline=False):
            self.name = name
            self.value = value
            self.inline = inline

    class _FakeFooter:
        def __init__(self, text=""):
            self.text = text

    class _FakeEmbed:
        def __init__(self, title="", description="", color=None):
            self.title = title
            self.description = description
            self.color = color
            self.fields = []
            self.footer = None

        def add_field(self, name, value, inline=False):
            self.fields.append(_FakeField(name, value, inline))

        def set_footer(self, text=""):
            self.footer = _FakeFooter(text=text)

    class _FakeMessage:
        message_snapshots = []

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
    discord_mod.NotFound = type("NotFound", (Exception,), {})
    discord_mod.HTTPException = type("HTTPException", (Exception,), {})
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
else:
    # When another offline test file ran first with an older fake discord stub,
    # supplement only the missing Color.gold / Embed.set_footer helpers on the fake stub.
    if getattr(discord.Color, "__module__", "") != "discord.colour" and not hasattr(discord.Color, "gold"):
        discord.Color.gold = staticmethod(lambda: 0xF1C40F)
    if getattr(discord.Embed, "__module__", "") != "discord.embeds" and not hasattr(discord.Embed, "set_footer"):
        def _stub_set_footer(self, text=""):
            self.footer = types.SimpleNamespace(text=text)
        discord.Embed.set_footer = _stub_set_footer

for mod in ["aiohttp", "google", "google.genai", "google.genai.types", "dotenv", "ddgs", "duckduckgo_search"]:
    if mod not in sys.modules:
        try:
            __import__(mod)
        except ImportError:
            sys.modules[mod] = MagicMock()

import pricing
import llm_client_gemini
import llm_client_lmstudio
import llm_client
import decision_agent
import bot as bot_module


class _FakeEnum:
    def __init__(self, value):
        self.value = value


class TestPricingLookupAndRates(unittest.TestCase):

    def test_exact_model_rates(self):
        cases = [
            ("gemini-4-hydrogen", 1.50, 7.50, 0.075, None, "per_query", 14.0),
            ("gemini-4-neon", 3.00, 15.00, 0.15, None, "per_query", 14.0),
            ("gemini-4-carbon", 4.00, 20.00, 0.20, None, "per_query", 14.0),
            ("gemini-3.5-flash-lite", 0.30, 2.50, 0.03, None, "per_query", 14.0),
            ("gemini-3.1-pro-preview", 2.00, 12.00, 0.20, None, "per_query", 14.0),
            ("gemini-2.5-pro", 1.25, 10.00, 0.125, None, "per_prompt", 35.0),
            ("gemini-2.5-flash-lite", 0.10, 0.40, 0.01, None, "per_prompt", 35.0),
            ("gemini-decision-1", 0.10, 0.0, 0.0, None, "none", 0.0),
            ("gemini-nano-banana-3", 1.50, 7.50, 0.0, 30.00, "per_query", 14.0),
            ("gemini-3.1-flash-image", 0.50, 3.00, 0.0, 60.00, "per_query", 14.0),
            ("gemini-3-pro-image", 2.00, 12.00, 0.0, 120.00, "per_query", 14.0),
            ("gemma-4-27b-it", 0.0, 0.0, 0.0, None, "none", 0.0),
        ]
        for model, exp_in, exp_out, exp_cache, exp_img_out, exp_gmode, exp_grate in cases:
            with self.subTest(model=model):
                p = pricing.get_model_pricing(model, as_of_date=date(2026, 12, 28))
                self.assertIsNotNone(p)
                self.assertEqual(p.input_per_1m, exp_in)
                self.assertEqual(p.output_per_1m, exp_out)
                self.assertEqual(p.cached_input_per_1m, exp_cache)
                self.assertEqual(p.image_output_per_1m, exp_img_out)
                self.assertEqual(p.grounding_billing_mode, exp_gmode)
                self.assertEqual(p.grounding_rate_per_1k, exp_grate)

    def test_date_aware_38_and_36_flash_pricing(self):
        for model in ("gemini-3.8-flash", "gemini-3.6-flash"):
            promo = pricing.get_model_pricing(model, as_of_date=date(2026, 12, 31))
            self.assertEqual((promo.input_per_1m, promo.output_per_1m, promo.cached_input_per_1m), (0.75, 3.75, 0.075))
            std = pricing.get_model_pricing(model, as_of_date=date(2027, 1, 1))
            self.assertEqual((std.input_per_1m, std.output_per_1m, std.cached_input_per_1m), (1.50, 7.50, 0.15))

    def test_normalization_and_specificity_guards(self):
        self.assertEqual(
            pricing.get_model_pricing("models/GEMINI-2.5-FLASH-001").model_key,
            "gemini-2.5-flash",
        )
        p_31 = pricing.get_model_pricing("models/gemini-3.1-pro-preview-05-2026")
        self.assertEqual(p_31.model_key, "gemini-3.1-pro")
        self.assertEqual((p_31.input_per_1m, p_31.output_per_1m), (2.00, 12.00))
        # Specificity guards: unknown -lite/-image/-pro variants must NOT collapse to base models
        self.assertIsNone(pricing.get_model_pricing("gemini-4-hydrogen-lite"))
        self.assertIsNone(pricing.get_model_pricing("gemini-4-hydrogen-image"))
        self.assertIsNone(pricing.get_model_pricing("gemini-2.5-flash-pro-custom"))
        self.assertIsNone(pricing.get_model_pricing("my-custom-tuned-gemini"))

    def test_long_context_threshold_31_pro_and_25_pro(self):
        # <=200k uses standard tier; >200k uses long-context tier
        short_31 = pricing.calculate_call_cost(
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-3.1-pro-preview",
                usage={"prompt_tokens": 200_000, "candidates_tokens": 1_000, "cached_tokens": 100_000},
            )
        )
        self.assertFalse(short_31["long_context"])
        # 100k uncached * $2/1M + 100k cached * $0.20/1M + 1k out * $12/1M = 0.20 + 0.02 + 0.012
        self.assertAlmostEqual(short_31["total_cost"], 0.232, places=8)

        long_31 = pricing.calculate_call_cost(
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-3.1-pro-preview",
                usage={"prompt_tokens": 200_001, "candidates_tokens": 1_000, "cached_tokens": 100_000},
            )
        )
        self.assertTrue(long_31["long_context"])
        # 100,001 uncached * $4/1M + 100k cached * $0.40/1M + 1k out * $18/1M
        self.assertAlmostEqual(
            long_31["total_cost"],
            (100_001 / 1e6) * 4.00 + (100_000 / 1e6) * 0.40 + (1_000 / 1e6) * 18.00,
            places=8,
        )

        long_25 = pricing.calculate_call_cost(
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-2.5-pro",
                usage={"prompt_tokens": 250_000, "candidates_tokens": 2_000, "cached_tokens": 50_000},
            )
        )
        self.assertTrue(long_25["long_context"])
        self.assertAlmostEqual(
            long_25["total_cost"],
            (200_000 / 1e6) * 2.50 + (50_000 / 1e6) * 0.25 + (2_000 / 1e6) * 15.00,
            places=8,
        )

    def test_format_usd(self):
        self.assertEqual(pricing.format_usd(0.0), "$0.00")
        self.assertEqual(pricing.format_usd(0.0000005), "<$0.000001")
        self.assertEqual(pricing.format_usd(0.0000324), "$0.000032")
        self.assertEqual(pricing.format_usd(0.03512), "$0.0351")
        self.assertEqual(pricing.format_usd(12.345), "$12.35")


class TestUsageExtractionAndCostMath(unittest.TestCase):

    def test_magic_mock_safety(self):
        mock_chunk = MagicMock()
        self.assertIsNone(pricing.extract_usage_from_gemini_response(mock_chunk))
        self.assertIsNone(pricing.extract_usage_from_decisions_response({"usage": {"total_input_tokens": True}}))
        self.assertIsNone(pricing.extract_usage_from_openai_response({"usage": {"prompt_tokens": MagicMock()}}))

    def test_input_modalities_cache_tool_use_and_thinking(self):
        sdk_usage = types.SimpleNamespace(
            prompt_token_count=2000,
            cached_content_token_count=500,
            tool_use_prompt_token_count=100,
            candidates_token_count=400,
            thoughts_token_count=300,
            total_token_count=2800,
            prompt_tokens_details=[
                types.SimpleNamespace(modality=_FakeEnum("MediaModality.TEXT"), token_count=700),
                types.SimpleNamespace(modality=_FakeEnum("MediaModality.IMAGE"), token_count=1100),
                types.SimpleNamespace(modality=_FakeEnum("MediaModality.AUDIO"), token_count=200),
            ],
            cache_tokens_details=[
                types.SimpleNamespace(modality=_FakeEnum("TEXT"), token_count=400),
                types.SimpleNamespace(modality=_FakeEnum("IMAGE"), token_count=100),
            ],
            candidates_tokens_details=[
                types.SimpleNamespace(modality=_FakeEnum("TEXT"), token_count=400),
            ],
        )
        extracted = pricing.extract_usage_from_gemini_response(types.SimpleNamespace(usage_metadata=sdk_usage))
        self.assertIsNotNone(extracted)

        cost = pricing.calculate_call_cost(
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-3-flash-preview",
                usage=extracted,
                input_image_count=1,
            )
        )
        # Uncached: text=300, image=1000, audio=200 (sum=1500 = 2000-500)
        self.assertEqual(cost["input_text_tokens"], 300)
        self.assertEqual(cost["input_image_tokens"], 1000)
        self.assertEqual(cost["input_audio_tokens"], 200)
        self.assertEqual(cost["cached_tokens"], 500)
        self.assertEqual(cost["tool_use_prompt_tokens"], 100)
        self.assertEqual(cost["output_text_tokens"], 400)
        self.assertEqual(cost["thoughts_tokens"], 300)
        expected = (
            (300 / 1e6) * 0.50
            + (1000 / 1e6) * 0.50
            + (200 / 1e6) * 1.00
            + (500 / 1e6) * 0.05
            + (100 / 1e6) * 0.50
            + (400 / 1e6) * 3.00
            + (300 / 1e6) * 3.00
        )
        self.assertAlmostEqual(cost["total_cost"], expected, places=9)

    def test_image_generation_exact_and_estimated_fallback(self):
        rest_resp = {
            "usageMetadata": {
                "promptTokenCount": 1150,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 30},
                    {"modality": "IMAGE", "tokenCount": 1120},
                ],
                "candidatesTokenCount": 1140,
                "candidatesTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 20},
                    {"modality": "IMAGE", "tokenCount": 1120},
                ],
                "thoughtsTokenCount": 100,
                "totalTokenCount": 2390,
            }
        }
        usage = pricing.extract_usage_from_gemini_response(rest_resp)
        exact_cost = pricing.calculate_call_cost(
            pricing.build_api_call_record(
                stage="image_generation",
                provider="GEMINI",
                model="gemini-nano-banana-3",
                usage=usage,
                image_generated=True,
                image_size="1K",
                input_image_count=1,
            )
        )
        self.assertFalse(exact_cost["is_estimated"])
        self.assertAlmostEqual(exact_cost["output_image_cost"], 0.0336, places=6)
        expected = (
            (1150 / 1e6) * 1.50
            + (20 / 1e6) * 7.50
            + (100 / 1e6) * 7.50
            + (1120 / 1e6) * 30.00
        )
        self.assertAlmostEqual(exact_cost["total_cost"], expected, places=8)

        # Fallback estimate when usageMetadata is missing
        est_cost = pricing.calculate_call_cost(
            pricing.build_api_call_record(
                stage="image_generation",
                provider="GEMINI",
                model="gemini-nano-banana-3",
                usage=None,
                image_generated=True,
                image_size="1K",
                input_image_count=0,
            )
        )
        self.assertTrue(est_cost["is_estimated"])
        self.assertEqual(est_cost["output_image_tokens"], 1120)
        self.assertAlmostEqual(est_cost["output_image_cost"], 0.0336, places=6)

    def test_grounding_per_query_per_prompt_and_websearch_summary(self):
        # Gemini 4: per_query ($0.014 * 3)
        g4_summary = pricing.summarize_request_cost([
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-4-hydrogen",
                usage={"prompt_tokens": 1000, "candidates_tokens": 200},
                grounding_used=True,
                grounding_method="google",
                grounding_query_count=3,
            )
        ])
        self.assertAlmostEqual(g4_summary["grounding"]["google_cost"], 0.042, places=6)
        self.assertEqual(g4_summary["grounding"]["google_units"], 3)
        self.assertAlmostEqual(
            g4_summary["total_cost_without_grounding"],
            g4_summary["total_cost"] - 0.042,
            places=9,
        )

        # Gemini 2.5: per_prompt ($0.035 regardless of query count)
        g25_summary = pricing.summarize_request_cost([
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-2.5-flash",
                usage={"prompt_tokens": 1000, "candidates_tokens": 200},
                grounding_used=True,
                grounding_method="google",
                grounding_query_count=4,
            )
        ])
        self.assertAlmostEqual(g25_summary["grounding"]["google_cost"], 0.035, places=6)
        self.assertEqual(g25_summary["grounding"]["google_units"], 1)
        self.assertAlmostEqual(
            g25_summary["total_cost_without_grounding"],
            g25_summary["total_cost"] - 0.035,
            places=9,
        )

        # Bot Web Search: multi-step LLM tokens summed with zero DDG fee & no double-counting
        ws_summary = pricing.summarize_request_cost([
            pricing.build_api_call_record(
                stage="decision",
                provider="GEMINI",
                model="gemini-decision-1",
                usage={"prompt_tokens": 300, "candidates_tokens": 0},
            ),
            pricing.build_api_call_record(
                stage="search_agent",
                provider="GEMINI",
                model="gemini-2.5-flash-lite",
                usage={"prompt_tokens": 500, "candidates_tokens": 50},
            ),
            pricing.build_api_call_record(
                stage="search_agent",
                provider="GEMINI",
                model="gemini-2.5-flash-lite",
                usage={"prompt_tokens": 1200, "candidates_tokens": 20},
            ),
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-2.5-flash-lite",
                usage={"prompt_tokens": 2000, "candidates_tokens": 300},
            ),
        ])
        dec_cost = (300 / 1e6) * 0.10
        sa_cost = ((500 + 1200) / 1e6) * 0.10 + ((50 + 20) / 1e6) * 0.40
        resp_cost = (2000 / 1e6) * 0.10 + (300 / 1e6) * 0.40
        self.assertEqual(ws_summary["search_agent"]["call_count"], 2)
        self.assertAlmostEqual(ws_summary["grounding"]["search_agent_cost"], sa_cost, places=9)
        self.assertAlmostEqual(ws_summary["grounding"]["google_cost"], 0.0, places=9)
        self.assertAlmostEqual(ws_summary["total_cost"], dec_cost + sa_cost + resp_cost, places=9)
        self.assertAlmostEqual(ws_summary["total_cost_without_grounding"], ws_summary["total_cost"], places=9)

    def test_lmstudio_plus_gemini_decision(self):
        summary = pricing.summarize_request_cost([
            pricing.build_api_call_record(
                stage="decision",
                provider="GEMINI",
                model="gemini-decision-1",
                usage={"prompt_tokens": 400, "candidates_tokens": 0},
            ),
            pricing.build_api_call_record(
                stage="response",
                provider="LMSTUDIO",
                model="qwen2.5-14b-instruct",
                usage={"prompt_tokens": 800, "candidates_tokens": 250},
            ),
        ])
        self.assertFalse(summary["is_local_only"])
        self.assertEqual(summary["total_tokens"], 1450)
        self.assertAlmostEqual(summary["decision"]["cost"], 0.00004, places=9)
        self.assertAlmostEqual(summary["input"]["total_cost"], 0.0, places=9)
        self.assertAlmostEqual(summary["output"]["total_cost"], 0.0, places=9)
        self.assertAlmostEqual(summary["total_cost"], 0.00004, places=9)

    def test_unknown_model_partial_total(self):
        summary = pricing.summarize_request_cost([
            pricing.build_api_call_record(
                stage="decision",
                provider="GEMINI",
                model="gemini-decision-1",
                usage={"prompt_tokens": 1000, "candidates_tokens": 0},
            ),
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-experimental-custom-99",
                usage={"prompt_tokens": 500, "candidates_tokens": 100},
            ),
        ])
        self.assertEqual(summary["unknown_models"], ["gemini-experimental-custom-99"])
        self.assertAlmostEqual(summary["total_cost"], 0.0001, places=9)


class TestLiveUsageCaptureIntegration(unittest.IsolatedAsyncioTestCase):

    async def test_streaming_contextvar_captures_non_grounded_and_grounded(self):
        def _make_chunk(text, prompt_tok, cand_tok, thoughts_tok=0, queries=None):
            chunk = MagicMock()
            part = MagicMock()
            part.text = text
            part.thought = False
            cand = MagicMock()
            cand.content.parts = [part]
            if queries:
                gm = MagicMock()
                gm.web_search_queries = queries
                gm.grounding_chunks = []
                cand.grounding_metadata = gm
            else:
                cand.grounding_metadata = None
            chunk.candidates = [cand]
            chunk.usage_metadata = types.SimpleNamespace(
                prompt_token_count=prompt_tok,
                cached_content_token_count=0,
                tool_use_prompt_token_count=0,
                candidates_token_count=cand_tok,
                thoughts_token_count=thoughts_tok,
                total_token_count=prompt_tok + cand_tok + thoughts_tok,
                prompt_tokens_details=[],
                cache_tokens_details=[],
                candidates_tokens_details=[],
            )
            return chunk

        async def _stream_non_grounded(msg):
            yield _make_chunk("Hello ", 100, 5)
            yield _make_chunk("world!", 100, 12, thoughts_tok=25)

        fake_chat = MagicMock()
        fake_chat.send_message_stream = _stream_non_grounded
        fake_client = MagicMock()
        fake_client.aio.chats.create = MagicMock(return_value=fake_chat)

        meta = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
             patch("llm_client_gemini.genai.Client", return_value=fake_client), \
             patch("llm_client_gemini.types", MagicMock()):
            res = await llm_client_gemini.get_llm_response(
                prompt="Hi",
                system_prompt="Assistant",
                grounding=False,
                model_name="gemini-4-hydrogen",
                metadata=meta,
            )

        self.assertEqual(res, "Hello world!")
        self.assertEqual(len(meta["api_calls"]), 1)
        self.assertEqual(meta["api_calls"][0]["usage"]["prompt_tokens"], 100)
        self.assertEqual(meta["api_calls"][0]["usage"]["candidates_tokens"], 12)
        self.assertEqual(meta["api_calls"][0]["usage"]["thoughts_tokens"], 25)
        self.assertFalse(meta["api_calls"][0]["grounding_used"])

        # Now grounded streaming
        async def _stream_grounded(msg):
            yield _make_chunk("Weather is sunny.", 250, 20, queries=["austin weather", "tx temp"])

        fake_chat.send_message_stream = _stream_grounded
        meta_g = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
             patch("llm_client_gemini.genai.Client", return_value=fake_client), \
             patch("llm_client_gemini.types", MagicMock()):
            res_g = await llm_client_gemini.get_llm_response(
                prompt="Weather?",
                system_prompt="Assistant",
                grounding=True,
                model_name="gemini-4-hydrogen",
                metadata=meta_g,
            )

        self.assertEqual(res_g, "Weather is sunny.")
        self.assertEqual(len(meta_g["api_calls"]), 1)
        self.assertTrue(meta_g["api_calls"][0]["grounding_used"])
        self.assertEqual(meta_g["api_calls"][0]["grounding_method"], "google")
        self.assertEqual(meta_g["api_calls"][0]["grounding_query_count"], 2)

    async def test_non_streaming_captures_usage_via_contextvar(self):
        fake_response = MagicMock()
        fake_response.text = "Non-streaming reply."
        fake_response.candidates = []
        fake_response.usage_metadata = types.SimpleNamespace(
            prompt_token_count=320,
            cached_content_token_count=20,
            tool_use_prompt_token_count=0,
            candidates_token_count=45,
            thoughts_token_count=0,
            total_token_count=365,
            prompt_tokens_details=[],
            cache_tokens_details=[],
            candidates_tokens_details=[],
        )
        fake_chat = MagicMock()
        fake_chat.send_message_stream = None
        fake_chat.send_message = AsyncMock(return_value=fake_response)
        fake_client = MagicMock()
        fake_client.aio.chats.create = MagicMock(return_value=fake_chat)

        meta = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
             patch("llm_client_gemini.genai.Client", return_value=fake_client), \
             patch("llm_client_gemini.types", MagicMock()):
            res = await llm_client_gemini.get_llm_response(
                prompt="Hi",
                system_prompt="Assistant",
                grounding=False,
                model_name="gemini-2.5-flash-lite",
                metadata=meta,
            )

        self.assertEqual(res, "Non-streaming reply.")
        self.assertEqual(len(meta["api_calls"]), 1)
        self.assertEqual(meta["api_calls"][0]["usage"]["prompt_tokens"], 320)
        self.assertEqual(meta["api_calls"][0]["usage"]["cached_tokens"], 20)
        self.assertEqual(meta["api_calls"][0]["usage"]["candidates_tokens"], 45)

    async def test_generate_gemini_image_populates_usage(self):
        fake_img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        resp_payload = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "Here is your cat."},
                            {"inlineData": {"mimeType": "image/png", "data": fake_img_b64}},
                        ]
                    },
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1130,
                "promptTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 10},
                    {"modality": "IMAGE", "tokenCount": 1120},
                ],
                "candidatesTokenCount": 1125,
                "candidatesTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 5},
                    {"modality": "IMAGE", "tokenCount": 1120},
                ],
                "thoughtsTokenCount": 40,
                "totalTokenCount": 2295,
            },
        }

        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.text = AsyncMock(return_value=json.dumps(resp_payload))

        fake_post_cm = MagicMock()
        fake_post_cm.__aenter__ = AsyncMock(return_value=fake_resp)
        fake_post_cm.__aexit__ = AsyncMock(return_value=None)

        fake_session = MagicMock()
        fake_session.post = MagicMock(return_value=fake_post_cm)

        fake_session_cm = MagicMock()
        fake_session_cm.__aenter__ = AsyncMock(return_value=fake_session)
        fake_session_cm.__aexit__ = AsyncMock(return_value=None)

        fake_aiohttp = MagicMock()
        fake_aiohttp.ClientTimeout = MagicMock(return_value=None)
        fake_aiohttp.ClientSession = MagicMock(return_value=fake_session_cm)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
             patch("llm_client_gemini.aiohttp", fake_aiohttp):
            result = await llm_client_gemini.generate_gemini_image(
                prompt="Put a hat on this cat",
                input_images=[{"data": b"rawimg", "mime_type": "image/png"}],
                model_name="gemini-nano-banana-3",
            )

        self.assertTrue(result.success)
        self.assertEqual(result.input_image_count, 1)
        self.assertIsNotNone(result.usage)
        self.assertEqual(result.usage["prompt_tokens"], 1130)
        self.assertEqual(result.usage["candidates_tokens_by_modality"]["IMAGE"], 1120)
        self.assertEqual(result.usage["thoughts_tokens"], 40)

    async def test_decision_agent_records_decisions_api_and_fallback_usage(self):
        async def mock_decisions_api(**kwargs):
            return {
                "answers": {
                    "needs_web_search": {"type": "yes_no", "value": "no"},
                    "needs_image_processing": {"type": "yes_no", "value": "no"},
                    "needs_image_generation": {"type": "yes_no", "value": "no"},
                },
                "usage": {
                    "total_input_tokens": 324,
                    "input_tokens_by_modality": [{"modality": "text", "tokens": 324}],
                    "total_output_tokens": 0,
                    "total_tokens": 324,
                },
            }

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            decision = await decision_agent.decide_message_routing(
                prompt="Tell me a joke",
                media_context={"has_any_media_candidates": False},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                query_gemini_decision_fn=mock_decisions_api,
            )

        self.assertEqual(len(decision.usage_records), 1)
        self.assertEqual(decision.usage_records[0]["stage"], "decision")
        self.assertEqual(decision.usage_records[0]["model"], "gemini-decision-1")
        self.assertEqual(decision.usage_records[0]["usage"]["prompt_tokens"], 324)

        # Fallback Gemini model path populates usage_records from metadata['api_calls']
        async def mock_fail_decisions(**kwargs):
            return "⚠️ **Gemini API Error**: 404 NOT_FOUND"

        async def mock_fb_gemini(**kwargs):
            kwargs["metadata"].setdefault("api_calls", []).append(
                pricing.build_api_call_record(
                    stage="decision",
                    provider="GEMINI",
                    model=kwargs["model_name"],
                    usage={"prompt_tokens": 410, "candidates_tokens": 22},
                )
            )
            return '{"web_search": false, "search_query": null, "image_processing": false}'

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            fb_decision = await decision_agent.decide_message_routing(
                prompt="Hello",
                media_context={"has_any_media_candidates": False},
                allow_web_search=True,
                decision_model="gemini-decision-1",
                fallback_model="gemini-2.5-flash-lite",
                active_provider="GEMINI",
                query_gemini_decision_fn=mock_fail_decisions,
                query_gemini_fn=mock_fb_gemini,
            )

        self.assertTrue(fb_decision.decision_fallback_used)
        self.assertEqual(len(fb_decision.usage_records), 1)
        self.assertTrue(fb_decision.usage_records[0]["fallback_used"])
        self.assertEqual(fb_decision.usage_records[0]["usage"]["prompt_tokens"], 410)

    async def test_lmstudio_client_records_usage(self):
        resp_payload = {
            "choices": [{"message": {"content": "Local hi!"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
        }
        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.json = AsyncMock(return_value=resp_payload)

        fake_post_cm = MagicMock()
        fake_post_cm.__aenter__ = AsyncMock(return_value=fake_resp)
        fake_post_cm.__aexit__ = AsyncMock(return_value=None)

        fake_session = MagicMock()
        fake_session.post = MagicMock(return_value=fake_post_cm)

        fake_session_cm = MagicMock()
        fake_session_cm.__aenter__ = AsyncMock(return_value=fake_session)
        fake_session_cm.__aexit__ = AsyncMock(return_value=None)

        fake_aiohttp = MagicMock()
        fake_aiohttp.ClientSession = MagicMock(return_value=fake_session_cm)

        meta = {"_current_stage": "response"}
        with patch("llm_client_lmstudio.aiohttp", fake_aiohttp):
            res = await llm_client_lmstudio.get_llm_response(
                prompt="Hi",
                system_prompt="Assistant",
                model_name="my-local-qwen",
                metadata=meta,
            )

        self.assertEqual(res, "Local hi!")
        self.assertEqual(len(meta["api_calls"]), 1)
        self.assertEqual(meta["api_calls"][0]["provider"], "LMSTUDIO")
        self.assertEqual(meta["api_calls"][0]["usage"]["prompt_tokens"], 120)
        self.assertEqual(meta["api_calls"][0]["usage"]["candidates_tokens"], 35)


class TestCostSlashCommandAndEmbeds(unittest.IsolatedAsyncioTestCase):

    def _make_bot(self):
        with patch.object(bot_module.LLMBot, "load_settings", return_value={
            "llm_provider": "GEMINI",
            "gemini_model": "gemini-4-hydrogen",
            "gemini_decision_model": "gemini-decision-1",
            "gemini_fallback_model": "gemini-2.5-flash-lite",
            "gemini_image_model": "gemini-nano-banana-3",
            "grounding_mode": "google",
        }), patch.object(bot_module.LLMBot, "load_prompts", return_value={"default": "assistant"}), \
             patch.object(bot_module.LLMBot, "load_banned_words", return_value=[]):
            return bot_module.LLMBot()

    def _field_map(self, embed):
        return {f.name: f.value for f in embed.fields}

    async def test_cost_command_no_prior_response(self):
        bot = self._make_bot()
        interaction = MagicMock()
        interaction.client = bot
        interaction.response.send_message = AsyncMock()

        await bot_module.cost_command.callback(interaction)
        interaction.response.send_message.assert_awaited_once()
        kwargs = interaction.response.send_message.call_args.kwargs
        self.assertTrue(kwargs.get("ephemeral"))
        embed = kwargs["embed"]
        self.assertIn("No responses have been generated yet", embed.description)
        self.assertLessEqual(len(embed.fields), 6)

    async def test_cost_embed_grounded_multimodal_with_thinking(self):
        api_calls = [
            pricing.build_api_call_record(
                stage="decision",
                provider="GEMINI",
                model="gemini-decision-1",
                usage={"prompt_tokens": 300, "candidates_tokens": 0},
            ),
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-4-hydrogen",
                usage={
                    "prompt_tokens": 1500,
                    "cached_content_token_count": 0,
                    "cached_tokens": 200,
                    "candidates_tokens": 250,
                    "thoughts_tokens": 120,
                    "prompt_tokens_by_modality": {"TEXT": 380, "IMAGE": 1120},
                    "cached_tokens_by_modality": {"TEXT": 200},
                },
                grounding_used=True,
                grounding_method="google",
                grounding_query_count=2,
                input_image_count=1,
            ),
        ]
        summary = pricing.summarize_request_cost(api_calls)
        info = {
            "provider": "GEMINI",
            "model": "gemini-4-hydrogen",
            "grounding_used": True,
            "grounding_resolved_mode": "google",
            "decision_used": True,
            "api_calls": api_calls,
            "cost_summary": summary,
        }
        embed = bot_module.build_cost_embed(info)
        fields = self._field_map(embed)
        self.assertIn(
            f"Estimated Total (with grounding): {pricing.format_usd(summary['total_cost'])}",
            embed.description,
        )
        self.assertIn(
            f"Estimated Total (without grounding): {pricing.format_usd(summary['total_cost_without_grounding'])}",
            embed.description,
        )
        self.assertIn("free grounding quota", embed.description)
        self.assertEqual(len(embed.fields), 5)
        for val in fields.values():
            self.assertLessEqual(len(val), 1024)
        self.assertIn("gemini-decision-1", fields["🧭 Decision Model"])
        self.assertIn("Image Input (1 img)", fields["📥 Input (Prompt & Images)"])
        self.assertIn("Cached Input", fields["📥 Input (Prompt & Images)"])
        self.assertIn("Thinking Output", fields["📤 Output Response"])
        self.assertIn("2` queries", fields["🌍 Grounding & Web Search"])
        self.assertIn("5,000 free queries/mo", fields["🌍 Grounding & Web Search"])
        self.assertIn("0 extra calls/latency", embed.footer.text)

    async def test_cost_embed_mention_image_edit_and_slash_imagine(self):
        # Mention-triggered image edit includes decision model
        edit_calls = [
            pricing.build_api_call_record(
                stage="decision",
                provider="GEMINI",
                model="gemini-decision-1",
                usage={"prompt_tokens": 250, "candidates_tokens": 0},
            ),
            pricing.build_api_call_record(
                stage="image_generation",
                provider="GEMINI",
                model="gemini-nano-banana-3",
                usage={
                    "prompt_tokens": 1150,
                    "candidates_tokens": 1130,
                    "thoughts_tokens": 40,
                    "prompt_tokens_by_modality": {"TEXT": 30, "IMAGE": 1120},
                    "candidates_tokens_by_modality": {"TEXT": 10, "IMAGE": 1120},
                },
                image_generated=True,
                image_size="1K",
                input_image_count=1,
            ),
        ]
        edit_embed = bot_module.build_cost_embed({
            "model": "gemini-nano-banana-3",
            "image_generation_used": True,
            "image_generation_mode": "edit",
            "image_generation_size": "1K",
            "image_generation_thinking_level": "minimal",
            "image_generation_transparent": True,
            "decision_used": True,
            "api_calls": edit_calls,
            "cost_summary": pricing.summarize_request_cost(edit_calls),
        })
        ef = self._field_map(edit_embed)
        self.assertIn("Estimated Total:", edit_embed.description)
        self.assertNotIn("Estimated Total (without grounding):", edit_embed.description)
        self.assertIn("Image Edit", edit_embed.description)
        self.assertIn("gemini-decision-1", ef["🧭 Decision Model"])
        self.assertIn("transparent PNG", ef["🎨 Image Generation"])
        self.assertIn("1,120", ef["🎨 Image Generation"])

        # /imagine omits decision model and flags estimated fallback when usage absent
        imagine_calls = [
            pricing.build_api_call_record(
                stage="image_generation",
                provider="GEMINI",
                model="gemini-nano-banana-3",
                usage=None,
                image_generated=True,
                image_size="1K",
                input_image_count=0,
            )
        ]
        imagine_embed = bot_module.build_cost_embed({
            "model": "gemini-nano-banana-3",
            "image_generation_used": True,
            "image_generation_mode": "generate",
            "image_generation_size": "1K",
            "decision_used": False,
            "api_calls": imagine_calls,
            "cost_summary": pricing.summarize_request_cost(imagine_calls),
        })
        imf = self._field_map(imagine_embed)
        self.assertIn("Estimated Total:", imagine_embed.description)
        self.assertNotIn("Estimated Total (without grounding):", imagine_embed.description)
        self.assertIn("`/imagine`", imf["🧭 Decision Model"])
        self.assertIn("*(est.)*", imf["🎨 Image Generation"])

    async def test_cost_embed_websearch_lmstudio_and_unknown_model(self):
        ws_calls = [
            pricing.build_api_call_record(
                stage="decision",
                provider="GEMINI",
                model="gemini-decision-1",
                usage={"prompt_tokens": 300, "candidates_tokens": 0},
            ),
            pricing.build_api_call_record(
                stage="search_agent",
                provider="GEMINI",
                model="gemini-2.5-flash-lite",
                usage={"prompt_tokens": 600, "candidates_tokens": 30},
            ),
            pricing.build_api_call_record(
                stage="response",
                provider="LMSTUDIO",
                model="local-llama",
                usage={"prompt_tokens": 1800, "candidates_tokens": 220},
            ),
        ]
        embed = bot_module.build_cost_embed({
            "model": "local-llama",
            "grounding_used": True,
            "grounding_resolved_mode": "websearch",
            "web_search_queries": ["latest python"],
            "web_search_pages_read": 2,
            "api_calls": ws_calls,
            "cost_summary": pricing.summarize_request_cost(ws_calls),
        })
        f = self._field_map(embed)
        self.assertIn("DuckDuckGo + Jina Search API (1 search, 2 pages read): **$0.00**", f["🌍 Grounding & Web Search"])
        self.assertIn("Search Agent LLM Steps (1 call)", f["🌍 Grounding & Web Search"])

        unknown_calls = [
            pricing.build_api_call_record(
                stage="response",
                provider="GEMINI",
                model="gemini-future-unknown",
                usage={"prompt_tokens": 200, "candidates_tokens": 50},
            )
        ]
        unk_embed = bot_module.build_cost_embed({
            "model": "gemini-future-unknown",
            "api_calls": unknown_calls,
            "cost_summary": pricing.summarize_request_cost(unknown_calls),
        })
        self.assertIn("Unknown pricing rate for `gemini-future-unknown`", unk_embed.description)

    async def test_help_and_setup_register_cost_command(self):
        bot = self._make_bot()
        await bot_module.setup(bot)
        cmd_names = [cmd.name for cmd in bot.tree.get_commands()]
        self.assertIn("cost", cmd_names)

        interaction = MagicMock()
        interaction.client = bot
        interaction.response.send_message = AsyncMock()
        await bot_module.help_command.callback(interaction)
        embed = interaction.response.send_message.call_args.kwargs["embed"]
        field_names = [f.name for f in embed.fields]
        self.assertIn("/cost", field_names)
        self.assertLessEqual(len(embed.fields), 25)


if __name__ == "__main__":
    unittest.main()
