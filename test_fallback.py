# test_fallback.py
import asyncio
import os
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

# Mock non-standard library packages if not installed in the test environment
for mod in [
    "aiohttp", "google", "google.genai", "google.genai.types", "dotenv",
    "discord", "discord.ext", "discord.ext.commands", "discord.app_commands",
    "ddgs", "duckduckgo_search"
]:
    if mod not in sys.modules:
        try:
            __import__(mod)
        except ImportError:
            sys.modules[mod] = MagicMock()

import llm_client_gemini
import llm_client


class TestGeminiFallbackAndTimeout(unittest.IsolatedAsyncioTestCase):

    def test_is_transient_or_overload_error(self):
        """Verify overload and timeout error classification."""
        user_error = Exception(
            "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.', 'status': 'UNAVAILABLE'}}"
        )
        self.assertTrue(llm_client_gemini._is_transient_or_overload_error(user_error))
        self.assertTrue(llm_client_gemini._is_transient_or_overload_error(asyncio.TimeoutError()))
        self.assertTrue(llm_client_gemini._is_transient_or_overload_error(TimeoutError()))
        self.assertTrue(llm_client_gemini._is_transient_or_overload_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded")))
        self.assertTrue(llm_client_gemini._is_transient_or_overload_error(Exception("504 Gateway Timeout")))

        # Non-transient errors
        self.assertFalse(llm_client_gemini._is_transient_or_overload_error(Exception("404 NOT_FOUND: model not found")))
        self.assertFalse(llm_client_gemini._is_transient_or_overload_error(Exception("API_KEY_INVALID: bad key")))

    async def test_gemini_primary_success(self):
        """When primary model succeeds, fallback is not called."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    return f"Response from {model_name}"

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute):
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="gemini-2.0-flash",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=15.0,
                        metadata=metadata
                    )

                    self.assertEqual(res, "Response from gemini-2.0-flash")
                    self.assertFalse(metadata.get("fallback_used"))
                    self.assertEqual(metadata.get("model"), "gemini-2.0-flash")

    async def test_gemini_overload_triggers_fallback(self):
        """When primary model encounters 503 overload, it retries fast twice then switches to fallback model."""
        user_error = Exception(
            "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.', 'status': 'UNAVAILABLE'}}"
        )

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                models_called = []
                status_updates = []

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    models_called.append(model_name)
                    if model_name == "gemini-2.0-flash":
                        raise user_error
                    return f"Response from {model_name}"

                async def mock_status_callback(msg: str):
                    status_updates.append(msg)

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute), \
                     patch("llm_client_gemini.asyncio.sleep", new=AsyncMock()) as mock_sleep:
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="gemini-2.0-flash",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=30.0,
                        metadata=metadata,
                        status_callback=mock_status_callback
                    )

                    self.assertEqual(
                        models_called,
                        ["gemini-2.0-flash", "gemini-2.0-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]
                    )
                    self.assertEqual(mock_sleep.call_count, 2)
                    self.assertEqual(res, "Response from gemini-2.5-flash-lite")
                    self.assertTrue(metadata.get("fallback_used"))
                    self.assertEqual(metadata.get("fallback_model"), "gemini-2.5-flash-lite")
                    self.assertEqual(metadata.get("fallback_reason"), "503 unavailable after 2 retries")
                    self.assertEqual(metadata.get("primary_retries"), 2)
                    self.assertEqual(metadata.get("primary_model"), "gemini-2.0-flash")
                    self.assertEqual(metadata.get("model"), "gemini-2.5-flash-lite")
                    self.assertTrue(len(status_updates) > 0)
                    self.assertIn("gemini-2.5-flash-lite", status_updates[0])
                    self.assertIn("503 unavailable after 2 retries", status_updates[0])

    async def test_gemini_timeout_triggers_fallback(self):
        """When primary model times out, it switches to fallback model immediately without retrying."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                models_called = []

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    models_called.append(model_name)
                    if model_name == "gemini-2.0-flash":
                        raise asyncio.TimeoutError()
                    return f"Response from {model_name}"

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute):
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="gemini-2.0-flash",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=5.0,
                        metadata=metadata
                    )

                    self.assertEqual(models_called, ["gemini-2.0-flash", "gemini-2.5-flash-lite"])
                    self.assertEqual(res, "Response from gemini-2.5-flash-lite")
                    self.assertTrue(metadata.get("fallback_used"))
                    self.assertEqual(metadata.get("fallback_reason"), "timeout after 5s")
                    self.assertEqual(metadata.get("primary_retries"), 0)
                    self.assertEqual(metadata.get("model"), "gemini-2.5-flash-lite")

    async def test_gemini_both_fail(self):
        """When both primary and fallback fail, returns informative error."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    if model_name == "gemini-2.0-flash":
                        raise Exception("503 Service Unavailable")
                    raise asyncio.TimeoutError()

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute), \
                     patch("llm_client_gemini.asyncio.sleep", new=AsyncMock()):
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="gemini-2.0-flash",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=10.0,
                        metadata=metadata
                    )

                    self.assertTrue(res.startswith("⚠️ **Gemini API Error"))
                    self.assertIn("gemini-2.0-flash", res)
                    self.assertIn("gemini-2.5-flash-lite", res)

    async def test_gemini_non_transient_error_no_fallback(self):
        """When error is non-transient (like model not found), fallback is not invoked."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                models_called = []

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    models_called.append(model_name)
                    raise Exception("404 NOT_FOUND: model not found")

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute):
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="invalid-model-name",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=10.0,
                        metadata=metadata
                    )

                    self.assertEqual(models_called, ["invalid-model-name"])
                    self.assertIn("Model Not Found", res)
                    self.assertFalse(metadata.get("fallback_used"))

    def test_discord_subtext_formatting(self):
        """Verify the exact Discord subtext formatting for system prompts and fallback notices."""
        # Case 1: Only fallback model used
        llm_response = "Here is the response."
        resp_metadata = {"fallback_used": True, "fallback_model": "gemini-2.5-flash-lite"}
        current_prompt_name = "default"
        random_mode = False

        discord_response = llm_response
        if (current_prompt_name and current_prompt_name.lower() != "default") or random_mode:
            random_suffix = " (random)" if random_mode else ""
            discord_response = f"{discord_response.rstrip()}\n-# System prompt: {current_prompt_name}{random_suffix}"

        if resp_metadata.get("fallback_used"):
            used_fallback = resp_metadata.get("fallback_model", "gemini-2.5-flash-lite")
            discord_response = f"{discord_response.rstrip()}\n-# Fallback model used: {used_fallback}"

        self.assertEqual(
            discord_response,
            "Here is the response.\n-# Fallback model used: gemini-2.5-flash-lite"
        )

        # Case 2: Both custom prompt and fallback model used
        current_prompt_name = "pirate"
        discord_response = llm_response
        if (current_prompt_name and current_prompt_name.lower() != "default") or random_mode:
            random_suffix = " (random)" if random_mode else ""
            discord_response = f"{discord_response.rstrip()}\n-# System prompt: {current_prompt_name}{random_suffix}"

        if resp_metadata.get("fallback_used"):
            used_fallback = resp_metadata.get("fallback_model", "gemini-2.5-flash-lite")
            discord_response = f"{discord_response.rstrip()}\n-# Fallback model used: {used_fallback}"

        self.assertEqual(
            discord_response,
            "Here is the response.\n-# System prompt: pirate\n-# Fallback model used: gemini-2.5-flash-lite"
        )

    async def test_query_llm_gemini_routing(self):
        """Verify query_llm properly routes fallback parameters for Gemini provider."""
        with patch("llm_client.get_gemini_response") as mock_gemini:
            mock_gemini.return_value = "Gemini ok"
            meta = {}
            res = await llm_client.query_llm(
                prompt="test",
                system_prompt="sys",
                provider="GEMINI",
                model="gemini-2.0-flash",
                fallback_model="gemini-2.5-flash-lite",
                timeout=25.0,
                metadata=meta
            )

            self.assertEqual(res, "Gemini ok")
            mock_gemini.assert_called_once()
            call_kwargs = mock_gemini.call_args.kwargs
            self.assertEqual(call_kwargs["model_name"], "gemini-2.0-flash")
            self.assertEqual(call_kwargs["fallback_model"], "gemini-2.5-flash-lite")
            self.assertEqual(call_kwargs["timeout"], 25.0)

    async def test_query_llm_lmstudio_routing(self):
        """Verify query_llm does NOT pass fallback or Gemini timeout to LM Studio."""
        with patch("llm_client.get_lmstudio_response") as mock_lmstudio:
            mock_lmstudio.return_value = "LMStudio ok"
            meta = {}
            res = await llm_client.query_llm(
                prompt="test",
                system_prompt="sys",
                provider="LMSTUDIO",
                model="local-model",
                fallback_model="gemini-2.5-flash-lite",
                timeout=25.0,
                metadata=meta
            )

            self.assertEqual(res, "LMStudio ok")
            mock_lmstudio.assert_called_once()
            call_kwargs = mock_lmstudio.call_args.kwargs
            self.assertNotIn("fallback_model", call_kwargs)
            self.assertNotIn("timeout", call_kwargs)


class TestMessageTriggerCriteria(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        class DummyBot:
            MAX_ROLE_MEMBERS_FOR_PING = 5
            def __init__(self, user):
                self.user = user

        self.bot = DummyBot(MagicMock(id=12345, name="TestBot"))
        from bot import should_respond_to_message
        self.should_respond = lambda msg: should_respond_to_message(self.bot, msg)

    async def test_ignore_own_message(self):
        msg = MagicMock()
        msg.author = self.bot.user
        self.assertFalse(await self.should_respond(msg))

    async def test_direct_mention_responds(self):
        msg = MagicMock()
        msg.author = MagicMock(id=999)
        msg.guild = MagicMock()
        msg.mentions = [self.bot.user]
        msg.mention_everyone = False
        msg.role_mentions = []
        self.assertTrue(await self.should_respond(msg))

    async def test_everyone_here_ignored(self):
        msg = MagicMock()
        msg.author = MagicMock(id=999)
        msg.guild = MagicMock()
        msg.mentions = []  # Not directly mentioned
        msg.mention_everyone = True
        msg.role_mentions = []
        self.assertFalse(await self.should_respond(msg))

    async def test_role_mention_with_under_5_members_responds(self):
        msg = MagicMock()
        msg.author = MagicMock(id=999)
        guild = MagicMock()
        msg.guild = guild

        # Role with 2 members
        small_role = MagicMock(id=888, name="SmallRole")
        small_role.is_default.return_value = False
        small_role.members = [MagicMock(), MagicMock()]  # 2 members (< 5)

        # Bot is in this role
        bot_member = MagicMock()
        bot_member.roles = [small_role]
        guild.me = bot_member

        msg.mentions = []
        msg.mention_everyone = False
        msg.role_mentions = [small_role]

        self.assertTrue(await self.should_respond(msg))

    async def test_role_mention_with_5_or_more_members_ignored(self):
        msg = MagicMock()
        msg.author = MagicMock(id=999)
        guild = MagicMock()
        msg.guild = guild

        # Role with 6 members
        large_role = MagicMock(id=777, name="LargeRole")
        large_role.is_default.return_value = False
        large_role.members = [MagicMock() for _ in range(6)]  # 6 members (>= 5)

        # Bot is in this role
        bot_member = MagicMock()
        bot_member.roles = [large_role]
        guild.me = bot_member

        msg.mentions = []
        msg.mention_everyone = False
        msg.role_mentions = [large_role]

        self.assertFalse(await self.should_respond(msg))

    async def test_role_mention_not_assigned_to_bot_ignored(self):
        msg = MagicMock()
        msg.author = MagicMock(id=999)
        guild = MagicMock()
        msg.guild = guild

        # Role with 2 members, but bot is NOT in it
        other_role = MagicMock(id=666, name="OtherRole")
        other_role.is_default.return_value = False
        other_role.members = [MagicMock(), MagicMock()]

        # Bot has different roles
        bot_member = MagicMock()
        bot_member.roles = []
        guild.me = bot_member

        msg.mentions = []
        msg.mention_everyone = False
        msg.role_mentions = [other_role]

        self.assertFalse(await self.should_respond(msg))

    def test_role_mention_prompt_cleaning(self):
        role = MagicMock(id=888)
        content = f"<@&888> Tell me a joke @everyone"
        cleaned = content.replace(f'<@!{self.bot.user.id}>', '').replace(f'<@{self.bot.user.id}>', '')
        cleaned = cleaned.replace(f'<@&{role.id}>', '')
        cleaned = cleaned.replace('@everyone', '').replace('@here', '').strip()
        self.assertEqual(cleaned, "Tell me a joke")


class TestSettingsAndIntents(unittest.IsolatedAsyncioTestCase):

    def test_bot_loads_fallback_and_members_intent_from_settings(self):
        """Verify bot reads fallback model, timeout, and members intent from settings."""
        from bot import LLMBot
        test_settings = {
            "gemini_fallback_model": "custom-fallback-model",
            "gemini_timeout": 45.0,
            "enable_members_intent": True,
            "llm_provider": "GEMINI",
            "gemini_model": "gemini-2.5-flash"
        }
        with patch.object(LLMBot, "load_settings", return_value=test_settings):
            with patch.object(LLMBot, "load_prompts", return_value={"default": "assistant"}):
                with patch.object(LLMBot, "load_banned_words", return_value=[]):
                    bot = LLMBot()
                    self.assertEqual(bot.gemini_fallback_model, "custom-fallback-model")
                    self.assertEqual(bot.gemini_timeout, 45.0)
                    self.assertTrue(bot.enable_members_intent)
                    self.assertTrue(bot.intents.members)

    def test_bot_members_intent_disabled_by_default(self):
        """Verify members intent is False when configured as False in settings."""
        from bot import LLMBot
        test_settings = {
            "gemini_fallback_model": "gemini-2.5-flash-lite",
            "gemini_timeout": 30.0,
            "enable_members_intent": False
        }
        with patch.object(LLMBot, "load_settings", return_value=test_settings):
            with patch.object(LLMBot, "load_prompts", return_value={"default": "assistant"}):
                with patch.object(LLMBot, "load_banned_words", return_value=[]):
                    bot = LLMBot()
                    self.assertFalse(bot.enable_members_intent)
                    self.assertFalse(bot.intents.members)

    def test_save_settings_persists_fallback_and_members_intent(self):
        """Verify save_settings includes fallback model, timeout, and members intent."""
        from bot import LLMBot
        test_settings = {
            "gemini_fallback_model": "gemini-test-fallback",
            "gemini_timeout": 20.0,
            "enable_members_intent": True
        }
        saved_data = {}
        def mock_dump(obj, f, **kwargs):
            saved_data.update(obj)

        with patch.object(LLMBot, "load_settings", return_value=test_settings):
            with patch.object(LLMBot, "load_prompts", return_value={"default": "assistant"}):
                with patch.object(LLMBot, "load_banned_words", return_value=[]):
                    bot = LLMBot()
                    with patch("builtins.open", MagicMock()):
                        with patch("json.dump", side_effect=mock_dump):
                            bot.save_settings()
                            self.assertEqual(saved_data.get("gemini_fallback_model"), "gemini-test-fallback")
                            self.assertEqual(saved_data.get("gemini_timeout"), 20.0)
                            self.assertEqual(saved_data.get("enable_members_intent"), True)

    async def test_gemini_separate_primary_and_fallback_timeouts(self):
        """Verify primary model uses short timeout and fallback model uses longer fallback_timeout."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client"):
                calls = []

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    calls.append((model_name, timeout))
                    if model_name == "gemini-3.5-flash-lite":
                        raise asyncio.TimeoutError()
                    return f"Fallback response from {model_name}"

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute):
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Test prompt",
                        system_prompt="Test system",
                        model_name="gemini-3.5-flash-lite",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=3.0,
                        fallback_timeout=45.0,
                        metadata=metadata
                    )

                    self.assertEqual(res, "Fallback response from gemini-2.5-flash-lite")
                    self.assertTrue(metadata.get("fallback_used"))
                    self.assertEqual(calls, [
                        ("gemini-3.5-flash-lite", 3.0),
                        ("gemini-2.5-flash-lite", 45.0)
                    ])

    async def test_grounding_stays_on_fallback_after_primary_timeout(self):
        """Verify that after primary times out in step 1, subsequent grounding steps only use fallback."""
        models_called = []
        timeouts_used = []

        async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
            models_called.append(model_name)
            timeouts_used.append(timeout)
            if model_name == "gemini-3.5-flash-lite":
                raise asyncio.TimeoutError()
            # If step 1 (decision router): decide NO_SEARCH
            if "NO_SEARCH" in system_prompt:
                return "NO_SEARCH"
            return "Final synthesized answer"

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client"), \
                 patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute):

                metadata = {}
                res = await llm_client.get_llm_response(
                    prompt="What is Python?",
                    system_prompt="You are an assistant.",
                    provider="GEMINI",
                    model="gemini-3.5-flash-lite",
                    fallback_model="gemini-2.5-flash-lite",
                    timeout=2.0,
                    fallback_timeout=35.0,
                    grounding=True,
                    metadata=metadata
                )

                self.assertEqual(res, "Final synthesized answer")
                self.assertTrue(metadata.get("fallback_used"))
                # Step 1: primary timed out at 2.0s -> fallback succeeded at 35.0s
                # Step 2: generation step called fallback DIRECTLY at 35.0s without touching primary!
                self.assertEqual(models_called, [
                    "gemini-3.5-flash-lite",  # Step 1: primary (timed out)
                    "gemini-2.5-flash-lite",  # Step 1: fallback switch
                    "gemini-2.5-flash-lite"   # Step 2: subsequent generation step directly on fallback
                ])
                self.assertEqual(timeouts_used, [2.0, 35.0, 35.0])

    async def test_timeout_and_fallbacktimeout_slash_commands(self):
        """Verify /timeout and /fallbacktimeout commands update timeouts and persist to settings."""
        from bot import LLMBot, timeout_command, fallback_timeout_command

        test_settings = {
            "gemini_timeout": 5.0,
            "gemini_fallback_timeout": 30.0
        }
        with patch.object(LLMBot, "load_settings", return_value=test_settings), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "assistant"}), \
             patch.object(LLMBot, "load_banned_words", return_value=[]):
            bot = LLMBot()
            saved_data = {}

            def mock_dump(obj, f, **kwargs):
                saved_data.update(obj)

            with patch("builtins.open", MagicMock()), patch("json.dump", side_effect=mock_dump):
                interaction = MagicMock()
                interaction.client = bot
                interaction.guild = None
                interaction.response.send_message = AsyncMock()

                # Test /timeout 3.0 40.0
                await timeout_command.callback(interaction, 3.0, 40.0)
                self.assertEqual(bot.gemini_timeout, 3.0)
                self.assertEqual(bot.gemini_fallback_timeout, 40.0)
                self.assertEqual(saved_data.get("gemini_timeout"), 3.0)
                self.assertEqual(saved_data.get("gemini_fallback_timeout"), 40.0)

                # Test /fallbacktimeout 55.0
                await fallback_timeout_command.callback(interaction, 55.0)
                self.assertEqual(bot.gemini_fallback_timeout, 55.0)
                self.assertEqual(saved_data.get("gemini_fallback_timeout"), 55.0)


class TestRetryStreamingAndReason(unittest.IsolatedAsyncioTestCase):

    async def test_gemini_fast_503_retry_recovers_without_fallback(self):
        """Verify primary recovers after a single fast 503 without triggering fallback."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                calls = []

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    calls.append(model_name)
                    if len(calls) == 1:
                        raise Exception("503 UNAVAILABLE: temporary spike")
                    return "Recovered primary response"

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute), \
                     patch("llm_client_gemini.asyncio.sleep", new=AsyncMock()) as mock_sleep:
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="gemini-4-hydrogen",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=15.0,
                        metadata=metadata,
                    )

                self.assertEqual(res, "Recovered primary response")
                self.assertEqual(calls, ["gemini-4-hydrogen", "gemini-4-hydrogen"])
                self.assertEqual(mock_sleep.call_count, 1)
                self.assertFalse(metadata.get("fallback_used"))
                self.assertEqual(metadata.get("primary_retries"), 1)
                self.assertIsNone(metadata.get("fallback_reason"))

    async def test_gemini_429_falls_back_without_retrying_primary(self):
        """Verify 429 rate limit immediately falls back without retrying primary."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
            with patch("llm_client_gemini.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client
                mock_client.aio = MagicMock()

                calls = []

                async def mock_execute(client, model_name, prompt, system_prompt, history, images, temperature, timeout):
                    calls.append(model_name)
                    if model_name == "gemini-4-hydrogen":
                        raise Exception("429 RESOURCE_EXHAUSTED: quota exceeded")
                    return "Fallback after 429"

                with patch("llm_client_gemini._execute_gemini_request", side_effect=mock_execute), \
                     patch("llm_client_gemini.asyncio.sleep", new=AsyncMock()) as mock_sleep:
                    metadata = {}
                    res = await llm_client_gemini.get_llm_response(
                        prompt="Hello",
                        system_prompt="Assistant",
                        model_name="gemini-4-hydrogen",
                        fallback_model="gemini-2.5-flash-lite",
                        timeout=15.0,
                        metadata=metadata,
                    )

                self.assertEqual(res, "Fallback after 429")
                self.assertEqual(calls, ["gemini-4-hydrogen", "gemini-2.5-flash-lite"])
                mock_sleep.assert_not_called()
                self.assertTrue(metadata.get("fallback_used"))
                self.assertEqual(metadata.get("fallback_reason"), "429 rate limit")
                self.assertEqual(metadata.get("primary_retries"), 0)

    async def test_gemini_streaming_ttft_allows_slow_completion_after_fast_first_chunk(self):
        """Verify streaming succeeds when first chunk arrives before TTFT timeout even if total stream exceeds TTFT."""
        chunk1 = MagicMock()
        p1 = MagicMock()
        p1.text = "Hello "
        p1.thought = False
        c1 = MagicMock()
        c1.content.parts = [p1]
        c1.grounding_metadata = None
        chunk1.candidates = [c1]

        chunk2 = MagicMock()
        p2 = MagicMock()
        p2.text = "world!"
        p2.thought = False
        c2 = MagicMock()
        c2.content.parts = [p2]
        gm = MagicMock()
        gm.web_search_queries = ["hello world"]
        web_chunk = MagicMock()
        web_chunk.web = MagicMock(uri="https://example.com/hello", title="Example Hello")
        gm.grounding_chunks = [web_chunk]
        c2.grounding_metadata = gm
        chunk2.candidates = [c2]

        async def fake_stream(msg):
            await asyncio.sleep(0.01)
            yield chunk1
            await asyncio.sleep(0.12)
            yield chunk2

        fake_chat = MagicMock()
        fake_chat.send_message_stream = fake_stream

        fake_client = MagicMock()
        fake_client.aio = MagicMock()
        fake_client.aio.chats = MagicMock()
        fake_client.aio.chats.create = MagicMock(return_value=fake_chat)

        fake_types = MagicMock()
        meta = {}
        with patch("llm_client_gemini.types", fake_types):
            res = await llm_client_gemini._execute_gemini_request(
                client=fake_client,
                model_name="gemini-4-hydrogen",
                prompt="Hi",
                system_prompt="Assistant",
                history=[],
                images=None,
                temperature=0.7,
                timeout=0.08,
                use_google_search=True,
                metadata=meta,
                stream_total_timeout=2.0,
            )

        self.assertIn("Hello world!", res)
        self.assertIn("-# Source: [Example Hello](<https://example.com/hello>)", res)
        self.assertTrue(meta.get("grounding_used"))

    async def test_gemini_streaming_ttft_times_out_before_first_chunk(self):
        """Verify streaming raises TimeoutError when first chunk does not arrive within TTFT timeout."""
        async def stalled_stream(msg):
            await asyncio.sleep(0.3)
            chunk = MagicMock()
            chunk.text = "Too late"
            yield chunk

        fake_chat = MagicMock()
        fake_chat.send_message_stream = stalled_stream

        fake_client = MagicMock()
        fake_client.aio = MagicMock()
        fake_client.aio.chats = MagicMock()
        fake_client.aio.chats.create = MagicMock(return_value=fake_chat)

        with patch("llm_client_gemini.types", MagicMock()):
            with self.assertRaises((asyncio.TimeoutError, TimeoutError)):
                await llm_client_gemini._execute_gemini_request(
                    client=fake_client,
                    model_name="gemini-4-hydrogen",
                    prompt="Hi",
                    system_prompt="Assistant",
                    history=[],
                    images=None,
                    temperature=0.7,
                    timeout=0.05,
                )

    def test_fallback_reason_in_discord_footer(self):
        """Verify fallback reason is appended in Discord subtext footer."""
        llm_response = "Here is the response."
        resp_metadata = {
            "fallback_used": True,
            "fallback_model": "gemini-2.5-flash-lite",
            "fallback_reason": "503 unavailable after 2 retries",
        }

        discord_response = llm_response
        if resp_metadata.get("fallback_used"):
            used_fallback = resp_metadata.get("fallback_model") or "gemini-2.5-flash-lite"
            fb_reason = resp_metadata.get("fallback_reason")
            reason_suffix = f" ({fb_reason})" if fb_reason else ""
            discord_response = f"{discord_response.rstrip()}\n-# Fallback model used: {used_fallback}{reason_suffix}"

        self.assertEqual(
            discord_response,
            "Here is the response.\n-# Fallback model used: gemini-2.5-flash-lite (503 unavailable after 2 retries)"
        )


if __name__ == "__main__":
    unittest.main()

