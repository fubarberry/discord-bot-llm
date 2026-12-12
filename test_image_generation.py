import asyncio
import base64
import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import decision_agent
import llm_client_gemini
from bot import (
    LLMBot,
    POPULAR_GEMINI_IMAGE_MODELS,
    image_limit_command,
    image_model_command,
    image_model_command_autocomplete,
    image_role_command,
    image_thinking_command,
    imagine_command,
    info_command,
    setup,
)
from decision_agent import (
    RoutingDecision,
    decide_message_routing,
    prompt_requests_pfp_edit,
    prompt_requests_transparency,
)
from llm_client_gemini import (
    DEFAULT_GEMINI_IMAGE_MODEL,
    DEFAULT_IMAGE_THINKING_LEVEL,
    ImageGenerationResult,
    MAX_IMAGE_GENERATION_SIZE,
    cap_image_generation_size,
    generate_gemini_image,
    normalize_image_thinking_level,
)

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _FakeHTTPResponse:
    def __init__(self, status: int, body: dict):
        self.status = status
        self._body = body

    async def text(self) -> str:
        return json.dumps(self._body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeClientSession:
    def __init__(self, responses, captured_requests):
        self._responses = list(responses)
        self._captured = captured_requests

    def post(self, url, headers=None, json=None):
        # Deep copy payload so later in-place mutations don't obscure captured history
        self._captured.append({"url": url, "headers": headers, "json": eval(repr(json))})
        resp = self._responses.pop(0)
        return resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _make_member(user_id: int, is_admin: bool = False, role_ids=None, name: str = "TestUser", avatar_bytes: bytes = TINY_PNG):
    member = MagicMock()
    member.id = user_id
    member.name = name
    member.display_name = name
    member.guild_permissions = MagicMock()
    member.guild_permissions.administrator = is_admin
    avatar = MagicMock()
    avatar.url = f"https://cdn.discordapp.com/avatars/{user_id}/avatar.png"
    avatar.read = AsyncMock(return_value=avatar_bytes)
    member.display_avatar = avatar
    roles = []
    for rid in (role_ids or []):
        r = MagicMock()
        r.id = rid
        r.name = f"Role{rid}"
        roles.append(r)
    member.roles = roles
    return member


def _make_guild(roles_by_id=None):
    guild = MagicMock()
    mapping = {}
    for rid, rname in (roles_by_id or {}).items():
        role_obj = MagicMock()
        role_obj.id = rid
        role_obj.name = rname
        mapping[rid] = role_obj
    guild.get_role = MagicMock(side_effect=lambda rid: mapping.get(rid))
    return guild


class TestDecisionAgentImageGeneration(unittest.IsolatedAsyncioTestCase):

    def test_prompt_requests_transparency_detection(self):
        self.assertTrue(prompt_requests_transparency("make a partially transparent crystal orb"))
        self.assertTrue(prompt_requests_transparency("draw a cat sticker with a transparent background"))
        self.assertTrue(prompt_requests_transparency("remove the background from this photo"))
        self.assertTrue(prompt_requests_transparency("create a logo with alpha channel"))
        self.assertFalse(prompt_requests_transparency("draw a sunset over mountains"))
        self.assertFalse(prompt_requests_transparency("edit this photo to add sunglasses"))

    def test_prompt_requests_pfp_edit_detection(self):
        self.assertTrue(prompt_requests_pfp_edit("put a santa hat on my pfp"))
        self.assertTrue(prompt_requests_pfp_edit("make my profile pic look like anime"))
        self.assertTrue(prompt_requests_pfp_edit("edit my profile picture to have laser eyes"))
        self.assertTrue(prompt_requests_pfp_edit("remove the background from my avatar"))
        self.assertTrue(prompt_requests_pfp_edit("give <@12345>'s pfp a cowboy hat"))
        self.assertTrue(prompt_requests_pfp_edit("combine my pfp and @Alice's pfp"))
        self.assertTrue(prompt_requests_pfp_edit("put sunglasses on his profile pic"))
        # Generating a brand-new PFP from scratch should NOT falsely trigger fetching existing PFP
        self.assertFalse(prompt_requests_pfp_edit("make me a new pfp of a cool cyberpunk dragon"))
        self.assertFalse(prompt_requests_pfp_edit("generate a profile pic of a cute fox"))
        self.assertFalse(prompt_requests_pfp_edit("draw an avatar of a knight"))
        self.assertFalse(prompt_requests_pfp_edit("draw Avatar the Last Airbender"))

    async def test_decisions_api_asks_image_generation_and_transparency(self):
        captured = {}

        async def mock_decisions_api(input_text, questions, model_name, timeout=None):
            captured["questions"] = questions
            return {
                "answers": {
                    "web_search": {"type": "noul", "noul": 0.05},
                    "image_generation": {"type": "noul", "noul": 0.96},
                    "transparent_background": {"type": "noul", "noul": 0.91},
                }
            }

        decision = await decide_message_routing(
            prompt="Generate a partially transparent glowing jellyfish icon",
            media_context={"has_any_media_candidates": False},
            allow_web_search=False,
            allow_image_generation=True,
            decision_model="gemini-decision-1",
            query_gemini_decision_fn=mock_decisions_api,
        )

        self.assertIsNotNone(decision)
        self.assertIn("image_generation", captured["questions"])
        self.assertIn("transparent_background", captured["questions"])
        self.assertIn("use_user_pfp", captured["questions"])
        self.assertTrue(decision.needs_image_generation)
        self.assertTrue(decision.wants_transparent_background)
        self.assertFalse(decision.wants_user_pfp)
        self.assertFalse(decision.needs_web_search)

    def test_parse_decisions_api_enforces_transparent_invariant(self):
        resp = {
            "answers": {
                "image_generation": {"type": "noul", "noul": 0.1},
                "transparent_background": {"type": "noul", "noul": 0.95},
            }
        }
        d = decision_agent.parse_decisions_api_response(resp, allow_web_search=False, has_media=False, allow_image_generation=True)
        self.assertFalse(d.needs_image_generation)
        self.assertFalse(d.wants_transparent_background)

    def test_parse_routing_decision_json_image_generation_and_transparency(self):
        raw = '{"web_search": false, "search_query": null, "image_processing": true, "image_generation": true, "transparent_background": true}'
        d = decision_agent.parse_routing_decision(raw, allow_web_search=True, has_media=True, allow_image_generation=True)
        self.assertTrue(d.needs_image_generation)
        self.assertTrue(d.wants_transparent_background)
        self.assertTrue(d.needs_image_processing)

        d_disabled = decision_agent.parse_routing_decision(raw, allow_web_search=True, has_media=True, allow_image_generation=False)
        self.assertFalse(d_disabled.needs_image_generation)
        self.assertFalse(d_disabled.wants_transparent_background)


class TestGenerateGeminiImage(unittest.IsolatedAsyncioTestCase):

    def test_resolution_cap_and_thinking_level_normalization(self):
        self.assertEqual(cap_image_generation_size("4K"), "1K")
        self.assertEqual(cap_image_generation_size("8K"), "1K")
        self.assertEqual(cap_image_generation_size("2K"), "1K")
        self.assertEqual(cap_image_generation_size(None), "1K")
        self.assertEqual(normalize_image_thinking_level(None), "minimal")
        self.assertEqual(normalize_image_thinking_level("invalid"), "minimal")
        self.assertEqual(normalize_image_thinking_level("HIGH"), "high")
        self.assertEqual(normalize_image_thinking_level("medium"), "medium")

    async def test_generate_image_payload_enforces_1k_minimal_and_transparent(self):
        captured = []
        b64_png = base64.b64encode(TINY_PNG).decode("ascii")
        fake_resp = _FakeHTTPResponse(
            200,
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal thought should be ignored"},
                                {"inlineData": {"mimeType": "image/png", "data": b64_png}},
                                {"text": "Here is your sticker!"},
                            ]
                        },
                    }
                ]
            },
        )

        with patch.object(
            llm_client_gemini.aiohttp,
            "ClientSession",
            side_effect=lambda *args, **kwargs: _FakeClientSession([fake_resp], captured),
        ):
            res = await generate_gemini_image(
                prompt="A glowing neon banana sticker",
                model_name="gemini-nano-banana-3",
                thinking_level=None,
                image_size="4K",  # Must be capped to 1K
                transparent_background=True,
                api_key="test-key",
            )

        self.assertTrue(res.success)
        self.assertEqual(res.image_bytes, TINY_PNG)
        self.assertEqual(res.mime_type, "image/png")
        self.assertEqual(res.text, "Here is your sticker!")
        self.assertEqual(res.image_size, MAX_IMAGE_GENERATION_SIZE)
        self.assertEqual(res.thinking_level, DEFAULT_IMAGE_THINKING_LEVEL)

        self.assertEqual(len(captured), 1)
        req = captured[0]
        self.assertIn("gemini-nano-banana-3:generateContent", req["url"])
        payload = req["json"]
        # Single-turn contents only (no conversation history)
        self.assertEqual(len(payload["contents"]), 1)
        gen_cfg = payload["generationConfig"]
        self.assertEqual(gen_cfg["imageConfig"]["imageSize"], "1K")
        self.assertEqual(gen_cfg["imageConfig"]["background"], "transparent")
        self.assertEqual(gen_cfg["thinkingConfig"]["thinkingLevel"], "MINIMAL")

    async def test_edit_up_to_two_images_and_reject_more_than_two(self):
        # Reject > 2 images structurally before any HTTP call
        multi_res = await generate_gemini_image(
            prompt="Combine these three",
            input_images=[
                {"data": TINY_PNG, "mime_type": "image/png"},
                {"data": TINY_PNG, "mime_type": "image/png"},
                {"data": TINY_PNG, "mime_type": "image/png"},
            ],
            api_key="test-key",
        )
        self.assertFalse(multi_res.success)
        self.assertIn("At most **2** input images", multi_res.error)

        # Two-image combine sends both inlineData parts + text
        captured = []
        b64_png = base64.b64encode(TINY_PNG).decode("ascii")
        fake_resp = _FakeHTTPResponse(
            200,
            {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64_png}}]}}]},
        )
        with patch.object(
            llm_client_gemini.aiohttp,
            "ClientSession",
            side_effect=lambda *args, **kwargs: _FakeClientSession([fake_resp], captured),
        ):
            res = await generate_gemini_image(
                prompt="Combine these two into one poster",
                input_images=[
                    {"data": TINY_PNG, "mime_type": "image/png"},
                    {"data": TINY_PNG, "mime_type": "image/jpeg"},
                ],
                model_name="gemini-nano-banana-3",
                api_key="test-key",
            )

        self.assertTrue(res.success)
        parts = captured[0]["json"]["contents"][0]["parts"]
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0]["inlineData"]["mimeType"], "image/png")
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/jpeg")
        self.assertEqual(parts[2]["text"], "Combine these two into one poster")

    async def test_400_unsupported_optional_field_retries_cleanly(self):
        captured = []
        b64_png = base64.b64encode(TINY_PNG).decode("ascii")
        err_resp = _FakeHTTPResponse(
            400,
            {"error": {"status": "INVALID_ARGUMENT", "message": "Unknown name \"background\" at 'generation_config.image_config'"}},
        )
        ok_resp = _FakeHTTPResponse(
            200,
            {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64_png}}]}}]},
        )

        with patch.object(
            llm_client_gemini.aiohttp,
            "ClientSession",
            side_effect=lambda *args, **kwargs: _FakeClientSession([err_resp, ok_resp], captured),
        ):
            res = await generate_gemini_image(
                prompt="A sticker",
                model_name="gemini-nano-banana-3",
                transparent_background=True,
                api_key="test-key",
            )

        self.assertTrue(res.success)
        self.assertEqual(len(captured), 2)
        self.assertIn("background", captured[0]["json"]["generationConfig"]["imageConfig"])
        self.assertNotIn("background", captured[1]["json"]["generationConfig"]["imageConfig"])
        self.assertEqual(captured[1]["json"]["generationConfig"]["imageConfig"]["imageSize"], "1K")


class TestBotImageGenerationControls(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._usage_path = os.path.join(self._tmpdir.name, "image_usage.json")
        self.settings_data = {
            "llm_provider": "GEMINI",
            "gemini_model": "gemini-4-hydrogen",
            "gemini_image_model": DEFAULT_GEMINI_IMAGE_MODEL,
            "image_gen_role_id": 555,
            "image_gen_role_name": "Artists",
            "image_gen_daily_limit": 2,
            "image_gen_thinking_level": "minimal",
        }
        with patch.object(LLMBot, "load_settings", return_value=dict(self.settings_data)), \
             patch.object(LLMBot, "load_prompts", return_value={"default": "Helpful."}), \
             patch.object(LLMBot, "load_banned_words", return_value=["badword"]):
            self.bot = LLMBot()
        self.bot.image_usage_file = self._usage_path
        self.bot._image_usage = {}
        self.bot.save_settings = MagicMock()
        mock_user = MagicMock()
        mock_user.id = 999999
        mock_user.name = "BotUser"
        mock_user.display_name = "BotUser"
        mock_user.display_avatar = MagicMock()
        mock_user.display_avatar.url = "https://example.com/bot.png"
        self.bot._connection.user = mock_user

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_role_and_admin_gating(self):
        guild = _make_guild({555: "Artists"})

        # DM blocked
        allowed, reason = self.bot.can_user_generate_images(_make_member(1, is_admin=True), None)
        self.assertFalse(allowed)
        self.assertIn("only available in servers", reason)

        # User without role and not admin -> blocked
        unauth = _make_member(2, is_admin=False, role_ids=[111])
        allowed, reason = self.bot.can_user_generate_images(unauth, guild)
        self.assertFalse(allowed)
        self.assertIn("@Artists", reason)

        # User with required role -> allowed
        artist = _make_member(3, is_admin=False, role_ids=[555])
        allowed, reason = self.bot.can_user_generate_images(artist, guild)
        self.assertTrue(allowed)
        self.assertIsNone(reason)

        # Admin without role -> allowed
        admin = _make_member(4, is_admin=True, role_ids=[])
        allowed, reason = self.bot.can_user_generate_images(admin, guild)
        self.assertTrue(allowed)
        self.assertIsNone(reason)

        # When no role is configured -> only admins allowed
        self.bot.image_gen_role_id = None
        self.bot.image_gen_role_name = None
        allowed_non_admin, reason = self.bot.can_user_generate_images(artist, guild)
        self.assertFalse(allowed_non_admin)
        self.assertIn("server Administrators", reason)
        allowed_admin, _ = self.bot.can_user_generate_images(admin, guild)
        self.assertTrue(allowed_admin)

    async def test_daily_quota_tracking_and_failed_generation_does_not_consume_quota(self):
        guild = _make_guild({555: "Artists"})
        artist = _make_member(10, is_admin=False, role_ids=[555])
        delivered = []

        async def deliver(caption, img_bytes, filename):
            delivered.append((caption, img_bytes, filename))
            return True

        # 1. Failed generation must NOT consume quota
        fail_res = ImageGenerationResult(error="⚠️ **Gemini API Error**: 503 unavailable")
        with patch("bot.generate_gemini_image", new=AsyncMock(return_value=fail_res)):
            ok, err = await self.bot._run_image_generation_request(
                user=artist,
                guild=guild,
                prompt="Draw a dragon",
                deliver_callback=deliver,
            )
        self.assertFalse(ok)
        self.assertIn("503", err)
        self.assertEqual(self.bot.get_user_daily_image_usage(10), 0)

        # 2. Successful generations consume quota up to limit (2)
        ok_res = ImageGenerationResult(
            image_bytes=TINY_PNG,
            mime_type="image/png",
            model_used="gemini-nano-banana-3",
            image_size="1K",
            thinking_level="minimal",
        )
        with patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)):
            ok1, _ = await self.bot._run_image_generation_request(user=artist, guild=guild, prompt="Draw cat 1", deliver_callback=deliver)
            ok2, _ = await self.bot._run_image_generation_request(user=artist, guild=guild, prompt="Draw cat 2", deliver_callback=deliver)
            ok3, err3 = await self.bot._run_image_generation_request(user=artist, guild=guild, prompt="Draw cat 3", deliver_callback=deliver)

        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertFalse(ok3)
        self.assertIn("daily image generation limit", err3.lower())
        self.assertIn("2/2", err3)
        self.assertEqual(self.bot.get_user_daily_image_usage(10), 2)

        # Persisted to disk and resets on a new date
        reloaded = self.bot.load_image_usage()
        today = self.bot._get_today_date_str()
        self.assertEqual(reloaded[today]["10"], 2)

        with patch.object(self.bot, "_get_today_date_str", return_value="2099-01-01"):
            self.assertEqual(self.bot.get_user_daily_image_usage(10), 0)

    async def test_per_user_concurrency_lock_blocks_overlapping_requests(self):
        guild = _make_guild({555: "Artists"})
        user_a = _make_member(101, is_admin=False, role_ids=[555])
        user_b = _make_member(202, is_admin=False, role_ids=[555])

        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_gen(**kwargs):
            started.set()
            await release.wait()
            return ImageGenerationResult(
                image_bytes=TINY_PNG,
                mime_type="image/png",
                model_used="gemini-nano-banana-3",
                image_size="1K",
                thinking_level="minimal",
            )

        async def deliver(caption, img_bytes, filename):
            return True

        with patch("bot.generate_gemini_image", side_effect=slow_gen):
            task1 = asyncio.create_task(
                self.bot._run_image_generation_request(user=user_a, guild=guild, prompt="First prompt", deliver_callback=deliver)
            )
            await started.wait()

            # Second concurrent attempt by same user must be immediately blocked
            ok_dup, err_dup = await self.bot._run_image_generation_request(
                user=user_a, guild=guild, prompt="Duplicate prompt", deliver_callback=deliver
            )
            self.assertFalse(ok_dup)
            self.assertIn("already have an image generation or edit in progress", err_dup)

            # A different user is NOT blocked by user_a's lock
            task_b = asyncio.create_task(
                self.bot._run_image_generation_request(user=user_b, guild=guild, prompt="User B prompt", deliver_callback=deliver)
            )

            release.set()
            ok1, _ = await task1
            ok_b, _ = await task_b
            self.assertTrue(ok1)
            self.assertTrue(ok_b)

        # Lock released cleanly afterward
        self.assertNotIn(101, self.bot._active_image_gen_users)
        self.assertNotIn(202, self.bot._active_image_gen_users)

    async def test_on_message_blocks_unauthorized_image_gen_and_multi_image_edits(self):
        guild = _make_guild({555: "Artists"})
        channel = MagicMock()
        channel.id = 7001

        # 1. Unauthorized user blocked before calling generate_gemini_image
        unauth = _make_member(30, is_admin=False, role_ids=[])
        msg1 = MagicMock(spec=discord.Message)
        msg1.author = unauth
        msg1.guild = guild
        msg1.channel = channel
        msg1.content = "<@999999> generate a picture of a spaceship"
        msg1.role_mentions = []
        msg1.reference = None
        msg1.attachments = []
        msg1.embeds = []
        status1 = MagicMock()
        status1.edit = AsyncMock()
        status1.delete = AsyncMock()
        msg1.reply = AsyncMock(return_value=status1)

        gen_decision = RoutingDecision(needs_image_generation=True, wants_transparent_background=False)
        self.bot.should_respond = AsyncMock(return_value=True)
        with patch("bot.decide_message_routing", new=AsyncMock(return_value=gen_decision)), \
             patch("bot.generate_gemini_image", new=AsyncMock()) as mock_gen:
            await self.bot.on_message(msg1)

        mock_gen.assert_not_called()
        final_text = status1.edit.call_args_list[-1].kwargs["content"]
        self.assertIn("@Artists", final_text)

        # 2. Authorized user submitting 3 images is blocked without using quota
        artist = _make_member(31, is_admin=False, role_ids=[555])
        atts = []
        for fname in ("a.png", "b.png", "c.png"):
            att = MagicMock()
            att.filename = fname
            att.content_type = "image/png"
            att.size = len(TINY_PNG)
            att.read = AsyncMock(return_value=TINY_PNG)
            atts.append(att)

        msg2 = MagicMock(spec=discord.Message)
        msg2.author = artist
        msg2.guild = guild
        msg2.channel = channel
        msg2.content = "<@999999> combine these three images"
        msg2.role_mentions = []
        msg2.reference = None
        msg2.attachments = atts
        msg2.embeds = []
        status2 = MagicMock()
        status2.edit = AsyncMock()
        status2.delete = AsyncMock()
        msg2.reply = AsyncMock(return_value=status2)

        with patch("bot.decide_message_routing", new=AsyncMock(return_value=gen_decision)), \
             patch("bot.generate_gemini_image", new=AsyncMock()) as mock_gen2:
            await self.bot.on_message(msg2)

        mock_gen2.assert_not_called()
        self.assertEqual(self.bot.get_user_daily_image_usage(31), 0)
        final_text2 = status2.edit.call_args_list[-1].kwargs["content"]
        self.assertIn("at most **2** input images", final_text2)

    async def test_on_message_transparent_two_image_combine_succeeds_without_history(self):
        guild = _make_guild({555: "Artists"})
        channel = MagicMock()
        channel.id = 7002
        # Populate channel history to verify it is NOT passed to image generation
        self.bot.message_history[7002] = [
            {"role": "user", "content": "Old message [Attached 3 image(s)]"},
            {"role": "assistant", "content": "Old reply"},
        ]

        artist = _make_member(40, is_admin=False, role_ids=[555])
        att1 = MagicMock()
        att1.filename = "photo1.png"
        att1.content_type = "image/png"
        att1.size = len(TINY_PNG)
        att1.read = AsyncMock(return_value=TINY_PNG)
        att2 = MagicMock()
        att2.filename = "photo2.png"
        att2.content_type = "image/png"
        att2.size = len(TINY_PNG)
        att2.read = AsyncMock(return_value=TINY_PNG)

        msg = MagicMock(spec=discord.Message)
        msg.author = artist
        msg.guild = guild
        msg.channel = channel
        msg.content = "<@999999> combine these two images with a partially transparent background"
        msg.role_mentions = []
        msg.reference = None
        msg.attachments = [att1, att2]
        msg.embeds = []
        status_msg = MagicMock()
        status_msg.edit = AsyncMock()
        status_msg.delete = AsyncMock()
        msg.reply = AsyncMock(return_value=status_msg)

        gen_decision = RoutingDecision(
            needs_image_generation=True,
            wants_transparent_background=True,
            decision_model_used="gemini-decision-1",
        )
        ok_res = ImageGenerationResult(
            image_bytes=TINY_PNG,
            mime_type="image/png",
            model_used="gemini-nano-banana-3",
            image_size="1K",
            thinking_level="minimal",
            transparent_background=True,
        )

        self.bot.should_respond = AsyncMock(return_value=True)
        self.bot.send_via_webhook = AsyncMock(return_value=True)

        with patch("bot.decide_message_routing", new=AsyncMock(return_value=gen_decision)), \
             patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen:
            await self.bot.on_message(msg)

        mock_gen.assert_called_once()
        gen_kwargs = mock_gen.call_args.kwargs
        self.assertEqual(gen_kwargs["model_name"], "gemini-nano-banana-3")
        self.assertEqual(gen_kwargs["image_size"], "1K")
        self.assertEqual(gen_kwargs["thinking_level"], "minimal")
        self.assertTrue(gen_kwargs["transparent_background"])
        self.assertEqual(len(gen_kwargs["input_images"]), 2)
        self.assertEqual(gen_kwargs["input_images"][0]["data"], TINY_PNG)
        self.assertEqual(gen_kwargs["input_images"][1]["data"], TINY_PNG)
        self.assertNotIn("history", gen_kwargs)

        self.bot.send_via_webhook.assert_called_once()
        wh_kwargs = self.bot.send_via_webhook.call_args.kwargs
        self.assertEqual(wh_kwargs["file_bytes"], TINY_PNG)
        self.assertEqual(wh_kwargs["filename"], "edited_image.png")
        self.assertIn("transparent PNG", wh_kwargs["content"])
        self.assertIn("Daily quota: 1/2", wh_kwargs["content"])
        status_msg.delete.assert_called_once()
        self.assertEqual(self.bot.get_user_daily_image_usage(40), 1)

    async def test_imagine_slash_command_and_admin_config_commands(self):
        guild = _make_guild({555: "Artists", 777: "VIP"})
        admin = _make_member(50, is_admin=True)
        artist = _make_member(51, is_admin=False, role_ids=[555])

        # 1. Verify setup registers all new commands
        await setup(self.bot)
        cmds = {c.name: c for c in self.bot.tree.get_commands()}
        for name in ("imagine", "imagemodel", "imagerole", "imagelimit", "imagethinking"):
            self.assertIn(name, cmds)
        for admin_cmd in ("imagemodel", "imagerole", "imagelimit", "imagethinking"):
            self.assertTrue(cmds[admin_cmd].default_permissions.administrator)

        # 2. /imagemodel autocomplete + update
        inter = MagicMock()
        inter.client = self.bot
        inter.guild = guild
        inter.user = admin
        inter.response = MagicMock()
        inter.response.send_message = AsyncMock()

        choices = [c.value for c in await image_model_command_autocomplete(inter, "")]
        self.assertEqual(choices, POPULAR_GEMINI_IMAGE_MODELS)
        self.assertEqual(choices[0], "gemini-nano-banana-3")

        await image_model_command.callback(inter, "gemini-3.1-flash-image")
        self.assertEqual(self.bot.gemini_image_model, "gemini-3.1-flash-image")

        # 3. /imagerole set and clear
        vip_role = MagicMock()
        vip_role.id = 777
        vip_role.name = "VIP"
        await image_role_command.callback(inter, role=vip_role, clear=False)
        self.assertEqual(self.bot.image_gen_role_id, 777)
        self.assertEqual(self.bot.image_gen_role_name, "VIP")

        await image_role_command.callback(inter, role=None, clear=True)
        self.assertIsNone(self.bot.image_gen_role_id)

        # Restore role 555 for /imagine test
        artists_role = MagicMock()
        artists_role.id = 555
        artists_role.name = "Artists"
        await image_role_command.callback(inter, role=artists_role, clear=False)

        # 4. /imagelimit & /imagethinking
        await image_limit_command.callback(inter, 10)
        self.assertEqual(self.bot.image_gen_daily_limit, 10)

        lvl_choice = MagicMock()
        lvl_choice.value = "medium"
        await image_thinking_command.callback(inter, lvl_choice)
        self.assertEqual(self.bot.image_gen_thinking_level, "medium")

        # 5. /imagine with transparent=True and 2 attachments
        att_a = MagicMock()
        att_a.filename = "a.png"
        att_a.content_type = "image/png"
        att_a.size = len(TINY_PNG)
        att_a.read = AsyncMock(return_value=TINY_PNG)
        att_b = MagicMock()
        att_b.filename = "b.png"
        att_b.content_type = "image/png"
        att_b.size = len(TINY_PNG)
        att_b.read = AsyncMock(return_value=TINY_PNG)

        im_inter = MagicMock()
        im_inter.client = self.bot
        im_inter.guild = guild
        im_inter.user = artist
        im_inter.response = MagicMock()
        im_inter.response.defer = AsyncMock()
        im_inter.response.send_message = AsyncMock()
        im_inter.followup = MagicMock()
        im_inter.followup.send = AsyncMock()

        ok_res = ImageGenerationResult(
            image_bytes=TINY_PNG,
            mime_type="image/png",
            model_used="gemini-3.1-flash-image",
            image_size="1K",
            thinking_level="medium",
            transparent_background=True,
        )
        with patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen:
            await imagine_command.callback(im_inter, prompt="blend into a glass badge", transparent=True, image=att_a, image2=att_b)

        im_inter.response.defer.assert_called_once()
        im_inter.followup.send.assert_called_once()
        self.assertTrue(mock_gen.call_args.kwargs["transparent_background"])
        self.assertEqual(len(mock_gen.call_args.kwargs["input_images"]), 2)
        self.assertEqual(self.bot.get_user_daily_image_usage(51), 1)

        # 6. /info shows image generation section
        inter.response.send_message.reset_mock()
        await info_command.callback(inter)
        embed = inter.response.send_message.call_args.kwargs["embed"]
        fields = {f.name: f.value for f in embed.fields}
        self.assertIn("🎨 Image Generation", fields)
        self.assertIn("gemini-3.1-flash-image", fields["🎨 Image Generation"])
        self.assertIn("1K", fields["🎨 Image Generation"])

    async def test_pfp_editing_own_mentioned_replied_and_imagine(self):
        guild = _make_guild({555: "Artists"})
        channel = MagicMock()
        channel.id = 8001
        self.bot.image_gen_daily_limit = 5

        bob_bytes = TINY_PNG + b"BOB"
        alice_bytes = TINY_PNG + b"ALICE"
        bob = _make_member(60, is_admin=False, role_ids=[555], name="Bob", avatar_bytes=bob_bytes)
        alice = _make_member(61, is_admin=False, role_ids=[555], name="Alice", avatar_bytes=alice_bytes)
        bot_mention = MagicMock()
        bot_mention.id = 999999

        ok_res = ImageGenerationResult(
            image_bytes=TINY_PNG,
            mime_type="image/png",
            model_used="gemini-nano-banana-3",
            image_size="1K",
            thinking_level="minimal",
        )
        self.bot.should_respond = AsyncMock(return_value=True)
        self.bot.send_via_webhook = AsyncMock(return_value=True)

        # 1. User edits their own PFP with no attached image
        msg1 = MagicMock(spec=discord.Message)
        msg1.author = bob
        msg1.guild = guild
        msg1.channel = channel
        msg1.content = "<@999999> put a santa hat on my pfp"
        msg1.mentions = [bot_mention]
        msg1.role_mentions = []
        msg1.reference = None
        msg1.attachments = []
        msg1.embeds = []
        st1 = MagicMock()
        st1.edit = AsyncMock()
        st1.delete = AsyncMock()
        msg1.reply = AsyncMock(return_value=st1)

        dec_pfp = RoutingDecision(needs_image_generation=True, wants_user_pfp=True)
        with patch("bot.decide_message_routing", new=AsyncMock(return_value=dec_pfp)), \
             patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen1:
            await self.bot.on_message(msg1)

        mock_gen1.assert_called_once()
        kw1 = mock_gen1.call_args.kwargs
        self.assertEqual(len(kw1["input_images"]), 1)
        self.assertEqual(kw1["input_images"][0]["data"], bob_bytes)
        self.assertIn("Bob's current Discord profile picture", kw1["prompt"])
        self.assertEqual(self.bot.send_via_webhook.call_args.kwargs["filename"], "edited_image.png")

        # 2. User combines their own PFP and a mentioned user's PFP (2 images)
        msg2 = MagicMock(spec=discord.Message)
        msg2.author = bob
        msg2.guild = guild
        msg2.channel = channel
        msg2.content = "<@999999> combine my pfp and <@61>'s pfp into a movie poster"
        msg2.mentions = [bot_mention, alice]
        msg2.role_mentions = []
        msg2.reference = None
        msg2.attachments = []
        msg2.embeds = []
        st2 = MagicMock()
        st2.edit = AsyncMock()
        st2.delete = AsyncMock()
        msg2.reply = AsyncMock(return_value=st2)

        with patch("bot.decide_message_routing", new=AsyncMock(return_value=dec_pfp)), \
             patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen2:
            await self.bot.on_message(msg2)

        mock_gen2.assert_called_once()
        kw2 = mock_gen2.call_args.kwargs
        self.assertEqual(len(kw2["input_images"]), 2)
        self.assertEqual(kw2["input_images"][0]["data"], bob_bytes)
        self.assertEqual(kw2["input_images"][1]["data"], alice_bytes)
        self.assertIn("Alice", kw2["prompt"])
        self.assertNotIn("<@61>", kw2["prompt"])

        # 3. User replies to Alice's message and asks to edit "her pfp"
        ref_msg = MagicMock(spec=discord.Message)
        ref_msg.author = alice
        ref_msg.content = "hello everyone"
        ref_msg.attachments = []
        ref_msg.embeds = []

        msg3 = MagicMock(spec=discord.Message)
        msg3.author = bob
        msg3.guild = guild
        msg3.channel = channel
        msg3.content = "<@999999> give her pfp cool sunglasses"
        msg3.mentions = [bot_mention]
        msg3.role_mentions = []
        msg3.reference = MagicMock()
        msg3.reference.message_id = 123456
        msg3.reference.type = None
        msg3.reference.resolved = ref_msg
        msg3.attachments = []
        msg3.embeds = []
        st3 = MagicMock()
        st3.edit = AsyncMock()
        st3.delete = AsyncMock()
        msg3.reply = AsyncMock(return_value=st3)

        with patch("bot.decide_message_routing", new=AsyncMock(return_value=dec_pfp)), \
             patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen3:
            await self.bot.on_message(msg3)

        mock_gen3.assert_called_once()
        kw3 = mock_gen3.call_args.kwargs
        self.assertEqual(len(kw3["input_images"]), 1)
        self.assertEqual(kw3["input_images"][0]["data"], alice_bytes)

        # 4. 2 attached images + "my pfp" = 3 images -> blocked by 2-image cap without consuming quota
        usage_before = self.bot.get_user_daily_image_usage(60)
        att_x = MagicMock(filename="x.png", content_type="image/png", size=len(TINY_PNG), read=AsyncMock(return_value=TINY_PNG))
        att_y = MagicMock(filename="y.png", content_type="image/png", size=len(TINY_PNG), read=AsyncMock(return_value=TINY_PNG))
        msg4 = MagicMock(spec=discord.Message)
        msg4.author = bob
        msg4.guild = guild
        msg4.channel = channel
        msg4.content = "<@999999> combine these two images with my pfp"
        msg4.mentions = [bot_mention]
        msg4.role_mentions = []
        msg4.reference = None
        msg4.attachments = [att_x, att_y]
        msg4.embeds = []
        st4 = MagicMock()
        st4.edit = AsyncMock()
        st4.delete = AsyncMock()
        msg4.reply = AsyncMock(return_value=st4)

        with patch("bot.decide_message_routing", new=AsyncMock(return_value=dec_pfp)), \
             patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen4:
            await self.bot.on_message(msg4)

        mock_gen4.assert_not_called()
        self.assertEqual(self.bot.get_user_daily_image_usage(60), usage_before)
        self.assertIn("at most **2** input images", st4.edit.call_args_list[-1].kwargs["content"])

        # 5. /imagine with "my pfp" automatically fetches caller's PFP
        im_inter = MagicMock()
        im_inter.client = self.bot
        im_inter.guild = guild
        im_inter.user = bob
        im_inter.response = MagicMock(defer=AsyncMock(), send_message=AsyncMock())
        im_inter.followup = MagicMock(send=AsyncMock())

        with patch("bot.generate_gemini_image", new=AsyncMock(return_value=ok_res)) as mock_gen5:
            await imagine_command.callback(im_inter, prompt="put a gold crown on my pfp", transparent=False, image=None, image2=None)

        mock_gen5.assert_called_once()
        self.assertEqual(len(mock_gen5.call_args.kwargs["input_images"]), 1)
        self.assertEqual(mock_gen5.call_args.kwargs["input_images"][0]["data"], bob_bytes)


if __name__ == "__main__":
    unittest.main()
