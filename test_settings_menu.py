# test_settings_menu.py
import asyncio
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock


# Install rich stdlib-only stubs for discord + discord.ui enforcing Discord API limits
try:
    import discord  # noqa: F401
except ImportError:
    discord_mod = types.ModuleType("discord")
    ext_mod = types.ModuleType("discord.ext")
    commands_mod = types.ModuleType("discord.ext.commands")
    app_commands_mod = types.ModuleType("discord.app_commands")
    ui_mod = types.ModuleType("discord.ui")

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

        @staticmethod
        def purple():
            return 0x9B59B6

        @staticmethod
        def magenta():
            return 0xE91E63

    class _FakeButtonStyle:
        primary = "primary"
        secondary = "secondary"
        success = "success"
        danger = "danger"

    class _FakeTextStyle:
        short = "short"
        paragraph = "paragraph"

    class _FakeSelectOption:
        def __init__(self, label, value, description=None, emoji=None, default=False):
            assert len(label) <= 100, f"SelectOption label > 100 chars: {label!r}"
            assert len(value) <= 100, f"SelectOption value > 100 chars: {value!r}"
            if description is not None:
                assert len(description) <= 100, f"SelectOption description > 100 chars: {description!r}"
            self.label = label
            self.value = value
            self.description = description
            self.emoji = emoji
            self.default = default

    class _FakeButton:
        def __init__(self, label="", style=None, custom_id=None, disabled=False, row=None):
            assert len(label) <= 80, f"Button label > 80 chars: {label!r}"
            if custom_id is not None:
                assert len(custom_id) <= 100, f"Button custom_id > 100 chars: {custom_id!r}"
            self.label = label
            self.style = style
            self.custom_id = custom_id
            self.disabled = disabled
            self.row = row
            self.callback = None

    class _FakeSelect:
        def __init__(
            self,
            placeholder="",
            options=None,
            min_values=1,
            max_values=1,
            custom_id=None,
            disabled=False,
            row=None,
        ):
            assert len(placeholder) <= 150, f"Select placeholder > 150 chars: {placeholder!r}"
            if custom_id is not None:
                assert len(custom_id) <= 100, f"Select custom_id > 100 chars: {custom_id!r}"
            opts = list(options or [])
            assert 1 <= len(opts) <= 25, f"Select options count {len(opts)} out of range 1..25"
            self.placeholder = placeholder
            self.options = opts
            self.min_values = min_values
            self.max_values = max_values
            self.custom_id = custom_id
            self.disabled = disabled
            self.row = row
            self.values = []
            self.callback = None

    class _FakeRoleSelect:
        def __init__(
            self,
            placeholder="",
            min_values=1,
            max_values=1,
            custom_id=None,
            disabled=False,
            row=None,
            default_values=None,
        ):
            assert len(placeholder) <= 150, f"RoleSelect placeholder > 150 chars: {placeholder!r}"
            if custom_id is not None:
                assert len(custom_id) <= 100, f"RoleSelect custom_id > 100 chars: {custom_id!r}"
            self.placeholder = placeholder
            self.min_values = min_values
            self.max_values = max_values
            self.custom_id = custom_id
            self.disabled = disabled
            self.row = row
            self.default_values = default_values
            self.values = []
            self.callback = None

    class _FakeTextInput:
        def __init__(
            self,
            label="",
            style=None,
            placeholder=None,
            default=None,
            required=True,
            min_length=None,
            max_length=None,
        ):
            assert len(label) <= 45, f"TextInput label > 45 chars: {label!r}"
            if placeholder is not None:
                assert len(placeholder) <= 100, f"TextInput placeholder > 100 chars: {placeholder!r}"
            if default is not None:
                assert isinstance(default, str), f"TextInput default must be str or None, got {type(default)}"
                assert len(default) <= 4000, f"TextInput default > 4000 chars: {len(default)}"
            self.label = label
            self.style = style
            self.placeholder = placeholder
            self.default = default
            self.value = default if default is not None else ""
            self.required = required
            self.min_length = min_length
            self.max_length = max_length

    class _FakeView:
        def __init__(self, timeout=180.0):
            self.timeout = timeout
            self.children = []
            self._stopped = False

        def add_item(self, item):
            self.children.append(item)

        def clear_items(self):
            self.children.clear()

        def stop(self):
            self._stopped = True

    class _FakeModal:
        def __init__(self, title="", timeout=None, custom_id=None):
            assert len(title) <= 45, f"Modal title > 45 chars: {title!r}"
            if custom_id is not None:
                assert len(custom_id) <= 100, f"Modal custom_id > 100 chars: {custom_id!r}"
            self.title = title
            self.timeout = timeout
            self.custom_id = custom_id
            self.children = []

        def add_item(self, item):
            self.children.append(item)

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

    discord_mod.abc = types.SimpleNamespace(Messageable=object)
    discord_mod.Intents = _FakeIntents
    discord_mod.Color = _FakeColor
    discord_mod.ButtonStyle = _FakeButtonStyle
    discord_mod.TextStyle = _FakeTextStyle
    discord_mod.SelectOption = _FakeSelectOption
    discord_mod.Embed = _FakeEmbed
    discord_mod.Message = _FakeMessage
    discord_mod.Interaction = object
    discord_mod.Role = object
    discord_mod.Attachment = object
    discord_mod.Asset = object
    discord_mod.Thread = object
    discord_mod.Webhook = object
    discord_mod.File = MagicMock()
    discord_mod.NotFound = type("NotFound", (Exception,), {})
    discord_mod.Forbidden = type("Forbidden", (Exception,), {})
    discord_mod.HTTPException = type("HTTPException", (Exception,), {})
    discord_mod.Client = _FakeBot
    discord_mod.app_commands = app_commands_mod
    discord_mod.ui = ui_mod
    discord_mod.ext = ext_mod

    ui_mod.View = _FakeView
    ui_mod.Modal = _FakeModal
    ui_mod.Button = _FakeButton
    ui_mod.Select = _FakeSelect
    ui_mod.RoleSelect = _FakeRoleSelect
    ui_mod.TextInput = _FakeTextInput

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
    sys.modules["discord.ui"] = ui_mod

try:
    import dotenv  # noqa: F401
except ImportError:
    dotenv_mod = types.ModuleType("dotenv")
    dotenv_mod.load_dotenv = lambda *a, **kw: None
    sys.modules["dotenv"] = dotenv_mod

try:
    import aiohttp  # noqa: F401
except ImportError:
    aiohttp_mod = types.ModuleType("aiohttp")
    aiohttp_mod.ClientSession = MagicMock()
    aiohttp_mod.ClientTimeout = MagicMock()
    sys.modules["aiohttp"] = aiohttp_mod

if "ddgs" not in sys.modules:
    ddgs_mod = types.ModuleType("ddgs")
    ddgs_mod.DDGS = MagicMock
    sys.modules["ddgs"] = ddgs_mod

if "google" not in sys.modules:
    google_mod = types.ModuleType("google")
    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")
    genai_mod.Client = MagicMock
    genai_mod.types = types_mod
    google_mod.genai = genai_mod
    sys.modules["google"] = google_mod
    sys.modules["google.genai"] = genai_mod
    sys.modules["google.genai.types"] = types_mod

import discord
import settings_menu
import bot as bot_mod


def _make_fake_bot():
    b = MagicMock()
    b.prompts = {
        "default": "You are a helpful AI assistant.",
        "pirate": "Talk like a pirate!",
        "shakespeare": "Speak in Early Modern English.",
    }
    b.prompt_profiles = {
        "default": {"avatar_url": "https://example.com/default.png", "username": "AI"},
        "pirate": {"avatar_url": None, "username": "Cap'n"},
        "shakespeare": {"avatar_url": None, "username": None},
    }
    b.system_prompt = b.prompts["default"]
    b.prompt_name = "default"
    b.random_mode = False
    b.last_random_prompt = "pirate"
    b.thinking_enabled = False
    b.grounding_mode = "websearch"
    b.llm_provider = "GEMINI"
    b.gemini_model = "gemini-4-hydrogen"
    b.gemini_decision_model = "gemini-decision-1"
    b.gemini_fallback_model = "gemini-2.5-flash-lite"
    b.gemini_image_model = "gemini-nano-banana-3"
    b.image_gen_role_id = None
    b.image_gen_role_name = None
    b.image_gen_daily_limit = 5
    b.image_gen_thinking_level = "minimal"
    b.video_processing_mode = "agentic"
    b.gemini_video_model = None
    b.video_local_max_duration = 180
    b.video_external_max_duration = 600
    b.audio_max_duration = 600
    b.video_daily_limit = 5
    b.audio_daily_limit = 15
    b.video_cooldown_seconds = 60
    b.video_role_id = None
    b.video_role_name = None
    b.daily_budget_usd = 1.0
    b.monthly_budget_usd = 10.0
    b.gemini_timeout = 5.0
    b.gemini_fallback_timeout = 30.0
    b.max_history = 15
    b.temperature = 0.7
    b.long_response_file_threshold = 4000
    b.media_cache_ttl = 86400
    b._media_cache = {"youtube:abc": {"summary": "cached"}}
    b.message_history = {77: [{"role": "user", "content": "hi"}]}
    b._processed_media_history = {77: {"youtube:abc": {"kind": "video"}}}
    b.save_settings = MagicMock()
    b.reload_prompts = MagicMock()
    b.clear_media_cache = MagicMock(side_effect=lambda: (b._media_cache.clear() or 1))
    b.reset_spend_usage = MagicMock()
    b.get_effective_media_model = lambda: b.gemini_video_model or b.gemini_model
    b._get_image_role_display = lambda g=None: (
        f"@{b.image_gen_role_name}" if b.image_gen_role_id else "Admins only"
    )
    b._get_video_role_display = lambda g=None: (
        f"@{b.video_role_name}" if b.video_role_id else "Everyone"
    )
    b.get_budget_status = lambda: {
        "daily_spent": 0.25,
        "daily_limit": b.daily_budget_usd,
        "daily_ratio": (0.25 / b.daily_budget_usd) if b.daily_budget_usd > 0 else 0.0,
        "monthly_spent": 2.0,
        "monthly_limit": b.monthly_budget_usd,
        "monthly_ratio": (2.0 / b.monthly_budget_usd) if b.monthly_budget_usd > 0 else 0.0,
        "is_warning": False,
        "is_exceeded": False,
    }
    return b


def _make_interaction(user_id=1, is_admin=True, in_guild=True, channel_id=77, bot=None):
    perms = SimpleNamespace(administrator=is_admin)
    user = SimpleNamespace(id=user_id, guild_permissions=perms, name=f"User{user_id}")
    guild = SimpleNamespace(id=999, get_role=lambda rid: None) if in_guild else None
    resp = MagicMock()
    resp.is_done = MagicMock(return_value=False)
    resp.send_message = AsyncMock()
    resp.edit_message = AsyncMock()
    resp.send_modal = AsyncMock()
    followup = MagicMock()
    followup.send = AsyncMock()
    return SimpleNamespace(
        user=user,
        guild=guild,
        channel_id=channel_id,
        channel=SimpleNamespace(id=channel_id),
        client=bot,
        response=resp,
        followup=followup,
        edit_original_response=AsyncMock(),
        data={},
    )


def _find_ctrl(view, custom_id):
    for ctrl in view.controls:
        if ctrl["custom_id"] == custom_id:
            return ctrl
    raise AssertionError(f"Control {custom_id!r} not found in {[c['custom_id'] for c in view.controls]}")


def _assert_discord_limits(testcase, embed, view):
    testcase.assertLessEqual(len(embed.title), 256)
    testcase.assertLessEqual(len(embed.description), 4096)
    testcase.assertLessEqual(len(embed.fields), 25)
    for f in embed.fields:
        testcase.assertLessEqual(len(f.name), 256)
        testcase.assertLessEqual(len(f.value), 1024)
    if embed.footer:
        testcase.assertLessEqual(len(embed.footer.text), 2048)

    rows = {}
    seen_ids = set()
    for ctrl in view.controls:
        cid = ctrl["custom_id"]
        testcase.assertLessEqual(len(cid), 100)
        testcase.assertNotIn(cid, seen_ids, f"Duplicate custom_id: {cid}")
        seen_ids.add(cid)

        row = ctrl["row"]
        testcase.assertTrue(0 <= row <= 4, f"Invalid row {row} for {cid}")
        rows.setdefault(row, []).append(ctrl)

        if ctrl["type"] == "role_select":
            item = ctrl.get("item")
            if item is not None:
                testcase.assertIsNone(getattr(item, "default_values", None))
        if ctrl["type"] == "select":
            opts = ctrl["options"]
            testcase.assertTrue(1 <= len(opts) <= 25)

    for row, items in rows.items():
        types_in_row = {i["type"] for i in items}
        if "select" in types_in_row or "role_select" in types_in_row:
            testcase.assertEqual(len(items), 1, f"Row {row} mixes select with other components: {types_in_row}")
        else:
            testcase.assertLessEqual(len(items), 5, f"Row {row} has >5 buttons: {len(items)}")


def _assert_modal_limits(testcase, modal):
    testcase.assertLessEqual(len(modal.title), 45)
    testcase.assertTrue(1 <= len(modal.children) <= 5)
    for inp in modal.children:
        testcase.assertLessEqual(len(inp.label), 45)
        if inp.placeholder is not None:
            testcase.assertLessEqual(len(inp.placeholder), 100)
        if inp.default is not None:
            testcase.assertIsInstance(inp.default, str)
            testcase.assertLessEqual(len(inp.default), 4000)


class TestSettingsMenu(unittest.TestCase):
    def setUp(self):
        self.bot = _make_fake_bot()

    def _new_view(self, category="overview", is_admin=True, in_guild=True, owner_id=1):
        origin = _make_interaction(user_id=owner_id, is_admin=is_admin, in_guild=in_guild, bot=self.bot)
        view = settings_menu.SettingsMenuView(
            bot=self.bot,
            owner_id=owner_id,
            guild=origin.guild,
            initial_category=category,
            is_admin=is_admin,
            origin_interaction=origin,
        )
        return view, origin

    def _submit_modal(self, modal, interaction, overrides):
        for k, v in overrides.items():
            modal._inputs[k].value = v
        asyncio.run(modal.on_submit(interaction))

    def test_all_tabs_and_all_modals_respect_discord_limits(self):
        for cat_id, _, _, _ in settings_menu.SETTINGS_CATEGORIES:
            view, _ = self._new_view(category=cat_id, is_admin=True)
            embed, v = view.render()
            _assert_discord_limits(self, embed, v)

            # Non-admin rendering also valid
            view_user, _ = self._new_view(category=cat_id, is_admin=False)
            embed_u, vu = view_user.render()
            _assert_discord_limits(self, embed_u, vu)

        # Open and inspect all 8 modals
        modal_triggers = [
            ("prompts", "settings_custom_prompt"),
            ("prompts", "settings_edit_chat_tuning"),
            ("models", "settings_custom_models"),
            ("images", "settings_image_modal"),
            ("video", "settings_video_durations"),
            ("video", "settings_video_model_custom"),
            ("safety", "settings_safety_limits"),
            ("safety", "settings_safety_budgets"),
        ]
        self.assertEqual(len(modal_triggers), 8)
        for cat, cid in modal_triggers:
            view, _ = self._new_view(category=cat, is_admin=True)
            view.render()
            inter = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
            asyncio.run(_find_ctrl(view, cid)["callback"](inter))
            inter.response.send_modal.assert_awaited_once()
            modal = inter.response.send_modal.call_args.args[0]
            _assert_modal_limits(self, modal)

    def test_overview_navigation_refresh_clear_history_and_close(self):
        view, _ = self._new_view(category="overview", is_admin=True)
        embed, _ = view.render()
        self.assertEqual(len(embed.fields), 6)

        # Quick-jump button to video
        inter = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_nav_video")["callback"](inter))
        self.assertEqual(view.category, "video")
        inter.response.edit_message.assert_awaited_once()

        # Category select back to overview
        inter2 = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
        _find_ctrl(view, "settings_category_select")["item"].values = ["overview"]
        asyncio.run(_find_ctrl(view, "settings_category_select")["callback"](inter2))
        self.assertEqual(view.category, "overview")

        # Refresh
        inter3 = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_refresh")["callback"](inter3))
        self.assertIn("Refreshed", view.status_message)

        # Clear channel history (first clears both history and media history, second reports empty)
        inter4 = _make_interaction(user_id=1, is_admin=True, channel_id=77, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_clear_history")["callback"](inter4))
        self.assertEqual(self.bot.message_history[77], [])
        self.assertNotIn(77, self.bot._processed_media_history)
        self.assertIn("cleared", view.status_message.lower())

        inter5 = _make_interaction(user_id=1, is_admin=True, channel_id=77, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_clear_history")["callback"](inter5))
        self.assertIn("no history", view.status_message.lower())

        # Close disables all controls and stops view
        inter6 = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_close")["callback"](inter6))
        self.assertTrue(view.closed)
        self.assertTrue(view._stopped)
        self.assertTrue(all(c["disabled"] for c in view.controls))

    def test_prompts_tab_user_and_admin_controls_and_over_25_presets(self):
        # >25 prompts with very long active prompt name at index 29
        long_active = "x" * 120
        self.bot.prompts = {f"preset_{i}": f"Prompt {i}" for i in range(29)}
        self.bot.prompts[long_active] = "Long active system prompt"
        self.bot.prompt_name = long_active
        self.bot.random_mode = True
        self.bot.llm_provider = "LMSTUDIO"

        view, _ = self._new_view(category="prompts", is_admin=False)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)

        # Active prompt must be included despite >25 presets
        prompt_ctrl = _find_ctrl(view, "settings_prompt_select")
        self.assertEqual(len(prompt_ctrl["options"]), 25)
        self.assertIn(long_active, view._prompt_option_map.values())

        # Select active long-name prompt -> disables random mode & saves
        chosen_key = next(k for k, v in view._prompt_option_map.items() if v == long_active)
        inter = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        prompt_ctrl["item"].values = [chosen_key]
        asyncio.run(prompt_ctrl["callback"](inter))
        self.assertFalse(self.bot.random_mode)
        self.assertEqual(self.bot.prompt_name, long_active)
        self.assertEqual(self.bot.system_prompt, "Long active system prompt")
        self.bot.save_settings.assert_called()

        # Grounding select on LMSTUDIO shows fallback note
        inter_g = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        _find_ctrl(view, "settings_grounding_select")["item"].values = ["google"]
        asyncio.run(_find_ctrl(view, "settings_grounding_select")["callback"](inter_g))
        self.assertEqual(self.bot.grounding_mode, "google")
        self.assertIn("LM Studio active", view.status_message)

        # Toggle random & thinking
        inter_r = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_toggle_random")["callback"](inter_r))
        self.assertTrue(self.bot.random_mode)
        self.assertIsNone(self.bot.last_random_prompt)

        inter_t = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_toggle_thinking")["callback"](inter_t))
        self.assertTrue(self.bot.thinking_enabled)

        # Reload prompts
        inter_rp = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_reload_prompts")["callback"](inter_rp))
        self.bot.reload_prompts.assert_called_once()

        # Custom prompt modal: empty rejected, valid saved
        inter_cm = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_custom_prompt")["callback"](inter_cm))
        cm = inter_cm.response.send_modal.call_args.args[0]
        inter_bad = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        self._submit_modal(cm, inter_bad, {"system_prompt": "   "})
        inter_bad.response.send_message.assert_awaited_once()
        self.assertEqual(self.bot.prompt_name, long_active)

        inter_ok = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        self._submit_modal(cm, inter_ok, {"system_prompt": "Custom pirate tutor"})
        self.assertEqual(self.bot.prompt_name, "custom")
        self.assertEqual(self.bot.system_prompt, "Custom pirate tutor")
        self.assertFalse(self.bot.random_mode)

        # Non-admin tuning button disabled AND blocked server-side
        self.assertTrue(_find_ctrl(view, "settings_edit_chat_tuning")["disabled"])
        inter_na = _make_interaction(user_id=1, is_admin=False, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_edit_chat_tuning")["callback"](inter_na))
        self.assertIn("Administrator required", inter_na.response.send_message.call_args.args[0])

        # Admin tuning modal: atomic rejection on bad fields, valid update saves all 5
        admin_view, _ = self._new_view(category="prompts", is_admin=True)
        admin_view.render()
        inter_tm = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
        asyncio.run(_find_ctrl(admin_view, "settings_edit_chat_tuning")["callback"](inter_tm))
        tm = inter_tm.response.send_modal.call_args.args[0]

        for bad_override in (
            {"temperature": "2.5"},
            {"temperature": "0.8", "gemini_timeout": "0.5"},
            {"temperature": "0.8", "gemini_timeout": "10", "gemini_fallback_timeout": "500"},
            {"temperature": "0.8", "gemini_timeout": "10", "gemini_fallback_timeout": "40", "long_output": "100"},
            {"temperature": "0.8", "gemini_timeout": "10", "gemini_fallback_timeout": "40", "long_output": "2500", "max_history": "0"},
        ):
            bad_i = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
            self._submit_modal(tm, bad_i, bad_override)
            self.assertIn("❌", bad_i.response.send_message.call_args.args[0])
            self.assertEqual(self.bot.temperature, 0.7)  # Never partially mutated

        ok_i = _make_interaction(user_id=1, is_admin=True, bot=self.bot)
        self._submit_modal(tm, ok_i, {
            "temperature": "1.15",
            "gemini_timeout": "12.34",
            "gemini_fallback_timeout": "45.67",
            "long_output": "3000",
            "max_history": "25",
        })
        self.assertEqual(self.bot.temperature, 1.15)
        self.assertEqual(self.bot.gemini_timeout, 12.3)
        self.assertEqual(self.bot.gemini_fallback_timeout, 45.7)
        self.assertEqual(self.bot.long_response_file_threshold, 3000)
        self.assertEqual(self.bot.max_history, 25)

    def test_empty_prompts_shows_disabled_placeholder(self):
        self.bot.prompts = {}
        view, _ = self._new_view(category="prompts", is_admin=False)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)
        ctrl = _find_ctrl(view, "settings_prompt_select")
        self.assertTrue(ctrl["disabled"])
        self.assertEqual(ctrl["options"][0].value, "__none__")

    def test_models_tab_selects_provider_modal_and_non_admin_block(self):
        self.bot.gemini_model = "custom-chat-model"
        view, _ = self._new_view(category="models", is_admin=True)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)
        self.assertIn("custom-chat-model", [o.value for o in _find_ctrl(view, "settings_primary_model")["options"]])

        # Provider buttons
        asyncio.run(_find_ctrl(view, "settings_provider_lmstudio")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual(self.bot.llm_provider, "LMSTUDIO")
        asyncio.run(_find_ctrl(view, "settings_provider_gemini")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual(self.bot.llm_provider, "GEMINI")

        # Selects
        for cid, attr, new_val in (
            ("settings_primary_model", "gemini_model", "gemini-3.5-flash-lite"),
            ("settings_decision_model", "gemini_decision_model", "gemini-4-hydrogen"),
            ("settings_fallback_model", "gemini_fallback_model", "gemini-3.5-flash-lite"),
        ):
            ctrl = _find_ctrl(view, cid)
            ctrl["item"].values = [new_val]
            asyncio.run(ctrl["callback"](_make_interaction(1, True, bot=self.bot)))
            self.assertEqual(getattr(self.bot, attr), new_val)

        # Custom models modal
        im = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_custom_models")["callback"](im))
        modal = im.response.send_modal.call_args.args[0]
        bad_i = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(modal, bad_i, {"gemini_model": "m1", "gemini_decision_model": "", "gemini_fallback_model": "m3"})
        self.assertIn("❌", bad_i.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.gemini_model, "gemini-3.5-flash-lite")

        self._submit_modal(modal, _make_interaction(1, True, bot=self.bot), {
            "gemini_model": "custom-1",
            "gemini_decision_model": "custom-2",
            "gemini_fallback_model": "custom-3",
        })
        self.assertEqual((self.bot.gemini_model, self.bot.gemini_decision_model, self.bot.gemini_fallback_model), ("custom-1", "custom-2", "custom-3"))

        # Non-admin blocked
        na_view, _ = self._new_view(category="models", is_admin=False)
        na_view.render()
        self.assertTrue(_find_ctrl(na_view, "settings_provider_lmstudio")["disabled"])
        na_i = _make_interaction(1, False, bot=self.bot)
        asyncio.run(_find_ctrl(na_view, "settings_provider_lmstudio")["callback"](na_i))
        self.assertIn("Administrator required", na_i.response.send_message.call_args.args[0])

    def test_images_tab_role_thinking_modal_and_dm_mode(self):
        view, _ = self._new_view(category="images", is_admin=True)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)
        self.assertTrue(_find_ctrl(view, "settings_image_role_clear")["disabled"])

        # Model & thinking selects
        _find_ctrl(view, "settings_image_model")["item"].values = ["gemini-3-pro-image"]
        asyncio.run(_find_ctrl(view, "settings_image_model")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual(self.bot.gemini_image_model, "gemini-3-pro-image")

        _find_ctrl(view, "settings_image_thinking")["item"].values = ["high"]
        asyncio.run(_find_ctrl(view, "settings_image_thinking")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual(self.bot.image_gen_thinking_level, "high")

        # RoleSelect & Clear
        fake_role = SimpleNamespace(id=555, name="Artists")
        _find_ctrl(view, "settings_image_role_select")["item"].values = [fake_role]
        asyncio.run(_find_ctrl(view, "settings_image_role_select")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual((self.bot.image_gen_role_id, self.bot.image_gen_role_name), (555, "Artists"))
        self.assertFalse(_find_ctrl(view, "settings_image_role_clear")["disabled"])

        asyncio.run(_find_ctrl(view, "settings_image_role_clear")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertIsNone(self.bot.image_gen_role_id)

        # Modal validation & save
        im = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_image_modal")["callback"](im))
        modal = im.response.send_modal.call_args.args[0]
        bad_i = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(modal, bad_i, {"daily_limit": "999", "image_model": "img-x"})
        self.assertIn("❌", bad_i.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.image_gen_daily_limit, 5)

        self._submit_modal(modal, _make_interaction(1, True, bot=self.bot), {"daily_limit": "12", "image_model": "gemini-3.1-flash-image"})
        self.assertEqual((self.bot.image_gen_daily_limit, self.bot.gemini_image_model), (12, "gemini-3.1-flash-image"))

        # DM disables RoleSelect
        dm_view, _ = self._new_view(category="images", is_admin=True, in_guild=False)
        dm_view.render()
        self.assertTrue(_find_ctrl(dm_view, "settings_image_role_select")["disabled"])

        # Non-admin blocked
        na_view, _ = self._new_view(category="images", is_admin=False)
        na_view.render()
        na_i = _make_interaction(1, False, bot=self.bot)
        asyncio.run(_find_ctrl(na_view, "settings_image_role_clear")["callback"](na_i))
        self.assertIn("Administrator required", na_i.response.send_message.call_args.args[0])

    def test_video_tab_warning_model_role_and_modals(self):
        self.bot.gemini_model = "gemini-2.5-flash-lite"  # Non-agentic
        view, _ = self._new_view(category="video", is_admin=True)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)

        # Agentic mode on non-agentic model triggers warning
        _find_ctrl(view, "settings_video_mode")["item"].values = ["agentic"]
        asyncio.run(_find_ctrl(view, "settings_video_mode")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertIn("does not support Agentic Video", view.status_message)

        # Dedicated media model override & clear via 'default'
        _find_ctrl(view, "settings_video_model")["item"].values = ["gemini-3.5-flash-lite"]
        asyncio.run(_find_ctrl(view, "settings_video_model")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual(self.bot.gemini_video_model, "gemini-3.5-flash-lite")

        _find_ctrl(view, "settings_video_model")["item"].values = ["default"]
        asyncio.run(_find_ctrl(view, "settings_video_model")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertIsNone(self.bot.gemini_video_model)

        # RoleSelect & Allow Everyone
        _find_ctrl(view, "settings_video_role_select")["item"].values = [SimpleNamespace(id=888, name="Media")]
        asyncio.run(_find_ctrl(view, "settings_video_role_select")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertEqual((self.bot.video_role_id, self.bot.video_role_name), (888, "Media"))
        asyncio.run(_find_ctrl(view, "settings_video_role_clear")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.assertIsNone(self.bot.video_role_id)

        # Video durations modal: atomic invalid rejection + valid save
        id_m = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_video_durations")["callback"](id_m))
        d_modal = id_m.response.send_modal.call_args.args[0]
        bad_d = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(d_modal, bad_d, {"local_seconds": "5", "external_seconds": "600", "audio_seconds": "600"})
        self.assertIn("❌", bad_d.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.video_local_max_duration, 180)

        self._submit_modal(d_modal, _make_interaction(1, True, bot=self.bot), {
            "local_seconds": "240",
            "external_seconds": "900",
            "audio_seconds": "1200",
        })
        self.assertEqual(
            (self.bot.video_local_max_duration, self.bot.video_external_max_duration, self.bot.audio_max_duration),
            (240, 900, 1200),
        )

        # Custom media model modal
        iv_m = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_video_model_custom")["callback"](iv_m))
        vm_modal = iv_m.response.send_modal.call_args.args[0]
        self._submit_modal(vm_modal, _make_interaction(1, True, bot=self.bot), {"video_model": "gemini-4-hydrogen"})
        self.assertEqual(self.bot.gemini_video_model, "gemini-4-hydrogen")
        self._submit_modal(vm_modal, _make_interaction(1, True, bot=self.bot), {"video_model": "auto"})
        self.assertIsNone(self.bot.gemini_video_model)

        bad_vm = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(vm_modal, bad_vm, {"video_model": "   "})
        self.assertIn("❌", bad_vm.response.send_message.call_args.args[0])

    def test_safety_tab_limits_budgets_cache_spend_and_non_admin(self):
        view, _ = self._new_view(category="safety", is_admin=True)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)

        # Video limits modal
        il = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_safety_limits")["callback"](il))
        l_modal = il.response.send_modal.call_args.args[0]
        bad_l = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(l_modal, bad_l, {"video_daily": "10", "audio_daily": "250", "cooldown_seconds": "60"})
        self.assertIn("❌", bad_l.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.video_daily_limit, 5)

        self._submit_modal(l_modal, _make_interaction(1, True, bot=self.bot), {
            "video_daily": "8",
            "audio_daily": "25",
            "cooldown_seconds": "30",
        })
        self.assertEqual((self.bot.video_daily_limit, self.bot.audio_daily_limit, self.bot.video_cooldown_seconds), (8, 25, 30))

        # Budget modal
        ib = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_safety_budgets")["callback"](ib))
        b_modal = ib.response.send_modal.call_args.args[0]
        bad_b = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(b_modal, bad_b, {"daily_usd": "-1", "monthly_usd": "10"})
        self.assertIn("❌", bad_b.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.daily_budget_usd, 1.0)

        self._submit_modal(b_modal, _make_interaction(1, True, bot=self.bot), {"daily_usd": "2.5", "monthly_usd": "25.0"})
        self.assertEqual((self.bot.daily_budget_usd, self.bot.monthly_budget_usd), (2.5, 25.0))

        # Clear media cache & reset spend
        asyncio.run(_find_ctrl(view, "settings_clear_cache")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.bot.clear_media_cache.assert_called_once()
        asyncio.run(_find_ctrl(view, "settings_reset_spend")["callback"](_make_interaction(1, True, bot=self.bot)))
        self.bot.reset_spend_usage.assert_called_once_with("all")

        # Non-admin can refresh stats but cannot clear cache or edit budgets
        na_view, _ = self._new_view(category="safety", is_admin=False)
        na_view.render()
        self.assertFalse(_find_ctrl(na_view, "settings_safety_refresh")["disabled"])
        self.assertTrue(_find_ctrl(na_view, "settings_clear_cache")["disabled"])
        na_i = _make_interaction(1, False, bot=self.bot)
        asyncio.run(_find_ctrl(na_view, "settings_clear_cache")["callback"](na_i))
        self.assertIn("Administrator required", na_i.response.send_message.call_args.args[0])

    def test_owner_check_and_timeout(self):
        view, origin = self._new_view(category="overview", is_admin=True, owner_id=42)
        view.render()

        intruder = _make_interaction(user_id=99, is_admin=True, bot=self.bot)
        allowed = asyncio.run(view.interaction_check(intruder))
        self.assertFalse(allowed)
        intruder.response.send_message.assert_awaited_once()

        owner_i = _make_interaction(user_id=42, is_admin=False, bot=self.bot)
        self.assertTrue(asyncio.run(view.interaction_check(owner_i)))
        self.assertFalse(view.is_admin)  # Live permission sync

        asyncio.run(view.on_timeout())
        self.assertTrue(view.timed_out)
        self.assertTrue(all(c["disabled"] for c in view.controls))
        origin.edit_original_response.assert_awaited_once()

    def test_bot_integration_settings_command_help_and_setup(self):
        fake_bot = discord.Client()
        asyncio.run(bot_mod.setup(fake_bot))
        cmds = {c.name: c for c in fake_bot.tree.get_commands()}
        self.assertIn("settings", cmds)
        self.assertIsNone(cmds["settings"].default_permissions)

        # /settings opens overview by default and direct tab when requested
        inter = _make_interaction(user_id=7, is_admin=True, bot=self.bot)
        asyncio.run(bot_mod.settings_command.callback(inter))
        kwargs = inter.response.send_message.call_args.kwargs
        self.assertTrue(kwargs["ephemeral"])
        self.assertEqual(kwargs["view"].category, "overview")
        _assert_discord_limits(self, kwargs["embed"], kwargs["view"])

        inter_vid = _make_interaction(user_id=7, is_admin=False, bot=self.bot)
        asyncio.run(bot_mod.settings_command.callback(inter_vid, category=SimpleNamespace(value="video")))
        self.assertEqual(inter_vid.response.send_message.call_args.kwargs["view"].category, "video")
        self.assertFalse(inter_vid.response.send_message.call_args.kwargs["view"].is_admin)

        # /help lists /settings first, stays <= 25 fields, preserves required field names
        help_inter = _make_interaction(user_id=7, is_admin=False, bot=self.bot)
        asyncio.run(bot_mod.help_command.callback(help_inter))
        help_embed = help_inter.response.send_message.call_args.kwargs["embed"]
        field_names = [f.name for f in help_embed.fields]
        self.assertLessEqual(len(field_names), 25)
        self.assertTrue(field_names[0].startswith("/settings"))
        self.assertIn("/cost", field_names)
        self.assertTrue(any("/videomode" in n for n in field_names))
        self.assertTrue(any("/longoutput" in n for n in field_names))

    def test_youtube_api_key_button_modal_masking_and_validation(self):
        secret = "AIzaSecretVideoKey12345"
        # Non-admin sees button disabled and cannot open modal
        ro_view, _ = self._new_view(category="video", is_admin=False)
        ro_embed, _ = ro_view.render()
        _assert_discord_limits(self, ro_embed, ro_view)
        ro_ctrl = _find_ctrl(ro_view, "settings_youtube_api_key")
        self.assertIsNotNone(ro_ctrl)
        self.assertTrue(ro_ctrl["disabled"])
        bad_actor = _make_interaction(2, False, bot=self.bot)
        asyncio.run(ro_ctrl["callback"](bad_actor))
        bad_actor.response.send_modal.assert_not_called()

        # Admin opens modal (default is always blank so raw secret is never shown)
        self.bot.youtube_api_key = ""
        view, _ = self._new_view(category="video", is_admin=True)
        embed, _ = view.render()
        _assert_discord_limits(self, embed, view)
        yt_field = next(f for f in embed.fields if "YouTube Data API" in f.name)
        self.assertIn("Not set", yt_field.value)

        open_inter = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_youtube_api_key")["callback"](open_inter))
        modal = open_inter.response.send_modal.call_args.args[0]

        # Reject invalid whitespace key
        bad_inter = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(modal, bad_inter, {"youtube_api_key": "bad key with spaces"})
        self.assertIn("❌", bad_inter.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.youtube_api_key, "")

        # Save valid key without leaking raw value in status or embed
        save_inter = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(modal, save_inter, {"youtube_api_key": secret})
        self.assertEqual(self.bot.youtube_api_key, secret)
        self.assertNotIn(secret, view.status_message)
        embed_saved, _ = view.render()
        _assert_discord_limits(self, embed_saved, view)
        yt_field_saved = next(f for f in embed_saved.fields if "YouTube Data API" in f.name)
        self.assertIn("Configured (`settings.json`)", yt_field_saved.value)
        self.assertNotIn(secret, yt_field_saved.value)

        # Modal default remains empty even when a key is saved
        reopen_inter = _make_interaction(1, True, bot=self.bot)
        asyncio.run(_find_ctrl(view, "settings_youtube_api_key")["callback"](reopen_inter))
        modal2 = reopen_inter.response.send_modal.call_args.args[0]
        self.assertEqual(modal2.fields_spec[0]["default"], "")

        # Clear key with 'clear'
        clear_inter = _make_interaction(1, True, bot=self.bot)
        self._submit_modal(modal2, clear_inter, {"youtube_api_key": "clear"})
        self.assertEqual(self.bot.youtube_api_key, "")
        self.assertIn("cleared", view.status_message)


if __name__ == "__main__":
    unittest.main()
