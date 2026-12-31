# settings_menu.py
"""
Interactive Discord /settings menu using embeds, selects, RoleSelects, buttons, and modals.

Kept in its own module so bot.py stays maintainable and without circular imports.
Designed to be completely stub-safe when test suites import bot.py with minimal
fake `discord` modules that omit `discord.ui`.
"""

from __future__ import annotations

import os
import discord
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from llm_client import (
    GROUNDING_MODE_OFF,
    GROUNDING_MODE_WEBSEARCH,
    GROUNDING_MODE_GOOGLE,
    normalize_grounding_mode,
    format_grounding_mode,
)
from decision_agent import DEFAULT_DECISION_MODEL
from llm_client_gemini import (
    model_supports_agentic_video,
    DEFAULT_GEMINI_IMAGE_MODEL,
    DEFAULT_IMAGE_THINKING_LEVEL,
    VALID_IMAGE_THINKING_LEVELS,
    normalize_image_thinking_level,
)
from media_utils import (
    VIDEO_MODE_AGENTIC,
    VIDEO_MODE_AUDIO_ONLY,
    VIDEO_MODE_TRANSCRIPT_ONLY,
    VIDEO_MODE_OFF,
    DEFAULT_MEDIA_CACHE_TTL_SECONDS,
    MAX_MEDIA_CACHE_ENTRIES,
    normalize_video_mode,
    format_video_mode,
    format_duration,
)
from pricing import format_usd

# Stub-safe base classes (offline test stubs may omit discord.ui entirely)
_DISCORD_UI = getattr(discord, "ui", None)
_BaseDiscordView = getattr(_DISCORD_UI, "View", object)
_BaseDiscordModal = getattr(_DISCORD_UI, "Modal", object)

DEFAULT_LONG_RESPONSE_THRESHOLD = 4000
DEFAULT_SETTINGS_TIMEOUT = 300.0
ADMIN_REQUIRED_MSG = "❌ You do not have permission to change this setting (Administrator required)."

DEFAULT_POPULAR_GEMINI_MODELS: List[str] = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-2.5-flash-lite",
]

DEFAULT_POPULAR_GEMINI_IMAGE_MODELS: List[str] = [
    "gemini-nano-banana-3",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
]

DEFAULT_POPULAR_GEMINI_VIDEO_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-2.5-flash-lite",
]

SETTINGS_CATEGORIES: List[Tuple[str, str, str, str]] = [
    ("overview", "Overview", "📋", "At-a-glance summary of all bot settings"),
    ("prompts", "Prompts & Chat", "🎭", "System prompt, grounding, random/thinking & tuning"),
    ("models", "Models & Provider", "🤖", "LLM provider, chat, decision & fallback models"),
    ("images", "Image Generation", "🎨", "Image model, thinking level, role & daily limit"),
    ("video", "Video & Audio", "🎬", "Video mode, dedicated model, role & max durations"),
    ("safety", "Limits, Cache & Budget", "🛡️", "Daily quotas, cooldown, summary cache & USD caps"),
]

_VALID_CATEGORY_IDS = {cat_id for cat_id, _, _, _ in SETTINGS_CATEGORIES}

SETTINGS_CATEGORY_CHOICES: List[Tuple[str, str]] = [
    (f"{emoji} {label}", cat_id) for cat_id, label, emoji, _ in SETTINGS_CATEGORIES
]


def normalize_settings_category(category: Optional[str]) -> str:
    """Normalizes any category string (or None) into a valid tab key."""
    if not category:
        return "overview"
    clean = str(category).strip().lower()
    aliases = {
        "home": "overview",
        "summary": "overview",
        "prompt": "prompts",
        "chat": "prompts",
        "model": "models",
        "provider": "models",
        "image": "images",
        "media": "video",
        "audio": "video",
        "limits": "safety",
        "budget": "safety",
        "cache": "safety",
    }
    clean = aliases.get(clean, clean)
    return clean if clean in _VALID_CATEGORY_IDS else "overview"


def is_interaction_admin(interaction: Any) -> bool:
    """
    Matches existing bot.py admin command behavior:
    - In DMs (guild is None), allow configuration.
    - In servers, require guild_permissions.administrator.
    """
    guild = getattr(interaction, "guild", None)
    if guild is None:
        return True
    user = getattr(interaction, "user", None)
    perms = getattr(user, "guild_permissions", None) if user is not None else None
    return bool(getattr(perms, "administrator", False))


def _truncate(text: Any, max_len: int) -> str:
    """Truncates text safely to fit Discord API hard limits."""
    clean = str(text if text is not None else "")
    if len(clean) <= max_len:
        return clean
    if max_len <= 1:
        return clean[:max_len]
    return clean[: max_len - 1] + "…"


def _embed_color(name: str) -> Any:
    """Returns a discord.Color while falling back cleanly for minimal test stubs."""
    color_cls = getattr(discord, "Color", None)
    if color_cls is None:
        return 0x3498DB
    fn = getattr(color_cls, name, None)
    if callable(fn):
        return fn()
    blue_fn = getattr(color_cls, "blue", None)
    if callable(blue_fn):
        return blue_fn()
    return 0x3498DB


def _dedupe_models(candidates: Sequence[Optional[str]], limit: int = 25) -> List[str]:
    """Preserves order, removes empty values and case-insensitive duplicates, caps length."""
    result: List[str] = []
    seen = set()
    for item in candidates:
        if not item:
            continue
        clean = str(item).strip()
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(clean)
        if len(result) >= limit:
            break
    return result


def _format_long_output_summary(threshold: int) -> str:
    if threshold > 0:
        return f"`.md`/code if `>{threshold:,}` chars or file task"
    return "Disabled (split messages)"


def _format_role_display(bot: Any, kind: str, guild: Any) -> str:
    if kind == "image":
        fn = getattr(bot, "_get_image_role_display", None)
        if callable(fn):
            return str(fn(guild))
        role_id = getattr(bot, "image_gen_role_id", None)
        role_name = getattr(bot, "image_gen_role_name", None)
        if role_id is None:
            return "Admins only"
        return f"@{role_name}" if role_name else f"Role ID {role_id}"

    fn = getattr(bot, "_get_video_role_display", None)
    if callable(fn):
        return str(fn(guild))
    role_id = getattr(bot, "video_role_id", None)
    role_name = getattr(bot, "video_role_name", None)
    if role_id is None:
        return "Everyone"
    return f"@{role_name}" if role_name else f"Role ID {role_id}"


def _get_effective_media_model(bot: Any) -> str:
    fn = getattr(bot, "get_effective_media_model", None)
    if callable(fn):
        return str(fn())
    override = getattr(bot, "gemini_video_model", None)
    if override and str(override).strip():
        return str(override).strip()
    return str(getattr(bot, "gemini_model", "gemini-4-hydrogen"))


def _get_budget_status(bot: Any) -> Dict[str, Any]:
    fn = getattr(bot, "get_budget_status", None)
    if callable(fn):
        return dict(fn())
    return {
        "daily_spent": 0.0,
        "daily_limit": float(getattr(bot, "daily_budget_usd", 0.0) or 0.0),
        "daily_ratio": 0.0,
        "monthly_spent": 0.0,
        "monthly_limit": float(getattr(bot, "monthly_budget_usd", 0.0) or 0.0),
        "monthly_ratio": 0.0,
        "is_warning": False,
        "is_exceeded": False,
    }


def _format_budget_line(status: Dict[str, Any]) -> str:
    parts: List[str] = []
    if status.get("daily_limit", 0) > 0:
        parts.append(
            f"Daily `{format_usd(status['daily_spent'])}/{format_usd(status['daily_limit'])}` "
            f"({status.get('daily_ratio', 0.0) * 100:.0f}%)"
        )
    else:
        parts.append(f"Daily `{format_usd(status.get('daily_spent', 0.0))}` (unlimited)")

    if status.get("monthly_limit", 0) > 0:
        parts.append(
            f"Monthly `{format_usd(status['monthly_spent'])}/{format_usd(status['monthly_limit'])}` "
            f"({status.get('monthly_ratio', 0.0) * 100:.0f}%)"
        )
    else:
        parts.append(f"Monthly `{format_usd(status.get('monthly_spent', 0.0))}` (unlimited)")

    if status.get("is_exceeded"):
        state = "🔴 Paused"
    elif status.get("is_warning"):
        state = "🟡 Saver Mode"
    else:
        state = "🟢 Normal"
    return f"{state} — " + " | ".join(parts)


async def _send_ephemeral(interaction: Any, content: str) -> None:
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


async def _update_settings_message(
    interaction: Any,
    embed: Any,
    view: Any,
    origin_interaction: Any = None,
) -> None:
    """Updates the interactive /settings embed message in place across component & modal flows."""
    resp = getattr(interaction, "response", None)
    if resp is not None:
        is_done_fn = getattr(resp, "is_done", None)
        already_done = bool(is_done_fn()) if callable(is_done_fn) else False
        edit_fn = getattr(resp, "edit_message", None)
        if not already_done and callable(edit_fn):
            try:
                await edit_fn(embed=embed, view=view)
                return
            except Exception:
                pass

    # Fallback: edit original ephemeral message (common after modals on some clients/versions)
    for target in (origin_interaction, interaction):
        if target is None:
            continue
        edit_orig = getattr(target, "edit_original_response", None)
        if callable(edit_orig):
            try:
                await edit_orig(embed=embed, view=view)
                return
            except Exception:
                pass

    # Last resort: followup message so the user always sees confirmation
    followup = getattr(interaction, "followup", None)
    if followup is not None:
        send_fn = getattr(followup, "send", None)
        if callable(send_fn):
            try:
                await send_fn(embed=embed, view=view, ephemeral=True)
            except Exception:
                pass


class _BaseSettingsModal(_BaseDiscordModal):
    """
    Reusable Discord Modal wrapper that supports both real discord.ui.Modal and
    offline unit test stubs.
    """

    def __init__(
        self,
        title: str,
        fields_spec: List[Dict[str, Any]],
        submit_handler: Callable[[Any, Dict[str, str]], Awaitable[None]],
        custom_id: Optional[str] = None,
        timeout: Optional[float] = 180.0,
    ):
        safe_title = _truncate(title, 45)
        if _BaseDiscordModal is not object:
            init_kwargs: Dict[str, Any] = {"title": safe_title}
            if timeout is not None:
                init_kwargs["timeout"] = timeout
            if custom_id:
                init_kwargs["custom_id"] = _truncate(custom_id, 100)
            try:
                super().__init__(**init_kwargs)
            except TypeError:
                try:
                    super().__init__(title=safe_title)
                except TypeError:
                    super().__init__()
        self.title = safe_title
        self.custom_id = _truncate(custom_id, 100) if custom_id else None
        self.fields_spec = fields_spec
        self._submit_handler = submit_handler
        self._inputs: Dict[str, Any] = {}
        if not hasattr(self, "children") or self.children is None:
            self.children: List[Any] = []

        text_input_cls = getattr(_DISCORD_UI, "TextInput", None) if _DISCORD_UI is not None else None
        text_style_enum = getattr(discord, "TextStyle", None)
        short_style = getattr(text_style_enum, "short", "short")
        paragraph_style = getattr(text_style_enum, "paragraph", "paragraph")

        for spec in fields_spec[:5]:
            key = spec["key"]
            label = _truncate(spec["label"], 45)
            style = paragraph_style if spec.get("paragraph") else short_style
            default_val = spec.get("default")
            safe_default = _truncate(str(default_val), 4000) if default_val is not None else None
            placeholder = _truncate(spec["placeholder"], 100) if spec.get("placeholder") else None
            required = bool(spec.get("required", True))
            max_length = spec.get("max_length")
            if max_length is not None:
                max_length = min(4000, max(1, int(max_length)))
            min_length = spec.get("min_length")

            if text_input_cls is not None:
                ti_kwargs: Dict[str, Any] = {
                    "label": label,
                    "style": style,
                    "required": required,
                }
                if safe_default is not None:
                    ti_kwargs["default"] = safe_default
                if placeholder is not None:
                    ti_kwargs["placeholder"] = placeholder
                if max_length is not None:
                    ti_kwargs["max_length"] = max_length
                if min_length is not None:
                    ti_kwargs["min_length"] = min_length
                try:
                    inp = text_input_cls(**ti_kwargs)
                except TypeError:
                    inp = text_input_cls(label=label, default=safe_default)
                add_item_fn = getattr(self, "add_item", None)
                if callable(add_item_fn):
                    add_item_fn(inp)
                else:
                    self.children.append(inp)
            else:
                inp = type(
                    "_FallbackTextInput",
                    (),
                    {
                        "label": label,
                        "style": style,
                        "default": safe_default,
                        "value": safe_default or "",
                        "placeholder": placeholder,
                        "required": required,
                        "max_length": max_length,
                        "min_length": min_length,
                    },
                )()
                self.children.append(inp)

            self._inputs[key] = inp

    async def on_submit(self, interaction: Any) -> None:
        values: Dict[str, str] = {}
        for key, inp in self._inputs.items():
            raw = getattr(inp, "value", None)
            values[key] = "" if raw is None else str(raw)
        await self._submit_handler(interaction, values)

    async def on_error(self, interaction: Any, error: Exception) -> None:
        print(f"Error in SettingsModal '{self.title}': {error}")
        await _send_ephemeral(interaction, f"❌ Could not apply setting: `{_truncate(error, 300)}`")


class SettingsMenuView(_BaseDiscordView):
    """
    Interactive, tabbed Discord View for browsing and updating all bot settings.

    - Regular users can browse all tabs and change Prompts & Chat preferences
      (preset prompt, custom prompt, grounding, random mode, LM thinking, reload prompts,
      and clearing channel history).
    - Administrators (or DM users) can additionally change models/provider, tuning,
      long-output threshold, image generation settings, video/audio settings, quotas,
      cache, and USD spend circuit breakers.
    """

    def __init__(
        self,
        bot: Any,
        owner_id: int,
        guild: Any = None,
        initial_category: str = "overview",
        is_admin: bool = True,
        origin_interaction: Any = None,
        popular_models: Optional[Sequence[str]] = None,
        popular_image_models: Optional[Sequence[str]] = None,
        popular_video_models: Optional[Sequence[str]] = None,
        timeout: float = DEFAULT_SETTINGS_TIMEOUT,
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
        self.owner_id = owner_id
        self.guild = guild
        self.category = normalize_settings_category(initial_category)
        self.is_admin = bool(is_admin)
        self.origin_interaction = origin_interaction
        self.popular_models = list(popular_models or DEFAULT_POPULAR_GEMINI_MODELS)
        self.popular_image_models = list(popular_image_models or DEFAULT_POPULAR_GEMINI_IMAGE_MODELS)
        self.popular_video_models = list(popular_video_models or DEFAULT_POPULAR_GEMINI_VIDEO_MODELS)

        self.status_message: Optional[str] = None
        self.closed: bool = False
        self.timed_out: bool = False
        self.controls: List[Dict[str, Any]] = []
        self._prompt_option_map: Dict[str, str] = {}
        self._used_custom_ids: set = set()

        if not hasattr(self, "children") or self.children is None:
            self.children = []

    # --- Internal UI builders ---

    def _clear_components(self) -> None:
        self.controls = []
        self._prompt_option_map = {}
        self._used_custom_ids = set()
        clear_fn = getattr(self, "clear_items", None)
        if callable(clear_fn):
            try:
                clear_fn()
                return
            except Exception:
                pass
        self.children = []

    def _next_custom_id(self, base: str) -> str:
        clean = _truncate(base, 95)
        if clean not in self._used_custom_ids:
            self._used_custom_ids.add(clean)
            return clean
        suffix = 2
        while f"{clean}_{suffix}" in self._used_custom_ids:
            suffix += 1
        candidate = _truncate(f"{clean}_{suffix}", 100)
        self._used_custom_ids.add(candidate)
        return candidate

    def _attach_item(self, item: Any, desc: Dict[str, Any]) -> None:
        self.controls.append(desc)
        if item is None:
            return
        add_item_fn = getattr(self, "add_item", None)
        if callable(add_item_fn):
            try:
                add_item_fn(item)
                return
            except Exception as exc:
                print(f"Warning: Could not attach settings UI item '{desc.get('custom_id')}': {exc}")
        self.children.append(item)

    def _make_option(
        self,
        label: str,
        value: str,
        description: Optional[str] = None,
        emoji: Optional[str] = None,
        default: bool = False,
    ) -> Any:
        option_cls = getattr(discord, "SelectOption", None) or getattr(_DISCORD_UI, "SelectOption", None)
        safe_label = _truncate(label, 100)
        safe_value = _truncate(value, 100)
        safe_desc = _truncate(description, 100) if description else None
        if option_cls is not None:
            kwargs: Dict[str, Any] = {
                "label": safe_label,
                "value": safe_value,
                "default": bool(default),
            }
            if safe_desc is not None:
                kwargs["description"] = safe_desc
            if emoji is not None:
                kwargs["emoji"] = emoji
            try:
                return option_cls(**kwargs)
            except TypeError:
                return option_cls(label=safe_label, value=safe_value)
        return {
            "label": safe_label,
            "value": safe_value,
            "description": safe_desc,
            "emoji": emoji,
            "default": bool(default),
        }

    def _add_button(
        self,
        label: str,
        custom_id: str,
        callback: Callable[[Any], Awaitable[None]],
        row: int,
        style_name: str = "secondary",
        disabled: bool = False,
    ) -> None:
        cid = self._next_custom_id(custom_id)
        safe_label = _truncate(label, 80)
        is_disabled = bool(disabled or self.closed or self.timed_out)
        style_enum = getattr(discord, "ButtonStyle", None)
        style = getattr(style_enum, style_name, style_name)
        btn_cls = getattr(_DISCORD_UI, "Button", None) if _DISCORD_UI is not None else None
        item = None
        if btn_cls is not None:
            try:
                item = btn_cls(label=safe_label, style=style, custom_id=cid, disabled=is_disabled, row=row)
            except TypeError:
                item = btn_cls(label=safe_label, style=style, custom_id=cid, disabled=is_disabled)
            item.callback = callback
        self._attach_item(
            item,
            {
                "type": "button",
                "label": safe_label,
                "custom_id": cid,
                "style": style_name,
                "disabled": is_disabled,
                "row": row,
                "callback": callback,
            },
        )

    def _add_select(
        self,
        placeholder: str,
        custom_id: str,
        options: List[Any],
        callback: Callable[[Any], Awaitable[None]],
        row: int,
        disabled: bool = False,
    ) -> None:
        cid = self._next_custom_id(custom_id)
        safe_placeholder = _truncate(placeholder, 150)
        safe_options = options[:25] if options else [self._make_option("No options available", "none", default=False)]
        is_disabled = bool(disabled or self.closed or self.timed_out)
        select_cls = getattr(_DISCORD_UI, "Select", None) if _DISCORD_UI is not None else None
        item = None
        if select_cls is not None:
            try:
                item = select_cls(
                    placeholder=safe_placeholder,
                    options=safe_options,
                    min_values=1,
                    max_values=1,
                    custom_id=cid,
                    disabled=is_disabled,
                    row=row,
                )
            except TypeError:
                item = select_cls(
                    placeholder=safe_placeholder,
                    options=safe_options,
                    custom_id=cid,
                    disabled=is_disabled,
                )
            item.callback = callback
        self._attach_item(
            item,
            {
                "type": "select",
                "placeholder": safe_placeholder,
                "custom_id": cid,
                "options": safe_options,
                "disabled": is_disabled,
                "row": row,
                "callback": callback,
                "item": item,
            },
        )

    def _add_role_select(
        self,
        placeholder: str,
        custom_id: str,
        callback: Callable[[Any], Awaitable[None]],
        row: int,
        disabled: bool = False,
    ) -> None:
        cid = self._next_custom_id(custom_id)
        safe_placeholder = _truncate(placeholder, 150)
        is_disabled = bool(disabled or self.closed or self.timed_out)
        role_select_cls = getattr(_DISCORD_UI, "RoleSelect", None) if _DISCORD_UI is not None else None
        item = None
        if role_select_cls is not None:
            try:
                item = role_select_cls(
                    placeholder=safe_placeholder,
                    min_values=1,
                    max_values=1,
                    custom_id=cid,
                    disabled=is_disabled,
                    row=row,
                )
            except TypeError:
                item = role_select_cls(
                    placeholder=safe_placeholder,
                    custom_id=cid,
                    disabled=is_disabled,
                )
            item.callback = callback
        self._attach_item(
            item,
            {
                "type": "role_select",
                "placeholder": safe_placeholder,
                "custom_id": cid,
                "disabled": is_disabled,
                "row": row,
                "callback": callback,
                "item": item,
            },
        )

    def _add_category_select(self) -> None:
        options = [
            self._make_option(
                label=label,
                value=cat_id,
                description=desc,
                emoji=emoji,
                default=(cat_id == self.category),
            )
            for cat_id, label, emoji, desc in SETTINGS_CATEGORIES
        ]
        self._add_select(
            placeholder="Jump to a settings category…",
            custom_id="settings_category_select",
            options=options,
            callback=self._on_category_select,
            row=0,
            disabled=False,
        )

    def _build_prompt_options(self) -> List[Any]:
        prompts: Dict[str, str] = getattr(self.bot, "prompts", {}) or {}
        if not prompts:
            return [self._make_option("No preset prompts loaded", "__none__", default=False)]

        active_name = getattr(self.bot, "prompt_name", None)
        names = list(prompts.keys())
        if len(names) > 25:
            selected_names: List[str] = []
            if active_name and active_name in prompts:
                selected_names.append(active_name)
            for n in names:
                if n not in selected_names:
                    selected_names.append(n)
                if len(selected_names) >= 25:
                    break
            names = selected_names

        options: List[Any] = []
        profiles = getattr(self.bot, "prompt_profiles", {}) or {}
        for idx, pname in enumerate(names):
            opt_val = f"p:{idx}"
            self._prompt_option_map[opt_val] = pname
            prof = profiles.get(pname, {}) if isinstance(profiles, dict) else {}
            has_avatar = bool(prof.get("avatar_url"))
            snippet = str(prompts.get(pname) or "").strip().replace("\n", " ")
            desc_prefix = "🖼️ Avatar • " if has_avatar else ""
            desc = _truncate(desc_prefix + snippet, 100) if snippet else ("Custom avatar preset" if has_avatar else None)
            options.append(
                self._make_option(
                    label=pname,
                    value=opt_val,
                    description=desc,
                    default=(pname == active_name and not getattr(self.bot, "random_mode", False)),
                )
            )
        return options

    # --- Component layout per tab ---

    def _rebuild_components(self) -> None:
        self._clear_components()
        self._add_category_select()

        cat = self.category
        if cat == "overview":
            self._add_button("🎭 Prompts", "settings_nav_prompts", self._make_nav_cb("prompts"), row=1, style_name="primary")
            self._add_button("🤖 Models", "settings_nav_models", self._make_nav_cb("models"), row=1, style_name="secondary")
            self._add_button("🎨 Images", "settings_nav_images", self._make_nav_cb("images"), row=1, style_name="secondary")
            self._add_button("🎬 Video & Audio", "settings_nav_video", self._make_nav_cb("video"), row=1, style_name="secondary")
            self._add_button("🛡️ Safety & Budget", "settings_nav_safety", self._make_nav_cb("safety"), row=1, style_name="secondary")

            self._add_button("🔄 Refresh", "settings_refresh", self._on_refresh, row=2, style_name="secondary")
            self._add_button("🧹 Clear Channel History", "settings_clear_history", self._on_clear_history, row=2, style_name="secondary")
            self._add_button("❌ Close", "settings_close", self._on_close, row=2, style_name="danger")

        elif cat == "prompts":
            has_prompts = bool(getattr(self.bot, "prompts", None))
            self._add_select(
                placeholder="Select a preset system prompt…",
                custom_id="settings_prompt_select",
                options=self._build_prompt_options(),
                callback=self._on_prompt_select,
                row=1,
                disabled=(not has_prompts),
            )
            curr_grounding = normalize_grounding_mode(getattr(self.bot, "grounding_mode", GROUNDING_MODE_OFF))
            grounding_opts = [
                self._make_option(
                    "Google Built-in Grounding (Gemini)",
                    GROUNDING_MODE_GOOGLE,
                    description="Native Google Search on Gemini (falls back on LM Studio)",
                    emoji="🌐",
                    default=(curr_grounding == GROUNDING_MODE_GOOGLE),
                ),
                self._make_option(
                    "Bot Web Search (DuckDuckGo + Jina)",
                    GROUNDING_MODE_WEBSEARCH,
                    description="Works with both Gemini and LM Studio",
                    emoji="🔍",
                    default=(curr_grounding == GROUNDING_MODE_WEBSEARCH),
                ),
                self._make_option(
                    "Off (No Web Access)",
                    GROUNDING_MODE_OFF,
                    description="Disable web search and grounding",
                    emoji="🚫",
                    default=(curr_grounding == GROUNDING_MODE_OFF),
                ),
            ]
            self._add_select(
                placeholder="Select web grounding mode…",
                custom_id="settings_grounding_select",
                options=grounding_opts,
                callback=self._on_grounding_select,
                row=2,
            )

            rnd_on = bool(getattr(self.bot, "random_mode", False))
            think_on = bool(getattr(self.bot, "thinking_enabled", False))
            self._add_button(
                f"🎲 Random Mode: {'ON' if rnd_on else 'OFF'}",
                "settings_toggle_random",
                self._on_toggle_random,
                row=3,
                style_name="success" if rnd_on else "secondary",
            )
            self._add_button(
                f"💭 LM Thinking: {'ON' if think_on else 'OFF'}",
                "settings_toggle_thinking",
                self._on_toggle_thinking,
                row=3,
                style_name="success" if think_on else "secondary",
            )
            self._add_button("✏️ Custom Prompt", "settings_custom_prompt", self._on_open_custom_prompt_modal, row=3, style_name="primary")
            self._add_button("🔄 Reload Prompts", "settings_reload_prompts", self._on_reload_prompts, row=3, style_name="secondary")

            self._add_button(
                "⚙️ Edit Tuning & Long Output",
                "settings_edit_chat_tuning",
                self._on_open_chat_tuning_modal,
                row=4,
                style_name="secondary",
                disabled=(not self.is_admin),
            )

        elif cat == "models":
            admin_disabled = not self.is_admin
            curr_primary = str(getattr(self.bot, "gemini_model", "") or "")
            curr_decision = str(getattr(self.bot, "gemini_decision_model", DEFAULT_DECISION_MODEL) or DEFAULT_DECISION_MODEL)
            curr_fallback = str(getattr(self.bot, "gemini_fallback_model", "gemini-2.5-flash-lite") or "gemini-2.5-flash-lite")

            primary_candidates = _dedupe_models(list(self.popular_models) + [curr_primary])
            self._add_select(
                placeholder=f"Primary Chat Model ({_truncate(curr_primary or 'unset', 40)})",
                custom_id="settings_primary_model",
                options=[
                    self._make_option(
                        m,
                        m,
                        description="Agentic video supported" if model_supports_agentic_video(m) else "Non-agentic video",
                        default=(m.lower() == curr_primary.lower()),
                    )
                    for m in primary_candidates
                ],
                callback=self._on_primary_model_select,
                row=1,
                disabled=admin_disabled,
            )

            decision_candidates = _dedupe_models([DEFAULT_DECISION_MODEL] + list(self.popular_models) + [curr_decision])
            self._add_select(
                placeholder=f"Decision Routing Model ({_truncate(curr_decision, 40)})",
                custom_id="settings_decision_model",
                options=[
                    self._make_option(m, m, default=(m.lower() == curr_decision.lower()))
                    for m in decision_candidates
                ],
                callback=self._on_decision_model_select,
                row=2,
                disabled=admin_disabled,
            )

            fallback_candidates = _dedupe_models(list(self.popular_models) + [curr_fallback])
            self._add_select(
                placeholder=f"Fallback Model ({_truncate(curr_fallback, 40)})",
                custom_id="settings_fallback_model",
                options=[
                    self._make_option(
                        m,
                        m,
                        description="Agentic video supported" if model_supports_agentic_video(m) else "Non-agentic video",
                        default=(m.lower() == curr_fallback.lower()),
                    )
                    for m in fallback_candidates
                ],
                callback=self._on_fallback_model_select,
                row=3,
                disabled=admin_disabled,
            )

            provider = str(getattr(self.bot, "llm_provider", "LMSTUDIO") or "LMSTUDIO").upper()
            self._add_button(
                "☁️ Google Gemini",
                "settings_provider_gemini",
                self._make_provider_cb("GEMINI"),
                row=4,
                style_name="primary" if provider == "GEMINI" else "secondary",
                disabled=admin_disabled,
            )
            self._add_button(
                "🖥️ LM Studio",
                "settings_provider_lmstudio",
                self._make_provider_cb("LMSTUDIO"),
                row=4,
                style_name="primary" if provider == "LMSTUDIO" else "secondary",
                disabled=admin_disabled,
            )
            self._add_button(
                "✏️ Custom Models",
                "settings_custom_models",
                self._on_open_custom_models_modal,
                row=4,
                style_name="secondary",
                disabled=admin_disabled,
            )

        elif cat == "images":
            admin_disabled = not self.is_admin
            curr_img_model = str(getattr(self.bot, "gemini_image_model", DEFAULT_GEMINI_IMAGE_MODEL) or DEFAULT_GEMINI_IMAGE_MODEL)
            img_candidates = _dedupe_models(list(self.popular_image_models) + [curr_img_model])
            self._add_select(
                placeholder=f"Image Generation Model ({_truncate(curr_img_model, 40)})",
                custom_id="settings_image_model",
                options=[
                    self._make_option(m, m, default=(m.lower() == curr_img_model.lower()))
                    for m in img_candidates
                ],
                callback=self._on_image_model_select,
                row=1,
                disabled=admin_disabled,
            )

            curr_think = normalize_image_thinking_level(
                getattr(self.bot, "image_gen_thinking_level", DEFAULT_IMAGE_THINKING_LEVEL)
            )
            think_labels = {
                "minimal": ("Minimal (Default - Fast)", "Best speed and lowest cost"),
                "medium": ("Medium (Balanced)", "Extra layout reasoning"),
                "high": ("High (Complex Layouts)", "Highest quality for dense prompts"),
            }
            think_opts = [
                self._make_option(
                    think_labels.get(lvl, (lvl.title(), ""))[0],
                    lvl,
                    description=think_labels.get(lvl, ("", ""))[1] or None,
                    default=(lvl == curr_think),
                )
                for lvl in VALID_IMAGE_THINKING_LEVELS
            ]
            self._add_select(
                placeholder=f"Image Thinking Level ({curr_think})",
                custom_id="settings_image_thinking",
                options=think_opts,
                callback=self._on_image_thinking_select,
                row=2,
                disabled=admin_disabled,
            )

            self._add_role_select(
                placeholder="Restrict /imagine to a Discord role…",
                custom_id="settings_image_role_select",
                callback=self._on_image_role_select,
                row=3,
                disabled=(admin_disabled or self.guild is None),
            )

            self._add_button(
                "🔢 Daily Limit & Custom Model",
                "settings_image_modal",
                self._on_open_image_modal,
                row=4,
                style_name="primary",
                disabled=admin_disabled,
            )
            self._add_button(
                "🔓 Clear Role (Admins Only)",
                "settings_image_role_clear",
                self._on_clear_image_role,
                row=4,
                style_name="danger",
                disabled=(admin_disabled or getattr(self.bot, "image_gen_role_id", None) is None),
            )

        elif cat == "video":
            admin_disabled = not self.is_admin
            curr_mode = normalize_video_mode(getattr(self.bot, "video_processing_mode", VIDEO_MODE_AGENTIC))
            mode_opts = [
                self._make_option(
                    "Agentic Mode (Default - Smart Video)",
                    VIDEO_MODE_AGENTIC,
                    description="Model navigates video frames/audio dynamically",
                    emoji="🎬",
                    default=(curr_mode == VIDEO_MODE_AGENTIC),
                ),
                self._make_option(
                    "Audio Only (Cost Saver)",
                    VIDEO_MODE_AUDIO_ONLY,
                    description="Processes only the video's audio track",
                    emoji="🎧",
                    default=(curr_mode == VIDEO_MODE_AUDIO_ONLY),
                ),
                self._make_option(
                    "Transcript Only (Ultra Cost Saver)",
                    VIDEO_MODE_TRANSCRIPT_ONLY,
                    description="Processes transcript only, billed as text tokens",
                    emoji="📝",
                    default=(curr_mode == VIDEO_MODE_TRANSCRIPT_ONLY),
                ),
                self._make_option(
                    "Off (Disabled)",
                    VIDEO_MODE_OFF,
                    description="Skip video inputs (standalone audio still works)",
                    emoji="🚫",
                    default=(curr_mode == VIDEO_MODE_OFF),
                ),
            ]
            self._add_select(
                placeholder=f"Video Processing Mode ({format_video_mode(curr_mode)})",
                custom_id="settings_video_mode",
                options=mode_opts,
                callback=self._on_video_mode_select,
                row=1,
                disabled=admin_disabled,
            )

            curr_override = getattr(self.bot, "gemini_video_model", None)
            vid_models = _dedupe_models(list(self.popular_video_models) + ([curr_override] if curr_override else []), limit=24)
            vid_opts = [
                self._make_option(
                    "default (follow /model)",
                    "default",
                    description=f"Currently: {_truncate(getattr(self.bot, 'gemini_model', 'unset'), 60)}",
                    default=(not curr_override),
                )
            ] + [
                self._make_option(
                    m,
                    m,
                    description="Agentic video supported" if model_supports_agentic_video(m) else "Non-agentic video",
                    default=(bool(curr_override) and m.lower() == str(curr_override).lower()),
                )
                for m in vid_models
            ]
            self._add_select(
                placeholder=f"Dedicated Media Model ({_truncate(curr_override or 'default', 40)})",
                custom_id="settings_video_model",
                options=vid_opts,
                callback=self._on_video_model_select,
                row=2,
                disabled=admin_disabled,
            )

            self._add_role_select(
                placeholder="Restrict audio/video to a Discord role…",
                custom_id="settings_video_role_select",
                callback=self._on_video_role_select,
                row=3,
                disabled=(admin_disabled or self.guild is None),
            )

            self._add_button(
                "⏱️ Edit Max Durations",
                "settings_video_durations",
                self._on_open_video_duration_modal,
                row=4,
                style_name="primary",
                disabled=admin_disabled,
            )
            self._add_button(
                "✏️ Custom Media Model",
                "settings_video_model_custom",
                self._on_open_custom_video_model_modal,
                row=4,
                style_name="secondary",
                disabled=admin_disabled,
            )
            self._add_button(
                "🌐 Allow Everyone",
                "settings_video_role_clear",
                self._on_clear_video_role,
                row=4,
                style_name="danger",
                disabled=(admin_disabled or getattr(self.bot, "video_role_id", None) is None),
            )
            self._add_button(
                "🔑 YouTube API Key",
                "settings_youtube_api_key",
                self._on_open_youtube_api_key_modal,
                row=4,
                style_name="secondary",
                disabled=admin_disabled,
            )

        elif cat == "safety":
            admin_disabled = not self.is_admin
            self._add_button(
                "📊 Edit A/V Limits & Cooldown",
                "settings_safety_limits",
                self._on_open_video_limits_modal,
                row=1,
                style_name="primary",
                disabled=admin_disabled,
            )
            self._add_button(
                "💵 Edit Spend Budgets",
                "settings_safety_budgets",
                self._on_open_budget_modal,
                row=1,
                style_name="primary",
                disabled=admin_disabled,
            )

            self._add_button(
                "🗑️ Clear Media Cache",
                "settings_clear_cache",
                self._on_clear_media_cache,
                row=2,
                style_name="danger",
                disabled=admin_disabled,
            )
            self._add_button(
                "🔄 Reset Spend Counters",
                "settings_reset_spend",
                self._on_reset_spend,
                row=2,
                style_name="danger",
                disabled=admin_disabled,
            )
            self._add_button(
                "🔄 Refresh Stats",
                "settings_safety_refresh",
                self._on_refresh,
                row=2,
                style_name="secondary",
            )

    # --- Embed builder per tab ---

    def build_embed(self) -> Any:
        bot = self.bot
        cat = self.category
        cat_meta = next((c for c in SETTINGS_CATEGORIES if c[0] == cat), SETTINGS_CATEGORIES[0])
        _, label, emoji, cat_desc = cat_meta

        color_map = {
            "overview": "blue",
            "prompts": "purple",
            "models": "blue",
            "images": "magenta",
            "video": "gold",
            "safety": "green",
        }
        title = _truncate(f"{emoji} Bot Settings — {label}", 256)
        desc_lines = [cat_desc]
        if self.status_message:
            desc_lines.append("")
            desc_lines.append(self.status_message)
        embed = discord.Embed(
            title=title,
            description=_truncate("\n".join(desc_lines), 4096),
            color=_embed_color(color_map.get(cat, "blue")),
        )

        provider = str(getattr(bot, "llm_provider", "LMSTUDIO") or "LMSTUDIO").upper()
        prompt_name = getattr(bot, "prompt_name", "custom") or "custom"
        random_mode = bool(getattr(bot, "random_mode", False))
        thinking_enabled = bool(getattr(bot, "thinking_enabled", False))
        grounding_mode = normalize_grounding_mode(getattr(bot, "grounding_mode", GROUNDING_MODE_OFF))
        long_thresh = int(getattr(bot, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_THRESHOLD) or 0)
        eff_media = _get_effective_media_model(bot)
        vid_mode = normalize_video_mode(getattr(bot, "video_processing_mode", VIDEO_MODE_AGENTIC))
        budget_status = _get_budget_status(bot)
        cache_count = len(getattr(bot, "_media_cache", {}) or {})

        if cat == "overview":
            prompt_summary = (
                f"Preset: `{'Random' if random_mode else prompt_name}`\n"
                f"Grounding: `{format_grounding_mode(grounding_mode)}`\n"
                f"LM Thinking: `{'ON' if thinking_enabled else 'OFF'}`"
            )
            embed.add_field(name="🎭 Prompts & Chat", value=_truncate(prompt_summary, 1024), inline=True)

            models_summary = (
                f"Provider: `{provider}`\n"
                f"Chat: `{getattr(bot, 'gemini_model', 'unset')}`\n"
                f"Decision: `{getattr(bot, 'gemini_decision_model', DEFAULT_DECISION_MODEL)}`\n"
                f"Fallback: `{getattr(bot, 'gemini_fallback_model', 'gemini-2.5-flash-lite')}`"
            )
            embed.add_field(name="🤖 Models & Provider", value=_truncate(models_summary, 1024), inline=True)

            tuning_summary = (
                f"Temp: `{getattr(bot, 'temperature', 0.7)}` | History: `{getattr(bot, 'max_history', 15)}`\n"
                f"Timeouts: `{getattr(bot, 'gemini_timeout', 5.0)}s` / `{getattr(bot, 'gemini_fallback_timeout', 30.0)}s`\n"
                f"Long Output: {_format_long_output_summary(long_thresh)}"
            )
            embed.add_field(name="⚙️ Tuning & Output", value=_truncate(tuning_summary, 1024), inline=False)

            img_summary = (
                f"Model: `{getattr(bot, 'gemini_image_model', DEFAULT_GEMINI_IMAGE_MODEL)}`\n"
                f"Thinking: `{getattr(bot, 'image_gen_thinking_level', DEFAULT_IMAGE_THINKING_LEVEL)}`\n"
                f"Role: **{_format_role_display(bot, 'image', self.guild)}** | Limit: `{getattr(bot, 'image_gen_daily_limit', 5)}/day`"
            )
            embed.add_field(name="🎨 Image Generation", value=_truncate(img_summary, 1024), inline=True)

            media_agentic = "✅" if model_supports_agentic_video(eff_media) else "❌"
            override_tag = " *(override)*" if getattr(bot, "gemini_video_model", None) else ""
            vid_summary = (
                f"Mode: `{format_video_mode(vid_mode)}`\n"
                f"Model: `{eff_media}`{override_tag} (Agentic: {media_agentic})\n"
                f"Role: **{_format_role_display(bot, 'video', self.guild)}**"
            )
            embed.add_field(name="🎬 Video & Audio", value=_truncate(vid_summary, 1024), inline=True)

            safety_summary = (
                f"Max Duration — Local: `{format_duration(getattr(bot, 'video_local_max_duration', 180))}` | "
                f"YouTube: `{format_duration(getattr(bot, 'video_external_max_duration', 600))}` | "
                f"Audio: `{format_duration(getattr(bot, 'audio_max_duration', 600))}`\n"
                f"Quotas — Video: `{getattr(bot, 'video_daily_limit', 5)}/day` | "
                f"Audio: `{getattr(bot, 'audio_daily_limit', 15)}/day` | "
                f"Cooldown: `{getattr(bot, 'video_cooldown_seconds', 60)}s` | Cache: `{cache_count}/{MAX_MEDIA_CACHE_ENTRIES}`\n"
                f"Budget: {_format_budget_line(budget_status)}"
            )
            embed.add_field(name="🛡️ Limits, Cache & Budget", value=_truncate(safety_summary, 1024), inline=False)

        elif cat == "prompts":
            sys_preview = str(getattr(bot, "system_prompt", "") or "").strip()
            if len(sys_preview) > 300:
                sys_preview = sys_preview[:297] + "…"
            prompts_count = len(getattr(bot, "prompts", {}) or {})
            embed.add_field(
                name="Active System Prompt",
                value=_truncate(
                    f"Name: **`{prompt_name}`** (`{prompts_count}` preset(s) loaded)\n"
                    f"Random Mode: **{'ON' if random_mode else 'OFF'}**\n"
                    f"```{sys_preview or '(empty)'}```",
                    1024,
                ),
                inline=False,
            )
            grounding_val = f"**{format_grounding_mode(grounding_mode)}**"
            if grounding_mode == GROUNDING_MODE_GOOGLE and provider != "GEMINI":
                grounding_val += "\n*Active provider is `LMSTUDIO`; falls back to Bot Web Search.*"
            embed.add_field(name="Web Grounding", value=_truncate(grounding_val, 1024), inline=True)
            embed.add_field(
                name="LM Studio Thinking",
                value=f"**{'ON' if thinking_enabled else 'OFF'}**\n*Applies to LM Studio only.*",
                inline=True,
            )
            admin_note = "" if self.is_admin else "\n*Admin required to edit tuning below.*"
            embed.add_field(
                name="⚙️ Chat Tuning & Long Output (Admin)",
                value=_truncate(
                    f"Temperature: `{getattr(bot, 'temperature', 0.7)}` | "
                    f"Channel History: `{getattr(bot, 'max_history', 15)}` exchanges\n"
                    f"Timeouts — Primary TTFT: `{getattr(bot, 'gemini_timeout', 5.0)}s` | "
                    f"Fallback: `{getattr(bot, 'gemini_fallback_timeout', 30.0)}s`\n"
                    f"Long Output Attachments: {_format_long_output_summary(long_thresh)}{admin_note}",
                    1024,
                ),
                inline=False,
            )

        elif cat == "models":
            curr_primary = str(getattr(bot, "gemini_model", "unset"))
            curr_decision = str(getattr(bot, "gemini_decision_model", DEFAULT_DECISION_MODEL))
            curr_fallback = str(getattr(bot, "gemini_fallback_model", "gemini-2.5-flash-lite"))
            embed.add_field(
                name="Active Provider",
                value=f"**`{provider}`** ({'Google Gemini (Cloud)' if provider == 'GEMINI' else 'LM Studio (Local)'})",
                inline=False,
            )
            embed.add_field(
                name="Primary Chat Model",
                value=f"`{curr_primary}`\nAgentic Video: {'✅ Supported' if model_supports_agentic_video(curr_primary) else '❌ Unsupported'}",
                inline=True,
            )
            embed.add_field(
                name="Decision Routing Model",
                value=f"`{curr_decision}`\n*Routes search, images & video mode.*",
                inline=True,
            )
            embed.add_field(
                name="Fallback Model",
                value=f"`{curr_fallback}`\nAgentic Video: {'✅ Supported' if model_supports_agentic_video(curr_fallback) else '❌ Unsupported'}",
                inline=True,
            )
            if not self.is_admin:
                embed.add_field(
                    name="Access",
                    value="🔒 Read-only — Administrator permission required to edit these settings.",
                    inline=False,
                )

        elif cat == "images":
            embed.add_field(
                name="Image Generation Model",
                value=f"`{getattr(bot, 'gemini_image_model', DEFAULT_GEMINI_IMAGE_MODEL)}`",
                inline=True,
            )
            embed.add_field(
                name="Thinking Level",
                value=f"`{getattr(bot, 'image_gen_thinking_level', DEFAULT_IMAGE_THINKING_LEVEL)}`",
                inline=True,
            )
            daily_lim = int(getattr(bot, "image_gen_daily_limit", 5))
            lim_txt = "`0` (disabled)" if daily_lim == 0 else f"`{daily_lim}/user/day`"
            embed.add_field(
                name="Daily Limit",
                value=f"{lim_txt}\n*Failed attempts don't count.*",
                inline=True,
            )
            role_note = _format_role_display(bot, "image", self.guild)
            if self.guild is None:
                role_note += "\n*Role picker available in servers only.*"
            embed.add_field(
                name="Allowed Role",
                value=f"**{role_note}**\n*Server Administrators are always allowed.*",
                inline=False,
            )
            if not self.is_admin:
                embed.add_field(
                    name="Access",
                    value="🔒 Read-only — Administrator permission required to edit these settings.",
                    inline=False,
                )

        elif cat == "video":
            override = getattr(bot, "gemini_video_model", None)
            agentic_ok = model_supports_agentic_video(eff_media)
            fb_ok = model_supports_agentic_video(getattr(bot, "gemini_fallback_model", ""))
            mode_note = f"**{format_video_mode(vid_mode)}** (`{vid_mode}`)"
            if vid_mode == VIDEO_MODE_AGENTIC and not agentic_ok:
                mode_note += "\n⚠️ *Effective model lacks Agentic Video support; users will be prompted to downgrade.*"
            elif vid_mode == VIDEO_MODE_TRANSCRIPT_ONLY:
                mode_note += "\n*Transcript billed as text tokens; clipping supported.*"
            elif vid_mode == VIDEO_MODE_OFF:
                mode_note += "\n*Video skipped; standalone audio remains available.*"
            embed.add_field(name="Video Processing Mode", value=_truncate(mode_note, 1024), inline=False)

            override_txt = f"Override: `{override}`" if override else f"Following `/model` (`{getattr(bot, 'gemini_model', 'unset')}`)"
            embed.add_field(
                name="Dedicated Media Model",
                value=_truncate(
                    f"Effective: **`{eff_media}`** ({override_txt})\n"
                    f"Agentic Support — Media: {'✅' if agentic_ok else '❌'} | Fallback: {'✅' if fb_ok else '❌'}",
                    1024,
                ),
                inline=False,
            )
            embed.add_field(
                name="Max Media Durations",
                value=(
                    f"Local/Direct Videos: `{format_duration(getattr(bot, 'video_local_max_duration', 180))}` (`{getattr(bot, 'video_local_max_duration', 180)}s`)\n"
                    f"YouTube Videos: `{format_duration(getattr(bot, 'video_external_max_duration', 600))}` (`{getattr(bot, 'video_external_max_duration', 600)}s`)\n"
                    f"Audio Clips: `{format_duration(getattr(bot, 'audio_max_duration', 600))}` (`{getattr(bot, 'audio_max_duration', 600)}s`)"
                ),
                inline=True,
            )
            role_note = _format_role_display(bot, "video", self.guild)
            if self.guild is None:
                role_note += "\n*Role picker available in servers only.*"
            embed.add_field(
                name="Allowed Role",
                value=f"**{role_note}**\n*Admins always allowed.*",
                inline=True,
            )
            settings_yt_key = str(getattr(bot, "youtube_api_key", "") or "").strip()
            env_yt_key = os.getenv("YOUTUBE_API_KEY", "").strip()
            if settings_yt_key:
                yt_status = "✅ Configured (`settings.json`)"
            elif env_yt_key:
                yt_status = "✅ Configured (`.env`)"
            else:
                yt_status = "⚪ Not set *(HTML fallback)*"
            embed.add_field(
                name="YouTube Data API v3",
                value=f"{yt_status}\n*Avoids HTML bot checks & enables public metadata fallback for age-restricted videos.*",
                inline=False,
            )
            if not self.is_admin:
                embed.add_field(
                    name="Access",
                    value="🔒 Read-only — Administrator permission required to edit these settings.",
                    inline=False,
                )

        elif cat == "safety":
            vlim = int(getattr(bot, "video_daily_limit", 5))
            alim = int(getattr(bot, "audio_daily_limit", 15))
            cd = int(getattr(bot, "video_cooldown_seconds", 60))
            embed.add_field(
                name="Daily Per-User Quotas & Cooldown",
                value=(
                    f"Video: `{vlim}/user`{' (disabled)' if vlim == 0 else ''}\n"
                    f"Audio: `{alim}/user`{' (disabled)' if alim == 0 else ''}\n"
                    f"Cooldown: `{cd}s`{' (disabled)' if cd == 0 else ' (Admins bypass)'}\n"
                    f"*Failed attempts do not count.*"
                ),
                inline=True,
            )
            ttl_hours = (getattr(bot, "media_cache_ttl", DEFAULT_MEDIA_CACHE_TTL_SECONDS) or 0) / 3600.0
            embed.add_field(
                name="Media Summary Cache",
                value=(
                    f"Entries: `{cache_count}` / `{MAX_MEDIA_CACHE_ENTRIES}`\n"
                    f"TTL: `{ttl_hours:g}h`\n"
                    f"*Clipped sub-windows are not cached.*"
                ),
                inline=True,
            )
            embed.add_field(
                name="API Spend Circuit Breakers",
                value=_truncate(
                    _format_budget_line(budget_status)
                    + "\n*75%: `agentic` → `audio_only` • 100%: A/V paused.*",
                    1024,
                ),
                inline=False,
            )
            if not self.is_admin:
                embed.add_field(
                    name="Access",
                    value="🔒 Read-only — Administrator permission required to edit these settings.",
                    inline=False,
                )

        access_mode = "Admin Mode" if self.is_admin else "Member Mode (read-only for Admin tabs)"
        if self.closed:
            footer_text = "Menu closed • Run /settings to reopen"
        elif self.timed_out:
            footer_text = "Menu expired • Run /settings to reopen"
        else:
            footer_text = f"{access_mode} • Changes auto-save to settings.json"
        embed.set_footer(text=_truncate(footer_text, 2048))
        return embed

    def render(self) -> Tuple[Any, "SettingsMenuView"]:
        """Rebuilds components and embed in lockstep."""
        self._rebuild_components()
        return self.build_embed(), self

    # --- Permission & lifecycle guards ---

    async def interaction_check(self, interaction: Any) -> bool:
        user = getattr(interaction, "user", None)
        uid = getattr(user, "id", None)
        if uid is not None and uid != self.owner_id:
            await _send_ephemeral(
                interaction,
                "🔒 Only the user who opened this `/settings` menu can interact with it. Run `/settings` to open your own.",
            )
            return False
        # Keep cached admin view state aligned with live permissions
        self.is_admin = is_interaction_admin(interaction)
        return True

    async def _require_admin(self, interaction: Any) -> bool:
        if not is_interaction_admin(interaction):
            self.is_admin = False
            await _send_ephemeral(interaction, ADMIN_REQUIRED_MSG)
            return False
        self.is_admin = True
        return True

    async def _refresh_view(self, interaction: Any, status: Optional[str] = None) -> None:
        if status is not None:
            self.status_message = status
        embed, view = self.render()
        await _update_settings_message(interaction, embed=embed, view=view, origin_interaction=self.origin_interaction)

    async def _open_modal(self, interaction: Any, modal: _BaseSettingsModal) -> None:
        resp = getattr(interaction, "response", None)
        send_modal = getattr(resp, "send_modal", None) if resp is not None else None
        if callable(send_modal):
            await send_modal(modal)
        else:
            await _send_ephemeral(interaction, "❌ Interactive modals are unavailable in this environment.")

    def _get_select_values(self, interaction: Any, custom_id: str) -> List[Any]:
        for ctrl in self.controls:
            if ctrl.get("custom_id") == custom_id:
                item = ctrl.get("item")
                vals = getattr(item, "values", None)
                if vals:
                    return list(vals)
        data = getattr(interaction, "data", None)
        if isinstance(data, dict) and data.get("values"):
            return list(data["values"])
        return []

    async def on_timeout(self) -> None:
        if self.closed:
            return
        self.timed_out = True
        self.status_message = "⏱️ This settings menu timed out. Run `/settings` to open a fresh one."
        embed, view = self.render()
        if self.origin_interaction is not None:
            edit_orig = getattr(self.origin_interaction, "edit_original_response", None)
            if callable(edit_orig):
                try:
                    await edit_orig(embed=embed, view=view)
                except Exception:
                    pass

    # --- Navigation & utility callbacks ---

    def _make_nav_cb(self, target_cat: str) -> Callable[[Any], Awaitable[None]]:
        async def _cb(interaction: Any) -> None:
            self.category = normalize_settings_category(target_cat)
            await self._refresh_view(interaction, status="")

        return _cb

    async def _on_category_select(self, interaction: Any) -> None:
        vals = self._get_select_values(interaction, "settings_category_select")
        if vals:
            self.category = normalize_settings_category(str(vals[0]))
        await self._refresh_view(interaction, status="")

    async def _on_refresh(self, interaction: Any) -> None:
        await self._refresh_view(interaction, status="🔄 Refreshed current settings.")

    async def _on_close(self, interaction: Any) -> None:
        self.closed = True
        self.status_message = "✅ Settings menu closed."
        embed, view = self.render()
        stop_fn = getattr(self, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn()
            except Exception:
                pass
        await _update_settings_message(interaction, embed=embed, view=view, origin_interaction=self.origin_interaction)

    async def _on_clear_history(self, interaction: Any) -> None:
        channel_id = getattr(interaction, "channel_id", None)
        if channel_id is None:
            ch = getattr(interaction, "channel", None)
            channel_id = getattr(ch, "id", None) if ch is not None else None
        if channel_id is None:
            await self._refresh_view(interaction, status="⚠️ Could not determine channel ID to clear history.")
            return
        hist = getattr(self.bot, "message_history", {})
        had_history = channel_id in hist and bool(hist.get(channel_id))
        if channel_id in hist:
            hist[channel_id] = []
        had_media = False
        if hasattr(self.bot, "_processed_media_history"):
            had_media = self.bot._processed_media_history.pop(channel_id, None) is not None
        if had_history or had_media:
            await self._refresh_view(interaction, status="🧹 Conversation history for this channel has been cleared.")
        else:
            await self._refresh_view(interaction, status="ℹ️ There is no history to clear for this channel.")

    # --- Prompts & Chat callbacks ---

    async def _on_prompt_select(self, interaction: Any) -> None:
        vals = self._get_select_values(interaction, "settings_prompt_select")
        if not vals:
            await self._refresh_view(interaction)
            return
        raw_val = str(vals[0])
        if raw_val == "__none__":
            await self._refresh_view(interaction, status="ℹ️ No preset prompts are loaded.")
            return
        real_name = self._prompt_option_map.get(raw_val, raw_val)
        prompts = getattr(self.bot, "prompts", {}) or {}
        if real_name not in prompts:
            await self._refresh_view(interaction, status="⚠️ Selected prompt is no longer loaded. Try **Reload Prompts**.")
            return
        notes: List[str] = []
        if getattr(self.bot, "random_mode", False):
            self.bot.random_mode = False
            notes.append("random mode disabled")
        self.bot.system_prompt = prompts[real_name]
        self.bot.prompt_name = real_name
        self.bot.save_settings()
        suffix = f" ({', '.join(notes)})" if notes else ""
        await self._refresh_view(interaction, status=f"✅ System prompt changed to **`{real_name}`**{suffix}.")

    async def _on_grounding_select(self, interaction: Any) -> None:
        vals = self._get_select_values(interaction, "settings_grounding_select")
        if not vals:
            await self._refresh_view(interaction)
            return
        selected = normalize_grounding_mode(str(vals[0]))
        self.bot.grounding_mode = selected
        self.bot.save_settings()
        msg = f"✅ Web grounding set to **{format_grounding_mode(selected)}**."
        if selected == GROUNDING_MODE_GOOGLE and str(getattr(self.bot, "llm_provider", "LMSTUDIO")).upper() != "GEMINI":
            msg += " *(LM Studio active: falls back to Bot Web Search until switched to Gemini.)*"
        await self._refresh_view(interaction, status=msg)

    async def _on_toggle_random(self, interaction: Any) -> None:
        new_val = not bool(getattr(self.bot, "random_mode", False))
        self.bot.random_mode = new_val
        if new_val:
            self.bot.last_random_prompt = None
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=f"✅ Random prompt mode **{'enabled' if new_val else 'disabled'}**.",
        )

    async def _on_toggle_thinking(self, interaction: Any) -> None:
        new_val = not bool(getattr(self.bot, "thinking_enabled", False))
        self.bot.thinking_enabled = new_val
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=f"✅ LM Studio thinking mode **{'enabled' if new_val else 'disabled'}**.",
        )

    async def _on_reload_prompts(self, interaction: Any) -> None:
        self.bot.reload_prompts()
        count = len(getattr(self.bot, "prompts", {}) or {})
        pfp_count = sum(
            1 for p in (getattr(self.bot, "prompt_profiles", {}) or {}).values() if p.get("avatar_url")
        )
        await self._refresh_view(
            interaction,
            status=f"✅ Reloaded **{count}** preset prompt(s) ({pfp_count} with custom avatars) from `prompts.json`.",
        )

    async def _on_open_custom_prompt_modal(self, interaction: Any) -> None:
        curr_prompt = str(getattr(self.bot, "system_prompt", "") or "")
        modal = _BaseSettingsModal(
            title="Set Custom System Prompt",
            custom_id="settings_modal_custom_prompt",
            fields_spec=[
                {
                    "key": "system_prompt",
                    "label": "System Prompt",
                    "paragraph": True,
                    "default": curr_prompt[:4000],
                    "placeholder": "Enter the bot's system instructions…",
                    "required": True,
                    "max_length": 4000,
                }
            ],
            submit_handler=self._submit_custom_prompt,
        )
        await self._open_modal(interaction, modal)

    async def _submit_custom_prompt(self, interaction: Any, values: Dict[str, str]) -> None:
        text = values.get("system_prompt", "").strip()
        if not text:
            await _send_ephemeral(interaction, "❌ System prompt cannot be empty.")
            return
        notes: List[str] = []
        if getattr(self.bot, "random_mode", False):
            self.bot.random_mode = False
            notes.append("random mode disabled")
        self.bot.system_prompt = text
        self.bot.prompt_name = "custom"
        self.bot.save_settings()
        suffix = f" ({', '.join(notes)})" if notes else ""
        await self._refresh_view(interaction, status=f"✅ Custom system prompt saved{suffix}.")

    async def _on_open_chat_tuning_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Edit Chat Tuning & Long Output",
            custom_id="settings_modal_chat_tuning",
            fields_spec=[
                {
                    "key": "temperature",
                    "label": "Temperature (0.0 - 2.0)",
                    "default": str(getattr(self.bot, "temperature", 0.7)),
                    "placeholder": "0.7",
                    "max_length": 16,
                },
                {
                    "key": "gemini_timeout",
                    "label": "Primary TTFT Timeout (1 - 300 sec)",
                    "default": str(getattr(self.bot, "gemini_timeout", 5.0)),
                    "placeholder": "5.0",
                    "max_length": 16,
                },
                {
                    "key": "gemini_fallback_timeout",
                    "label": "Fallback Timeout (1 - 300 sec)",
                    "default": str(getattr(self.bot, "gemini_fallback_timeout", 30.0)),
                    "placeholder": "30.0",
                    "max_length": 16,
                },
                {
                    "key": "long_output",
                    "label": "Long Output File Chars (0 or 500-20000)",
                    "default": str(getattr(self.bot, "long_response_file_threshold", DEFAULT_LONG_RESPONSE_THRESHOLD)),
                    "placeholder": "4000 (0 disables)",
                    "max_length": 16,
                },
                {
                    "key": "max_history",
                    "label": "Channel History Exchanges (1 - 100)",
                    "default": str(getattr(self.bot, "max_history", 15)),
                    "placeholder": "15",
                    "max_length": 16,
                },
            ],
            submit_handler=self._submit_chat_tuning,
        )
        await self._open_modal(interaction, modal)

    async def _submit_chat_tuning(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        # Validate ALL fields atomically before mutating bot state
        try:
            temp = float(values.get("temperature", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Temperature must be a number between `0.0` and `2.0`.")
            return
        if temp < 0.0 or temp > 2.0:
            await _send_ephemeral(interaction, "❌ Temperature must be between `0.0` and `2.0`.")
            return

        try:
            primary_to = float(values.get("gemini_timeout", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Primary TTFT timeout must be a number between `1.0` and `300.0` seconds.")
            return
        if primary_to < 1.0 or primary_to > 300.0:
            await _send_ephemeral(interaction, "❌ Primary TTFT timeout must be between `1.0` and `300.0` seconds.")
            return

        try:
            fallback_to = float(values.get("gemini_fallback_timeout", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Fallback timeout must be a number between `1.0` and `300.0` seconds.")
            return
        if fallback_to < 1.0 or fallback_to > 300.0:
            await _send_ephemeral(interaction, "❌ Fallback timeout must be between `1.0` and `300.0` seconds.")
            return

        try:
            long_thresh = int(values.get("long_output", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Long output threshold must be an integer (`0` or `500`–`20000`).")
            return
        if long_thresh != 0 and (long_thresh < 500 or long_thresh > 20000):
            await _send_ephemeral(interaction, "❌ Long output threshold must be `0` (disable) or between `500` and `20000` characters.")
            return

        try:
            max_hist = int(values.get("max_history", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Channel history exchanges must be an integer between `1` and `100`.")
            return
        if max_hist < 1 or max_hist > 100:
            await _send_ephemeral(interaction, "❌ Channel history exchanges must be between `1` and `100`.")
            return

        self.bot.temperature = round(temp, 2)
        self.bot.gemini_timeout = round(primary_to, 1)
        self.bot.gemini_fallback_timeout = round(fallback_to, 1)
        self.bot.long_response_file_threshold = long_thresh
        self.bot.max_history = max_hist
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=(
                f"✅ Tuning saved: Temp `{self.bot.temperature}`, Timeouts `{self.bot.gemini_timeout}s`/`{self.bot.gemini_fallback_timeout}s`, "
                f"Long Output `{long_thresh}`, History `{max_hist}`."
            ),
        )

    # --- Models & Provider callbacks ---

    def _make_provider_cb(self, provider: str) -> Callable[[Any], Awaitable[None]]:
        async def _cb(interaction: Any) -> None:
            if not await self._require_admin(interaction):
                return
            self.bot.llm_provider = provider
            self.bot.save_settings()
            label = "Google Gemini" if provider == "GEMINI" else "LM Studio"
            await self._refresh_view(interaction, status=f"✅ Active LLM provider switched to **{label}** (`{provider}`).")

        return _cb

    async def _on_primary_model_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_primary_model")
        if vals:
            self.bot.gemini_model = str(vals[0]).strip()
            self.bot.save_settings()
            await self._refresh_view(interaction, status=f"✅ Primary chat model updated to **`{self.bot.gemini_model}`**.")

    async def _on_decision_model_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_decision_model")
        if vals:
            self.bot.gemini_decision_model = str(vals[0]).strip()
            self.bot.save_settings()
            await self._refresh_view(interaction, status=f"✅ Decision routing model updated to **`{self.bot.gemini_decision_model}`**.")

    async def _on_fallback_model_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_fallback_model")
        if vals:
            self.bot.gemini_fallback_model = str(vals[0]).strip()
            self.bot.save_settings()
            await self._refresh_view(interaction, status=f"✅ Fallback model updated to **`{self.bot.gemini_fallback_model}`**.")

    async def _on_open_custom_models_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Set Custom Gemini Models",
            custom_id="settings_modal_custom_models",
            fields_spec=[
                {
                    "key": "gemini_model",
                    "label": "Primary Chat Model",
                    "default": str(getattr(self.bot, "gemini_model", "") or ""),
                    "placeholder": "e.g. gemini-4-hydrogen",
                    "max_length": 100,
                },
                {
                    "key": "gemini_decision_model",
                    "label": "Decision Routing Model",
                    "default": str(getattr(self.bot, "gemini_decision_model", DEFAULT_DECISION_MODEL) or DEFAULT_DECISION_MODEL),
                    "placeholder": DEFAULT_DECISION_MODEL,
                    "max_length": 100,
                },
                {
                    "key": "gemini_fallback_model",
                    "label": "Fallback Model",
                    "default": str(getattr(self.bot, "gemini_fallback_model", "gemini-2.5-flash-lite") or "gemini-2.5-flash-lite"),
                    "placeholder": "gemini-2.5-flash-lite",
                    "max_length": 100,
                },
            ],
            submit_handler=self._submit_custom_models,
        )
        await self._open_modal(interaction, modal)

    async def _submit_custom_models(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        primary = values.get("gemini_model", "").strip()
        decision = values.get("gemini_decision_model", "").strip()
        fallback = values.get("gemini_fallback_model", "").strip()
        if not primary or not decision or not fallback:
            await _send_ephemeral(interaction, "❌ Primary, Decision, and Fallback model names cannot be empty.")
            return
        self.bot.gemini_model = primary
        self.bot.gemini_decision_model = decision
        self.bot.gemini_fallback_model = fallback
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=f"✅ Models saved: Chat `{primary}`, Decision `{decision}`, Fallback `{fallback}`.",
        )

    # --- Image Generation callbacks ---

    async def _on_image_model_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_image_model")
        if vals:
            self.bot.gemini_image_model = str(vals[0]).strip()
            self.bot.save_settings()
            await self._refresh_view(interaction, status=f"✅ Image generation model updated to **`{self.bot.gemini_image_model}`**.")

    async def _on_image_thinking_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_image_thinking")
        if vals:
            selected = normalize_image_thinking_level(str(vals[0]))
            self.bot.image_gen_thinking_level = selected
            self.bot.save_settings()
            await self._refresh_view(interaction, status=f"✅ Image generation thinking level set to **`{selected}`**.")

    async def _on_image_role_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_image_role_select")
        if not vals:
            await self._refresh_view(interaction)
            return
        role = vals[0]
        role_id = getattr(role, "id", None)
        role_name = getattr(role, "name", None)
        if role_id is None and self.guild is not None and hasattr(self.guild, "get_role"):
            try:
                resolved = self.guild.get_role(int(role))
                if resolved is not None:
                    role_id = resolved.id
                    role_name = resolved.name
            except Exception:
                pass
        if role_id is None:
            await _send_ephemeral(interaction, "❌ Could not resolve the selected role.")
            return
        self.bot.image_gen_role_id = int(role_id)
        self.bot.image_gen_role_name = str(role_name or role_id)
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=f"✅ Image generation restricted to **@{self.bot.image_gen_role_name}** (and Administrators).",
        )

    async def _on_clear_image_role(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        self.bot.image_gen_role_id = None
        self.bot.image_gen_role_name = None
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status="✅ Image generation role cleared. Only server Administrators can use `/imagine`.",
        )

    async def _on_open_image_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Image Limit & Custom Model",
            custom_id="settings_modal_image",
            fields_spec=[
                {
                    "key": "daily_limit",
                    "label": "Daily Image Limit per User (0 - 100)",
                    "default": str(getattr(self.bot, "image_gen_daily_limit", 5)),
                    "placeholder": "5 (0 disables)",
                    "max_length": 10,
                },
                {
                    "key": "image_model",
                    "label": "Image Generation Model",
                    "default": str(getattr(self.bot, "gemini_image_model", DEFAULT_GEMINI_IMAGE_MODEL) or DEFAULT_GEMINI_IMAGE_MODEL),
                    "placeholder": DEFAULT_GEMINI_IMAGE_MODEL,
                    "max_length": 100,
                },
            ],
            submit_handler=self._submit_image_modal,
        )
        await self._open_modal(interaction, modal)

    async def _submit_image_modal(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        try:
            limit = int(values.get("daily_limit", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Daily image limit must be an integer between `0` and `100`.")
            return
        if limit < 0 or limit > 100:
            await _send_ephemeral(interaction, "❌ Daily image limit must be between `0` and `100`.")
            return
        model_name = values.get("image_model", "").strip()
        if not model_name:
            await _send_ephemeral(interaction, "❌ Image generation model name cannot be empty.")
            return
        self.bot.image_gen_daily_limit = limit
        self.bot.gemini_image_model = model_name
        self.bot.save_settings()
        lim_note = "`0` (disabled)" if limit == 0 else f"`{limit}/user/day`"
        await self._refresh_view(
            interaction,
            status=f"✅ Image settings saved: Model `{model_name}`, Limit {lim_note}.",
        )

    # --- Video & Audio callbacks ---

    async def _on_video_mode_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_video_mode")
        if not vals:
            await self._refresh_view(interaction)
            return
        selected = normalize_video_mode(str(vals[0]))
        self.bot.video_processing_mode = selected
        self.bot.save_settings()
        msg = f"✅ Video mode updated to **{format_video_mode(selected)}** (`{selected}`)."
        eff = _get_effective_media_model(self.bot)
        if selected == VIDEO_MODE_AGENTIC and not model_supports_agentic_video(eff):
            msg += (
                f" ⚠️ Effective media model `{eff}` does not support Agentic Video — "
                "users will be prompted to use **Transcript Only** or **Audio Only**."
            )
        await self._refresh_view(interaction, status=msg)

    async def _on_video_model_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_video_model")
        if not vals:
            await self._refresh_view(interaction)
            return
        chosen = str(vals[0]).strip()
        if chosen.lower() in ("default", "auto", "clear", "none"):
            self.bot.gemini_video_model = None
            self.bot.save_settings()
            eff = _get_effective_media_model(self.bot)
            await self._refresh_view(
                interaction,
                status=f"✅ Dedicated media model cleared — now following `/model` (`{eff}`).",
            )
            return
        self.bot.gemini_video_model = chosen
        self.bot.save_settings()
        msg = f"✅ Dedicated audio/video model set to **`{chosen}`**."
        if normalize_video_mode(getattr(self.bot, "video_processing_mode", VIDEO_MODE_AGENTIC)) == VIDEO_MODE_AGENTIC and not model_supports_agentic_video(chosen):
            msg += f" ⚠️ `{chosen}` does not support Agentic Video Mode."
        await self._refresh_view(interaction, status=msg)

    async def _on_video_role_select(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        vals = self._get_select_values(interaction, "settings_video_role_select")
        if not vals:
            await self._refresh_view(interaction)
            return
        role = vals[0]
        role_id = getattr(role, "id", None)
        role_name = getattr(role, "name", None)
        if role_id is None and self.guild is not None and hasattr(self.guild, "get_role"):
            try:
                resolved = self.guild.get_role(int(role))
                if resolved is not None:
                    role_id = resolved.id
                    role_name = resolved.name
            except Exception:
                pass
        if role_id is None:
            await _send_ephemeral(interaction, "❌ Could not resolve the selected role.")
            return
        self.bot.video_role_id = int(role_id)
        self.bot.video_role_name = str(role_name or role_id)
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=f"✅ Audio/video processing restricted to **@{self.bot.video_role_name}** (and Administrators).",
        )

    async def _on_clear_video_role(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        self.bot.video_role_id = None
        self.bot.video_role_name = None
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status="✅ Audio/video role restriction cleared — now open to **Everyone**.",
        )

    async def _on_open_video_duration_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Edit Max Media Durations",
            custom_id="settings_modal_video_durations",
            fields_spec=[
                {
                    "key": "local_seconds",
                    "label": "Local Video Max Seconds (10 - 3600)",
                    "default": str(getattr(self.bot, "video_local_max_duration", 180)),
                    "placeholder": "180",
                    "max_length": 10,
                },
                {
                    "key": "external_seconds",
                    "label": "YouTube Video Max Seconds (10 - 7200)",
                    "default": str(getattr(self.bot, "video_external_max_duration", 600)),
                    "placeholder": "600",
                    "max_length": 10,
                },
                {
                    "key": "audio_seconds",
                    "label": "Audio Clip Max Seconds (10 - 3600)",
                    "default": str(getattr(self.bot, "audio_max_duration", 600)),
                    "placeholder": "600",
                    "max_length": 10,
                },
            ],
            submit_handler=self._submit_video_durations,
        )
        await self._open_modal(interaction, modal)

    async def _submit_video_durations(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        try:
            local_s = int(values.get("local_seconds", "").strip())
            ext_s = int(values.get("external_seconds", "").strip())
            aud_s = int(values.get("audio_seconds", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ All duration values must be whole integers in seconds.")
            return
        if local_s < 10 or local_s > 3600:
            await _send_ephemeral(interaction, "❌ Local video max duration must be between `10` and `3600` seconds.")
            return
        if ext_s < 10 or ext_s > 7200:
            await _send_ephemeral(interaction, "❌ YouTube video max duration must be between `10` and `7200` seconds.")
            return
        if aud_s < 10 or aud_s > 3600:
            await _send_ephemeral(interaction, "❌ Audio clip max duration must be between `10` and `3600` seconds.")
            return
        self.bot.video_local_max_duration = local_s
        self.bot.video_external_max_duration = ext_s
        self.bot.audio_max_duration = aud_s
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=(
                f"✅ Max durations saved: Local `{format_duration(local_s)}`, "
                f"YouTube `{format_duration(ext_s)}`, Audio `{format_duration(aud_s)}`."
            ),
        )

    async def _on_open_custom_video_model_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        curr = getattr(self.bot, "gemini_video_model", None) or "default"
        modal = _BaseSettingsModal(
            title="Set Dedicated Audio/Video Model",
            custom_id="settings_modal_video_model",
            fields_spec=[
                {
                    "key": "video_model",
                    "label": "Media Model ('default' follows /model)",
                    "default": str(curr),
                    "placeholder": "default or gemini-3.5-flash-lite",
                    "max_length": 100,
                }
            ],
            submit_handler=self._submit_custom_video_model,
        )
        await self._open_modal(interaction, modal)

    async def _submit_custom_video_model(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        clean = values.get("video_model", "").strip()
        if not clean:
            await _send_ephemeral(interaction, "❌ Model name cannot be empty (enter `default` to follow `/model`).")
            return
        if clean.lower() in ("default", "auto", "clear", "none"):
            self.bot.gemini_video_model = None
            self.bot.save_settings()
            eff = _get_effective_media_model(self.bot)
            await self._refresh_view(
                interaction,
                status=f"✅ Dedicated media model cleared — now following `/model` (`{eff}`).",
            )
            return
        self.bot.gemini_video_model = clean
        self.bot.save_settings()
        msg = f"✅ Dedicated audio/video model set to **`{clean}`**."
        if normalize_video_mode(getattr(self.bot, "video_processing_mode", VIDEO_MODE_AGENTIC)) == VIDEO_MODE_AGENTIC and not model_supports_agentic_video(clean):
            msg += f" ⚠️ `{clean}` does not support Agentic Video Mode."
        await self._refresh_view(interaction, status=msg)

    async def _on_open_youtube_api_key_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Set YouTube Data API v3 Key",
            custom_id="settings_modal_youtube_api_key",
            fields_spec=[
                {
                    "key": "youtube_api_key",
                    "label": "API Key (type 'clear' to remove)",
                    "default": "",
                    "placeholder": "AIza... or 'clear'",
                    "max_length": 200,
                }
            ],
            submit_handler=self._submit_youtube_api_key,
        )
        await self._open_modal(interaction, modal)

    async def _submit_youtube_api_key(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        raw_val = values.get("youtube_api_key", "").strip()
        if raw_val.lower() in ("clear", "none", "off", "remove", "delete"):
            self.bot.youtube_api_key = ""
            self.bot.save_settings()
            await self._refresh_view(
                interaction,
                status="✅ YouTube Data API v3 key cleared from settings.json.",
            )
            return
        if not raw_val or any(ch.isspace() for ch in raw_val):
            await _send_ephemeral(interaction, "❌ Invalid API key (cannot be blank or contain spaces).")
            return
        self.bot.youtube_api_key = raw_val
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status="✅ YouTube Data API v3 key saved to settings.json (hidden for security).",
        )

    # --- Limits, Cache & Budget callbacks ---

    async def _on_open_video_limits_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Edit A/V Limits & Cooldown",
            custom_id="settings_modal_video_limits",
            fields_spec=[
                {
                    "key": "video_daily",
                    "label": "Video Daily Limit per User (0 - 100)",
                    "default": str(getattr(self.bot, "video_daily_limit", 5)),
                    "placeholder": "5 (0 disables)",
                    "max_length": 10,
                },
                {
                    "key": "audio_daily",
                    "label": "Audio Daily Limit per User (0 - 200)",
                    "default": str(getattr(self.bot, "audio_daily_limit", 15)),
                    "placeholder": "15 (0 disables)",
                    "max_length": 10,
                },
                {
                    "key": "cooldown_seconds",
                    "label": "Media Cooldown Seconds (0 - 3600)",
                    "default": str(getattr(self.bot, "video_cooldown_seconds", 60)),
                    "placeholder": "60 (0 disables)",
                    "max_length": 10,
                },
            ],
            submit_handler=self._submit_video_limits,
        )
        await self._open_modal(interaction, modal)

    async def _submit_video_limits(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        try:
            v_lim = int(values.get("video_daily", "").strip())
            a_lim = int(values.get("audio_daily", "").strip())
            cd = int(values.get("cooldown_seconds", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Daily limits and cooldown must be whole integers.")
            return
        if v_lim < 0 or v_lim > 100:
            await _send_ephemeral(interaction, "❌ Video daily limit must be between `0` and `100`.")
            return
        if a_lim < 0 or a_lim > 200:
            await _send_ephemeral(interaction, "❌ Audio daily limit must be between `0` and `200`.")
            return
        if cd < 0 or cd > 3600:
            await _send_ephemeral(interaction, "❌ Media cooldown must be between `0` and `3600` seconds.")
            return
        self.bot.video_daily_limit = v_lim
        self.bot.audio_daily_limit = a_lim
        self.bot.video_cooldown_seconds = cd
        self.bot.save_settings()
        await self._refresh_view(
            interaction,
            status=f"✅ Limits saved: Video `{v_lim}/day`, Audio `{a_lim}/day`, Cooldown `{cd}s`.",
        )

    async def _on_open_budget_modal(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        modal = _BaseSettingsModal(
            title="Edit API Spend Budgets (USD)",
            custom_id="settings_modal_budgets",
            fields_spec=[
                {
                    "key": "daily_usd",
                    "label": "Daily Budget USD (0 - 1000; 0 disables)",
                    "default": str(getattr(self.bot, "daily_budget_usd", 0.0)),
                    "placeholder": "0.0",
                    "max_length": 16,
                },
                {
                    "key": "monthly_usd",
                    "label": "Monthly Budget USD (0 - 10000; 0 disables)",
                    "default": str(getattr(self.bot, "monthly_budget_usd", 0.0)),
                    "placeholder": "0.0",
                    "max_length": 16,
                },
            ],
            submit_handler=self._submit_budgets,
        )
        await self._open_modal(interaction, modal)

    async def _submit_budgets(self, interaction: Any, values: Dict[str, str]) -> None:
        if not await self._require_admin(interaction):
            return
        try:
            daily = float(values.get("daily_usd", "").strip())
            monthly = float(values.get("monthly_usd", "").strip())
        except ValueError:
            await _send_ephemeral(interaction, "❌ Budget caps must be numeric USD values.")
            return
        if daily < 0.0 or daily > 1000.0:
            await _send_ephemeral(interaction, "❌ Daily budget must be between `0` and `1000` USD.")
            return
        if monthly < 0.0 or monthly > 10000.0:
            await _send_ephemeral(interaction, "❌ Monthly budget must be between `0` and `10000` USD.")
            return
        self.bot.daily_budget_usd = float(daily)
        self.bot.monthly_budget_usd = float(monthly)
        self.bot.save_settings()
        daily_lbl = format_usd(daily) if daily > 0 else "unlimited"
        monthly_lbl = format_usd(monthly) if monthly > 0 else "unlimited"
        await self._refresh_view(
            interaction,
            status=f"✅ Spend budgets saved: Daily `{daily_lbl}`, Monthly `{monthly_lbl}`.",
        )

    async def _on_clear_media_cache(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        removed = self.bot.clear_media_cache()
        await self._refresh_view(
            interaction,
            status=f"✅ Cleared **{removed}** cached media summary {'entry' if removed == 1 else 'entries'}.",
        )

    async def _on_reset_spend(self, interaction: Any) -> None:
        if not await self._require_admin(interaction):
            return
        self.bot.reset_spend_usage("all")
        await self._refresh_view(
            interaction,
            status="✅ Daily and monthly tracked spend counters reset to `$0.00`.",
        )
