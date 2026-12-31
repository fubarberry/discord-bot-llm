# test_audio_video_support.py
import asyncio
import base64
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
import wave
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch


# Install lightweight stdlib-only stubs for optional third-party packages if not installed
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

    class _FakeButtonStyle:
        primary = "primary"
        secondary = "secondary"
        danger = "danger"

    class _FakeButton:
        def __init__(self, label="", style=None, custom_id=None, disabled=False):
            self.label = label
            self.style = style
            self.custom_id = custom_id
            self.disabled = disabled
            self.callback = None

    class _FakeView:
        def __init__(self, timeout=180.0):
            self.timeout = timeout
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
    discord_mod.Embed = _FakeEmbed
    discord_mod.Message = _FakeMessage
    discord_mod.Interaction = object
    discord_mod.Role = object
    discord_mod.Attachment = object
    discord_mod.Asset = object
    discord_mod.Thread = object
    discord_mod.Webhook = object
    discord_mod.File = lambda fp, filename="file": SimpleNamespace(fp=fp, filename=filename)
    discord_mod.NotFound = type("NotFound", (Exception,), {})
    discord_mod.Forbidden = type("Forbidden", (Exception,), {})
    discord_mod.HTTPException = type("HTTPException", (Exception,), {})

    ui_mod.View = _FakeView
    ui_mod.Button = _FakeButton
    discord_mod.ui = ui_mod

    app_commands_mod.command = _command
    app_commands_mod.describe = _passthrough
    app_commands_mod.choices = _passthrough
    app_commands_mod.default_permissions = _default_permissions
    app_commands_mod.Choice = _FakeChoice

    commands_mod.Bot = _FakeBot
    ext_mod.commands = commands_mod
    discord_mod.ext = ext_mod
    discord_mod.app_commands = app_commands_mod

    sys.modules["discord"] = discord_mod
    sys.modules["discord.ext"] = ext_mod
    sys.modules["discord.ext.commands"] = commands_mod
    sys.modules["discord.app_commands"] = app_commands_mod
    sys.modules["discord.ui"] = ui_mod

if "aiohttp" not in sys.modules:
    aiohttp_mod = types.ModuleType("aiohttp")

    class _FakeClientTimeout:
        def __init__(self, total=None):
            self.total = total

    aiohttp_mod.ClientTimeout = _FakeClientTimeout
    aiohttp_mod.ClientSession = MagicMock
    sys.modules["aiohttp"] = aiohttp_mod

if "dotenv" not in sys.modules:
    dotenv_mod = types.ModuleType("dotenv")
    dotenv_mod.load_dotenv = lambda *args, **kwargs: None
    sys.modules["dotenv"] = dotenv_mod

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

if "PIL" not in sys.modules:
    pil_mod = types.ModuleType("PIL")
    pil_img = types.ModuleType("PIL.Image")
    pil_img.Image = object
    pil_mod.Image = pil_img
    sys.modules["PIL"] = pil_mod
    sys.modules["PIL.Image"] = pil_img

if "ddgs" not in sys.modules:
    ddgs_mod = types.ModuleType("ddgs")
    ddgs_mod.DDGS = MagicMock
    sys.modules["ddgs"] = ddgs_mod

if "bs4" not in sys.modules:
    bs4_mod = types.ModuleType("bs4")
    bs4_mod.BeautifulSoup = MagicMock
    sys.modules["bs4"] = bs4_mod

import media_utils
import pricing
import decision_agent
import llm_client_gemini
import llm_client
import search_agent
import bot as bot_mod


def _make_mp4_mvhd_v0(timescale: int, duration: int) -> bytes:
    mvhd_body = struct.pack(">BBBBIII", 0, 0, 0, 0, 0, 0, timescale) + struct.pack(">I", duration) + b"\x00" * 80
    mvhd_box = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov_box = struct.pack(">I4s", 8 + len(mvhd_box), b"moov") + mvhd_box
    ftyp_box = struct.pack(">I4s", 16, b"ftyp") + b"isom\x00\x00\x02\x00"
    return ftyp_box + moov_box


def _make_mp4_mvhd_v1(timescale: int, duration: int) -> bytes:
    mvhd_body = struct.pack(">BBBBQQIQ", 1, 0, 0, 0, 0, 0, timescale, duration) + b"\x00" * 80
    mvhd_box = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov_box = struct.pack(">I4s", 8 + len(mvhd_box), b"moov") + mvhd_box
    return moov_box


def _make_webm(timestamp_scale: int, duration: float) -> bytes:
    ts_data = timestamp_scale.to_bytes(4, "big")
    ts_elem = b"\x2A\xD7\xB1" + bytes([0x80 | len(ts_data)]) + ts_data
    dur_data = struct.pack(">d", duration)
    dur_elem = b"\x44\x89" + bytes([0x80 | len(dur_data)]) + dur_data
    info_body = ts_elem + dur_elem
    info_elem = b"\x15\x49\xA9\x66" + bytes([0x80 | len(info_body)]) + info_body
    seg_elem = b"\x18\x53\x80\x67" + bytes([0x80 | len(info_body) + 5]) + info_elem
    ebml_hdr = b"\x1A\x45\xDF\xA3\x81\x00"
    return ebml_hdr + seg_elem


def _make_avi(microsec_per_frame: int, total_frames: int) -> bytes:
    avih_body = struct.pack("<IIII", microsec_per_frame, 0, 0, 0) + struct.pack("<I", total_frames) + b"\x00" * 36
    avih_chunk = b"avih" + struct.pack("<I", len(avih_body)) + avih_body
    hdrl_list = b"LIST" + struct.pack("<I", 4 + len(avih_chunk)) + b"hdrl" + avih_chunk
    return b"RIFF" + struct.pack("<I", 4 + len(hdrl_list)) + b"AVI " + hdrl_list


def _make_wav(duration_sec: float, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * rate))
    return buf.getvalue()


def _make_flac(sample_rate: int, total_samples: int) -> bytes:
    # STREAMINFO block (34 bytes): min/max block(4), min/max frame(6),
    # then 64-bit packed: sample_rate(20), channels-1(3), bps-1(5), total_samples(36)
    packed = (sample_rate << 44) | (0 << 41) | (15 << 36) | total_samples
    streaminfo = b"\x00" * 10 + struct.pack(">Q", packed) + b"\x00" * 16
    hdr = bytes([0x80 | 0]) + (34).to_bytes(3, "big")
    return b"fLaC" + hdr + streaminfo


def _make_ogg_opus(pre_skip: int, granule_pos: int) -> bytes:
    opus_head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, pre_skip, 48000, 0, 0)
    page1 = b"OggS\x00\x02" + struct.pack("<QIIIB", 0, 1, 0, 0, 1) + bytes([len(opus_head)]) + opus_head
    page2 = b"OggS\x00\x04" + struct.pack("<QIIIB", granule_pos, 1, 1, 0, 1) + b"\x01\x00"
    return page1 + page2


def _make_mp3_cbr(bitrate_kbps_idx: int = 9, num_bytes: int = 160000) -> bytes:
    # MPEG1 Layer3, 128kbps (idx=9), 44100Hz (idx=0)
    id3 = b"ID3\x03\x00\x00\x00\x00\x00\x0A" + b"\x00" * 10
    frame_hdr = bytes([0xFF, 0xFB, (bitrate_kbps_idx << 4) | 0x00, 0x00])
    return id3 + frame_hdr + b"\x00" * (num_bytes - len(frame_hdr))


class _FakeAsyncResponse:
    def __init__(self, status=200, text_body="", headers=None, lines=None, chunks=None, raw_chunks=None):
        self.status = status
        self._text_body = text_body
        self.headers = headers or {}
        self._lines = list(lines or [])
        self._chunks = list(chunks or ([text_body.encode("utf-8")] if text_body else []))
        self._raw_chunks = list(raw_chunks) if raw_chunks is not None else None
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def text(self, *args, **kwargs):
        return self._text_body

    async def json(self):
        return json.loads(self._text_body)

    async def readline(self):
        if not self._lines:
            return b""
        return self._lines.pop(0)

    async def readany(self):
        if self._raw_chunks is not None:
            if not self._raw_chunks:
                return b""
            return self._raw_chunks.pop(0)
        if not self._lines:
            return b""
        return self._lines.pop(0)

    def iter_chunked(self, size):
        async def _gen():
            for ch in self._chunks:
                yield ch
        return _gen()


class _FakeClientSession:
    def __init__(self, handler):
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def post(self, url, headers=None, json=None, data=None, **kwargs):
        return self._handler("POST", url, headers=headers, json_body=json, data=data)

    def put(self, url, headers=None, json=None, data=None, **kwargs):
        return self._handler("PUT", url, headers=headers, json_body=json, data=data)

    def get(self, url, headers=None, cookies=None, **kwargs):
        return self._handler("GET", url, headers=headers, cookies=cookies)

    def delete(self, url, headers=None, **kwargs):
        return self._handler("DELETE", url, headers=headers)


def _make_interaction(user_id=101, is_admin=False, roles=None, guild_roles=None):
    resp = SimpleNamespace(
        _done=False,
        send_message=AsyncMock(),
        defer=AsyncMock(),
        is_done=lambda: resp._done,
    )
    async def _mark_send(*args, **kwargs):
        resp._done = True
    async def _mark_defer(*args, **kwargs):
        resp._done = True
    resp.send_message.side_effect = _mark_send
    resp.defer.side_effect = _mark_defer
    user = SimpleNamespace(
        id=user_id,
        name=f"User{user_id}",
        guild_permissions=SimpleNamespace(administrator=is_admin),
        roles=list(roles or []),
    )
    role_map = {r.id: r for r in (guild_roles or []) if hasattr(r, "id")}
    return SimpleNamespace(
        user=user,
        guild=SimpleNamespace(id=1, get_role=lambda rid: role_map.get(rid)),
        channel_id=55,
        response=resp,
        followup=SimpleNamespace(send=AsyncMock()),
    )


def _make_bot(tmp_dir: str) -> bot_mod.LLMBot:
    b = bot_mod.LLMBot()
    b.llm_provider = "GEMINI"
    b.gemini_model = "gemini-4-hydrogen"
    b.gemini_video_model = None
    b.gemini_fallback_model = "gemini-2.5-flash-lite"
    b.gemini_decision_model = "gemini-decision-1"
    b.video_processing_mode = media_utils.VIDEO_MODE_AGENTIC
    b.video_local_max_duration = 180
    b.video_external_max_duration = 600
    b.audio_max_duration = 600
    b.video_daily_limit = 5
    b.audio_daily_limit = 15
    b.video_cooldown_seconds = 0
    b.video_role_id = None
    b.video_role_name = None
    b.daily_budget_usd = 0.0
    b.monthly_budget_usd = 0.0
    b.long_response_file_threshold = 4000
    b.media_usage_file = os.path.join(tmp_dir, "media_usage.json")
    b._media_usage = {}
    b.media_cache_file = os.path.join(tmp_dir, "media_cache.json")
    b.media_cache_ttl = media_utils.DEFAULT_MEDIA_CACHE_TTL_SECONDS
    b._media_cache = {}
    b.spend_usage_file = os.path.join(tmp_dir, "spend_usage.json")
    b._spend_usage = {"daily": {}, "monthly": {}}
    b._last_media_request_ts = {}
    b._active_media_users = set()
    b._processed_media_history = {}
    b.message_history = {}
    b._user = SimpleNamespace(id=999, name="TestBot", display_name="TestBot", display_avatar=None)
    b.send_via_webhook = AsyncMock(return_value=False)
    b.save_settings = MagicMock()
    return b


def _make_discord_message(
    msg_id: int,
    content: str,
    author_id: int = 101,
    channel=None,
    attachments=None,
    embeds=None,
    reference=None,
    bot_user_id: int = 999,
    bot_user=None,
    mentions=None,
    is_admin: bool = False,
    roles=None,
    guild_roles=None,
):
    ch = channel or SimpleNamespace(id=55, send=AsyncMock(), fetch_message=AsyncMock())
    status_msg = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock())
    if mentions is None:
        mentions = [bot_user] if bot_user is not None else [SimpleNamespace(id=bot_user_id)]
    role_map = {r.id: r for r in (guild_roles or []) if hasattr(r, "id")}
    msg = SimpleNamespace(
        id=msg_id,
        content=f"<@{bot_user_id}> {content}".strip(),
        author=SimpleNamespace(
            id=author_id,
            name=f"User{author_id}",
            guild_permissions=SimpleNamespace(administrator=is_admin),
            roles=list(roles or []),
        ),
        channel=ch,
        guild=SimpleNamespace(id=1, get_role=lambda rid: role_map.get(rid)),
        mentions=list(mentions),
        role_mentions=[],
        attachments=list(attachments or []),
        embeds=list(embeds or []),
        reference=reference,
        webhook_id=None,
        flags=SimpleNamespace(suppress_embeds=False),
        reply=AsyncMock(return_value=status_msg),
    )
    if channel is None:
        ch.fetch_message = AsyncMock(return_value=msg)
    msg._status_msg = status_msg
    return msg


class TestMediaUtils(unittest.TestCase):
    def test_youtube_id_and_canonicalization(self):
        cases = [
            ("https://www.youtube.com/watch?v=9hE5-98ZeCg", "9hE5-98ZeCg"),
            ("https://youtu.be/9hE5-98ZeCg?t=42", "9hE5-98ZeCg"),
            ("https://youtube.com/shorts/9hE5-98ZeCg", "9hE5-98ZeCg"),
            ("https://www.youtube.com/embed/9hE5-98ZeCg", "9hE5-98ZeCg"),
            ("https://m.youtube.com/live/9hE5-98ZeCg", "9hE5-98ZeCg"),
            ("https://music.youtube.com/watch?v=9hE5-98ZeCg&list=PL1", "9hE5-98ZeCg"),
            ("https://www.youtube.com/v/9hE5-98ZeCg", "9hE5-98ZeCg"),
            ("https://www.youtube.com/watch?v=short", None),
            ("https://example.com/watch?v=9hE5-98ZeCg", None),
        ]
        for url, expected in cases:
            self.assertEqual(media_utils.extract_youtube_video_id(url), expected, msg=url)
            if expected:
                self.assertTrue(media_utils.is_youtube_url(url))
                self.assertEqual(
                    media_utils.canonicalize_youtube_url(url),
                    f"https://www.youtube.com/watch?v={expected}",
                )
            else:
                self.assertFalse(media_utils.is_youtube_url(url))

    def test_pure_python_duration_parsers(self):
        self.assertAlmostEqual(media_utils.probe_mp4_duration(_make_mp4_mvhd_v0(1000, 45000)), 45.0, places=2)
        self.assertAlmostEqual(media_utils.probe_mp4_duration(_make_mp4_mvhd_v1(1000, 125000)), 125.0, places=2)
        self.assertAlmostEqual(media_utils.probe_webm_duration(_make_webm(1_000_000, 90000.0)), 90.0, places=2)
        self.assertAlmostEqual(media_utils.probe_avi_duration(_make_avi(33333, 300)), 10.0, places=1)
        self.assertAlmostEqual(media_utils.probe_wav_duration(_make_wav(2.5)), 2.5, places=2)
        self.assertAlmostEqual(media_utils.probe_flac_duration(_make_flac(44100, 44100 * 12)), 12.0, places=2)
        self.assertAlmostEqual(media_utils.probe_ogg_duration(_make_ogg_opus(312, 312 + 48000 * 8)), 8.0, places=2)
        # 160,000 bytes at 128 kbps = 10s
        self.assertAlmostEqual(media_utils.probe_mp3_duration(_make_mp3_cbr(9, 160000)), 10.0, delta=0.5)

    def test_attachment_and_url_classification(self):
        vid_att = SimpleNamespace(content_type="video/mp4", filename="clip.mp4")
        aud_att = SimpleNamespace(content_type="audio/ogg", filename="voice-message.ogg")
        img_att = SimpleNamespace(content_type="image/png", filename="pic.png")
        self.assertTrue(media_utils.is_video_attachment(vid_att))
        self.assertFalse(media_utils.is_audio_attachment(vid_att))
        self.assertTrue(media_utils.is_audio_attachment(aud_att))
        self.assertFalse(media_utils.is_video_attachment(img_att))
        self.assertTrue(media_utils.is_direct_video_url("https://cdn.example.com/demo.mp4?token=1"))
        self.assertTrue(media_utils.is_direct_audio_url("https://cdn.example.com/note.mp3"))
        self.assertFalse(media_utils.is_direct_video_url("https://example.com/page.html"))

    def test_youtube_metadata_probe_scenarios(self):
        scenarios = [
            (
                "normal",
                '<script>var ytInitialPlayerResponse = {"videoDetails":{"lengthSeconds":"125","title":"Clip","isLive":false,"isLiveContent":false},"playabilityStatus":{"status":"OK"}};</script>',
                {"duration_seconds": 125.0, "is_live": False, "is_private_or_unavailable": False, "title": "Clip"},
            ),
            (
                "past_vod_livestream",
                '<script>var ytInitialPlayerResponse = {"videoDetails":{"lengthSeconds":"300","title":"Old Stream","isLive":false,"isLiveContent":true},"playabilityStatus":{"status":"OK"}};</script>',
                {"duration_seconds": 300.0, "is_live": False, "is_private_or_unavailable": False, "title": "Old Stream"},
            ),
            (
                "active_live",
                '<script>var ytInitialPlayerResponse = {"videoDetails":{"lengthSeconds":"0","title":"Live Now","isLive":true,"isLiveContent":true},"playabilityStatus":{"status":"OK"}};</script>',
                {"is_live": True, "is_private_or_unavailable": False},
            ),
            (
                "private",
                '<script>var ytInitialPlayerResponse = {"playabilityStatus":{"status":"LOGIN_REQUIRED","reason":"Private video"}};</script>',
                {"is_private_or_unavailable": True},
            ),
            (
                "unknown_duration",
                "<html><title>Something</title></html>",
                {"duration_seconds": None, "is_private_or_unavailable": False},
            ),
        ]
        for label, html, expected in scenarios:
            def _make_handler(body):
                def _handler(method, url, **kwargs):
                    return _FakeAsyncResponse(status=200, text_body=body)
                return _handler

            fake_aio = SimpleNamespace(
                ClientTimeout=lambda total=None: SimpleNamespace(total=total),
                ClientSession=lambda *args, **kwargs: _FakeClientSession(_make_handler(html)),
            )
            with patch.dict(os.environ, {"YOUTUBE_API_KEY": ""}, clear=False), \
                 patch.object(media_utils, "aiohttp", fake_aio):
                res = asyncio.run(media_utils.probe_youtube_metadata("https://www.youtube.com/watch?v=9hE5-98ZeCg"))
            for k, v in expected.items():
                self.assertEqual(res.get(k), v, msg=f"{label}:{k}")

    def test_zero_subprocess_probe_and_file_caps(self):
        self.assertFalse(hasattr(media_utils, "shutil"))
        self.assertFalse(hasattr(media_utils, "tempfile"))
        self.assertFalse(hasattr(media_utils, "extract_audio_from_video_bytes"))
        self.assertFalse(hasattr(media_utils, "probe_media_duration_ffprobe"))
        self.assertEqual(media_utils.MAX_VIDEO_FILE_SIZE, 25 * 1024 * 1024)
        self.assertEqual(media_utils.MAX_AUDIO_FILE_SIZE, 20 * 1024 * 1024)
        self.assertEqual(media_utils.MAX_GLOBAL_CONCURRENT_MEDIA, 2)

        with patch.object(asyncio, "create_subprocess_exec", side_effect=AssertionError("subprocess forbidden")):
            dur_hint = asyncio.run(media_utils.probe_local_media_duration(b"junk", filename="clip.mp4", attachment_duration=42.5))
            self.assertEqual(dur_hint, 42.5)
            dur_mp4 = asyncio.run(media_utils.probe_local_media_duration(_make_mp4_mvhd_v0(1000, 15000), filename="clip.mp4"))
            self.assertAlmostEqual(dur_mp4, 15.0, places=2)

    def test_parse_timestamp_clip(self):
        # Explicit ranges
        self.assertEqual(media_utils.parse_timestamp_clip("summarize 12:00-14:30", total_duration=2700), (720, 870))
        self.assertEqual(media_utils.parse_timestamp_clip("from 1:00 to 2:30", total_duration=600), (60, 150))
        self.assertEqual(media_utils.parse_timestamp_clip("between 1h02m and 1h05m", total_duration=7200), (3720, 3900))
        # Relative edges
        self.assertEqual(media_utils.parse_timestamp_clip("first 2 minutes please", total_duration=600), (0, 120))
        self.assertEqual(media_utils.parse_timestamp_clip("last 90 seconds", total_duration=600), (510, 600))
        # Single contextual timestamps (default radius 60s)
        self.assertEqual(media_utils.parse_timestamp_clip("what happens at 12:30?", total_duration=2700), (690, 810))
        self.assertEqual(media_utils.parse_timestamp_clip("around 2m30s mark", total_duration=600), (90, 210))
        self.assertEqual(media_utils.parse_timestamp_clip("check the 05:10 mark", total_duration=600), (250, 370))
        # URLs and AM/PM clock times ignored
        self.assertIsNone(media_utils.parse_timestamp_clip("https://youtu.be/9hE5-98ZeCg?t=12:30", total_duration=2700))
        self.assertIsNone(media_utils.parse_timestamp_clip("meet from 10:00 am to 11:00 am", total_duration=2700))
        self.assertIsNone(media_utils.parse_timestamp_clip("streamed at 9:30 pm", total_duration=2700))
        # Out-of-range start rejected; end clamped; full-video range returns None
        self.assertIsNone(media_utils.parse_timestamp_clip("at 50:00", total_duration=1200))
        self.assertEqual(media_utils.parse_timestamp_clip("19:30-25:00", total_duration=1200), (1170, 1200))
        self.assertIsNone(media_utils.parse_timestamp_clip("0:00-10:00", total_duration=600))
        self.assertIsNone(media_utils.parse_timestamp_clip("first 15 minutes", total_duration=600))


class TestPricingAudioVideo(unittest.TestCase):
    def test_unified_and_separate_audio_rates_and_no_double_count(self):
        # Unified rate: gemini-3.5-flash-lite ($0.30/1M in, $1.50/1M out)
        usage_unified = {
            "promptTokenCount": 5000,
            "candidatesTokenCount": 200,
            "thoughtsTokenCount": 300,
            "toolUsePromptTokenCount": 1000,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 1000},
                {"modality": "VIDEO", "tokenCount": 4000},
            ],
            "toolUsePromptTokensDetails": [
                {"modality": "AUDIO", "tokenCount": 400},
                {"modality": "VIDEO", "tokenCount": 600},
            ],
        }
        norm = pricing.extract_usage_from_gemini_response({"usageMetadata": usage_unified})
        self.assertEqual(norm["tool_use_prompt_tokens_by_modality"], {"AUDIO": 400, "VIDEO": 600})
        rec = pricing.build_api_call_record(
            stage="response",
            provider="GEMINI",
            model="gemini-3.5-flash-lite",
            usage=norm,
            input_video_count=1,
            video_processing_mode="agentic",
            media_duration_seconds=120.0,
        )
        summary = pricing.summarize_request_cost([rec], as_of_date=date(2026, 12, 1))
        inp = summary["input"]
        self.assertEqual(inp["video_tokens"], 4000)
        self.assertEqual(inp["text_tokens"], 1000)
        self.assertEqual(inp["tool_use_tokens"], 1000)
        # other_media_tokens mirrors audio+video for backwards compat, NOT double-counted in totals
        self.assertEqual(inp["other_media_tokens"], 4000)
        self.assertEqual(inp["total_tokens"], 1000 + 4000 + 1000)
        self.assertEqual(summary["total_tokens"], 6000 + 200 + 300)
        self.assertEqual(inp["video_processing_modes"], ["agentic"])
        self.assertEqual(inp["media_duration_seconds"], 120.0)

        # Separate audio rate: gemini-2.5-flash ($0.30/1M text, $1.00/1M audio)
        usage_sep = {
            "promptTokenCount": 2000,
            "candidatesTokenCount": 100,
            "toolUsePromptTokenCount": 1000,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 1000},
                {"modality": "AUDIO", "tokenCount": 1000},
            ],
            "toolUsePromptTokensDetails": [
                {"modality": "AUDIO", "tokenCount": 1000},
            ],
        }
        rec_sep = pricing.build_api_call_record(
            stage="response",
            provider="GEMINI",
            model="gemini-2.5-flash",
            usage=pricing.extract_usage_from_gemini_response({"usageMetadata": usage_sep}),
            input_audio_count=1,
        )
        cost = pricing.calculate_call_cost(rec_sep, as_of_date=date(2026, 12, 1))
        self.assertAlmostEqual(cost["input_text_cost"], 0.0003, places=8)
        self.assertAlmostEqual(cost["input_audio_cost"], 0.001, places=8)
        self.assertAlmostEqual(cost["tool_use_prompt_cost"], 0.001, places=8)


class TestGeminiVideoClient(unittest.TestCase):
    def test_model_supports_agentic_video_matrix(self):
        yes = [
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-4-neon",
            "gemini-helium",
            "gemini-5-flash",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "models/gemini-4-hydrogen",
        ]
        no = [
            "gemini-3.1-flash",
            "gemini-3-flash",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-1.5-pro",
            "gemini-nano-banana-3",
            "gemini-decision-1",
            "gemini-4-live",
            "gemini-4-live-translate",
            "gemini-transcribe-live-1",
            "gemini-embedding-2",
            "gemma-3-27b",
            "custom-unknown-model",
            "",
        ]
        for m in yes:
            self.assertTrue(llm_client_gemini.model_supports_agentic_video(m), msg=f"Expected True for {m}")
        for m in no:
            self.assertFalse(llm_client_gemini.model_supports_agentic_video(m), msg=f"Expected False for {m}")

    def test_build_video_part_invariants(self):
        # Agentic payload on supported model
        p_ag = llm_client_gemini._build_video_part(
            {"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True},
            media_utils.VIDEO_MODE_AGENTIC,
            "gemini-4-hydrogen",
        )
        self.assertEqual(p_ag["mediaProcessing"], "AGENTIC")
        self.assertEqual(p_ag["mediaResolution"], {"level": "MEDIA_RESOLUTION_LOW"})
        self.assertEqual(p_ag["fileData"]["mimeType"], "video/mp4")

        # Blank or semicolon-only mime_type falls back to video/mp4; codec suffix is stripped
        p_blank = llm_client_gemini._build_video_part(
            {"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True, "mime_type": " ; codecs=vp9"},
            media_utils.VIDEO_MODE_AGENTIC,
            "gemini-3.5-flash-lite",
        )
        self.assertEqual(p_blank["fileData"]["mimeType"], "video/mp4")

        p_webm = llm_client_gemini._build_video_part(
            {"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True, "mime_type": "video/webm; codecs=vp9"},
            media_utils.VIDEO_MODE_AGENTIC,
            "gemini-3.5-flash-lite",
        )
        self.assertEqual(p_webm["fileData"]["mimeType"], "video/webm")

        # Audio-only payload uses contentLayers=["AUDIO"] + endOffset
        p_ao = llm_client_gemini._build_video_part(
            {"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True, "max_duration_seconds": 300},
            media_utils.VIDEO_MODE_AUDIO_ONLY,
            "gemini-2.5-flash-lite",
        )
        self.assertEqual(p_ao["fileData"]["mimeType"], "video/mp4")
        self.assertEqual(
            p_ao["videoMetadata"],
            {"contentLayers": ["AUDIO"], "startOffset": "0s", "endOffset": "300s"},
        )

        # Audio-only with extracted_audio uses inlineData audio part
        p_ext = llm_client_gemini._build_video_part(
            {
                "data": b"video",
                "extracted_audio": {"data": b"mp3bytes", "mime_type": "audio/mp3"},
                "max_duration_seconds": 120,
            },
            media_utils.VIDEO_MODE_AUDIO_ONLY,
            "gemini-2.5-flash-lite",
        )
        self.assertEqual(p_ext["inlineData"]["mimeType"], "audio/mp3")
        self.assertEqual(p_ext["audioMetadata"], {"startOffset": "0s", "endOffset": "120s"})

        # Unsupported model in agentic mode raises
        with self.assertRaises(llm_client_gemini._AgenticVideoUnsupportedError):
            llm_client_gemini._build_video_part(
                {"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True},
                media_utils.VIDEO_MODE_AGENTIC,
                "gemini-2.5-flash-lite",
            )

        # Off mode refuses static video
        with self.assertRaises(ValueError):
            llm_client_gemini._build_video_part(
                {"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True},
                media_utils.VIDEO_MODE_OFF,
                "gemini-4-hydrogen",
            )

    def test_sse_request_order_and_usage_capture(self):
        captured_payloads = []
        sse_lines = [
            b'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}\n',
            (
                b'data: {"candidates":[{"content":{"parts":[{"text":"world!"}]}}],'
                b'"usageMetadata":{"promptTokenCount":1200,"candidatesTokenCount":10,'
                b'"thoughtsTokenCount":250,"toolUsePromptTokenCount":400,'
                b'"promptTokensDetails":[{"modality":"TEXT","tokenCount":200},{"modality":"VIDEO","tokenCount":1000}],'
                b'"toolUsePromptTokensDetails":[{"modality":"AUDIO","tokenCount":100},{"modality":"VIDEO","tokenCount":300}]}}\n'
            ),
            b"data: [DONE]\n",
        ]

        def _handler(method, url, headers=None, json_body=None, **kwargs):
            captured_payloads.append((url, json_body))
            return _FakeAsyncResponse(status=200, lines=sse_lines)

        fake_aio = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler),
        )
        meta = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio):
            out = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Be brief.",
                    model_name="gemini-4-hydrogen",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True, "duration_seconds": 60}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    metadata=meta,
                )
            )
        self.assertEqual(out, "Hello world!")
        self.assertEqual(len(captured_payloads), 1)
        parts = captured_payloads[0][1]["contents"][0]["parts"]
        # Media part MUST come BEFORE text prompt
        self.assertIn("fileData", parts[0])
        self.assertEqual(parts[0]["mediaProcessing"], "AGENTIC")
        self.assertEqual(parts[0]["mediaResolution"], {"level": "MEDIA_RESOLUTION_LOW"})
        self.assertEqual(parts[1], {"text": "Summarize"})
        self.assertEqual(meta["api_calls"][0]["usage"]["tool_use_prompt_tokens"], 400)
        self.assertEqual(meta["api_calls"][0]["video_processing_mode"], "agentic")

    def test_agentic_fallback_signals_and_never_degrades(self):
        # 1. Primary unsupported -> signals primary_unsupported BEFORE uploading files
        meta1 = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "upload_gemini_file", new_callable=AsyncMock) as mock_up:
            res1 = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-2.5-flash",
                    fallback_model="gemini-4-hydrogen",
                    videos=[{"data": b"x" * (15 * 1024 * 1024), "mime_type": "video/mp4"}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    metadata=meta1,
                )
            )
        mock_up.assert_not_called()
        self.assertEqual(meta1["agentic_fallback_required"]["stage"], "primary_unsupported")
        self.assertTrue(meta1["agentic_fallback_required"]["fallback_supports_agentic"])
        self.assertIn("Audio Only", res1)

        # 2. Primary 503 + non-agentic fallback -> signals fallback_unsupported WITHOUT calling fallback
        calls = []

        def _handler_503(method, url, **kwargs):
            calls.append(url)
            return _FakeAsyncResponse(status=503, text_body='{"error":{"status":"UNAVAILABLE","message":"overloaded"}}')

        fake_aio = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_503),
        )
        meta2 = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio):
            asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    fallback_model="gemini-2.5-flash-lite",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    max_retries=0,
                    metadata=meta2,
                )
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(meta2["agentic_fallback_required"]["stage"], "fallback_unsupported")

        # 3. Primary 503 + agentic fallback -> falls back cleanly
        fb_calls = []

        def _handler_fb_ok(method, url, **kwargs):
            fb_calls.append(url)
            if "gemini-4-hydrogen" in url:
                return _FakeAsyncResponse(status=503, text_body='{"error":{"status":"UNAVAILABLE","message":"busy"}}')
            return _FakeAsyncResponse(
                status=200,
                lines=[b'data: {"candidates":[{"content":{"parts":[{"text":"Fallback ok"}]}}]}\n', b"data: [DONE]\n"],
            )

        fake_aio_fb = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_fb_ok),
        )
        meta3 = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_fb):
            res3 = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    fallback_model="gemini-3.5-flash-lite",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    max_retries=0,
                    metadata=meta3,
                )
            )
        self.assertEqual(res3, "Fallback ok")
        self.assertTrue(meta3["fallback_used"])
        self.assertEqual(meta3["model"], "gemini-3.5-flash-lite")

        # 4. HTTP 400 rejecting mediaProcessing -> api_rejected_agentic (never strips mediaProcessing)
        def _handler_400_ag(method, url, **kwargs):
            return _FakeAsyncResponse(
                status=400,
                text_body='{"error":{"status":"INVALID_ARGUMENT","message":"mediaProcessing AGENTIC not supported"}}',
            )

        fake_aio_400 = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_400_ag),
        )
        meta4 = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_400):
            asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    max_retries=0,
                    metadata=meta4,
                )
            )
        self.assertEqual(meta4["agentic_fallback_required"]["stage"], "api_rejected_agentic")

        # 5. HTTP 400 rejecting contentLayers -> error, never degrades to static
        def _handler_400_ao(method, url, **kwargs):
            return _FakeAsyncResponse(
                status=400,
                text_body='{"error":{"status":"INVALID_ARGUMENT","message":"contentLayers not supported"}}',
            )

        fake_aio_ao = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_400_ao),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_ao):
            res5 = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-2.5-flash-lite",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AUDIO_ONLY,
                    max_retries=0,
                )
            )
        self.assertIn("Audio-Only Video Error", res5)

    def test_files_api_upload_and_cleanup_contract(self):
        uploaded_info = {
            "name": "files/temp123",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/temp123",
            "video_duration_seconds": 42.0,
        }
        # Kept alive in pending_gemini_files when agentic_fallback_required triggers
        meta_pending = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "upload_gemini_file", new=AsyncMock(return_value=uploaded_info)), \
             patch.object(llm_client_gemini, "delete_gemini_file", new=AsyncMock()) as mock_del, \
             patch.object(
                 llm_client_gemini,
                 "_execute_gemini_media_request",
                 new=AsyncMock(side_effect=llm_client_gemini._AgenticVideoUnsupportedError("no")),
             ):
            asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Hi",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    videos=[{"data": b"z" * (15 * 1024 * 1024), "mime_type": "video/mp4"}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    metadata=meta_pending,
                )
            )
        self.assertEqual(meta_pending["pending_gemini_files"], ["files/temp123"])
        mock_del.assert_not_called()

        # Deleted in finally on normal completion, and raw bytes freed immediately after upload
        vid_item = {"data": b"z" * (15 * 1024 * 1024), "mime_type": "video/mp4"}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "upload_gemini_file", new=AsyncMock(return_value=uploaded_info)), \
             patch.object(llm_client_gemini, "delete_gemini_file", new=AsyncMock()) as mock_del2, \
             patch.object(llm_client_gemini, "_execute_gemini_media_request", new=AsyncMock(return_value="Done")):
            res = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Hi",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    videos=[vid_item],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                )
            )
        self.assertEqual(res, "Done")
        self.assertNotIn("data", vid_item)
        mock_del2.assert_awaited_once_with("files/temp123", api_key="test-key")

    def test_transcript_only_and_clip_offsets(self):
        # Transcript-only part with clipping offsets
        p_tr = llm_client_gemini._build_video_part(
            {
                "uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg",
                "is_youtube": True,
                "max_duration_seconds": 600,
                "clip_start_seconds": 720,
                "clip_end_seconds": 840,
            },
            media_utils.VIDEO_MODE_TRANSCRIPT_ONLY,
            "gemini-2.5-flash-lite",
        )
        self.assertEqual(p_tr["fileData"]["mimeType"], "video/mp4")
        self.assertEqual(
            p_tr["videoMetadata"],
            {"contentLayers": ["TRANSCRIPT"], "startOffset": "720s", "endOffset": "840s"},
        )

        # Standalone audio part with clipping offsets
        p_aud = llm_client_gemini._build_audio_part(
            {
                "data": b"ID3audio",
                "mime_type": "audio/mp3",
                "max_duration_seconds": 600,
                "clip_start_seconds": 60,
                "clip_end_seconds": 180,
            }
        )
        self.assertEqual(p_aud["audioMetadata"], {"startOffset": "60s", "endOffset": "180s"})

        # HTTP 400 rejecting contentLayers in transcript_only fails safely (never degrades to static)
        def _handler_400_tr(method, url, **kwargs):
            return _FakeAsyncResponse(
                status=400,
                text_body='{"error":{"status":"INVALID_ARGUMENT","message":"contentLayers TRANSCRIPT not supported"}}',
            )

        fake_aio_tr = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_400_tr),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_tr):
            res_tr = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-2.5-flash-lite",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_TRANSCRIPT_ONLY,
                    max_retries=0,
                )
            )
        self.assertIn("Transcript-Only Video Error", res_tr)

    def test_sse_large_thought_signature_line_over_512kb(self):
        big_sig = "A" * (700 * 1024)
        event1 = json.dumps({
            "candidates": [{
                "content": {
                    "parts": [
                        {"thoughtSignature": big_sig},
                        {"text": "Summary after large thoughtSignature."},
                    ]
                }
            }],
            "usageMetadata": {
                "promptTokenCount": 2000,
                "candidatesTokenCount": 25,
                "thoughtsTokenCount": 500,
            },
        })
        event2 = json.dumps({
            "candidates": [{
                "content": {"parts": [{"text": " Tail without newline."}]},
                "finishReason": "STOP",
            }]
        })
        # Use \r\n after event1 and NO trailing newline after event2 (EOF flush)
        stream_bytes = f"data: {event1}\r\n\r\ndata: {event2}".encode("utf-8")
        self.assertGreater(len(stream_bytes), 524288)
        chunk_size = 64 * 1024
        chunks = [stream_bytes[i:i + chunk_size] for i in range(0, len(stream_bytes), chunk_size)]

        class _NoReadlineResponse(_FakeAsyncResponse):
            async def readline(self):
                raise AssertionError("readline() must not be called")

        def _handler_big(method, url, **kwargs):
            return _NoReadlineResponse(status=200, raw_chunks=chunks)

        fake_aio_big = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_big),
        )
        meta_big = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_big):
            out = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    max_retries=0,
                    metadata=meta_big,
                )
            )
        self.assertEqual(out, "Summary after large thoughtSignature. Tail without newline.")
        self.assertEqual(meta_big["api_calls"][0]["usage"]["thoughts_tokens"], 500)

        # Exceeding MAX_SSE_LINE_BYTES fails cleanly without unbounded buffering
        oversized = b"data: " + b"x" * 2048 + b"\n"

        def _handler_over(method, url, **kwargs):
            return _NoReadlineResponse(status=200, raw_chunks=[oversized[:1200], oversized[1200:]])

        fake_aio_over = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_handler_over),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "MAX_SSE_LINE_BYTES", 1024), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_over):
            res_over = asyncio.run(
                llm_client_gemini.get_llm_response(
                    prompt="Summarize",
                    system_prompt="Sys",
                    model_name="gemini-4-hydrogen",
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    max_retries=0,
                )
            )
        self.assertIn("safety limit", res_over)


class TestDecisionAgentAndSearchAgent(unittest.TestCase):
    def test_decisions_api_and_json_fallback_video_audio(self):
        media_ctx = {
            "has_any_media_candidates": True,
            "has_image_candidates": False,
            "has_audio_candidates": True,
            "has_video_candidates": True,
            "already_processed_videos": [{"label": "Demo Clip", "mode": "agentic"}],
            "already_processed_audio": [],
        }
        captured = {}

        async def _fake_dec_api(input_text, questions, model_name, timeout):
            captured["input_text"] = input_text
            captured["questions"] = questions
            return {
                "answers": {
                    "web_search": {"noul": 0.05},
                    "audio_processing": {"noul": 0.95},
                    "video_processing": {"noul": 0.05},
                }
            }

        with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
            dec = asyncio.run(
                decision_agent.decide_message_routing(
                    prompt="What did they say in the audio clip?",
                    media_context=media_ctx,
                    allow_web_search=True,
                    allow_audio=True,
                    allow_video=True,
                    query_gemini_decision_fn=_fake_dec_api,
                )
            )
        self.assertIn("ALREADY", captured["questions"]["video_processing"]["instructions"].upper())
        self.assertIn("already processed", captured["input_text"].lower())
        self.assertTrue(dec.needs_audio_processing)
        self.assertFalse(dec.needs_video_processing)

        # Malformed JSON defaults audio/video to False (fail-closed)
        bad_dec = decision_agent.parse_routing_decision(
            "not json at all",
            allow_web_search=False,
            has_media=False,
            has_audio=True,
            has_video=True,
        )
        self.assertFalse(bad_dec.needs_audio_processing)
        self.assertFalse(bad_dec.needs_video_processing)

        # Legacy text/image-only context still maps cleanly
        flags = decision_agent._extract_media_flags({"has_any_media_candidates": True})
        self.assertTrue(flags["has_images"])
        self.assertFalse(flags["has_audio"])
        self.assertFalse(flags["has_video"])

    def test_search_agent_never_passes_media_to_search_loops(self):
        seen_calls = []

        async def _fake_query_llm(prompt, system_prompt, history=None, images=None, audio=None, videos=None):
            seen_calls.append(dict(prompt=prompt, videos=videos, audio=audio))
            if len(seen_calls) == 1:
                return "READY"
            return "Final answer combining search and video."

        fake_dec = decision_agent.RoutingDecision(
            needs_web_search=True,
            search_query="python 3.14 release",
            needs_video_processing=True,
        )
        with patch.object(search_agent, "search_duckduckgo", new=AsyncMock(return_value=[])):
            out = asyncio.run(
                search_agent.run_search_augmented_generation(
                    prompt="Check claims in this video",
                    system_prompt="Sys",
                    history=[],
                    query_llm_fn=_fake_query_llm,
                    routing_decision=fake_dec,
                    videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
                    audio=[{"data": b"abc", "mime_type": "audio/ogg"}],
                )
            )
        self.assertEqual(out, "Final answer combining search and video.")
        self.assertGreaterEqual(len(seen_calls), 2)
        # Intermediate search loop step(s) receive NO videos/audio
        for intermediate in seen_calls[:-1]:
            self.assertIsNone(intermediate["videos"])
            self.assertIsNone(intermediate["audio"])
        # Final synthesis step DOES receive videos/audio
        self.assertIsNotNone(seen_calls[-1]["videos"])
        self.assertIsNotNone(seen_calls[-1]["audio"])

        # Footer regex strips Video processed and Video context lines
        self.assertTrue(search_agent._BOT_FOOTER_LINE_RE.match("-# Video processed: audio-only mode"))
        self.assertTrue(search_agent._BOT_FOOTER_LINE_RE.match("-# Video context: cached summary"))

        # Cached summary snippets included cleanly in decision_agent media summary
        summary_with_cache = decision_agent.format_media_context_summary({
            "has_video_candidates": True,
            "already_processed_videos": [{"label": "Talk", "mode": "transcript_only", "summary": "Discusses Python 3.14 JIT speedups."}],
        })
        self.assertIn("Discusses Python 3.14 JIT speedups.", summary_with_cache)
        summary_no_cache = decision_agent.format_media_context_summary({
            "has_video_candidates": True,
            "already_processed_videos": [{"label": "Talk", "mode": "agentic"}],
        })
        self.assertIn("already processed", summary_no_cache.lower())


class TestBotAudioVideoEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.bot = _make_bot(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_youtube_end_to_end_history_quota_dedup_and_thumbnail_skip(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_embed = SimpleNamespace(
            type="video",
            url=yt_url,
            title="Test Video",
            thumbnail=SimpleNamespace(url="https://i.ytimg.com/vi/9hE5-98ZeCg/hqdefault.jpg"),
            image=None,
            video=None,
            author=None,
            description="",
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg = _make_discord_message(1, f"summarize this {yt_url}", embeds=[yt_embed], bot_user=self.bot.user)
        fake_dec = decision_agent.RoutingDecision(
            needs_web_search=False,
            needs_image_processing=True,
            needs_video_processing=True,
        )

        async def _fake_llm(prompt, system_prompt, **kwargs):
            kwargs["metadata"]["provider"] = "GEMINI"
            kwargs["metadata"]["model"] = "gemini-4-hydrogen"
            kwargs["metadata"]["video_processing_mode"] = "agentic"
            kwargs["metadata"]["api_calls"] = [
                pricing.build_api_call_record(
                    stage="response",
                    provider="GEMINI",
                    model="gemini-4-hydrogen",
                    usage={
                        "prompt_tokens": 1200,
                        "candidates_tokens": 150,
                        "thoughts_tokens": 200,
                        "tool_use_prompt_tokens": 500,
                        "prompt_tokens_by_modality": {"TEXT": 200, "VIDEO": 1000},
                    },
                    input_video_count=1,
                    video_processing_mode="agentic",
                    media_duration_seconds=90.0,
                )
            ]
            return "Great summary of the video."

        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=fake_dec)), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value={
                 "duration_seconds": 90.0, "is_live": False, "is_private_or_unavailable": False, "title": "Test Video"
             })), \
             patch.object(bot_mod, "_fetch_image_from_url", new=AsyncMock()) as mock_img_dl, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_llm)):
            asyncio.run(self.bot.on_message(msg))

        mock_img_dl.assert_not_called()
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 1)
        self.assertEqual(len(self.bot.message_history[55]), 2)
        self.assertIn("[Processed video (agentic): Test Video, 1:30]", self.bot.message_history[55][0]["content"])
        self.assertNotIn("data", self.bot.message_history[55][0]["content"])

        # Follow-up reply to same video passes already_processed_videos and skips re-processing
        msg2 = _make_discord_message(
            2,
            "what was point 2 again?",
            reference=SimpleNamespace(message_id=1, type=0, resolved=msg),
            bot_user=self.bot.user,
        )
        msg2.channel.fetch_message = AsyncMock(side_effect=lambda mid: msg if mid == 1 else msg2)
        captured_ctx = {}

        async def _fake_dec2(**kwargs):
            captured_ctx.update(kwargs["media_context"])
            return decision_agent.RoutingDecision(needs_web_search=False, needs_video_processing=False)

        with patch.object(bot_mod, "decide_message_routing", side_effect=_fake_dec2), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock()) as mock_yt2, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Point 2 was X.")):
            asyncio.run(self.bot.on_message(msg2))

        self.assertTrue(captured_ctx["already_processed_videos"])
        mock_yt2.assert_not_called()
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 1)

    def test_youtube_rejections_fail_closed_and_preserve_quota(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        for label, probe_res, expected_snippet in [
            ("over_limit", {"duration_seconds": 999.0, "is_live": False, "is_private_or_unavailable": False, "title": "Long"}, "Too Long"),
            ("live", {"duration_seconds": 0.0, "is_live": True, "is_private_or_unavailable": False, "title": "Live"}, "Live Stream Blocked"),
            ("unknown_dur", {"duration_seconds": None, "is_live": False, "is_private_or_unavailable": False, "title": None}, "unknown duration"),
        ]:
            msg = _make_discord_message(10, f"watch {yt_url}", bot_user=self.bot.user)
            dec = decision_agent.RoutingDecision(needs_video_processing=True)
            with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)), \
                 patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=probe_res)), \
                 patch.object(bot_mod, "get_llm_response", new=AsyncMock()) as mock_llm:
                asyncio.run(self.bot.on_message(msg))
            mock_llm.assert_not_called()
            edited = msg._status_msg.edit.call_args.kwargs.get("content", "")
            self.assertIn(expected_snippet, edited, msg=label)
            self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 0, msg=label)

    def test_local_video_and_voice_ogg(self):
        mp4_bytes = _make_mp4_mvhd_v0(1000, 30000)
        vid_att = SimpleNamespace(
            id=111, filename="demo.mp4", content_type="video/mp4", size=len(mp4_bytes),
            duration=None, read=AsyncMock(return_value=mp4_bytes),
        )
        msg_vid = _make_discord_message(20, "what happens in this clip?", attachments=[vid_att], bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="A dog runs.")) as mock_llm:
            asyncio.run(self.bot.on_message(msg_vid))
        self.assertEqual(mock_llm.call_args.kwargs["video_mode"], "agentic")
        self.assertEqual(mock_llm.call_args.kwargs["videos"][0]["duration_seconds"], 30.0)
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 1)

        ogg_bytes = _make_ogg_opus(312, 312 + 48000 * 5)
        aud_att = SimpleNamespace(
            id=222, filename="voice-message.ogg", content_type="audio/ogg", size=len(ogg_bytes),
            duration=5.0, read=AsyncMock(return_value=ogg_bytes),
        )
        msg_aud = _make_discord_message(21, "transcribe this", attachments=[aud_att], bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_audio_processing=True))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Hello there.")) as mock_llm2:
            asyncio.run(self.bot.on_message(msg_aud))
        self.assertEqual(mock_llm2.call_args.kwargs["audio"][0]["mime_type"], "audio/ogg")
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "audio"), 1)

    def test_video_fallback_view_buttons_permissions_and_cleanup(self):
        status_msg = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock())
        channel = SimpleNamespace(id=55, send=AsyncMock())
        view = bot_mod.VideoFallbackView(
            bot=self.bot,
            channel=channel,
            author_id=101,
            status_msg=status_msg,
            prompt="Summarize",
            history=[],
            current_system_prompt="Sys",
            current_prompt_name="default",
            images=[],
            audio=[],
            videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True, "label": "Vid", "duration_seconds": 60.0, "dedup_key": "video:yt:9hE5-98ZeCg"}],
            routing_decision=decision_agent.RoutingDecision(needs_video_processing=True),
            fallback_info={
                "stage": "fallback_unsupported",
                "primary_model": "gemini-4-hydrogen",
                "fallback_model": "gemini-2.5-flash-lite",
                "fallback_supports_agentic": False,
                "reason": "timeout",
            },
            pending_gemini_files=["files/pending1"],
        )

        # Unauthorized user rejected
        other_inter = _make_interaction(user_id=9999, is_admin=False)
        asyncio.run(view.handle_audio_only(other_inter))
        other_inter.response.send_message.assert_awaited_once()
        self.assertFalse(view._resolved)

        # Authorized user clicks Audio Only -> runs on fallback in audio_only mode + footer + quota + cleanup
        owner_inter = _make_interaction(user_id=101, is_admin=False)

        async def _fake_ao(prompt, sys_p, **kwargs):
            kwargs["metadata"]["provider"] = "GEMINI"
            kwargs["metadata"]["model"] = kwargs["model"]
            kwargs["metadata"]["video_processing_mode"] = kwargs["video_mode"]
            return "Audio-only summary."

        with patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_ao)) as mock_llm, \
             patch.object(self.bot, "_cleanup_gemini_files", new=AsyncMock()) as mock_clean:
            asyncio.run(view.handle_audio_only(owner_inter))
        self.assertEqual(mock_llm.call_args.kwargs["video_mode"], "audio_only")
        self.assertEqual(mock_llm.call_args.kwargs["model"], "gemini-2.5-flash-lite")
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 1)
        mock_clean.assert_awaited_once_with(["files/pending1"])
        final_text = status_msg.edit.call_args.kwargs["content"]
        self.assertIn("-# Video processed: audio-only mode", final_text)

        # Cancel path cleans up files and consumes no quota
        status_msg2 = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock())
        view2 = bot_mod.VideoFallbackView(
            bot=self.bot,
            channel=channel,
            author_id=101,
            status_msg=status_msg2,
            prompt="Summarize",
            history=[],
            current_system_prompt="Sys",
            current_prompt_name="default",
            images=[],
            audio=[],
            videos=[],
            routing_decision=None,
            fallback_info={"stage": "primary_unsupported", "primary_model": "gemini-2.5-flash", "fallback_model": "gemini-4-hydrogen", "fallback_supports_agentic": True, "reason": "no"},
            pending_gemini_files=["files/cancel1"],
        )
        self.assertTrue(any("Agentic on gemini-4-hydrogen" in b["label"] for b in view2.action_buttons))
        with patch.object(self.bot, "_cleanup_gemini_files", new=AsyncMock()) as mock_clean2:
            asyncio.run(view2.handle_cancel(_make_interaction(user_id=101)))
        mock_clean2.assert_awaited_once_with(["files/cancel1"])
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 1)

        # Retry triggers fallback again -> hands off pending files without deleting
        status_msg3 = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock())
        view3 = bot_mod.VideoFallbackView(
            bot=self.bot,
            channel=channel,
            author_id=101,
            status_msg=status_msg3,
            prompt="Summarize",
            history=[],
            current_system_prompt="Sys",
            current_prompt_name="default",
            images=[],
            audio=[],
            videos=[{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}],
            routing_decision=None,
            fallback_info={"stage": "fallback_unsupported", "primary_model": "gemini-4-hydrogen", "fallback_model": "gemini-2.5-flash-lite", "fallback_supports_agentic": False, "reason": "503"},
            pending_gemini_files=["files/retry1"],
        )

        async def _retry_still_fb(prompt, sys_p, **kwargs):
            kwargs["metadata"]["agentic_fallback_required"] = {
                "stage": "fallback_unsupported",
                "primary_model": "gemini-4-hydrogen",
                "fallback_model": "gemini-2.5-flash-lite",
                "fallback_supports_agentic": False,
                "reason": "503 again",
            }
            return "Still failing."

        with patch.object(bot_mod, "get_llm_response", side_effect=_retry_still_fb), \
             patch.object(self.bot, "_cleanup_gemini_files", new=AsyncMock()) as mock_clean3:
            asyncio.run(view3.handle_retry_primary(_make_interaction(user_id=101)))
        mock_clean3.assert_not_called()
        new_view = status_msg3.edit.call_args.kwargs["view"]
        self.assertIsInstance(new_view, bot_mod.VideoFallbackView)
        self.assertEqual(new_view.pending_gemini_files, ["files/retry1"])

        # Timeout cleans up files
        with patch.object(self.bot, "_cleanup_gemini_files", new=AsyncMock()) as mock_clean4:
            asyncio.run(new_view.on_timeout())
        mock_clean4.assert_awaited_once_with(["files/retry1"])

    def test_limits_concurrency_and_provider_guards(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        dec = decision_agent.RoutingDecision(needs_video_processing=True)

        # Daily limit 0 disables video
        self.bot.video_daily_limit = 0
        m0 = _make_discord_message(30, f"watch {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)):
            asyncio.run(self.bot.on_message(m0))
        self.assertIn("Disabled", m0._status_msg.edit.call_args.kwargs["content"])

        # Concurrency guard blocks second request
        self.bot.video_daily_limit = 5
        self.bot._active_media_users.add(101)
        m1 = _make_discord_message(31, f"watch {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)):
            asyncio.run(self.bot.on_message(m1))
        self.assertIn("already have an active", m1._status_msg.edit.call_args.kwargs["content"])
        self.bot._active_media_users.clear()

        # Non-Gemini provider blocked
        self.bot.llm_provider = "LMSTUDIO"
        m2 = _make_discord_message(32, f"watch {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)):
            asyncio.run(self.bot.on_message(m2))
        self.assertIn("Google Gemini", m2._status_msg.edit.call_args.kwargs["content"])

    def test_admin_commands_cost_info_help_and_clearhistory(self):
        # Non-admin denied
        non_admin = _make_interaction(user_id=202, is_admin=False)
        non_admin.client = self.bot
        asyncio.run(bot_mod.video_mode_command.callback(non_admin, SimpleNamespace(value="audio_only")))
        self.assertIn("permission", non_admin.response.send_message.call_args.args[0])

        # Admin /videomode warns if primary doesn't support agentic
        self.bot.gemini_model = "gemini-2.5-flash"
        admin = _make_interaction(user_id=1, is_admin=True)
        admin.client = self.bot
        asyncio.run(bot_mod.video_mode_command.callback(admin, SimpleNamespace(value="agentic")))
        self.assertIn("does **not** support Agentic Video Mode", admin.response.send_message.call_args.args[0])
        self.assertEqual(self.bot.video_processing_mode, "agentic")

        # Admin /videoduration validation and update
        admin2 = _make_interaction(user_id=1, is_admin=True)
        admin2.client = self.bot
        asyncio.run(bot_mod.video_duration_command.callback(admin2, local_seconds=5))
        self.assertIn("between 10 and 3600", admin2.response.send_message.call_args.args[0])

        admin3 = _make_interaction(user_id=1, is_admin=True)
        admin3.client = self.bot
        asyncio.run(bot_mod.video_duration_command.callback(admin3, local_seconds=120, external_seconds=900, audio_seconds=300))
        self.assertEqual(self.bot.video_local_max_duration, 120)
        self.assertEqual(self.bot.video_external_max_duration, 900)
        self.assertEqual(self.bot.audio_max_duration, 300)

        # Admin /videolimit validation and update
        admin4 = _make_interaction(user_id=1, is_admin=True)
        admin4.client = self.bot
        asyncio.run(bot_mod.video_limit_command.callback(admin4, video_daily=3, audio_daily=10))
        self.assertEqual(self.bot.video_daily_limit, 3)
        self.assertEqual(self.bot.audio_daily_limit, 10)

        # /cost embed preserves 5 fields and updates labels for agentic video
        rec = pricing.build_api_call_record(
            stage="response",
            provider="GEMINI",
            model="gemini-4-hydrogen",
            usage={
                "prompt_tokens": 1200,
                "candidates_tokens": 100,
                "thoughts_tokens": 250,
                "tool_use_prompt_tokens": 400,
                "prompt_tokens_by_modality": {"TEXT": 200, "VIDEO": 1000},
            },
            input_video_count=1,
            video_processing_mode="agentic",
            media_duration_seconds=90.0,
        )
        info_vid = {
            "provider": "GEMINI",
            "model": "gemini-4-hydrogen",
            "video_processing_used": True,
            "video_processing_mode": "agentic",
            "video_duration_seconds": 90.0,
            "decision_web_search": False,
            "decision_image_processing": False,
            "decision_video_processing": True,
            "decision_audio_processing": False,
            "api_calls": [rec],
            "cost_summary": pricing.summarize_request_cost([rec]),
        }
        cost_embed = bot_mod.build_cost_embed(info_vid)
        self.assertEqual(len(cost_embed.fields), 5)
        self.assertIn("Video Analysis (Agentic)", cost_embed.description)
        self.assertEqual(cost_embed.fields[1].name, "📥 Input (Prompt & Media)")
        self.assertIn("Video Input", cost_embed.fields[1].value)
        self.assertIn("Agentic Video / Tool-use Input", cost_embed.fields[1].value)
        self.assertIn("*(incl. video navigation)*", cost_embed.fields[2].value)

        # /info embed keeps exact compatibility fields + adds Audio/Video fields
        self.bot.last_response_info = info_vid
        info_inter = _make_interaction(user_id=1, is_admin=True)
        info_inter.client = self.bot
        asyncio.run(bot_mod.info_command.callback(info_inter))
        info_embed = info_inter.response.send_message.call_args.kwargs["embed"]
        field_names = [f.name for f in info_embed.fields]
        self.assertIn("🖼️ Image Processing Used", field_names)
        self.assertIn("🎬 Audio/Video Processing Used", field_names)
        self.assertIn("🎬 Video & Audio", field_names)
        routing_field = next(f for f in info_embed.fields if f.name == "🧭 Decision Routing")
        self.assertIn("Video: **Yes**", routing_field.value)

        # /help embed stays <= 25 fields and documents new commands
        help_inter = _make_interaction(user_id=1)
        help_inter.client = self.bot
        asyncio.run(bot_mod.help_command.callback(help_inter))
        help_embed = help_inter.response.send_message.call_args.kwargs["embed"]
        self.assertLessEqual(len(help_embed.fields), 25)
        self.assertTrue(any("/videomode" in f.name for f in help_embed.fields))

        # /clearhistory clears processed media history too
        self.bot.message_history[55] = [{"role": "user", "content": "hi"}]
        self.bot._processed_media_history[55] = {"video:yt:abc": {"kind": "video"}}
        clr_inter = _make_interaction(user_id=1)
        clr_inter.client = self.bot
        asyncio.run(bot_mod.clear_history.callback(clr_inter))
        self.assertEqual(self.bot.message_history[55], [])
        self.assertNotIn(55, self.bot._processed_media_history)

        # setup() registers all new Phase 2 commands
        fresh_bot = _make_bot(self._tmp.name)
        asyncio.run(bot_mod.setup(fresh_bot))
        cmd_names = {c.name for c in fresh_bot.tree.get_commands()}
        for expected in ("videomode", "videomodel", "videoduration", "videolimit", "videorole", "budget", "videocache"):
            self.assertIn(expected, cmd_names)

    def test_transcript_only_mode_fallback_view_and_cost(self):
        status_msg = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock())
        channel = SimpleNamespace(id=55, send=AsyncMock())
        view = bot_mod.VideoFallbackView(
            bot=self.bot,
            channel=channel,
            author_id=101,
            status_msg=status_msg,
            prompt="Summarize",
            history=[],
            current_system_prompt="Sys",
            current_prompt_name="default",
            images=[],
            audio=[],
            videos=[{
                "uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg",
                "is_youtube": True,
                "label": "Lecture",
                "duration_seconds": 120.0,
                "dedup_key": "video:yt:9hE5-98ZeCg",
            }],
            routing_decision=decision_agent.RoutingDecision(needs_video_processing=True),
            fallback_info={
                "stage": "fallback_unsupported",
                "primary_model": "gemini-4-hydrogen",
                "fallback_model": "gemini-2.5-flash-lite",
                "fallback_supports_agentic": False,
                "reason": "timeout",
            },
        )
        self.assertTrue(any("Transcript Only" in b["label"] for b in view.action_buttons))

        async def _fake_tr(prompt, sys_p, **kwargs):
            kwargs["metadata"]["provider"] = "GEMINI"
            kwargs["metadata"]["model"] = kwargs["model"]
            kwargs["metadata"]["video_processing_mode"] = kwargs["video_mode"]
            return "Transcript summary."

        with patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_tr)) as mock_llm:
            asyncio.run(view.handle_transcript_only(_make_interaction(user_id=101)))
        self.assertEqual(mock_llm.call_args.kwargs["video_mode"], media_utils.VIDEO_MODE_TRANSCRIPT_ONLY)
        self.assertIn("-# Video processed: transcript-only mode", status_msg.edit.call_args.kwargs["content"])

        cost_embed = bot_mod.build_cost_embed({
            "provider": "GEMINI",
            "model": "gemini-2.5-flash-lite",
            "video_processing_used": True,
            "video_processing_mode": media_utils.VIDEO_MODE_TRANSCRIPT_ONLY,
            "video_duration_seconds": 120.0,
            "api_calls": [
                pricing.build_api_call_record(
                    stage="response",
                    provider="GEMINI",
                    model="gemini-2.5-flash-lite",
                    usage={"prompt_tokens": 500, "candidates_tokens": 50},
                    input_video_count=1,
                    video_processing_mode=media_utils.VIDEO_MODE_TRANSCRIPT_ONLY,
                )
            ],
        })
        self.assertEqual(len(cost_embed.fields), 5)
        self.assertIn("Video Analysis (Transcript-Only)", cost_embed.description)

    def test_cross_user_media_cache_and_videocache_command(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_key = media_utils.build_media_dedup_key("video", youtube_id="9hE5-98ZeCg")
        # Populate cache via full video item; clipped item must be skipped
        self.bot.cache_media_result(
            [{"dedup_key": yt_key, "label": "Keynote", "duration_seconds": 180.0}],
            kind="video",
            summary_text="Keynote announced Python speedups.",
            mode="agentic",
        )
        self.bot.cache_media_result(
            [{
                "dedup_key": "youtube:clipped1234",
                "label": "Clipped",
                "duration_seconds": 900.0,
                "clip_start_seconds": 60,
                "clip_end_seconds": 120,
            }],
            kind="video",
            summary_text="Should not cache.",
            mode="audio_only",
        )
        self.assertIn(yt_key, self.bot._media_cache)
        self.assertNotIn("youtube:clipped1234", self.bot._media_cache)
        self.assertTrue(os.path.exists(self.bot.media_cache_file))

        # Reload verifies persistence + TTL expiration
        reloaded = _make_bot(self._tmp.name)
        reloaded.media_cache_ttl = 3600
        self.assertIn(yt_key, reloaded.load_media_cache())
        reloaded._media_cache["youtube:expired1111"] = {
            "kind": "video",
            "label": "Old",
            "summary": "Expired entry.",
            "cached_at": 1.0,
        }
        reloaded.save_media_cache()
        self.assertNotIn("youtube:expired1111", reloaded._media_cache)

        # Max 50 entry eviction
        for i in range(60):
            self.bot._media_cache[f"youtube:item{i:04d}"] = {
                "kind": "video",
                "label": f"V{i}",
                "summary": f"Summary {i}",
                "cached_at": 9999999999.0,
            }
        self.bot.save_media_cache()
        self.assertEqual(len(self.bot._media_cache), media_utils.MAX_MEDIA_CACHE_ENTRIES)

        # Fresh user in a DIFFERENT channel posting same cached link gets cached summary without calling YouTube probe or consuming quota
        self.bot._media_cache.clear()
        self.bot.cache_media_result(
            [{"dedup_key": yt_key, "label": "Keynote", "duration_seconds": 180.0}],
            kind="video",
            summary_text="Keynote announced Python speedups.",
            mode="agentic",
        )
        other_ch = SimpleNamespace(id=777, send=AsyncMock(), fetch_message=AsyncMock())
        msg = _make_discord_message(50, yt_url, author_id=505, channel=other_ch, bot_user=self.bot.user)
        other_ch.fetch_message = AsyncMock(return_value=msg)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock()) as mock_probe, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Based on cache: Python speedups.")) as mock_llm:
            asyncio.run(self.bot.on_message(msg))
        mock_probe.assert_not_called()
        self.assertIsNone(mock_llm.call_args.kwargs.get("videos"))
        self.assertIn("Keynote announced Python speedups.", mock_llm.call_args.args[0])
        self.assertIn("-# Video context: cached summary", msg._status_msg.edit.call_args.kwargs["content"])
        self.assertEqual(self.bot.get_user_daily_media_usage(505, "video"), 0)

        # /videocache view and clear
        admin = _make_interaction(user_id=1, is_admin=True)
        admin.client = self.bot
        asyncio.run(bot_mod.video_cache_command.callback(admin, clear=False))
        self.assertIn("`1`", admin.response.send_message.call_args.args[0])
        admin_clr = _make_interaction(user_id=1, is_admin=True)
        admin_clr.client = self.bot
        asyncio.run(bot_mod.video_cache_command.callback(admin_clr, clear=True))
        self.assertIn("Cleared **1**", admin_clr.response.send_message.call_args.args[0])
        self.assertEqual(len(self.bot._media_cache), 0)

    def test_video_model_override_and_autocomplete(self):
        self.bot.gemini_model = "gemini-4-hydrogen"
        admin = _make_interaction(user_id=1, is_admin=True)
        admin.client = self.bot
        asyncio.run(bot_mod.video_model_command.callback(admin, model="gemini-3.5-flash-lite"))
        self.assertEqual(self.bot.gemini_video_model, "gemini-3.5-flash-lite")
        self.assertEqual(self.bot.get_effective_media_model(), "gemini-3.5-flash-lite")

        # Autocomplete includes 'default' and POPULAR_GEMINI_VIDEO_MODELS
        choices = asyncio.run(bot_mod.video_model_autocomplete(admin, ""))
        choice_vals = [c.value for c in choices]
        self.assertIn("default", choice_vals)
        self.assertIn("gemini-3.5-flash-lite", choice_vals)

        # Audio/video routes to dedicated media model; normal chat keeps gemini_model
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        msg_vid = _make_discord_message(60, f"summarize {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value={
                 "duration_seconds": 60.0, "is_live": False, "is_private_or_unavailable": False, "title": "Short"
             })), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Summary.")) as mock_vid:
            asyncio.run(self.bot.on_message(msg_vid))
        self.assertEqual(mock_vid.call_args.kwargs["model"], "gemini-3.5-flash-lite")

        msg_chat = _make_discord_message(61, "hello there", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision())), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Hi!")) as mock_chat:
            asyncio.run(self.bot.on_message(msg_chat))
        self.assertEqual(mock_chat.call_args.kwargs["model"], "gemini-4-hydrogen")

        # Reset with 'default'
        admin_rst = _make_interaction(user_id=1, is_admin=True)
        admin_rst.client = self.bot
        asyncio.run(bot_mod.video_model_command.callback(admin_rst, model="default"))
        self.assertIsNone(self.bot.gemini_video_model)
        self.assertEqual(self.bot.get_effective_media_model(), "gemini-4-hydrogen")

    def test_budget_circuit_breaker_and_command(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        admin = _make_interaction(user_id=1, is_admin=True)
        admin.client = self.bot
        asyncio.run(bot_mod.budget_command.callback(admin, daily_usd=1.0, monthly_usd=10.0))
        self.assertEqual(self.bot.daily_budget_usd, 1.0)
        self.assertEqual(self.bot.monthly_budget_usd, 10.0)

        # Spend 80% -> persists spend_usage.json and auto-downgrades agentic to audio_only
        self.bot.record_api_spend(0.80)
        self.assertTrue(os.path.exists(self.bot.spend_usage_file))
        reloaded = _make_bot(self._tmp.name)
        reloaded.daily_budget_usd = 1.0
        reloaded._spend_usage = reloaded.load_spend_usage()
        self.assertAlmostEqual(reloaded.get_spend_totals()[0], 0.80, places=4)

        async def _fake_saver(prompt, sys_p, **kwargs):
            kwargs["metadata"]["provider"] = "GEMINI"
            kwargs["metadata"]["model"] = kwargs["model"]
            kwargs["metadata"]["video_processing_mode"] = kwargs["video_mode"]
            return "Audio saver response."

        msg_warn = _make_discord_message(70, f"watch {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value={
                 "duration_seconds": 60.0, "is_live": False, "is_private_or_unavailable": False, "title": "Saver"
             })), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_saver)) as mock_llm:
            asyncio.run(self.bot.on_message(msg_warn))
        self.assertEqual(mock_llm.call_args.kwargs["video_mode"], media_utils.VIDEO_MODE_AUDIO_ONLY)
        self.assertIn("(budget saver)", msg_warn._status_msg.edit.call_args.kwargs["content"])

        # Spend >= 100% -> blocks both on_message and VideoFallbackView
        self.bot.record_api_spend(0.25)
        msg_blk = _make_discord_message(71, f"watch {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock()) as mock_blk:
            asyncio.run(self.bot.on_message(msg_blk))
        mock_blk.assert_not_called()
        self.assertIn("Budget Reached", msg_blk._status_msg.edit.call_args.kwargs["content"])

        view = bot_mod.VideoFallbackView(
            bot=self.bot,
            channel=SimpleNamespace(id=55, send=AsyncMock()),
            author_id=101,
            status_msg=SimpleNamespace(edit=AsyncMock(), delete=AsyncMock()),
            prompt="Summarize",
            history=[],
            current_system_prompt="Sys",
            current_prompt_name="default",
            images=[],
            audio=[],
            videos=[{"uri": yt_url, "is_youtube": True}],
            routing_decision=None,
            fallback_info={"stage": "fallback_unsupported", "primary_model": "gemini-4-hydrogen", "fallback_model": "gemini-2.5-flash-lite", "fallback_supports_agentic": False, "reason": "503"},
        )
        click_inter = _make_interaction(user_id=101)
        with patch.object(bot_mod, "get_llm_response", new=AsyncMock()) as mock_v_blk:
            asyncio.run(view.handle_audio_only(click_inter))
        mock_v_blk.assert_not_called()
        self.assertIn("Budget Reached", click_inter.response.send_message.call_args.args[0])

        # /budget reset:True clears counters
        admin_rst = _make_interaction(user_id=1, is_admin=True)
        admin_rst.client = self.bot
        asyncio.run(bot_mod.budget_command.callback(admin_rst, reset=True))
        self.assertEqual(self.bot.get_spend_totals(), (0.0, 0.0))

    def test_timestamp_clipping_and_agentic_tip(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        long_meta = {"duration_seconds": 2700.0, "is_live": False, "is_private_or_unavailable": False, "title": "Podcast"}

        # Rejected in agentic mode with helpful tip
        self.bot.video_processing_mode = media_utils.VIDEO_MODE_AGENTIC
        msg_ag = _make_discord_message(80, f"summarize 12:00-14:00 of {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=long_meta)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock()) as mock_ag:
            asyncio.run(self.bot.on_message(msg_ag))
        mock_ag.assert_not_called()
        ag_err = msg_ag._status_msg.edit.call_args.kwargs["content"]
        self.assertIn("Too Long", ag_err)
        self.assertIn("audio_only", ag_err)
        self.assertIn("transcript_only", ag_err)

        # Allowed in audio_only and transcript_only with clip offsets + footer
        for idx, mode_val in enumerate((media_utils.VIDEO_MODE_AUDIO_ONLY, media_utils.VIDEO_MODE_TRANSCRIPT_ONLY), start=81):
            self.bot.video_processing_mode = mode_val
            msg_clip = _make_discord_message(idx, f"summarize 12:00-14:00 of {yt_url}", bot_user=self.bot.user)

            async def _fake_clip_llm(prompt, sys_p, **kwargs):
                kwargs["metadata"]["provider"] = "GEMINI"
                kwargs["metadata"]["model"] = kwargs["model"]
                kwargs["metadata"]["video_processing_mode"] = kwargs["video_mode"]
                return "Clip summary."

            with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
                 patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=long_meta)), \
                 patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_clip_llm)) as mock_clip:
                asyncio.run(self.bot.on_message(msg_clip))
            vid_arg = mock_clip.call_args.kwargs["videos"][0]
            self.assertEqual(vid_arg["clip_start_seconds"], 720)
            self.assertEqual(vid_arg["clip_end_seconds"], 840)
            self.assertIn("(clip 12:00–14:00)", msg_clip._status_msg.edit.call_args.kwargs["content"])

    def test_cooldown_role_concurrency_and_ram_release(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        dec = decision_agent.RoutingDecision(needs_video_processing=True)

        # Cooldown via /videolimit: enforced for regular users, bypassed by Admins
        admin = _make_interaction(user_id=1, is_admin=True)
        admin.client = self.bot
        asyncio.run(bot_mod.video_limit_command.callback(admin, cooldown_seconds=60))
        self.assertEqual(self.bot.video_cooldown_seconds, 60)
        self.bot.record_user_media_cooldown(101)
        self.bot.record_user_media_cooldown(1)

        m_cd = _make_discord_message(90, f"watch {yt_url}", author_id=101, is_admin=False, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)):
            asyncio.run(self.bot.on_message(m_cd))
        self.assertIn("Please wait", m_cd._status_msg.edit.call_args.kwargs["content"])

        m_adm = _make_discord_message(91, f"watch {yt_url}", author_id=1, is_admin=True, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value={
                 "duration_seconds": 30.0, "is_live": False, "is_private_or_unavailable": False, "title": "Adm"
             })), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Admin ok.")):
            asyncio.run(self.bot.on_message(m_adm))
        self.assertIn("Admin ok.", m_adm._status_msg.edit.call_args.kwargs["content"])

        # /videorole: Everyone by default, restricts to role (Admin bypass), clear resets
        self.bot.video_cooldown_seconds = 0
        vip_role = SimpleNamespace(id=77, name="VIP")
        admin_r = _make_interaction(user_id=1, is_admin=True)
        admin_r.client = self.bot
        asyncio.run(bot_mod.video_role_command.callback(admin_r, role=vip_role))
        self.assertEqual(self.bot.video_role_id, 77)

        m_no_role = _make_discord_message(92, f"watch {yt_url}", author_id=202, guild_roles=[vip_role], bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)):
            asyncio.run(self.bot.on_message(m_no_role))
        self.assertIn("@VIP", m_no_role._status_msg.edit.call_args.kwargs["content"])

        m_vip = _make_discord_message(93, f"watch {yt_url}", author_id=203, roles=[vip_role], guild_roles=[vip_role], bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value={
                 "duration_seconds": 30.0, "is_live": False, "is_private_or_unavailable": False, "title": "VIP"
             })), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="VIP ok.")):
            asyncio.run(self.bot.on_message(m_vip))
        self.assertIn("VIP ok.", m_vip._status_msg.edit.call_args.kwargs["content"])

        admin_rc = _make_interaction(user_id=1, is_admin=True)
        admin_rc.client = self.bot
        asyncio.run(bot_mod.video_role_command.callback(admin_rc, clear=True))
        self.assertIsNone(self.bot.video_role_id)

        # Global concurrency cap of 2 blocks 3rd user
        self.bot._active_media_users = {1001, 1002}
        m_cap = _make_discord_message(94, f"watch {yt_url}", author_id=1003, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)):
            asyncio.run(self.bot.on_message(m_cap))
        self.assertIn("maximum of **2**", m_cap._status_msg.edit.call_args.kwargs["content"])
        self.bot._active_media_users.clear()

        # _extract_audio_and_videos pops raw bytes immediately after Files API upload
        unknown_att = SimpleNamespace(
            id=333, filename="mystery.mp4", content_type="video/mp4", size=128,
            duration=None, read=AsyncMock(return_value=b"unknown-container-bytes"),
        )
        m_unk = _make_discord_message(95, "check this", attachments=[unknown_att], bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "upload_gemini_file",
            new=AsyncMock(return_value={"name": "files/u1", "uri": "https://example/f/u1", "video_duration_seconds": 30.0}),
        ):
            _, vids, tmp_files, err = asyncio.run(
                self.bot._extract_audio_and_videos(
                    message=m_unk,
                    referenced_message=None,
                    curr_media_info=bot_mod._inspect_message_media(m_unk),
                    ref_media_info=bot_mod._inspect_message_media(None),
                    want_audio=False,
                    want_video=True,
                    effective_video_mode=media_utils.VIDEO_MODE_AGENTIC,
                )
            )
        self.assertIsNone(err)
        self.assertEqual(tmp_files, ["files/u1"])
        self.assertNotIn("data", vids[0])
        self.assertEqual(vids[0]["gemini_file_uri"], "https://example/f/u1")

    def test_resolve_downgraded_video_mode_matrix(self):
        self.assertEqual(media_utils.resolve_downgraded_video_mode("agentic", "transcript_only"), ("transcript_only", True))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("agentic", "audio_only"), ("audio_only", True))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("audio_only", "transcript_only"), ("transcript_only", True))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("agentic", "agentic"), ("agentic", False))
        # Upgrades strictly blocked
        self.assertEqual(media_utils.resolve_downgraded_video_mode("audio_only", "agentic"), ("audio_only", False))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("transcript_only", "audio_only"), ("transcript_only", False))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("transcript_only", "agentic"), ("transcript_only", False))
        # Never switches to off or accepts invalid values
        self.assertEqual(media_utils.resolve_downgraded_video_mode("agentic", "off"), ("agentic", False))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("agentic", "bogus"), ("agentic", False))
        self.assertEqual(media_utils.resolve_downgraded_video_mode("off", "transcript_only"), ("off", False))

    def test_decision_model_video_mode_choice_and_json_fallback(self):
        media_ctx = {"has_video_candidates": True, "has_image_candidates": False, "has_audio_candidates": False}
        captured = {}

        async def _fake_dec(input_text, questions, model_name, timeout):
            captured["questions"] = questions
            return {
                "answers": {
                    "video_processing": {"type": "noul", "noul": 0.96, "confidence": 0.96},
                    "video_processing_mode": {"type": "choice", "choice": "transcript_only", "confidence": 0.91},
                }
            }

        with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
            dec = asyncio.run(
                decision_agent.decide_message_routing(
                    prompt="give me a timestamped transcript of this video",
                    media_context=media_ctx,
                    allow_web_search=False,
                    allow_video=True,
                    configured_video_mode="agentic",
                    query_gemini_decision_fn=_fake_dec,
                )
            )
        self.assertEqual(captured["questions"]["video_processing_mode"]["type"], "choice")
        self.assertTrue(dec.needs_video_processing)
        self.assertEqual(dec.suggested_video_mode, "transcript_only")

        # High-confidence audio_only accepted; low-confidence (< 0.6) downgrade ignored
        d_ao = decision_agent.parse_decisions_api_response(
            {
                "answers": {
                    "video_processing": {"noul": 0.9},
                    "video_processing_mode": {"type": "choice", "choice": "audio_only", "confidence": 0.78},
                }
            },
            allow_web_search=False,
            has_video=True,
            allow_video=True,
        )
        self.assertEqual(d_ao.suggested_video_mode, "audio_only")

        d_low = decision_agent.parse_decisions_api_response(
            {
                "answers": {
                    "video_processing": {"noul": 0.9},
                    "video_processing_mode": {"type": "choice", "choice": "transcript_only", "confidence": 0.45},
                }
            },
            allow_web_search=False,
            has_video=True,
            allow_video=True,
        )
        self.assertIsNone(d_low.suggested_video_mode)

        # Forced None when video_processing=false
        d_off = decision_agent.parse_decisions_api_response(
            {
                "answers": {
                    "video_processing": {"noul": 0.1},
                    "video_processing_mode": {"type": "choice", "choice": "transcript_only", "confidence": 0.99},
                }
            },
            allow_web_search=False,
            has_video=True,
            allow_video=True,
        )
        self.assertFalse(d_off.needs_video_processing)
        self.assertIsNone(d_off.suggested_video_mode)

        # Skipped when configured_video_mode == "transcript_only"
        captured2 = {}

        async def _fake_dec_tr(input_text, questions, model_name, timeout):
            captured2["questions"] = questions
            return {"answers": {"video_processing": {"noul": 0.95}}}

        with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
            asyncio.run(
                decision_agent.decide_message_routing(
                    prompt="summarize this",
                    media_context=media_ctx,
                    allow_web_search=False,
                    allow_video=True,
                    configured_video_mode="transcript_only",
                    query_gemini_decision_fn=_fake_dec_tr,
                )
            )
        self.assertNotIn("video_processing_mode", captured2["questions"])

        # JSON fallback parsing
        j_tr = decision_agent.parse_routing_decision(
            '{"web_search": false, "video_processing": true, "video_mode": "transcript_only"}',
            allow_web_search=False,
            has_video=True,
            allow_video=True,
        )
        self.assertEqual(j_tr.suggested_video_mode, "transcript_only")
        j_ao = decision_agent.parse_routing_decision(
            '{"web_search": false, "video_processing": true, "video_mode": "audio_only"}',
            allow_web_search=False,
            has_video=True,
            allow_video=True,
        )
        self.assertEqual(j_ao.suggested_video_mode, "audio_only")
        j_bad = decision_agent.parse_routing_decision(
            '{"web_search": false, "video_processing": true, "video_mode": "off"}',
            allow_web_search=False,
            has_video=True,
            allow_video=True,
        )
        self.assertIsNone(j_bad.suggested_video_mode)

    def test_end_to_end_transcript_auto_downgrade_and_txt_attachment(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        long_transcript = "\n".join(
            f"[00:{i:02d}] This is line {i} of the detailed timestamped transcript for testing attachment output."
            for i in range(80)
        )
        self.assertGreater(len(long_transcript), 4500)
        self.bot.video_processing_mode = media_utils.VIDEO_MODE_AGENTIC
        dec = decision_agent.RoutingDecision(
            needs_web_search=False,
            needs_video_processing=True,
            suggested_video_mode="transcript_only",
        )
        long_meta = {
            "duration_seconds": 2700.0,
            "is_live": False,
            "is_private_or_unavailable": False,
            "title": "Deep Dive Talk!",
        }

        async def _fake_tr_llm(prompt, sys_p, **kwargs):
            kwargs["metadata"]["provider"] = "GEMINI"
            kwargs["metadata"]["model"] = kwargs["model"]
            kwargs["metadata"]["video_processing_mode"] = kwargs["video_mode"]
            return long_transcript

        # 1. Non-webhook path attaches via message.reply(content=..., file=...)
        msg_nw = _make_discord_message(110, f"give me a timestamped transcript for 12:00-14:00 of {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)) as mock_dec, \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=long_meta)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_tr_llm)) as mock_llm:
            asyncio.run(self.bot.on_message(msg_nw))

        self.assertEqual(mock_dec.call_args.kwargs["configured_video_mode"], "agentic")
        self.assertEqual(mock_llm.call_args.kwargs["video_mode"], "transcript_only")
        # Reply called twice: first for early status, second for final .md attachment reply
        self.assertEqual(msg_nw.reply.call_count, 2)
        final_kwargs = msg_nw.reply.call_args_list[1].kwargs
        self.assertLessEqual(len(final_kwargs["content"]), 2000)
        self.assertIn("transcript-only mode (clip 12:00–14:00) (auto-downgraded)", final_kwargs["content"])
        self.assertIn("transcript_deep_dive_talk.md", final_kwargs["content"])
        self.assertEqual(final_kwargs["file"].filename, "transcript_deep_dive_talk.md")
        self.assertEqual(final_kwargs["file"].fp.read().decode("utf-8"), long_transcript)
        msg_nw._status_msg.delete.assert_awaited_once()
        # History caps oversized assistant response
        self.assertIn("attached as transcript_deep_dive_talk.md", self.bot.message_history[55][1]["content"])

        # 2. Webhook path sends file_bytes + filename via send_via_webhook
        self.bot.send_via_webhook = AsyncMock(return_value=True)
        msg_wh = _make_discord_message(111, f"give me a timestamped transcript of {yt_url}", bot_user=self.bot.user)
        short_meta = {"duration_seconds": 90.0, "is_live": False, "is_private_or_unavailable": False, "title": "Quick Clip"}
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec)), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=short_meta)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_tr_llm)):
            asyncio.run(self.bot.on_message(msg_wh))

        wh_kwargs = self.bot.send_via_webhook.call_args.kwargs
        self.assertEqual(wh_kwargs["filename"], "transcript_quick_clip.md")
        self.assertEqual(wh_kwargs["file_bytes"].decode("utf-8"), long_transcript)
        self.assertLessEqual(len(wh_kwargs["content"]), 2000)
        self.assertIn("transcript-only mode (auto-downgraded)", wh_kwargs["content"])
        msg_wh._status_msg.delete.assert_awaited_once()

    def test_decision_downgrade_never_upgrades_or_overrides_budget_saver(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        short_meta = {"duration_seconds": 60.0, "is_live": False, "is_private_or_unavailable": False, "title": "Clip"}
        dec_ag = decision_agent.RoutingDecision(needs_video_processing=True, suggested_video_mode="agentic")

        async def _fake_llm(prompt, sys_p, **kwargs):
            kwargs["metadata"]["provider"] = "GEMINI"
            kwargs["metadata"]["model"] = kwargs["model"]
            kwargs["metadata"]["video_processing_mode"] = kwargs["video_mode"]
            return "Ok."

        # Configured audio_only + decision suggests agentic -> stays audio_only
        self.bot.video_processing_mode = media_utils.VIDEO_MODE_AUDIO_ONLY
        m1 = _make_discord_message(120, f"check {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec_ag)), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=short_meta)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_llm)) as mock_llm1:
            asyncio.run(self.bot.on_message(m1))
        self.assertEqual(mock_llm1.call_args.kwargs["video_mode"], "audio_only")
        self.assertNotIn("auto-downgraded", m1._status_msg.edit.call_args.kwargs["content"])

        # Configured agentic + budget saver >= 75% + decision suggests agentic -> stays audio_only (budget saver)
        self.bot.video_processing_mode = media_utils.VIDEO_MODE_AGENTIC
        self.bot.daily_budget_usd = 1.0
        self.bot.record_api_spend(0.80)
        m2 = _make_discord_message(121, f"check {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec_ag)), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=short_meta)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(side_effect=_fake_llm)) as mock_llm2:
            asyncio.run(self.bot.on_message(m2))
        self.assertEqual(mock_llm2.call_args.kwargs["video_mode"], "audio_only")
        self.assertIn("(budget saver)", m2._status_msg.edit.call_args.kwargs["content"])
        self.assertNotIn("auto-downgraded", m2._status_msg.edit.call_args.kwargs["content"])

    def test_longoutput_command_info_help_and_setup(self):
        # Validation: 100 rejected
        admin = _make_interaction(user_id=1, is_admin=True)
        admin.client = self.bot
        asyncio.run(bot_mod.long_output_command.callback(admin, threshold=100))
        self.assertIn("500", admin.response.send_message.call_args.args[0])

        # Valid update
        admin2 = _make_interaction(user_id=1, is_admin=True)
        admin2.client = self.bot
        asyncio.run(bot_mod.long_output_command.callback(admin2, threshold=3000))
        self.assertEqual(self.bot.long_response_file_threshold, 3000)
        self.bot.save_settings.assert_called()

        # 0 disables file attachments and chunks across multiple messages
        admin3 = _make_interaction(user_id=1, is_admin=True)
        admin3.client = self.bot
        asyncio.run(bot_mod.long_output_command.callback(admin3, threshold=0))
        self.assertEqual(self.bot.long_response_file_threshold, 0)

        msg = _make_discord_message(130, "long essay", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision())), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Word " * 700)):
            asyncio.run(self.bot.on_message(msg))
        self.assertEqual(msg.reply.call_count, 1)  # Only early status reply
        self.assertTrue(msg.channel.send.await_count >= 1)

        # /info shows 📄 Long Output File, decision_video_mode, and decision_file_output
        self.bot.long_response_file_threshold = 4000
        self.bot.last_response_info = {
            "provider": "GEMINI",
            "model": "gemini-4-hydrogen",
            "decision_web_search": False,
            "decision_image_processing": False,
            "decision_video_processing": True,
            "decision_video_mode": "transcript_only",
            "decision_file_output": True,
        }
        info_inter = _make_interaction(user_id=1, is_admin=True)
        info_inter.client = self.bot
        asyncio.run(bot_mod.info_command.callback(info_inter))
        info_embed = info_inter.response.send_message.call_args.kwargs["embed"]
        fields = {f.name: f.value for f in info_embed.fields}
        self.assertEqual(fields["📄 Long Output File"], "Attach `.md`/code if `>4,000` chars or file task")
        self.assertIn("Video: **Yes** (`transcript_only`)", fields["🧭 Decision Routing"])
        self.assertIn("File: **Yes**", fields["🧭 Decision Routing"])

        # /help stays <= 25 fields and setup() registers longoutput with default 4000
        help_inter = _make_interaction(user_id=1)
        help_inter.client = self.bot
        asyncio.run(bot_mod.help_command.callback(help_inter))
        help_embed = help_inter.response.send_message.call_args.kwargs["embed"]
        self.assertLessEqual(len(help_embed.fields), 25)
        long_help = next(f for f in help_embed.fields if "/longoutput" in f.name)
        self.assertIn("4000", long_help.value)

        fresh_bot = _make_bot(self._tmp.name)
        asyncio.run(bot_mod.setup(fresh_bot))
        registered_cmds = fresh_bot.tree.get_commands()
        self.assertIn("longoutput", {c.name for c in registered_cmds})
        for cmd in registered_cmds:
            self.assertGreater(len(cmd.description), 0, f"/{cmd.name} missing description")
            self.assertLessEqual(len(cmd.description), 100, f"/{cmd.name} description exceeds 100 chars ({len(cmd.description)})")

    def test_selective_txt_attachment_threshold_and_file_tasks(self):
        # 1. Normal 3,101-char response stays inline (chunked) with default 4000 threshold
        self.bot.long_response_file_threshold = bot_mod.DEFAULT_LONG_RESPONSE_FILE_THRESHOLD
        self.assertEqual(self.bot.long_response_file_threshold, 4000)
        normal_3101 = ("Detailed explanation sentence. " * 100) + "x" * 1
        self.assertEqual(len(normal_3101), 3101)
        msg_normal = _make_discord_message(131, "explain how CPU caches work", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=False)),
        ) as mock_dec_norm, patch.object(
            bot_mod, "get_llm_response", new=AsyncMock(return_value=normal_3101)
        ):
            asyncio.run(self.bot.on_message(msg_normal))
        self.assertTrue(mock_dec_norm.call_args.kwargs["allow_file_output"])
        # Only initial status reply; no file attachment reply; second chunk sent via channel.send
        self.assertEqual(msg_normal.reply.call_count, 1)
        self.assertEqual(msg_normal.channel.send.await_count, 1)

        # 2. Normal response exceeding 4,000 chars attaches as response.md with length header
        very_long = "## History of Rome\n\n" + ("Paragraph content here. " * 180)
        self.assertGreater(len(very_long), 4000)
        msg_long = _make_discord_message(132, "give me a full history of Rome", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=False)),
        ), patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value=very_long)):
            asyncio.run(self.bot.on_message(msg_long))
        self.assertEqual(msg_long.reply.call_count, 2)
        long_kwargs = msg_long.reply.call_args_list[1].kwargs
        self.assertEqual(long_kwargs["file"].filename, "response.md")
        self.assertIn("Response is ", long_kwargs["content"])

        # 3a. Standalone single-code-block Python program unwraps fences and attaches as script.py
        raw_py = "def step():\n    return 42\n\n" * 45
        program_out = f"```python\n{raw_py}```"
        self.assertGreaterEqual(len(program_out), bot_mod.FILE_OUTPUT_TASK_MIN_CHARS)
        self.assertLess(len(program_out), 4000)
        msg_prog = _make_discord_message(133, "write a python program to manage todos", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=True)),
        ), patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value=program_out)):
            asyncio.run(self.bot.on_message(msg_prog))
        self.assertEqual(msg_prog.reply.call_count, 2)
        prog_kwargs = msg_prog.reply.call_args_list[1].kwargs
        self.assertEqual(prog_kwargs["file"].filename, "script.py")
        self.assertIn("Output attached as `script.py`", prog_kwargs["content"])
        self.assertIn("```python", prog_kwargs["content"])  # Preview keeps syntax-highlighted fence
        attached_py = prog_kwargs["file"].fp.read().decode("utf-8")
        self.assertFalse(attached_py.startswith("```"))  # Attached .py has fences stripped
        self.assertEqual(attached_py, raw_py[:-1])

        # 3b. Mixed prose + code block stays response.md (never strips explanation)
        mixed_out = "Here is the Python todo manager:\n\n" + program_out + "\n\nRun it with `python3 script.py`."
        msg_mixed = _make_discord_message(137, "write a python program with usage instructions", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=True)),
        ), patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value=mixed_out)):
            asyncio.run(self.bot.on_message(msg_mixed))
        self.assertEqual(msg_mixed.reply.call_count, 2)
        mixed_kwargs = msg_mixed.reply.call_args_list[1].kwargs
        self.assertEqual(mixed_kwargs["file"].filename, "response.md")
        self.assertEqual(mixed_kwargs["file"].fp.read().decode("utf-8"), mixed_out)

        # 3c. Helper edge cases: multi-block stays .md, standalone JSON/SRT unwrap properly
        two_blocks = "```python\na = 1\n```\n```python\nb = 2\n```"
        fn_two, body_two = bot_mod._prepare_response_file_attachment(two_blocks, "two scripts", [], [], None)
        self.assertEqual(fn_two, "response.md")
        self.assertEqual(body_two, two_blocks)

        fn_json, body_json = bot_mod._prepare_response_file_attachment('```json\n{"ok": true}\n```', "config", [], [], None)
        self.assertEqual(fn_json, "data.json")
        self.assertEqual(body_json, '{"ok": true}')

        fn_srt, body_srt = bot_mod._prepare_response_file_attachment(
            "```srt\n1\n00:00:00,000 --> 00:00:02,000\nHello\n```",
            "transcribe this",
            [{"title": "Demo Clip"}],
            [],
            media_utils.VIDEO_MODE_TRANSCRIPT_ONLY,
        )
        self.assertEqual(fn_srt, "transcript_demo_clip.srt")
        self.assertEqual(body_srt, "1\n00:00:00,000 --> 00:00:02,000\nHello")

        # 4. Very short output (120 chars) on wants_file_output=True without explicit request stays inline
        short_transcript = "They said: Hey, don't forget to pick up milk on the way home."
        msg_short = _make_discord_message(134, "transcribe this quick voice note", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=True)),
        ), patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value=short_transcript)):
            asyncio.run(self.bot.on_message(msg_short))
        self.assertEqual(msg_short.reply.call_count, 1)  # No attachment; edited inline

        # 5. Explicit .txt request ("put this in a .txt file") honors .txt even when short
        msg_explicit = _make_discord_message(135, "put a 3-item grocery list in a .txt file", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=True)),
        ), patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="- Milk\n- Bread\n- Eggs")):
            asyncio.run(self.bot.on_message(msg_explicit))
        self.assertEqual(msg_explicit.reply.call_count, 2)
        self.assertEqual(msg_explicit.reply.call_args_list[1].kwargs["file"].filename, "response.txt")

        # 6. Threshold 0 disables ALL file attachments and passes allow_file_output=False
        self.bot.long_response_file_threshold = 0
        msg_off = _make_discord_message(136, "put this program in a text file", bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(wants_file_output=True)),
        ) as mock_dec_off, patch.object(
            bot_mod, "get_llm_response", new=AsyncMock(return_value=program_out)
        ):
            asyncio.run(self.bot.on_message(msg_off))
        self.assertFalse(mock_dec_off.call_args.kwargs["allow_file_output"])
        self.assertEqual(msg_off.reply.call_count, 1)  # No file attachment when disabled

    def test_video_embeds_not_classified_as_images_and_thumbs_skipped(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_embed = SimpleNamespace(
            type="video",
            url=yt_url,
            title="Chain Manufacturing",
            thumbnail=SimpleNamespace(url="https://cdn.example.com/custom-proxy-thumb.jpg", proxy_url="https://images-ext-1.discordapp.net/external/abc/thumb.jpg"),
            image=None,
            video=SimpleNamespace(url="https://www.youtube.com/embed/9hE5-98ZeCg"),
            author=None,
            description="",
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg_yt = _make_discord_message(201, f"what happens in {yt_url}", embeds=[yt_embed], bot_user=self.bot.user)
        info_yt = bot_mod._inspect_message_media(msg_yt)
        self.assertTrue(info_yt["has_video_media"])
        self.assertFalse(info_yt["has_image_media"])

        # Forwarded YouTube link snapshot also does not set has_image_media=True
        snap = SimpleNamespace(content=yt_url, attachments=[], embeds=[yt_embed])
        msg_fwd = _make_discord_message(202, "what happens in this?", bot_user=self.bot.user)
        msg_fwd.message_snapshots = [snap]
        info_fwd = bot_mod._inspect_message_media(msg_fwd)
        self.assertTrue(info_fwd["has_video_media"])
        self.assertFalse(info_fwd["has_image_media"])

        # Direct .mp4 video embed does not set has_image_media=True
        mp4_embed = SimpleNamespace(
            type="video",
            url="https://cdn.example.com/clip.mp4",
            title="Demo",
            thumbnail=SimpleNamespace(url="https://cdn.example.com/clip_thumb.jpg", proxy_url=None),
            image=None,
            video=SimpleNamespace(url="https://cdn.example.com/clip.mp4"),
            author=None,
            description="",
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg_mp4 = _make_discord_message(203, "watch this", embeds=[mp4_embed], bot_user=self.bot.user)
        info_mp4 = bot_mod._inspect_message_media(msg_mp4)
        self.assertTrue(info_mp4["has_video_media"])
        self.assertFalse(info_mp4["has_image_media"])

        # Message with YouTube link + real PNG attachment has BOTH flags and skips ONLY the thumbnail
        # even when should_process_video=False
        png_att = SimpleNamespace(
            id=501, filename="diagram.png", content_type="image/png", size=128,
            read=AsyncMock(return_value=b"\x89PNG\r\n\x1a\nfake"),
        )
        msg_combo = _make_discord_message(
            204,
            f"compare this image to {yt_url}",
            attachments=[png_att],
            embeds=[yt_embed],
            bot_user=self.bot.user,
        )
        info_combo = bot_mod._inspect_message_media(msg_combo)
        self.assertTrue(info_combo["has_video_media"])
        self.assertTrue(info_combo["has_image_media"])

        dec_img_only = decision_agent.RoutingDecision(needs_image_processing=True, needs_video_processing=False)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=dec_img_only)), \
             patch.object(bot_mod, "_fetch_image_from_url", new=AsyncMock()) as mock_thumb_dl, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Compared diagram.")) as mock_llm:
            asyncio.run(self.bot.on_message(msg_combo))
        mock_thumb_dl.assert_not_called()
        imgs = mock_llm.call_args.kwargs.get("images") or []
        self.assertEqual(len(imgs), 1)
        self.assertEqual(imgs[0].get("mime_type"), "image/png")

    def test_agentic_video_sets_medium_thinking_only_on_minimal_models(self):
        self.assertTrue(llm_client_gemini._model_defaults_to_minimal_thinking("gemini-3.5-flash-lite"))
        self.assertTrue(llm_client_gemini._model_defaults_to_minimal_thinking("models/gemini-3.1-flash-lite"))
        self.assertFalse(llm_client_gemini._model_defaults_to_minimal_thinking("gemini-3.6-flash"))
        self.assertFalse(llm_client_gemini._model_defaults_to_minimal_thinking("gemini-4-hydrogen"))

        captured = []

        def _capture_handler(method, url, **kwargs):
            captured.append({"url": url, "json": kwargs.get("json_body")})
            return _FakeAsyncResponse(
                status=200,
                lines=[
                    b'data: {"candidates":[{"content":{"parts":[{"text":"Chain links are forged."}]},"finishReason":"STOP"}]}\n',
                    b"data: [DONE]\n",
                ],
            )

        fake_aio = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_capture_handler),
        )
        yt_vid = [{"uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg", "is_youtube": True}]

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio):
            for model, vmode in (
                ("gemini-3.5-flash-lite", media_utils.VIDEO_MODE_AGENTIC),
                ("gemini-3.6-flash", media_utils.VIDEO_MODE_AGENTIC),
                ("gemini-4-hydrogen", media_utils.VIDEO_MODE_AGENTIC),
                ("gemini-3.5-flash-lite", media_utils.VIDEO_MODE_AUDIO_ONLY),
            ):
                asyncio.run(
                    llm_client_gemini._execute_gemini_media_request(
                        model_name=model,
                        prompt="What happens?",
                        system_prompt="Sys",
                        history=[],
                        videos=yt_vid,
                        video_mode=vmode,
                        api_key="test-key",
                    )
                )

        self.assertEqual(
            captured[0]["json"]["generationConfig"].get("thinkingConfig"),
            {"thinkingLevel": "MEDIUM"},
        )
        self.assertNotIn("thinkingConfig", captured[1]["json"]["generationConfig"])
        self.assertNotIn("thinkingConfig", captured[2]["json"]["generationConfig"])
        self.assertNotIn("thinkingConfig", captured[3]["json"]["generationConfig"])

    def test_cache_and_dedup_reject_errors_and_process_media_leakage(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_key = media_utils.build_media_dedup_key("video", youtube_id="9hE5-98ZeCg")
        leaked = (
            "Asian industrial clip showing steel cable anchorage.\n\n"
            "Let's run `process_media` to inspect the video content accurately."
        )
        self.assertFalse(bot_mod._is_cacheable_media_response(leaked))
        self.assertFalse(bot_mod._is_cacheable_media_response("⚠️ API error"))
        self.assertFalse(bot_mod._is_cacheable_media_response("🚫 Blocked"))
        self.assertFalse(bot_mod._is_cacheable_media_response("   "))
        self.assertTrue(bot_mod._is_cacheable_media_response("A worker bends and welds chain links."))

        self.bot._media_cache.clear()
        self.bot.cache_media_result([{"dedup_key": yt_key, "label": "Chain"}], kind="video", summary_text=leaked, mode="agentic")
        self.assertEqual(len(self.bot._media_cache), 0)

        msg = _make_discord_message(205, f"what happens in {yt_url}", bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value={
                 "duration_seconds": 45.0, "is_live": False, "is_private_or_unavailable": False, "title": "Chain"
             })), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value=leaked)):
            asyncio.run(self.bot.on_message(msg))
        self.assertEqual(len(self.bot._media_cache), 0)
        self.assertEqual(self.bot.find_already_processed_media(55, [yt_key]), [])

    def test_decision_prompts_separate_images_and_video(self):
        q_vid_only = decision_agent._build_decisions_api_questions(
            allow_web_search=False,
            has_media=False,
            allow_image_generation=False,
            has_video=True,
            allow_video=True,
        )
        self.assertNotIn("image_processing", q_vid_only)
        self.assertIn("video_processing", q_vid_only)
        self.assertNotIn("significant API cost", q_vid_only["video_processing"]["instructions"])
        self.assertIn("what happens in", q_vid_only["video_processing"]["criteria"]["true_description"])

        q_both = decision_agent._build_decisions_api_questions(
            allow_web_search=False,
            has_media=True,
            allow_image_generation=False,
            has_video=True,
            allow_video=True,
            video_already_processed=True,
        )
        self.assertIn("link-preview thumbnails", q_both["image_processing"]["criteria"]["false_description"])
        self.assertIn("incomplete or does not answer", q_both["video_processing"]["criteria"]["true_description"])

        ctx_text = decision_agent.format_media_context_summary({
            "has_video_candidates": True,
            "already_processed_videos": [{"label": "Chain", "mode": "agentic", "summary": "Old summary."}],
        })
        self.assertNotIn("WARNING:", ctx_text)
        self.assertIn("ONLY if that summary already accurately and completely answers", ctx_text)

        vmode_criteria = q_vid_only["video_processing_mode"]["criteria"]
        self.assertIn("general video summaries", vmode_criteria["agentic"])
        self.assertIn("NOT for general video summaries", vmode_criteria["transcript_only"])
        self.assertNotIn("purely speech/dialogue Q&A or summaries", vmode_criteria["transcript_only"])

        sys_prompt = decision_agent._build_decision_system_prompt(
            allow_web_search=False,
            has_media=False,
            has_video=True,
            allow_video=True,
            ask_video_mode=True,
        )
        self.assertIn("do NOT use for general video summaries", sys_prompt)

    def test_hls_bluesky_and_social_video_embed_classification(self):
        bsky_post_url = "https://mu.social/profile/hypv.bsky.social/post/3n5ssm3umvk2y"
        bsky_m3u8 = (
            "https://video.bsky.app/watch/"
            "did%3Aplc%3A73hkwya2rrrfg26vdcwnmo6p/"
            "bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u/"
            "playlist.m3u8"
        )
        bsky_thumb = (
            "https://video.bsky.app/watch/"
            "did%3Aplc%3A73hkwya2rrrfg26vdcwnmo6p/"
            "bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u/"
            "thumbnail.jpg"
        )

        # Both type="article" and type="video" Bluesky / mu.social embeds are video-only
        for emb_type in ("article", "video"):
            bsky_embed = SimpleNamespace(
                type=emb_type,
                url=bsky_post_url,
                title="julia",
                author=SimpleNamespace(name="julia (@hypv.bsky.social)"),
                description="clip",
                thumbnail=SimpleNamespace(url=bsky_thumb, proxy_url=None),
                image=None,
                video=SimpleNamespace(url=bsky_m3u8, proxy_url=None),
                fields=[],
                footer=None,
                timestamp=None,
            )
            msg = _make_discord_message(301, f"what happens in {bsky_post_url}", embeds=[bsky_embed], bot_user=self.bot.user)
            info = bot_mod._inspect_message_media(msg)
            self.assertTrue(info["has_video_media"], msg=f"Failed for type={emb_type}")
            self.assertFalse(info["has_image_media"], msg=f"Failed for type={emb_type}")
            self.assertEqual(info["video_urls"], [bsky_m3u8])
            self.assertEqual(info["embeds"], [])

        # Extensionless FxTwitter video embed (proxy domain in text vs x.com in embed.url)
        fx_embed = SimpleNamespace(
            type="video",
            url="https://x.com/u/status/123456",
            title="Tweet",
            author=SimpleNamespace(name="User"),
            description="Look",
            thumbnail=SimpleNamespace(url="https://pbs.twimg.com/thumb.jpg", proxy_url=None),
            image=None,
            video=SimpleNamespace(url="https://d.fxtwitter.com/u/status/123456", proxy_url=None),
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg_fx = _make_discord_message(302, "https://fxtwitter.com/u/status/123456", embeds=[fx_embed], bot_user=self.bot.user)
        info_fx = bot_mod._inspect_message_media(msg_fx)
        self.assertTrue(info_fx["has_video_media"])
        self.assertFalse(info_fx["has_image_media"])
        self.assertEqual(info_fx["video_urls"], ["https://d.fxtwitter.com/u/status/123456"])
        self.assertEqual(info_fx["embeds"], [])

        # Tenor gifv remains non-video image embed
        gifv_embed = SimpleNamespace(
            type="gifv",
            url="https://tenor.com/view/cat-12345",
            title="Cat GIF",
            author=None,
            description="",
            thumbnail=SimpleNamespace(url="https://media.tenor.com/cat.png", proxy_url=None),
            image=None,
            video=SimpleNamespace(url="https://media.tenor.com/cat.mp4", proxy_url=None),
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg_gif = _make_discord_message(303, "funny cat", embeds=[gifv_embed], bot_user=self.bot.user)
        info_gif = bot_mod._inspect_message_media(msg_gif)
        self.assertFalse(info_gif["has_video_media"])
        self.assertTrue(info_gif["has_image_media"])

        # Spotify / Vimeo HTML iframe embeds are NOT misclassified as downloadable video
        for iframe_url in (
            "https://open.spotify.com/embed/track/abc123",
            "https://player.vimeo.com/video/123456",
        ):
            iframe_emb = SimpleNamespace(
                type="video",
                url=iframe_url,
                title="Player",
                author=None,
                description="",
                thumbnail=SimpleNamespace(url="https://cdn.example.com/thumb.jpg", proxy_url=None),
                image=None,
                video=SimpleNamespace(url=iframe_url, proxy_url=None),
                fields=[],
                footer=None,
                timestamp=None,
            )
            msg_if = _make_discord_message(304, "listen", embeds=[iframe_emb], bot_user=self.bot.user)
            info_if = bot_mod._inspect_message_media(msg_if)
            self.assertFalse(info_if["has_video_media"], msg=iframe_url)

        # Bluesky URL parser
        parsed_enc = media_utils.parse_bluesky_video_url(bsky_m3u8)
        self.assertEqual(
            parsed_enc,
            ("did:plc:73hkwya2rrrfg26vdcwnmo6p", "bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u"),
        )
        parsed_cdn = media_utils.parse_bluesky_video_url(
            "https://video.cdn.bsky.app/hls/did:plc:73hkwya2rrrfg26vdcwnmo6p/bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u/360p/video0.ts"
        )
        self.assertEqual(
            parsed_cdn,
            ("did:plc:73hkwya2rrrfg26vdcwnmo6p", "bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u"),
        )
        parsed_web = media_utils.parse_bluesky_video_url(
            "https://video.bsky.app/watch/did%3Aweb%3Aexample.com/bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u/playlist.m3u8"
        )
        self.assertEqual(
            parsed_web,
            ("did:web:example.com", "bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u"),
        )
        self.assertIsNone(media_utils.parse_bluesky_video_url("https://example.com/watch/did:plc:abc/bafkreiauwo34fav/playlist.m3u8"))

        # HLS master & media playlist parsing
        master = (
            "#EXTM3U\n"
            '#EXT-X-STREAM-INF:BANDWIDTH=3900000,RESOLUTION=720x1026,CODECS="avc1.4d401f,mp4a.40.2"\n'
            "720p/video.m3u8\n"
            '#EXT-X-STREAM-INF:BANDWIDTH=1085000,RESOLUTION=360x514,CODECS="avc1.4d401e,mp4a.40.2"\n'
            "360p/video.m3u8\n"
        )
        variants = media_utils.parse_hls_master_variants(master, "https://cdn.example.com/vid/playlist.m3u8")
        self.assertEqual(len(variants), 2)
        self.assertEqual(variants[0]["url"], "https://cdn.example.com/vid/360p/video.m3u8")

        vod_ts = (
            "#EXTM3U\n"
            "#EXT-X-PLAYLIST-TYPE:VOD\n"
            "#EXTINF:6.000,\nvideo0.ts\n"
            "#EXTINF:4.500,\nvideo1.ts\n"
            "#EXT-X-ENDLIST\n"
        )
        p_ts = media_utils.parse_hls_media_playlist(vod_ts, "https://cdn.example.com/vid/360p/video.m3u8")
        self.assertTrue(p_ts["is_vod"])
        self.assertFalse(p_ts["is_live"])
        self.assertFalse(p_ts["is_fmp4"])
        self.assertFalse(p_ts["is_encrypted"])
        self.assertEqual(p_ts["duration_seconds"], 10.5)

        live_m3u8 = "#EXTM3U\n#EXTINF:2.0,\nseg0.ts\n"
        p_live = media_utils.parse_hls_media_playlist(live_m3u8, "https://cdn.example.com/live/index.m3u8")
        self.assertTrue(p_live["is_live"])
        self.assertFalse(p_live["is_vod"])

        fmp4_enc = (
            "#EXTM3U\n"
            '#EXT-X-KEY:METHOD=AES-128,URI="https://cdn.example.com/key"\n'
            '#EXT-X-MAP:URI="init.mp4"\n'
            "#EXTINF:3.0,\nseg0.m4s\n"
            "#EXT-X-ENDLIST\n"
        )
        p_fmp4 = media_utils.parse_hls_media_playlist(fmp4_enc, "https://cdn.example.com/vid/video.m3u8")
        self.assertTrue(p_fmp4["is_fmp4"])
        self.assertTrue(p_fmp4["is_encrypted"])
        self.assertEqual(p_fmp4["init_segment_url"], "https://cdn.example.com/vid/init.mp4")

    def test_bluesky_mu_social_video_end_to_end_and_fail_closed(self):
        bsky_post_url = "https://mu.social/profile/hypv.bsky.social/post/3n5ssm3umvk2y"
        bsky_m3u8 = (
            "https://video.bsky.app/watch/"
            "did%3Aplc%3A73hkwya2rrrfg26vdcwnmo6p/"
            "bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u/"
            "playlist.m3u8"
        )
        bsky_thumb = "https://video.bsky.app/watch/did%3Aplc%3A73hkwya2rrrfg26vdcwnmo6p/bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u/thumbnail.jpg"
        bsky_embed = SimpleNamespace(
            type="article",
            url=bsky_post_url,
            title="julia",
            author=SimpleNamespace(name="julia (@hypv.bsky.social)"),
            description="",
            thumbnail=SimpleNamespace(url=bsky_thumb, proxy_url=None),
            image=None,
            video=SimpleNamespace(url=bsky_m3u8, proxy_url=None),
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg = _make_discord_message(310, f"what happens in this video? {bsky_post_url}", embeds=[bsky_embed], bot_user=self.bot.user)
        pds_blob_url = "https://inkcap.us-east.host.bsky.network/xrpc/com.atproto.sync.getBlob?did=did%3Aplc%3A73hkwya2rrrfg26vdcwnmo6p&cid=bafkreiauwo34favsiuudb2222obem65danopmkd6gla7tfdozlzo64ip3u"

        uploaded = {
            "name": "files/bsky123",
            "uri": "https://generativelanguage.googleapis.com/v1beta/files/bsky123",
            "mime_type": "video/mp4",
            "video_duration_seconds": 94.6,
            "bytes_uploaded": 36993735,
        }
        hls_ok = {
            "is_vod": True,
            "is_live": False,
            "is_encrypted": False,
            "is_fmp4": False,
            "duration_seconds": 94.6,
            "segment_urls": ["https://video.bsky.app/seg0.ts"],
            "error": None,
        }

        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_hls_playlist", new=AsyncMock(return_value=hls_ok)), \
             patch.object(bot_mod, "resolve_bluesky_blob_url", new=AsyncMock(return_value=pds_blob_url)) as mock_resolve, \
             patch.object(bot_mod, "upload_gemini_file_from_url", new=AsyncMock(return_value=uploaded)) as mock_stream_up, \
             patch.object(bot_mod, "delete_gemini_file", new=AsyncMock()) as mock_del, \
             patch.object(bot_mod, "_fetch_image_from_url", new=AsyncMock()) as mock_thumb_dl, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Chain links are forged in sequence.")) as mock_llm:
            asyncio.run(self.bot.on_message(msg))

        mock_thumb_dl.assert_not_called()
        mock_resolve.assert_awaited_once()
        mock_stream_up.assert_awaited_once()
        sent_videos = mock_llm.call_args.kwargs.get("videos") or []
        self.assertEqual(len(sent_videos), 1)
        self.assertEqual(sent_videos[0]["gemini_file_uri"], uploaded["uri"])
        self.assertEqual(sent_videos[0]["mime_type"], "video/mp4")
        self.assertEqual(sent_videos[0]["duration_seconds"], 94.6)
        mock_del.assert_awaited_once_with("files/bsky123")

        # Fail-closed for live HLS stream before resolving/uploading
        msg_live = _make_discord_message(311, f"what happens in this video? {bsky_post_url}", embeds=[bsky_embed], bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_hls_playlist", new=AsyncMock(return_value={"is_live": True, "is_vod": False, "duration_seconds": 30.0, "error": None})), \
             patch.object(bot_mod, "resolve_bluesky_blob_url", new=AsyncMock()) as mock_res_live, \
             patch.object(bot_mod, "upload_gemini_file_from_url", new=AsyncMock()) as mock_up_live:
            asyncio.run(self.bot.on_message(msg_live))
        mock_res_live.assert_not_called()
        mock_up_live.assert_not_called()
        edits_live = " ".join(str(c.kwargs.get("content", "")) for c in msg_live._status_msg.edit.call_args_list)
        self.assertIn("Live Stream Blocked", edits_live)

        # Fail-closed for over-duration HLS stream (> 180s local max) before resolving/uploading
        msg_long = _make_discord_message(312, f"what happens in this video? {bsky_post_url}", embeds=[bsky_embed], bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_hls_playlist", new=AsyncMock(return_value={"is_live": False, "is_vod": True, "duration_seconds": 400.0, "error": None})), \
             patch.object(bot_mod, "resolve_bluesky_blob_url", new=AsyncMock()) as mock_res_long, \
             patch.object(bot_mod, "upload_gemini_file_from_url", new=AsyncMock()) as mock_up_long:
            asyncio.run(self.bot.on_message(msg_long))
        mock_res_long.assert_not_called()
        mock_up_long.assert_not_called()
        edits_long = " ".join(str(c.kwargs.get("content", "")) for c in msg_long._status_msg.edit.call_args_list)
        self.assertIn("Video Too Long", edits_long)

    def test_html_embed_video_rejected_cleanly(self):
        fx_embed = SimpleNamespace(
            type="video",
            url="https://x.com/u/status/999999",
            title="Video",
            author=None,
            description="",
            thumbnail=SimpleNamespace(url="https://pbs.twimg.com/thumb.jpg", proxy_url=None),
            image=None,
            video=SimpleNamespace(url="https://d.fxtwitter.com/u/status/999999", proxy_url=None),
            fields=[],
            footer=None,
            timestamp=None,
        )
        msg = _make_discord_message(315, "what happens in https://fxtwitter.com/u/status/999999", embeds=[fx_embed], bot_user=self.bot.user)

        def _html_handler(method, url, **kwargs):
            return _FakeAsyncResponse(
                status=200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                chunks=[b"<html>player</html>"],
            )

        fake_aio = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda headers=None, timeout=None: _FakeClientSession(_html_handler),
        )
        with patch.object(bot_mod, "aiohttp", fake_aio), \
             patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock()) as mock_llm:
            asyncio.run(self.bot.on_message(msg))
        mock_llm.assert_not_called()
        edits = " ".join(str(c.kwargs.get("content", "")) for c in msg._status_msg.edit.call_args_list)
        self.assertIn("web page/player", edits)

    def test_upload_gemini_file_from_url_chunked_streaming(self):
        payload = b"A" * 1024 + b"B" * 1024 + b"C" * 452  # 2500 bytes
        calls = []

        def _stream_handler(method, url, **kwargs):
            calls.append({
                "method": method,
                "url": url,
                "headers": dict(kwargs.get("headers") or {}),
                "data_len": len(kwargs.get("data")) if kwargs.get("data") is not None else None,
            })
            if method == "GET" and url == "https://pds.example/video":
                return _FakeAsyncResponse(
                    status=200,
                    headers={"Content-Type": "video/mp4", "Content-Length": str(len(payload))},
                    chunks=[payload[i:i + 500] for i in range(0, len(payload), 500)],
                )
            if method == "POST" and url == llm_client_gemini.GEMINI_FILES_UPLOAD_URL:
                return _FakeAsyncResponse(
                    status=200,
                    headers={"X-Goog-Upload-URL": "https://upload.example/session-1"},
                    text_body="{}",
                )
            if method == "POST" and url == "https://upload.example/session-1":
                cmd = (kwargs.get("headers") or {}).get("X-Goog-Upload-Command")
                if cmd == "upload, finalize":
                    return _FakeAsyncResponse(
                        status=200,
                        text_body=json.dumps({
                            "file": {
                                "name": "files/chunked1",
                                "uri": "https://generativelanguage.googleapis.com/v1beta/files/chunked1",
                                "mimeType": "video/mp4",
                                "state": "PROCESSING",
                            }
                        }),
                    )
                return _FakeAsyncResponse(status=200, text_body="{}")
            if method == "GET" and url.endswith("/files/chunked1"):
                return _FakeAsyncResponse(
                    status=200,
                    text_body=json.dumps({
                        "file": {
                            "name": "files/chunked1",
                            "uri": "https://generativelanguage.googleapis.com/v1beta/files/chunked1",
                            "mimeType": "video/mp4",
                            "state": "ACTIVE",
                            "videoMetadata": {"videoDuration": "94.6s"},
                        }
                    }),
                )
            raise AssertionError(f"Unexpected call: {method} {url}")

        fake_aio = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_stream_handler),
        )
        with patch.object(llm_client_gemini, "aiohttp", fake_aio), \
             patch.object(llm_client_gemini, "GEMINI_FILES_UPLOAD_CHUNK_SIZE", 1024), \
             patch.object(llm_client_gemini.asyncio, "sleep", new=AsyncMock()):
            res = asyncio.run(
                llm_client_gemini.upload_gemini_file_from_url(
                    "https://pds.example/video",
                    mime_type="video/mp4",
                    display_name="bluesky.mp4",
                    max_size=10000,
                    api_key="test-key",
                )
            )

        self.assertEqual(res["name"], "files/chunked1")
        self.assertEqual(res["video_duration_seconds"], 94.6)
        self.assertEqual(res["bytes_uploaded"], 2500)

        up_posts = [c for c in calls if c["method"] == "POST" and c["url"] == "https://upload.example/session-1"]
        self.assertEqual(len(up_posts), 3)
        self.assertEqual((up_posts[0]["headers"]["X-Goog-Upload-Offset"], up_posts[0]["data_len"], up_posts[0]["headers"]["X-Goog-Upload-Command"]), ("0", 1024, "upload"))
        self.assertEqual((up_posts[1]["headers"]["X-Goog-Upload-Offset"], up_posts[1]["data_len"], up_posts[1]["headers"]["X-Goog-Upload-Command"]), ("1024", 1024, "upload"))
        self.assertEqual((up_posts[2]["headers"]["X-Goog-Upload-Offset"], up_posts[2]["data_len"], up_posts[2]["headers"]["X-Goog-Upload-Command"]), ("2048", 452, "upload, finalize"))

        # HTML response rejected immediately
        def _html_src(method, url, **kwargs):
            return _FakeAsyncResponse(status=200, headers={"Content-Type": "text/html"}, chunks=[b"<html>"])

        fake_aio_html = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_html_src),
        )
        with patch.object(llm_client_gemini, "aiohttp", fake_aio_html):
            with self.assertRaises(ValueError):
                asyncio.run(llm_client_gemini.upload_gemini_file_from_url("https://pds.example/html", api_key="test-key"))

        # Oversized stream rejected immediately
        def _big_src(method, url, **kwargs):
            if method == "POST" and url == llm_client_gemini.GEMINI_FILES_UPLOAD_URL:
                return _FakeAsyncResponse(
                    status=200,
                    headers={"X-Goog-Upload-URL": "https://upload.example/session-big"},
                    text_body="{}",
                )
            return _FakeAsyncResponse(status=200, headers={"Content-Type": "video/mp4"}, chunks=[b"X" * 600, b"Y" * 600])

        fake_aio_big = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_big_src),
        )
        with patch.object(llm_client_gemini, "aiohttp", fake_aio_big):
            with self.assertRaises(ValueError):
                asyncio.run(llm_client_gemini.upload_gemini_file_from_url("https://pds.example/big", max_size=1000, api_key="test-key"))

    def test_youtube_data_api_and_login_required_classification(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        api_cases = [
            (
                "public",
                {
                    "items": [{
                        "snippet": {
                            "title": "Public Demo",
                            "channelTitle": "TestChannel",
                            "description": "A clean public clip.",
                            "tags": ["demo", "test"],
                            "liveBroadcastContent": "none",
                        },
                        "contentDetails": {"duration": "PT2M5S", "contentRating": {}},
                        "status": {"privacyStatus": "public"},
                    }]
                },
                {
                    "title": "Public Demo",
                    "channel_title": "TestChannel",
                    "description": "A clean public clip.",
                    "tags": ["demo", "test"],
                    "duration_seconds": 125.0,
                    "privacy_status": "public",
                    "is_age_restricted": False,
                    "is_unlisted": False,
                    "is_private_or_unavailable": False,
                    "metadata_source": "youtube_api",
                },
            ),
            (
                "age_restricted",
                {
                    "items": [{
                        "snippet": {
                            "title": "Intense Documentary",
                            "channelTitle": "HistoryLab",
                            "description": "Contains graphic battlefield photography.",
                            "tags": ["history", "warning"],
                            "liveBroadcastContent": "none",
                        },
                        "contentDetails": {
                            "duration": "PT3M10S",
                            "contentRating": {"ytRating": "ytAgeRestricted"},
                        },
                        "status": {"privacyStatus": "public"},
                    }]
                },
                {
                    "duration_seconds": 190.0,
                    "is_age_restricted": True,
                    "requires_sign_in": True,
                    "is_private_or_unavailable": False,
                    "is_unlisted": False,
                },
            ),
            (
                "unlisted",
                {
                    "items": [{
                        "snippet": {
                            "title": "Internal Review",
                            "channelTitle": "Team",
                            "description": "Unlisted walkthrough.",
                            "liveBroadcastContent": "none",
                        },
                        "contentDetails": {"duration": "PT1M0S"},
                        "status": {"privacyStatus": "unlisted"},
                    }]
                },
                {
                    "is_unlisted": True,
                    "unavailable_reason": "unlisted",
                    "privacy_status": "unlisted",
                    "is_private_or_unavailable": False,
                },
            ),
            (
                "private_empty",
                {"items": []},
                {
                    "is_private_or_unavailable": True,
                    "unavailable_reason": "private",
                    "metadata_source": "youtube_api",
                },
            ),
        ]
        captured_urls = []
        for label, payload, expected in api_cases:
            def _make_api_handler(body_dict):
                def _handler(method, url, **kwargs):
                    captured_urls.append(url)
                    return _FakeAsyncResponse(status=200, text_body=json.dumps(body_dict))
                return _handler

            fake_aio = SimpleNamespace(
                ClientTimeout=lambda total=None: SimpleNamespace(total=total),
                ClientSession=lambda *args, **kwargs: _FakeClientSession(_make_api_handler(payload)),
            )
            with patch.dict(os.environ, {"YOUTUBE_API_KEY": ""}, clear=False), \
                 patch.object(media_utils, "aiohttp", fake_aio):
                res = asyncio.run(media_utils.probe_youtube_metadata(yt_url, api_key="AIzaTestKey123"))
            for k, v in expected.items():
                self.assertEqual(res.get(k), v, msg=f"{label}:{k}")
        self.assertTrue(all("part=contentDetails,snippet,liveStreamingDetails,status" in u for u in captured_urls))
        self.assertTrue(all("key=AIzaTestKey123" in u for u in captured_urls))

        # HTML LOGIN_REQUIRED classification
        html_cases = [
            (
                "age",
                '<meta property="og:title" content="Age Gated Clip"><meta property="og:description" content="Viewer discretion advised."><script>var ytInitialPlayerResponse = {"playabilityStatus":{"status":"LOGIN_REQUIRED","reason":"Sign in to confirm your age"}};</script>',
                {"is_private_or_unavailable": True, "is_age_restricted": True, "requires_sign_in": True, "unavailable_reason": "age_restricted", "title": "Age Gated Clip", "description": "Viewer discretion advised."},
            ),
            (
                "bot_check",
                '<script>var ytInitialPlayerResponse = {"playabilityStatus":{"status":"LOGIN_REQUIRED","reason":"Sign in to confirm you\'re not a bot"}};</script>',
                {"is_private_or_unavailable": True, "requires_sign_in": True, "unavailable_reason": "bot_check"},
            ),
            (
                "private",
                '<script>var ytInitialPlayerResponse = {"playabilityStatus":{"status":"LOGIN_REQUIRED","reason":"Private video"}};</script>',
                {"is_private_or_unavailable": True, "unavailable_reason": "private"},
            ),
        ]
        for label, html_body, expected in html_cases:
            def _make_html_handler(body):
                def _handler(method, url, **kwargs):
                    return _FakeAsyncResponse(status=200, text_body=body)
                return _handler

            fake_aio = SimpleNamespace(
                ClientTimeout=lambda total=None: SimpleNamespace(total=total),
                ClientSession=lambda *args, **kwargs: _FakeClientSession(_make_html_handler(html_body)),
            )
            with patch.dict(os.environ, {"YOUTUBE_API_KEY": ""}, clear=False), \
                 patch.object(media_utils, "aiohttp", fake_aio):
                res = asyncio.run(media_utils.probe_youtube_metadata(yt_url))
            for k, v in expected.items():
                self.assertEqual(res.get(k), v, msg=f"html:{label}:{k}")

        # format_youtube_public_metadata includes rating & fields
        formatted = media_utils.format_youtube_public_metadata({
            "title": "Intense Doc",
            "channel_title": "HistoryLab",
            "duration_seconds": 190.0,
            "is_age_restricted": True,
            "tags": ["history", "cw"],
            "description": "Viewer warning.",
            "canonical_url": yt_url,
        })
        self.assertIn("Age-Restricted (18+ / sign-in required on YouTube)", formatted)
        self.assertIn("Channel: HistoryLab", formatted)
        self.assertIn("Duration: 3:10", formatted)

    def test_youtube_api_key_persistence_and_info_masking(self):
        secret_key = "AIzaSuperSecretNeverLeak999"
        cwd = os.getcwd()
        os.chdir(self._tmp.name)
        try:
            b = _make_bot(self._tmp.name)
            b.youtube_api_key = secret_key
            bot_mod.LLMBot.save_settings(b)
            with open("settings.json", "r") as f:
                saved = json.load(f)
            self.assertEqual(saved["youtube_api_key"], secret_key)
            self.assertEqual(b.get_youtube_api_key(), secret_key)
            self.assertEqual(b.get_youtube_api_key_source(), "settings")
            info_txt = bot_mod._format_video_audio_info(b, SimpleNamespace(get_role=lambda _: None))
            self.assertIn("YouTube API: ✅", info_txt)
            self.assertNotIn(secret_key, info_txt)

            # Env fallback works when settings key is cleared
            b.youtube_api_key = ""
            with patch.dict(os.environ, {"YOUTUBE_API_KEY": "AIzaEnvFallback"}, clear=False):
                self.assertEqual(b.get_youtube_api_key(), "AIzaEnvFallback")
                self.assertEqual(b.get_youtube_api_key_source(), "env")
        finally:
            os.chdir(cwd)

    def test_youtube_metadata_fallback_and_block_reason(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_key = media_utils.build_media_dedup_key("video", youtube_id="9hE5-98ZeCg")

        # 1. promptFeedback.blockReason captured in _execute_gemini_media_request
        def _block_handler(method, url, **kwargs):
            return _FakeAsyncResponse(
                status=200,
                lines=[
                    b'data: {"promptFeedback":{"blockReason":"SAFETY"}}\n',
                    b"data: [DONE]\n",
                ],
            )

        fake_aio_block = SimpleNamespace(
            ClientTimeout=lambda total=None: SimpleNamespace(total=total),
            ClientSession=lambda timeout=None: _FakeClientSession(_block_handler),
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(llm_client_gemini, "aiohttp", fake_aio_block):
            block_res = asyncio.run(
                llm_client_gemini._execute_gemini_media_request(
                    model_name="gemini-4-hydrogen",
                    prompt="Summarize",
                    system_prompt="Sys",
                    history=[],
                    videos=[{"uri": yt_url, "is_youtube": True}],
                    video_mode=media_utils.VIDEO_MODE_AGENTIC,
                    api_key="test-key",
                )
            )
        self.assertIn("Block reason: SAFETY", block_res)

        # 2. Age-restricted video via API key where Gemini rejects with 403 -> falls back to metadata summary, 0 quota, no cache
        self.bot.youtube_api_key = "AIzaConfigured"
        self.bot._media_cache.clear()
        self.bot._media_usage.clear()
        age_meta = {
            "video_id": "9hE5-98ZeCg",
            "canonical_url": yt_url,
            "title": "Graphic Crash Analysis",
            "channel_title": "SafetyBoard",
            "description": "Includes severe accident footage; viewer discretion advised.",
            "tags": ["safety", "crash"],
            "duration_seconds": 120.0,
            "privacy_status": "public",
            "is_live": False,
            "is_private_or_unavailable": False,
            "is_age_restricted": True,
            "is_unlisted": False,
            "requires_sign_in": True,
            "unavailable_reason": None,
            "metadata_source": "youtube_api",
            "error": None,
        }
        msg_403 = _make_discord_message(401, f"give me a content warning for {yt_url}", bot_user=self.bot.user)
        llm_403 = AsyncMock(side_effect=[
            "⚠️ **Gemini API Error**: 403 PERMISSION_DENIED: Video requires authentication",
            "Content warning: based on metadata, this video includes severe accident footage.",
        ])
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=age_meta)), \
             patch.object(bot_mod, "get_llm_response", new=llm_403):
            asyncio.run(self.bot.on_message(msg_403))
        self.assertEqual(llm_403.await_count, 2)
        self.assertIn("[Public YouTube Video Metadata]", llm_403.call_args_list[1].args[0])
        self.assertIsNone(llm_403.call_args_list[1].kwargs.get("videos"))
        sent_403 = " ".join(str(c.kwargs.get("content", "")) for c in msg_403._status_msg.edit.call_args_list)
        self.assertIn("public YouTube metadata only", sent_403)
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 0)
        self.assertNotIn(yt_key, self.bot._media_cache)

        # 3. Finish reason: SAFETY also falls back to metadata
        msg_safety = _make_discord_message(402, f"summarize {yt_url}", bot_user=self.bot.user)
        llm_safety = AsyncMock(side_effect=[
            "⚠️ **Gemini Error**: Model returned no text. Finish reason: SAFETY.",
            "Metadata summary: SafetyBoard documentary.",
        ])
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=age_meta)), \
             patch.object(bot_mod, "get_llm_response", new=llm_safety):
            asyncio.run(self.bot.on_message(msg_safety))
        self.assertEqual(llm_safety.await_count, 2)
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 0)

        # 4. Transient 429 error does NOT trigger metadata fallback
        msg_429 = _make_discord_message(403, f"summarize {yt_url}", bot_user=self.bot.user)
        llm_429 = AsyncMock(return_value="⚠️ **Gemini API Error (Rate Limit/Quota)**: 429 RESOURCE_EXHAUSTED")
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=age_meta)), \
             patch.object(bot_mod, "get_llm_response", new=llm_429):
            asyncio.run(self.bot.on_message(msg_429))
        self.assertEqual(llm_429.await_count, 1)

        # 5. Unlisted video skips Gemini video call and runs text-only metadata fallback directly
        unlisted_meta = dict(age_meta, is_age_restricted=False, requires_sign_in=False, is_unlisted=True, privacy_status="unlisted", unavailable_reason="unlisted")
        msg_unlisted = _make_discord_message(404, f"summarize {yt_url}", bot_user=self.bot.user)
        llm_unlisted = AsyncMock(return_value="Unlisted summary from description.")
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=unlisted_meta)), \
             patch.object(bot_mod, "get_llm_response", new=llm_unlisted):
            asyncio.run(self.bot.on_message(msg_unlisted))
        self.assertEqual(llm_unlisted.await_count, 1)
        self.assertIsNone(llm_unlisted.call_args.kwargs.get("videos"))
        sent_unlisted = " ".join(str(c.kwargs.get("content", "")) for c in msg_unlisted._status_msg.edit.call_args_list)
        self.assertIn("unlisted video", sent_unlisted)
        self.assertEqual(self.bot.get_user_daily_media_usage(101, "video"), 0)

        # 6. HTML bot check & age-restricted with no metadata (no API key) give specific messages
        self.bot.youtube_api_key = ""
        with patch.dict(os.environ, {"YOUTUBE_API_KEY": ""}, clear=False):
            msg_bot = _make_discord_message(405, f"summarize {yt_url}", bot_user=self.bot.user)
            bot_meta = {"is_private_or_unavailable": True, "requires_sign_in": True, "unavailable_reason": "bot_check", "error": "Sign in to confirm you're not a bot"}
            with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
                 patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=bot_meta)):
                asyncio.run(self.bot.on_message(msg_bot))
            edits_bot = " ".join(str(c.kwargs.get("content", "")) for c in msg_bot._status_msg.edit.call_args_list)
            self.assertIn("YouTube Bot Check", edits_bot)
            self.assertIn("/settings", edits_bot)

            msg_age_empty = _make_discord_message(406, f"summarize {yt_url}", bot_user=self.bot.user)
            age_empty_meta = {"is_private_or_unavailable": True, "is_age_restricted": True, "requires_sign_in": True, "unavailable_reason": "age_restricted", "title": None, "description": None}
            with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=True))), \
                 patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=age_empty_meta)):
                asyncio.run(self.bot.on_message(msg_age_empty))
            edits_age = " ".join(str(c.kwargs.get("content", "")) for c in msg_age_empty._status_msg.edit.call_args_list)
            self.assertIn("Age-Restricted YouTube Video", edits_age)

    def test_prompt_requires_fresh_video_watch_helper(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch(f"give me a full transcript of {yt_url}", []),
            (True, "transcript_only"),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch("can I get verbatim captions?", []),
            (True, "transcript_only"),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch("please re-watch this video", []),
            (True, None),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch("what happens around 1:20 to 1:45?", []),
            (True, None),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch(
                "what color shirt is he wearing on screen?",
                [{"mode": "transcript_only"}],
            ),
            (True, "agentic"),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch(
                "what color shirt is he wearing on screen?",
                [{"mode": "audio_only"}],
            ),
            (True, "agentic"),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch(
                "what color shirt is he wearing on screen?",
                [{"mode": "agentic"}],
            ),
            (False, None),
        )
        self.assertEqual(bot_mod._prompt_requires_fresh_video_watch(yt_url, []), (False, None))
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch("what was point 2 again?", [{"mode": "agentic"}]),
            (False, None),
        )
        self.assertEqual(
            bot_mod._prompt_requires_fresh_video_watch("haha nice", [{"mode": "agentic"}]),
            (False, None),
        )

    def test_cached_video_fresh_override_and_anti_hallucination_note(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_key = media_utils.build_media_dedup_key("video", youtube_id="9hE5-98ZeCg")
        self.bot.video_processing_mode = "agentic"
        self.bot._media_cache.clear()
        self.bot.cache_media_result(
            [{"dedup_key": yt_key, "label": "Demo", "duration_seconds": 180.0}],
            kind="video",
            summary_text="Brief intro summary.",
            mode="agentic",
        )
        meta_ok = {"duration_seconds": 180.0, "is_live": False, "is_private_or_unavailable": False, "title": "Demo"}

        # 1. Transcript follow-up overrides stale decision=False and downgrades cleanly to transcript_only without cache
        msg_tr = _make_discord_message(501, f"give me a full transcript of {yt_url}", author_id=201, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=meta_ok)) as mock_probe, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="00:00 Hello world transcript.")) as mock_llm:
            asyncio.run(self.bot.on_message(msg_tr))
        mock_probe.assert_awaited_once()
        self.assertTrue(mock_llm.call_args.kwargs.get("videos"))
        self.assertEqual(mock_llm.call_args.kwargs.get("video_mode"), "transcript_only")
        self.assertNotIn("[Cached summary", mock_llm.call_args.args[0])
        self.assertIsNone(msg_tr._status_msg.edit.call_args.kwargs.get("view"))

        # 2. Non-override follow-up uses cache + anti-hallucination note + attaches rewatch view
        msg_cache = _make_discord_message(502, f"explain point 2 from {yt_url}", author_id=202, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False))), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock()) as mock_probe2, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="From summary: not listed.")) as mock_llm2:
            asyncio.run(self.bot.on_message(msg_cache))
        mock_probe2.assert_not_called()
        self.assertIsNone(mock_llm2.call_args.kwargs.get("videos"))
        self.assertIn("[Cached summary", mock_llm2.call_args.args[0])
        self.assertIn("only have this cached summary", mock_llm2.call_args.args[0])
        self.assertIn("Re-watch Video", mock_llm2.call_args.args[0])
        attached_view = msg_cache._status_msg.edit.call_args.kwargs.get("view")
        self.assertIsInstance(attached_view, bot_mod.CachedMediaRewatchView)
        self.assertIs(attached_view.target_msg, msg_cache._status_msg)
        self.assertNotIn("[Cached summary", attached_view.base_prompt)

        # 3. Visual detail request against transcript_only cache upgrades to agentic even if decision suggested transcript_only
        self.bot._media_cache.clear()
        self.bot.cache_media_result(
            [{"dedup_key": yt_key, "label": "Demo", "duration_seconds": 180.0}],
            kind="video",
            summary_text="Speaker talks about widgets.",
            mode="transcript_only",
        )
        msg_vis = _make_discord_message(503, f"what chart is shown on screen in {yt_url}?", author_id=203, bot_user=self.bot.user)
        with patch.object(
            bot_mod,
            "decide_message_routing",
            new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False, suggested_video_mode="transcript_only")),
        ), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=meta_ok)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="A bar chart showing Q4 growth.")) as mock_llm3:
            asyncio.run(self.bot.on_message(msg_vis))
        self.assertTrue(mock_llm3.call_args.kwargs.get("videos"))
        self.assertEqual(mock_llm3.call_args.kwargs.get("video_mode"), "agentic")
        self.assertNotIn("[Cached summary", mock_llm3.call_args.args[0])

    def test_cached_media_rewatch_view_normal_and_webhook_and_guards(self):
        yt_url = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        yt_key = media_utils.build_media_dedup_key("video", youtube_id="9hE5-98ZeCg")
        self.bot.video_processing_mode = "agentic"
        self.bot.long_response_file_threshold = 200
        self.bot._media_cache.clear()
        self.bot.cache_media_result(
            [{"dedup_key": yt_key, "label": "Keynote", "duration_seconds": 120.0}],
            kind="video",
            summary_text="Old brief summary.",
            mode="agentic",
        )
        meta_ok = {"duration_seconds": 120.0, "is_live": False, "is_private_or_unavailable": False, "title": "Keynote"}

        # 1. Normal message path: attach view, reject unauthorized click, execute authorized re-watch in place
        msg = _make_discord_message(601, yt_url, author_id=301, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Cached reply text.")):
            asyncio.run(self.bot.on_message(msg))
        view = msg._status_msg.edit.call_args.kwargs.get("view")
        self.assertIsInstance(view, bot_mod.CachedMediaRewatchView)
        self.assertIs(view.target_msg, msg._status_msg)
        self.assertEqual(self.bot.get_user_daily_media_usage(301, "video"), 0)

        # Unauthorized click rejected ephemerally without modifying target_msg
        edits_before = msg._status_msg.edit.await_count
        intruder = _make_interaction(user_id=999, is_admin=False)
        asyncio.run(view.handle_rewatch(intruder))
        intruder.response.send_message.assert_awaited_once()
        self.assertTrue(intruder.response.send_message.call_args.kwargs.get("ephemeral"))
        self.assertFalse(view._resolved)
        self.assertEqual(msg._status_msg.edit.await_count, edits_before)

        # Authorized click edits same target_msg in place, removes button, skips cached summary, updates cache & quota
        owner = _make_interaction(user_id=301, is_admin=False)
        with patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=meta_ok)) as mock_probe, \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Fresh detailed analysis.")) as mock_llm:
            asyncio.run(view.handle_rewatch(owner))
        mock_probe.assert_awaited_once()
        self.assertTrue(mock_llm.call_args.kwargs.get("videos"))
        self.assertNotIn("[Cached summary", mock_llm.call_args.args[0])
        self.assertTrue(view._resolved)
        new_edits = msg._status_msg.edit.call_args_list[edits_before:]
        self.assertTrue(any("Re-watching video" in str(c.kwargs.get("content", "")) and c.kwargs.get("view") is None for c in new_edits))
        self.assertIn("Fresh detailed analysis.", new_edits[-1].kwargs.get("content", ""))
        self.assertIsNone(new_edits[-1].kwargs.get("view"))
        self.assertEqual(self.bot._media_cache[yt_key]["summary"], "Fresh detailed analysis.")
        self.assertEqual(self.bot.get_user_daily_media_usage(301, "video"), 1)

        # 2. Webhook path: edits webhook message in place without sending a second webhook message
        wh_msg = SimpleNamespace(edit=AsyncMock())
        wh_calls = []
        async def _fake_send_wh(**kwargs):
            wh_calls.append(kwargs)
            sm = kwargs.get("sent_messages")
            if isinstance(sm, list):
                sm.append(wh_msg)
            return True

        msg_wh = _make_discord_message(602, yt_url, author_id=302, bot_user=self.bot.user)
        with patch.object(self.bot, "send_via_webhook", side_effect=_fake_send_wh), \
             patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Cached persona reply.")):
            asyncio.run(self.bot.on_message(msg_wh))
        self.assertEqual(len(wh_calls), 1)
        wh_view = wh_calls[0].get("view")
        self.assertIsInstance(wh_view, bot_mod.CachedMediaRewatchView)
        self.assertIs(wh_view.target_msg, wh_msg)

        long_fresh = "Detailed line. " * 30  # > long_response_file_threshold (200)
        owner_wh = _make_interaction(user_id=302, is_admin=False)
        with patch.object(self.bot, "send_via_webhook", side_effect=_fake_send_wh), \
             patch.object(bot_mod, "probe_youtube_metadata", new=AsyncMock(return_value=meta_ok)), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value=long_fresh)):
            asyncio.run(wh_view.handle_rewatch(owner_wh))
        self.assertEqual(len(wh_calls), 1)
        final_wh_edit = wh_msg.edit.call_args_list[-1]
        self.assertIsNone(final_wh_edit.kwargs.get("view"))
        self.assertTrue(final_wh_edit.kwargs.get("attachments"))
        self.assertEqual(self.bot.get_user_daily_media_usage(302, "video"), 1)

        # 3. on_timeout removes button without overwriting content
        msg_to = _make_discord_message(603, yt_url, author_id=303, bot_user=self.bot.user)
        with patch.object(bot_mod, "decide_message_routing", new=AsyncMock(return_value=decision_agent.RoutingDecision(needs_video_processing=False))), \
             patch.object(bot_mod, "get_llm_response", new=AsyncMock(return_value="Cached reply stays.")):
            asyncio.run(self.bot.on_message(msg_to))
        to_view = msg_to._status_msg.edit.call_args.kwargs.get("view")
        self.assertIsInstance(to_view, bot_mod.CachedMediaRewatchView)
        msg_to._status_msg.edit.reset_mock()
        asyncio.run(to_view.on_timeout())
        msg_to._status_msg.edit.assert_awaited_once_with(view=None)


if __name__ == "__main__":
    unittest.main()
