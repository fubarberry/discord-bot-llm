# decision_agent.py
import os
import json
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from llm_client_gemini import (
    get_llm_response as get_gemini_response,
    get_gemini_decisions_response,
    is_gemini_decisions_api_model,
)
from llm_client_lmstudio import get_llm_response as get_lmstudio_response
from pricing import build_api_call_record, extract_usage_from_decisions_response

DEFAULT_DECISION_MODEL = "gemini-decision-1"


@dataclass
class RoutingDecision:
    """Result of the initial routing decision for a user message."""
    needs_web_search: bool = False
    search_query: Optional[str] = None
    needs_image_processing: bool = False
    needs_audio_processing: bool = False
    needs_video_processing: bool = False
    suggested_video_mode: Optional[str] = None
    needs_image_generation: bool = False
    wants_transparent_background: bool = False
    wants_user_pfp: bool = False
    wants_file_output: bool = False
    decision_model_used: Optional[str] = None
    decision_provider: Optional[str] = None
    decision_fallback_used: bool = False
    decision_fallback_reason: Optional[str] = None
    raw_response: Optional[str] = None
    usage_records: List[Dict[str, Any]] = field(default_factory=list)


_TRANSPARENCY_REQUEST_RE = re.compile(
    r"\b("
    r"transparent\s+background|"
    r"partially\s+transparent|"
    r"semi[- ]?transparent|"
    r"transparent\s+png|"
    r"transparent\s+image|"
    r"with\s+transparency|"
    r"alpha\s+channel|"
    r"alpha\s+transparency|"
    r"remove\s+(?:the\s+)?background|"
    r"no\s+background|"
    r"clear\s+background|"
    r"translucent\s+background|"
    r"make\s+(?:the\s+)?background\s+transparent"
    r")\b",
    re.IGNORECASE,
)

_EXISTING_PFP_REF_RE = re.compile(
    r"(?:"
    r"\b(?:my|our|his|her|their|your|this|that)\s+(?:current\s+|discord\s+)?(?:pfps?|p\.f\.p\.?s?|profile\s+(?:pics?|pictures?|photos?|images?)|avatars?)\b|"
    r"(?:<@!?\d+>|@\S+|\b[a-zA-Z0-9_]+)['’]s\s+(?:current\s+|discord\s+)?(?:pfps?|p\.f\.p\.?s?|profile\s+(?:pics?|pictures?|photos?|images?)|avatars?)\b|"
    r"\bthe\s+(?:pfp|p\.f\.p\.?|profile\s+(?:pic|picture|photo|image))\b|"
    r"\bdiscord\s+(?:pfps?|profile\s+(?:pics?|pictures?|photos?|images?)|avatars?)\b"
    r")",
    re.IGNORECASE,
)

_FILE_TARGET_NOUN_RE = (
    r"(?:"
    r"(?:plain\s+)?text\s+file|"
    r"markdown\s+file|"
    r"(?:code|script|source|data|config)\s+file|"
    r"\.(?:txt|md|py|js|ts|json|csv|yaml|yml|html|css|sql|sh|xml|srt|vtt)(?:\s+file)?|"
    r"(?:txt|md|py|json|csv|yaml|html|sql|srt|vtt)\s+file|"
    r"file\s+attachment|"
    r"downloadable\s+file"
    r")"
)

_FILE_OUTPUT_REQUEST_RE = re.compile(
    r"(?:"
    r"\b(?:put|export|send|attach|give|output|provide|deliver|return)\b"
    r"(?:[^.!?\n]{0,60}?)"
    rf"\b(?:as|in|into|to)\s+(?:a\s+)?{_FILE_TARGET_NOUN_RE}\b|"
    r"\bsave\s+(?:this|it|that|your\s+(?:response|output|reply|answer)|the\s+(?:response|output|reply|answer|result|transcript|code|script|program|list))\s+"
    rf"(?:as|in|into|to)\s+(?:a\s+)?{_FILE_TARGET_NOUN_RE}\b|"
    rf"\b(?:as|into)\s+a\s+{_FILE_TARGET_NOUN_RE}\b|"
    r"\battach\b(?:[^.!?\n]{0,40}?)\bas\s+a\s+file\b"
    r")",
    re.IGNORECASE,
)


def prompt_requests_transparency(prompt: Optional[str]) -> bool:
    """Detects explicit natural-language requests for transparent or partially transparent PNG output."""
    if not prompt or not isinstance(prompt, str):
        return False
    return bool(_TRANSPARENCY_REQUEST_RE.search(prompt))


def prompt_requests_pfp_edit(prompt: Optional[str]) -> bool:
    """
    Detects natural-language requests that refer to an existing user's Discord profile picture
    (e.g. 'my pfp', '@User's profile pic', 'their avatar') rather than generating a new pfp from scratch.
    """
    if not prompt or not isinstance(prompt, str):
        return False
    return bool(_EXISTING_PFP_REF_RE.search(prompt))


def prompt_requests_file_output(prompt: Optional[str]) -> bool:
    """
    Detects explicit natural-language requests to deliver the bot's output as a file attachment
    (e.g. 'put this in a markdown file', 'export as a .txt file', 'send as a .py file', 'attach this as a file').
    """
    if not prompt or not isinstance(prompt, str):
        return False
    return bool(_FILE_OUTPUT_REQUEST_RE.search(prompt))


def get_default_decision_model() -> str:
    """Reads gemini_decision_model from settings.json or falls back to env/default."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_decision_model" in data and data["gemini_decision_model"]:
                return str(data["gemini_decision_model"])
            if "decision_model" in data and data["decision_model"]:
                return str(data["decision_model"])
    except Exception:
        pass
    return os.getenv("GEMINI_DECISION_MODEL", DEFAULT_DECISION_MODEL)


def _format_single_message_media(label: str, info: Optional[Dict[str, Any]]) -> List[str]:
    """Formats lightweight media metadata for a single message (current or referenced)."""
    if not info or not isinstance(info, dict):
        return []

    lines: List[str] = []
    attachments = info.get("image_attachments") or []
    audio_attachments = info.get("audio_attachments") or []
    video_attachments = info.get("video_attachments") or []
    youtube_urls = info.get("youtube_urls") or []
    video_urls = info.get("video_urls") or []
    audio_urls = info.get("audio_urls") or []
    embeds = info.get("embeds") or []
    urls = info.get("urls") or []
    snapshot_media = info.get("snapshot_media")

    if attachments:
        lines.append(f"- {label} image attachments ({len(attachments)}): {', '.join(str(a) for a in attachments)}")
    if audio_attachments:
        lines.append(f"- {label} audio attachments ({len(audio_attachments)}): {', '.join(str(a) for a in audio_attachments)}")
    if video_attachments:
        lines.append(f"- {label} video attachments ({len(video_attachments)}): {', '.join(str(v) for v in video_attachments)}")
    if youtube_urls:
        lines.append(f"- {label} YouTube URLs ({len(youtube_urls)}): {', '.join(str(u) for u in youtube_urls)}")
    if video_urls:
        lines.append(f"- {label} direct video URLs ({len(video_urls)}): {', '.join(str(u) for u in video_urls)}")
    if audio_urls:
        lines.append(f"- {label} direct audio URLs ({len(audio_urls)}): {', '.join(str(u) for u in audio_urls)}")
    if embeds:
        lines.append(f"- {label} media embeds ({len(embeds)}): {', '.join(str(e) for e in embeds)}")
    if urls:
        lines.append(f"- {label} URLs ({len(urls)}): {', '.join(str(u) for u in urls)}")
    if isinstance(snapshot_media, dict) and snapshot_media.get("has_media"):
        att_c = snapshot_media.get("attachments", 0)
        aud_c = snapshot_media.get("audio", 0)
        vid_c = snapshot_media.get("videos", 0)
        emb_c = snapshot_media.get("embeds", 0)
        url_c = snapshot_media.get("urls", 0)
        snap_bits = [f"{att_c} attachment(s)"]
        if aud_c:
            snap_bits.append(f"{aud_c} audio")
        if vid_c:
            snap_bits.append(f"{vid_c} video")
        snap_bits.extend([f"{emb_c} embed(s)", f"{url_c} URL(s)"])
        lines.append(f"- {label} forwarded snapshot media: {', '.join(snap_bits)}")
    elif snapshot_media is True:
        lines.append(f"- {label} forwarded snapshot contains media")

    return lines


def format_media_context_summary(media_context: Optional[Dict[str, Any]]) -> str:
    """Formats lightweight metadata (attachments, embeds, URLs, forwarded media) into a concise text block."""
    if not media_context or not isinstance(media_context, dict):
        return "Attached/linked media context: None."

    has_any = bool(
        media_context.get("has_any_media_candidates")
        or media_context.get("has_image_candidates")
        or media_context.get("has_audio_candidates")
        or media_context.get("has_video_candidates")
    )
    lines: List[str] = []
    lines.extend(_format_single_message_media("Current message", media_context.get("current_message")))
    lines.extend(_format_single_message_media("Referenced/replied-to message", media_context.get("referenced_message")))

    already_vids = media_context.get("already_processed_videos")
    if already_vids:
        snippets = []
        if isinstance(already_vids, (list, tuple)):
            for entry in already_vids:
                if isinstance(entry, dict) and entry.get("summary"):
                    lbl = str(entry.get("label") or "video")
                    mode_lbl = str(entry.get("mode") or "processed")
                    snip = str(entry["summary"]).replace("\n", " ").strip()
                    if len(snip) > 350:
                        snip = snip[:347] + "..."
                    snippets.append(f'Video "{lbl}" ({mode_lbl}): "{snip}"')
        if snippets:
            lines.append(
                "- Note: A cached summary exists from an earlier analysis of the referenced/linked video(s). "
                f"Cached summary snippet: {' | '.join(snippets)}. "
                "Set video_processing=false ONLY if that summary already accurately and completely answers the user's question; "
                "ALWAYS set video_processing=true for requests asking for a transcript, exact quotes, timestamps, visual details, "
                "or any specific information not explicitly present in that short snippet, or when asked to re-analyze the video."
            )
        else:
            lines.append(
                "- Note: The referenced/linked video(s) were already processed earlier in this conversation. "
                "Set video_processing=false ONLY if existing conversation context already accurately and completely answers "
                "the user's question; ALWAYS set video_processing=true for requests asking for a transcript, exact quotes, "
                "timestamps, visual details, or details not covered, or when asked to re-analyze the video."
            )

    already_aud = media_context.get("already_processed_audio")
    if already_aud:
        snippets = []
        if isinstance(already_aud, (list, tuple)):
            for entry in already_aud:
                if isinstance(entry, dict) and entry.get("summary"):
                    lbl = str(entry.get("label") or "audio")
                    snip = str(entry["summary"]).replace("\n", " ").strip()
                    if len(snip) > 350:
                        snip = snip[:347] + "..."
                    snippets.append(f'Audio "{lbl}": "{snip}"')
        if snippets:
            lines.append(
                "- WARNING: The referenced/linked audio clip(s) were ALREADY processed/cached. "
                f"Cached summary snippet: {' | '.join(snippets)}. "
                "Prefer audio_processing=false if this summary already answers the user's request."
            )
        else:
            lines.append(
                "- WARNING: The referenced/linked audio clip(s) were ALREADY processed earlier in this conversation. "
                "Prefer audio_processing=false if the follow-up can be answered from existing context."
            )

    if media_context.get("prompt_is_empty"):
        lines.append("- Current message has no accompanying text prompt.")

    if not lines:
        if has_any:
            return "Attached/linked media context: Media candidates are present."
        return "Attached/linked media context: None."

    return "Attached/linked media context:\n" + "\n".join(lines)


def _extract_media_flags(media_context: Optional[Dict[str, Any]]) -> Dict[str, bool]:
    """
    Extracts granular image/audio/video candidate flags while preserving 100% backwards
    compatibility with legacy media_context={'has_any_media_candidates': True}.
    """
    if not media_context or not isinstance(media_context, dict):
        return {
            "has_images": False,
            "has_audio": False,
            "has_video": False,
            "video_already_processed": False,
            "audio_already_processed": False,
        }
    has_granular = any(
        k in media_context
        for k in ("has_image_candidates", "has_audio_candidates", "has_video_candidates")
    )
    if has_granular:
        has_images = bool(media_context.get("has_image_candidates"))
        has_audio = bool(media_context.get("has_audio_candidates"))
        has_video = bool(media_context.get("has_video_candidates"))
    else:
        has_images = bool(media_context.get("has_any_media_candidates"))
        has_audio = False
        has_video = False
    return {
        "has_images": has_images,
        "has_audio": has_audio,
        "has_video": has_video,
        "video_already_processed": bool(media_context.get("already_processed_videos")),
        "audio_already_processed": bool(media_context.get("already_processed_audio")),
    }


def _coerce_bool(val: Any, default: bool = False) -> bool:
    """Converts common JSON/string representations into a boolean."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered in ("true", "yes", "1", "y", "on"):
            return True
        if lowered in ("false", "no", "0", "n", "off", "null", "none", ""):
            return False
    return default


def _normalize_query(val: Any) -> Optional[str]:
    """Normalizes search_query, converting empty/'null'/'none' strings to None."""
    if val is None or isinstance(val, bool):
        return None
    text = str(val).strip().strip('"\'')
    if not text or text.lower() in ("null", "none", "n/a", "nil"):
        return None
    return text


def _normalize_suggested_video_mode(val: Any) -> Optional[str]:
    """Normalizes a suggested video mode to 'agentic', 'audio_only', or 'transcript_only' (never 'off')."""
    if not isinstance(val, str):
        return None
    cleaned = val.strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned or cleaned in ("null", "none", "n/a", "nil", "off"):
        return None
    if cleaned in ("agentic", "default", "full", "smart", "auto"):
        return "agentic"
    if cleaned in ("audio_only", "audioonly", "audio", "sound_only", "sound"):
        return "audio_only"
    if cleaned in ("transcript_only", "transcriptonly", "transcript", "text", "captions"):
        return "transcript_only"
    return None


def _extract_choice_value(
    answer_entry: Any,
    valid_choices: Tuple[str, ...],
    min_downgrade_confidence: float = 0.6,
) -> Optional[str]:
    """
    Extracts a validated choice ID from a Gemini Decisions API `ChoiceAnswer` object or string.
    Downgrade choices ('audio_only', 'transcript_only') require confidence/probability >= min_downgrade_confidence
    when a numeric confidence score is provided.
    """
    raw_choice: Optional[str] = None
    confidence: Optional[float] = None

    if isinstance(answer_entry, str):
        raw_choice = answer_entry
    elif isinstance(answer_entry, dict):
        for key in ("choice", "selected", "value"):
            if isinstance(answer_entry.get(key), str):
                raw_choice = answer_entry[key]
                break
        conf_val = answer_entry.get("confidence")
        if isinstance(conf_val, (int, float)) and not isinstance(conf_val, bool):
            confidence = float(conf_val)
        elif raw_choice is not None and isinstance(answer_entry.get("probabilities"), dict):
            prob_val = answer_entry["probabilities"].get(raw_choice)
            if isinstance(prob_val, (int, float)) and not isinstance(prob_val, bool):
                confidence = float(prob_val)

    normalized = _normalize_suggested_video_mode(raw_choice)
    if normalized is None or normalized not in valid_choices:
        return None
    if normalized in ("audio_only", "transcript_only") and confidence is not None and confidence < min_downgrade_confidence:
        return None
    return normalized


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Strips markdown code fences and attempts to parse a JSON object from raw model output."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return None


def parse_routing_decision(
    raw_text: str,
    allow_web_search: bool = True,
    has_media: bool = False,
    allow_image_generation: bool = True,
    has_audio: bool = False,
    has_video: bool = False,
    allow_audio: bool = True,
    allow_video: bool = True,
    allow_file_output: bool = True,
) -> RoutingDecision:
    """
    Parses the decision model's output into a RoutingDecision, enforcing web-search, media
    (image/audio/video), image-generation, and file-output invariants.
    Audio, video, and file_output default to False (fail-closed) when omitted or unparseable.
    """
    raw_str = raw_text or ""
    parsed_dict = _extract_json_object(raw_str)

    needs_web_search = False
    search_query: Optional[str] = None
    needs_image_processing = has_media
    needs_audio_processing = False
    needs_video_processing = False
    suggested_video_mode: Optional[str] = None
    needs_image_generation = False
    wants_transparent_background = False
    wants_user_pfp = False
    wants_file_output = False

    if parsed_dict is not None:
        ws_key = next(
            (k for k in ("web_search", "needs_web_search", "search") if k in parsed_dict),
            None
        )
        if ws_key is not None:
            needs_web_search = _coerce_bool(parsed_dict[ws_key], default=False)

        q_key = next(
            (k for k in ("search_query", "query") if k in parsed_dict),
            None
        )
        if q_key is not None:
            search_query = _normalize_query(parsed_dict[q_key])

        img_key = next(
            (k for k in ("image_processing", "needs_image_processing", "vision", "process_images") if k in parsed_dict),
            None
        )
        if img_key is not None:
            needs_image_processing = _coerce_bool(parsed_dict[img_key], default=has_media)

        aud_key = next(
            (k for k in ("audio_processing", "needs_audio_processing", "process_audio", "audio") if k in parsed_dict),
            None
        )
        if aud_key is not None:
            needs_audio_processing = _coerce_bool(parsed_dict[aud_key], default=False)

        vid_key = next(
            (k for k in ("video_processing", "needs_video_processing", "process_video", "video") if k in parsed_dict),
            None
        )
        if vid_key is not None:
            needs_video_processing = _coerce_bool(parsed_dict[vid_key], default=False)

        vmode_key = next(
            (k for k in ("video_mode", "video_processing_mode", "suggested_video_mode") if k in parsed_dict),
            None
        )
        if vmode_key is not None:
            suggested_video_mode = _normalize_suggested_video_mode(parsed_dict[vmode_key])

        gen_key = next(
            (k for k in ("image_generation", "needs_image_generation", "generate_image", "image_edit") if k in parsed_dict),
            None
        )
        if gen_key is not None:
            needs_image_generation = _coerce_bool(parsed_dict[gen_key], default=False)

        trans_key = next(
            (k for k in ("transparent_background", "wants_transparent_background", "transparent", "alpha") if k in parsed_dict),
            None
        )
        if trans_key is not None:
            wants_transparent_background = _coerce_bool(parsed_dict[trans_key], default=False)

        pfp_key = next(
            (k for k in ("use_user_pfp", "wants_user_pfp", "edit_pfp", "user_pfp") if k in parsed_dict),
            None
        )
        if pfp_key is not None:
            wants_user_pfp = _coerce_bool(parsed_dict[pfp_key], default=False)

        file_key = next(
            (k for k in ("file_output", "wants_file_output", "attach_file", "export_as_file", "use_text_file") if k in parsed_dict),
            None
        )
        if file_key is not None:
            wants_file_output = _coerce_bool(parsed_dict[file_key], default=False)

        # If a non-empty search query was returned without explicit web_search=false, treat as search needed
        if ws_key is None and search_query:
            needs_web_search = True
    else:
        # Regex fallback parsing if JSON was not returned
        upper_text = raw_str.upper()
        search_match = re.search(r"SEARCH:\s*(.+)", raw_str, re.IGNORECASE)
        if "NO_SEARCH" in upper_text and not re.search(r"^\s*SEARCH:", raw_str, re.IGNORECASE | re.MULTILINE):
            needs_web_search = False
            search_query = None
        elif search_match:
            needs_web_search = True
            search_query = _normalize_query(search_match.group(1))

        img_match = re.search(r"IMAGE_PROCESSING\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if img_match:
            needs_image_processing = _coerce_bool(img_match.group(1), default=has_media)
        else:
            # Default safely so images are not silently dropped on unparseable output
            needs_image_processing = has_media

        aud_match = re.search(r"AUDIO_PROCESSING\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if aud_match:
            needs_audio_processing = _coerce_bool(aud_match.group(1), default=False)

        vid_match = re.search(r"VIDEO_PROCESSING\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if vid_match:
            needs_video_processing = _coerce_bool(vid_match.group(1), default=False)

        vmode_match = re.search(r"VIDEO_MODE\s*:\s*([a-zA-Z_-]+)", raw_str, re.IGNORECASE)
        if vmode_match:
            suggested_video_mode = _normalize_suggested_video_mode(vmode_match.group(1))

        gen_match = re.search(r"IMAGE_GENERATION\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if gen_match:
            needs_image_generation = _coerce_bool(gen_match.group(1), default=False)

        trans_match = re.search(r"TRANSPARENT(?:_BACKGROUND)?\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if trans_match:
            wants_transparent_background = _coerce_bool(trans_match.group(1), default=False)

        pfp_match = re.search(r"(?:USE_USER_PFP|USER_PFP|EDIT_PFP)\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if pfp_match:
            wants_user_pfp = _coerce_bool(pfp_match.group(1), default=False)

        file_match = re.search(r"(?:FILE_OUTPUT|ATTACH_FILE|TEXT_FILE)\s*:\s*(true|false|yes|no)", raw_str, re.IGNORECASE)
        if file_match:
            wants_file_output = _coerce_bool(file_match.group(1), default=False)

    # Enforce invariants
    if not allow_web_search:
        needs_web_search = False
        search_query = None
    elif not needs_web_search:
        search_query = None

    if not has_media:
        needs_image_processing = False

    if not (has_audio and allow_audio):
        needs_audio_processing = False

    if not (has_video and allow_video):
        needs_video_processing = False
    if not needs_video_processing:
        suggested_video_mode = None

    if not allow_image_generation:
        needs_image_generation = False
        wants_transparent_background = False
        wants_user_pfp = False
    elif not needs_image_generation:
        wants_transparent_background = False
        wants_user_pfp = False

    if not allow_file_output:
        wants_file_output = False

    return RoutingDecision(
        needs_web_search=needs_web_search,
        search_query=search_query,
        needs_image_processing=needs_image_processing,
        needs_audio_processing=needs_audio_processing,
        needs_video_processing=needs_video_processing,
        suggested_video_mode=suggested_video_mode,
        needs_image_generation=needs_image_generation,
        wants_transparent_background=wants_transparent_background,
        wants_user_pfp=wants_user_pfp,
        wants_file_output=wants_file_output,
        raw_response=raw_str
    )


def _build_decision_system_prompt(
    allow_web_search: bool,
    has_media: bool,
    allow_image_generation: bool = False,
    has_audio: bool = False,
    has_video: bool = False,
    allow_audio: bool = True,
    allow_video: bool = True,
    video_already_processed: bool = False,
    audio_already_processed: bool = False,
    ask_video_mode: bool = True,
    allow_file_output: bool = False,
) -> str:
    """Builds the system instruction for the decision routing model."""
    ws_rule = (
        "- web_search: true if answering the user's prompt requires real-time information, current events, "
        "recent news, live scores/weather, specifications of recently released products, fact-checking claims, "
        "or an explicit request to search the web. Otherwise false (e.g., general knowledge, greetings, coding, "
        "math, creative writing, conversational replies).\n"
        "- search_query: a concise web search query string if web_search is true and the query can be formed from "
        "the text; otherwise null. IMPORTANT: If the user asks to verify/fact-check an image or screenshot whose "
        "claim is inside the image pixels (not stated in text), output "
        '{"web_search": true, "search_query": null, "image_processing": true}.\n'
        if allow_web_search
        else '- web_search: MUST always be false and search_query MUST always be null (web search is disabled).\n'
    )

    img_rule = (
        "- image_processing: true if answering the message requires inspecting or analyzing attached, embedded, "
        "linked, forwarded, or replied-to images (e.g., describing the image, reading text/screenshots, answering "
        '"what is this?" or "is this real?", or when a bare image/media message is sent with no text). '
        "false if the message is unrelated text chat (even if replying to a message that happened to contain an "
        "image or link preview, or if the URL is a regular non-image text webpage), and false for video/YouTube "
        "links or their link-preview thumbnails (those are handled by video_processing, not image_processing).\n"
        if has_media
        else "- image_processing: MUST be false because no image or media candidates are present.\n"
    )

    schema_fields = [
        '"web_search": true/false',
        '"search_query": "concise query or null"',
        '"image_processing": true/false',
    ]

    extra_rules = ""
    if has_audio and allow_audio:
        already_aud = (
            " The audio clip was ALREADY processed earlier in this conversation; return false if the follow-up "
            "can be answered from existing context."
            if audio_already_processed
            else ""
        )
        extra_rules += (
            "- audio_processing: true ONLY if answering requires listening to, transcribing, or summarizing "
            "an attached audio clip/voice message or direct audio URL (or when a bare audio message is sent "
            "with no text and wasn't already processed). false for casual/unrelated chat or follow-ups answerable "
            f"from history.{already_aud}\n"
        )
        schema_fields.append('"audio_processing": true/false')

    if has_video and allow_video:
        already_vid = (
            " Note: A prior/cached summary exists, which is only an abbreviated snippet; "
            "MUST return true whenever the user asks a new, deeper, or specific question "
            "(transcript, captions, exact quotes, timestamps, visual/on-screen details, checking if something was mentioned, "
            "or re-watching), and return false ONLY for casual chat unrelated to video contents, bare reposts of an already-summarized video, "
            "or follow-ups completely answered word-for-word by the existing context/cache."
            if video_already_processed
            else ""
        )
        extra_rules += (
            "- video_processing: true if the user asks what happens in, or asks to watch, summarize, describe, "
            "explain, transcribe, fact-check, or answer questions about an attached/linked/replied-to video or "
            "YouTube link (or sent a bare video/YouTube link mentioning the bot with no text AND it was not already "
            "processed in history, or when a prior/cached summary is incomplete or does not answer the user's question). "
            "false ONLY for casual/unrelated chat, mentioning a link without asking the bot to watch/analyze it, "
            "bare reposts of an already-summarized video, or follow-ups completely answered word-for-word by existing context/cache."
            f"{already_vid}\n"
        )
        schema_fields.append('"video_processing": true/false')
        if ask_video_mode:
            extra_rules += (
                '- video_mode: if video_processing is true, default to "agentic" for general video summaries, '
                'explanations, and "what happens" questions; only downgrade to "transcript_only" or "audio_only" '
                'when the request clearly only needs that layer; otherwise null.\n'
                '  * "agentic": default for general video summaries, explanations, "what happens in this video", '
                'visual content (on-screen text, slides, code, charts, objects, people, actions, scenes), or bare video links.\n'
                '  * "audio_only": ONLY when the user specifically asks about music, lyrics, singing, sound effects, '
                'background audio, tone/emotion, or accents without needing visual frames.\n'
                '  * "transcript_only": ONLY when the user explicitly asks for a transcript, timestamped transcript, '
                'captions/subtitles, or verbatim spoken quotes/exact wording (do NOT use for general video summaries or "what happens" questions).\n'
            )
            schema_fields.append('"video_mode": "agentic"|"audio_only"|"transcript_only"|null')

    if allow_image_generation:
        gen_rule = (
            "- image_generation: true ONLY if the user is explicitly asking to generate, create, draw, render, "
            "design, or make a new image, OR asking to edit, modify, restyle, combine, or remove the background "
            "from an attached/replied-to image OR a user's Discord profile picture (pfp/avatar). Otherwise false "
            "(describing/analyzing/reading an image is image_processing, NOT image_generation).\n"
            "- transparent_background: true if image_generation is true AND the user asks for a transparent or "
            "partially transparent background, alpha transparency, background removal, no background, or an isolated "
            "cutout/sticker/icon on transparency. Otherwise false.\n"
            "- use_user_pfp: true if image_generation is true AND the user asks to edit, modify, restyle, or combine "
            "their own or another user's existing Discord profile picture (pfp/profile pic/avatar), e.g. 'put a hat "
            "on my pfp' or 'give @User's pfp laser eyes'. false if generating a brand-new pfp from scratch (e.g. "
            "'make me a new pfp of a dragon') or not referencing an existing profile picture.\n"
        )
        schema_fields.extend([
            '"image_generation": true/false',
            '"transparent_background": true/false',
            '"use_user_pfp": true/false',
        ])
    else:
        gen_rule = ""

    if allow_file_output:
        file_output_rule = (
            "- file_output: true ONLY if the user explicitly asks for a text file/attachment, OR the task "
            "specifically benefits from an external downloadable file — such as writing a complete program, "
            "script, or full source/config/data file (JSON/CSV/YAML/SQL/HTML), or transcribing audio/video "
            "into a verbatim transcript/captions/subtitles. false for normal Q&A, explanations, essays, "
            "summaries, lists, comparisons, news/search answers, small code examples, or casual chat (even if detailed).\n"
        )
        schema_fields.append('"file_output": true/false')
    else:
        file_output_rule = ""

    schema = "{" + ", ".join(schema_fields) + "}"

    return (
        "You are an AI routing decision model. Your job is to decide whether a user message requires "
        "web search, image/audio/video processing, image generation/editing, and/or external text-file delivery.\n"
        "Respond strictly with a single valid JSON object and nothing else (no markdown, no explanation) in this exact schema:\n"
        f"{schema}\n\n"
        "Rules:\n"
        f"{ws_rule}"
        f"{img_rule}"
        f"{extra_rules}"
        f"{gen_rule}"
        f"{file_output_rule}"
    )


def _build_decisions_api_questions(
    allow_web_search: bool,
    has_media: bool,
    allow_image_generation: bool = False,
    has_audio: bool = False,
    has_video: bool = False,
    allow_audio: bool = True,
    allow_video: bool = True,
    video_already_processed: bool = False,
    audio_already_processed: bool = False,
    ask_video_mode: bool = True,
    allow_file_output: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Builds the structured `noul` and `choice` question map for the Gemini Decisions API."""
    questions: Dict[str, Dict[str, Any]] = {}

    if allow_web_search:
        questions["web_search"] = {
            "type": "noul",
            "instructions": (
                "Does answering the user's prompt require a web search for real-time information, "
                "current events, recent news, live scores/weather, specifications of recently released products, "
                "fact-checking claims, or an explicit request to search the web?"
            ),
            "criteria": {
                "true_description": (
                    "Answering requires up-to-date/real-time info, recent events, live data, "
                    "fact-checking a claim or screenshot, or the user explicitly asked to search the web."
                ),
                "false_description": (
                    "General knowledge, greetings, coding, math, creative writing, "
                    "or casual conversational replies that do not need web search."
                ),
            },
        }

    if has_media:
        questions["image_processing"] = {
            "type": "noul",
            "instructions": (
                "Does answering the user's message require inspecting or analyzing attached, embedded, "
                "linked, forwarded, or replied-to images or screenshots?"
            ),
            "criteria": {
                "true_description": (
                    "The user asks to describe, read, identify, explain, or fact-check an image or screenshot, "
                    "asks 'what is this?' or 'is this real?', or sent a bare image message with no text."
                ),
                "false_description": (
                    "Unrelated text chat that does not depend on inspecting any image, "
                    "even if replying to a message that happened to contain an image or a regular non-image webpage link; "
                    "false for video/YouTube links or their link-preview thumbnails (those are handled by video_processing, not image_processing)."
                ),
            },
        }

    if has_audio and allow_audio:
        aud_note = (
            " NOTE: This audio clip was ALREADY processed earlier in the conversation."
            if audio_already_processed
            else ""
        )
        questions["audio_processing"] = {
            "type": "noul",
            "instructions": (
                "Does answering the user's message require listening to, transcribing, or analyzing "
                f"attached/linked/replied-to audio or voice message files?{aud_note}"
            ),
            "criteria": {
                "true_description": (
                    "The user asks to transcribe, summarize, listen to, or answer questions about an audio clip "
                    "or voice message, or sent a bare audio file with no text that has not already been processed."
                ),
                "false_description": (
                    "Casual/unrelated chat, mentioning an audio link without asking to analyze it, "
                    "OR the audio was already processed in recent conversation history and the follow-up can be "
                    "answered from existing context without re-processing."
                ),
            },
        }

    if has_video and allow_video:
        vid_note = (
            " Note: A prior/cached summary already exists, which is only an abbreviated snippet; "
            "answer true whenever the user asks a new, deeper, or specific question (transcript, captions, "
            "exact quotes, timestamps, visual/on-screen details, checking if something was mentioned, or re-watching)."
            if video_already_processed
            else ""
        )
        questions["video_processing"] = {
            "type": "noul",
            "instructions": (
                "Does answering the user's message require processing an attached, linked, or replied-to "
                f"video or YouTube link?{vid_note}"
            ),
            "criteria": {
                "true_description": (
                    "The user asks what happens in, or asks to watch, summarize, describe, explain, transcribe, "
                    "fact-check, or answer questions about an attached/linked/replied-to video or YouTube link "
                    "(or when a prior/cached summary is incomplete or does not answer the user's question, "
                    "including transcripts, captions, exact quotes, timestamps, visual/on-screen details, or re-watching), "
                    "or sent a bare video/YouTube link mentioning the bot with no text AND it was not already processed in history."
                ),
                "false_description": (
                    "Casual/unrelated chat, mentioning a link without asking the bot to watch/analyze it, "
                    "bare reposts of an already-summarized video, OR a follow-up completely answered word-for-word "
                    "by existing context/cache without re-processing the video."
                ),
            },
        }
        if ask_video_mode:
            questions["video_processing_mode"] = {
                "type": "choice",
                "instructions": (
                    "If the video needs to be processed, which video processing mode should be used? "
                    "Default to 'agentic' for general summaries and open-ended questions; only downgrade to "
                    "'transcript_only' or 'audio_only' when the user's request clearly only needs that layer."
                ),
                "criteria": {
                    "agentic": (
                        "Default for general video summaries, explanations, 'what happens in this video', "
                        "visual content (on-screen text, slides, code, charts, objects, people, actions, scenes), "
                        "or bare video links."
                    ),
                    "audio_only": (
                        "ONLY when the user specifically asks about music, lyrics, singing, sound effects, "
                        "background audio, tone/emotion, or accents without needing visual frames."
                    ),
                    "transcript_only": (
                        "ONLY when the user explicitly asks for a transcript, timestamped transcript, captions/subtitles, "
                        "or verbatim spoken quotes/exact wording (NOT for general video summaries)."
                    ),
                },
            }

    if allow_image_generation:
        questions["image_generation"] = {
            "type": "noul",
            "instructions": (
                "Is the user explicitly asking the bot to generate, create, draw, render, or make a new image, "
                "or to edit, modify, restyle, combine, or remove the background from an attached/replied-to image "
                "or a user's Discord profile picture (pfp/avatar)?"
            ),
            "criteria": {
                "true_description": (
                    "The user explicitly asks to generate, create, draw, paint, render, design, or make an image, "
                    "illustration, icon, logo, or sticker, OR asks to edit, modify, alter, restyle, combine, or remove "
                    "the background from an existing attached/replied-to image or a user's profile picture / pfp / avatar."
                ),
                "false_description": (
                    "Normal text chat, questions, summaries, coding, ASCII art, or asking to describe, read, "
                    "identify, or fact-check an image without generating or editing an image."
                ),
            },
        }
        questions["transparent_background"] = {
            "type": "noul",
            "instructions": (
                "If the user is asking to generate or edit an image, are they asking for a transparent or "
                "partially transparent background, alpha transparency, background removal, no background, "
                "or an isolated cutout/sticker with transparency?"
            ),
            "criteria": {
                "true_description": (
                    "The user asks for a transparent background, partially transparent or translucent PNG/image "
                    "with alpha channel, removing the background, no background, or an isolated cutout/sticker/icon."
                ),
                "false_description": (
                    "The user wants a normal opaque image with a regular scene or solid background, "
                    "or is not asking to generate or edit an image."
                ),
            },
        }
        questions["use_user_pfp"] = {
            "type": "noul",
            "instructions": (
                "If the user is asking to generate or edit an image, are they asking to edit, modify, restyle, "
                "or combine an existing Discord user's profile picture (pfp / profile pic / avatar), rather than "
                "generating a brand-new profile picture from scratch?"
            ),
            "criteria": {
                "true_description": (
                    "The user asks to modify, edit, restyle, add elements to, remove the background from, or combine "
                    "their own or another mentioned/replied-to user's existing profile picture, pfp, or Discord avatar "
                    "(e.g., 'put a hat on my pfp', 'make my profile pic anime', 'give @User's pfp laser eyes')."
                ),
                "false_description": (
                    "The user wants a brand-new pfp generated from scratch (e.g., 'make me a new pfp of a dragon'), "
                    "or is not referencing an existing user's profile picture."
                ),
            },
        }

    if allow_file_output:
        questions["file_output"] = {
            "type": "noul",
            "instructions": (
                "Does the user's request specifically benefit from delivering the response as an attached "
                "downloadable file (.md, code/data file, or .txt) rather than regular inline Discord chat messages?"
            ),
            "criteria": {
                "true_description": (
                    "The user explicitly asks for a file/attachment/export (e.g., 'put this in a .md/.txt file', "
                    "'export as a file'), OR asks to write a complete program, script, or full source/config/data "
                    "file (JSON/CSV/YAML/SQL/HTML), OR asks to transcribe audio/video or produce a verbatim "
                    "transcript, captions, or subtitles where an external file is genuinely more useful to save or copy."
                ),
                "false_description": (
                    "Normal Q&A, explanations, essays, summaries, lists, comparisons, recommendations, news/search "
                    "answers, creative writing, brainstorming, math, small code examples or debugging snippets, "
                    "or casual conversation — even if the answer may be fairly detailed or multi-paragraph."
                ),
            },
        }

    return questions


def _extract_noul_bool(answer_entry: Any, threshold: float = 0.5, default: bool = False) -> bool:
    """Extracts a boolean decision from a Gemini Decisions API `noul` answer object."""
    if isinstance(answer_entry, bool):
        return answer_entry
    if isinstance(answer_entry, (int, float)):
        return float(answer_entry) >= threshold
    if isinstance(answer_entry, dict):
        for key in ("noul", "probability", "score"):
            val = answer_entry.get(key)
            if isinstance(val, bool):
                return val
            if isinstance(val, (int, float)):
                return float(val) >= threshold
    return default


def parse_decisions_api_response(
    response_data: Dict[str, Any],
    allow_web_search: bool = True,
    has_media: bool = False,
    threshold: float = 0.5,
    allow_image_generation: bool = True,
    has_audio: bool = False,
    has_video: bool = False,
    allow_audio: bool = True,
    allow_video: bool = True,
    allow_file_output: bool = True,
    file_output_threshold: Optional[float] = None,
) -> RoutingDecision:
    """
    Parses a Gemini Decisions API JSON response into a RoutingDecision,
    enforcing web-search, media (image/audio/video), image-generation, and file-output invariants.
    Audio, video, and file_output default to False (fail-closed) if missing from answers.
    file_output uses a slightly more conservative confidence threshold (default 0.65) to avoid
    over-attaching borderline chat replies as files.
    """
    answers = response_data.get("answers")
    if not isinstance(answers, dict):
        answers = response_data.get("results")
    if not isinstance(answers, dict):
        answers = {}

    needs_web_search = False
    if allow_web_search and "web_search" in answers:
        needs_web_search = _extract_noul_bool(answers["web_search"], threshold=threshold, default=False)

    needs_image_processing = False
    if has_media:
        if "image_processing" in answers:
            needs_image_processing = _extract_noul_bool(
                answers["image_processing"],
                threshold=threshold,
                default=True,
            )
        else:
            needs_image_processing = True

    needs_audio_processing = False
    if has_audio and allow_audio and "audio_processing" in answers:
        needs_audio_processing = _extract_noul_bool(
            answers["audio_processing"],
            threshold=threshold,
            default=False,
        )

    needs_video_processing = False
    suggested_video_mode: Optional[str] = None
    if has_video and allow_video and "video_processing" in answers:
        needs_video_processing = _extract_noul_bool(
            answers["video_processing"],
            threshold=threshold,
            default=False,
        )
    if needs_video_processing and "video_processing_mode" in answers:
        suggested_video_mode = _extract_choice_value(
            answers["video_processing_mode"],
            valid_choices=("agentic", "audio_only", "transcript_only"),
            min_downgrade_confidence=0.6,
        )

    needs_image_generation = False
    wants_transparent_background = False
    wants_user_pfp = False
    if allow_image_generation and "image_generation" in answers:
        needs_image_generation = _extract_noul_bool(
            answers["image_generation"],
            threshold=threshold,
            default=False,
        )
        if needs_image_generation and "transparent_background" in answers:
            wants_transparent_background = _extract_noul_bool(
                answers["transparent_background"],
                threshold=threshold,
                default=False,
            )
        if needs_image_generation and "use_user_pfp" in answers:
            wants_user_pfp = _extract_noul_bool(
                answers["use_user_pfp"],
                threshold=threshold,
                default=False,
            )

    wants_file_output = False
    if allow_file_output and "file_output" in answers:
        eff_file_thresh = file_output_threshold if file_output_threshold is not None else max(threshold, 0.65)
        wants_file_output = _extract_noul_bool(
            answers["file_output"],
            threshold=eff_file_thresh,
            default=False,
        )

    try:
        raw_str = json.dumps(response_data)
    except Exception:
        raw_str = str(response_data)

    return RoutingDecision(
        needs_web_search=needs_web_search,
        search_query=None,
        needs_image_processing=needs_image_processing,
        needs_audio_processing=needs_audio_processing,
        needs_video_processing=needs_video_processing,
        suggested_video_mode=suggested_video_mode,
        needs_image_generation=needs_image_generation,
        wants_transparent_background=wants_transparent_background,
        wants_user_pfp=wants_user_pfp,
        wants_file_output=wants_file_output,
        raw_response=raw_str,
    )


def _extract_decision_error_reason(
    raw_resp: Optional[str],
    decision_meta: Optional[Dict[str, Any]] = None,
    exc: Optional[Exception] = None
) -> str:
    """Produces a concise reason string explaining why the decision model failed or fell back."""
    if decision_meta and decision_meta.get("fallback_reason"):
        return str(decision_meta["fallback_reason"])

    if exc is not None:
        msg = f"{type(exc).__name__}: {exc}".strip()
        return msg[:87] + "..." if len(msg) > 90 else msg

    if raw_resp and raw_resp.startswith("⚠️"):
        cleaned = raw_resp.lstrip("⚠️").strip().replace("**", "").replace("`", "")
        lowered = cleaned.lower()
        if "model not found" in lowered or "404" in lowered:
            return "404 model not found"
        if "invalid key" in lowered or "gemini_api_key" in lowered:
            return "invalid/missing API key"
        if "rate limit" in lowered or "429" in lowered or "resource_exhausted" in lowered:
            return "429 rate limit"
        if "timeout" in lowered or "timed out" in lowered:
            m = re.search(r"timed out after ([0-9.]+s)", lowered)
            return f"timeout after {m.group(1)}" if m else "timeout"
        if "overloaded" in lowered or "503" in lowered or "unavailable" in lowered:
            return "503 unavailable"

        cleaned = re.sub(r"^Gemini\s*(?:API\s*)?Error(?:\s*\([^)]+\))?:\s*", "", cleaned, flags=re.IGNORECASE).strip()
        return cleaned[:87] + "..." if len(cleaned) > 90 else (cleaned or "decision model error")

    return "decision model error"


async def decide_message_routing(
    prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    media_context: Optional[Dict[str, Any]] = None,
    allow_web_search: bool = True,
    allow_image_generation: bool = False,
    allow_audio: bool = True,
    allow_video: bool = True,
    configured_video_mode: Optional[str] = None,
    allow_file_output: bool = False,
    decision_model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    active_provider: Optional[str] = None,
    active_model: Optional[str] = None,
    timeout: Optional[float] = None,
    fallback_timeout: Optional[float] = None,
    thinking_enabled: bool = False,
    query_gemini_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    query_lmstudio_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    query_gemini_decision_fn: Optional[Callable[..., Awaitable[Any]]] = None,
) -> Optional[RoutingDecision]:
    """
    Runs the decision model (defaulting to gemini-decision-1) to determine whether
    web search, image/audio/video processing (plus video mode downgrades),
    image generation/editing, and/or external text-file delivery are needed for a message.
    """
    media_flags = _extract_media_flags(media_context)
    has_media = media_flags["has_images"]
    has_audio = media_flags["has_audio"]
    has_video = media_flags["has_video"]
    video_already_processed = media_flags["video_already_processed"]
    audio_already_processed = media_flags["audio_already_processed"]

    # Short-circuit when web search, all enabled media candidates, image generation, and file output are inactive
    if (
        not allow_web_search
        and not has_media
        and not (has_audio and allow_audio)
        and not (has_video and allow_video)
        and not allow_image_generation
        and not allow_file_output
    ):
        return RoutingDecision(
            needs_web_search=False,
            search_query=None,
            needs_image_processing=False,
            needs_audio_processing=False,
            needs_video_processing=False,
            needs_image_generation=False,
            wants_transparent_background=False,
            wants_file_output=False,
        )

    ask_video_mode = bool(
        has_video
        and allow_video
        and (configured_video_mode or "").strip().lower() != "transcript_only"
    )

    target_decision_model = decision_model or get_default_decision_model()
    target_fallback_model = fallback_model
    gemini_fn = query_gemini_fn or get_gemini_response
    lmstudio_fn = query_lmstudio_fn or get_lmstudio_response

    recent_history_context = ""
    if history:
        last_messages = history[-4:]
        formatted_history = "\n".join(
            f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in last_messages
        )
        recent_history_context = f"Recent conversation context:\n{formatted_history}\n\n"

    media_summary = format_media_context_summary(media_context)
    decision_input = f"{recent_history_context}{media_summary}\n\nUser prompt: {prompt}"
    decision_system = _build_decision_system_prompt(
        allow_web_search=allow_web_search,
        has_media=has_media,
        allow_image_generation=allow_image_generation,
        has_audio=has_audio,
        has_video=has_video,
        allow_audio=allow_audio,
        allow_video=allow_video,
        video_already_processed=video_already_processed,
        audio_already_processed=audio_already_processed,
        ask_video_mode=ask_video_mode,
        allow_file_output=allow_file_output,
    )

    tried_gemini_models = set()
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY"))
    use_decisions_api = is_gemini_decisions_api_model(target_decision_model) and (
        query_gemini_decision_fn is not None or query_gemini_fn is None
    )
    can_try_gemini = (
        query_gemini_decision_fn is not None
        or query_gemini_fn is not None
        or has_gemini_key
    )
    failure_reason: Optional[str] = None if can_try_gemini else "GEMINI_API_KEY missing"

    def _extract_user_text_only(full_prompt: str) -> str:
        """Strips leading bracketed reply/embed/forwarded context blocks so regex checks inspect only the user's own text."""
        if not full_prompt or not isinstance(full_prompt, str):
            return ""
        parts = [p for p in full_prompt.split("\n\n") if p.strip()]
        user_parts = [
            p for p in parts
            if not (
                p.startswith("[Context:")
                or p.startswith("[Embedded content")
                or p.startswith("[Forwarded text:")
            )
        ]
        return "\n\n".join(user_parts)

    def _apply_transparency_fallback(decision: RoutingDecision) -> RoutingDecision:
        if decision.needs_image_generation:
            if not decision.wants_transparent_background and prompt_requests_transparency(prompt):
                decision.wants_transparent_background = True
            if not decision.wants_user_pfp and prompt_requests_pfp_edit(prompt):
                decision.wants_user_pfp = True
        if allow_file_output and not decision.wants_file_output:
            if prompt_requests_file_output(_extract_user_text_only(prompt)):
                decision.wants_file_output = True
        return decision

    # 1. Try Gemini decision model (even when main provider is LMSTUDIO)
    if can_try_gemini:
        decision_meta: Dict[str, Any] = {"_current_stage": "decision"}
        tried_gemini_models.add(target_decision_model.strip().lower())
        last_exc: Optional[Exception] = None
        raw_resp: Optional[str] = None

        if use_decisions_api:
            decisions_fn = query_gemini_decision_fn or get_gemini_decisions_response
            questions = _build_decisions_api_questions(
                allow_web_search=allow_web_search,
                has_media=has_media,
                allow_image_generation=allow_image_generation,
                has_audio=has_audio,
                has_video=has_video,
                allow_audio=allow_audio,
                allow_video=allow_video,
                video_already_processed=video_already_processed,
                audio_already_processed=audio_already_processed,
                ask_video_mode=ask_video_mode,
                allow_file_output=allow_file_output,
            )
            try:
                api_resp = await decisions_fn(
                    input_text=decision_input,
                    questions=questions,
                    model_name=target_decision_model,
                    timeout=timeout,
                )
            except Exception as e:
                print(f"Decision model '{target_decision_model}' raised exception: {e}")
                last_exc = e
                api_resp = None

            if isinstance(api_resp, dict):
                decision = parse_decisions_api_response(
                    api_resp,
                    allow_web_search=allow_web_search,
                    has_media=has_media,
                    allow_image_generation=allow_image_generation,
                    has_audio=has_audio,
                    has_video=has_video,
                    allow_audio=allow_audio,
                    allow_video=allow_video,
                    allow_file_output=allow_file_output,
                )
                decision.decision_provider = "GEMINI"
                decision.decision_model_used = target_decision_model
                decision.decision_fallback_used = False
                dec_usage = extract_usage_from_decisions_response(api_resp)
                decision.usage_records = [
                    build_api_call_record(
                        stage="decision",
                        provider="GEMINI",
                        model=target_decision_model,
                        usage=dec_usage,
                        fallback_used=False,
                    )
                ]
                return _apply_transparency_fallback(decision)
            elif isinstance(api_resp, str):
                raw_resp = api_resp
        else:
            try:
                raw_resp = await gemini_fn(
                    prompt=decision_input,
                    system_prompt=decision_system,
                    history=[],
                    model_name=target_decision_model,
                    images=None,
                    temperature=0.0,
                    fallback_model=target_fallback_model,
                    timeout=timeout,
                    fallback_timeout=fallback_timeout,
                    metadata=decision_meta,
                    status_callback=None,
                    max_retries=0
                )
            except Exception as e:
                print(f"Decision model '{target_decision_model}' raised exception: {e}")
                last_exc = e
                raw_resp = None

            if raw_resp and not raw_resp.startswith("⚠️"):
                decision = parse_routing_decision(
                    raw_resp,
                    allow_web_search=allow_web_search,
                    has_media=has_media,
                    allow_image_generation=allow_image_generation,
                    has_audio=has_audio,
                    has_video=has_video,
                    allow_audio=allow_audio,
                    allow_video=allow_video,
                    allow_file_output=allow_file_output,
                )
                decision.decision_provider = "GEMINI"
                decision.decision_model_used = decision_meta.get("model") or target_decision_model
                decision.decision_fallback_used = bool(decision_meta.get("fallback_used", False))
                if decision.decision_fallback_used:
                    decision.decision_fallback_reason = decision_meta.get("fallback_reason") or "transient error"
                calls = [
                    dict(c, stage="decision")
                    for c in decision_meta.get("api_calls", [])
                    if isinstance(c, dict)
                ]
                if not calls:
                    calls = [
                        build_api_call_record(
                            stage="decision",
                            provider="GEMINI",
                            model=decision.decision_model_used,
                            usage=None,
                            fallback_used=decision.decision_fallback_used,
                        )
                    ]
                decision.usage_records = calls
                return _apply_transparency_fallback(decision)

        failure_reason = _extract_decision_error_reason(raw_resp, decision_meta, last_exc)
        print(f"Decision model '{target_decision_model}' failed ({failure_reason}).")

        # If Gemini returned an error (e.g. 404 NOT_FOUND on gemini-decision-1) and fallback wasn't tried yet
        is_key_error = bool(raw_resp and ("Invalid Key" in raw_resp or "GEMINI_API_KEY" in raw_resp))
        if (
            not is_key_error
            and target_fallback_model
            and not decision_meta.get("fallback_used")
            and target_fallback_model.strip().lower() not in tried_gemini_models
        ):
            tried_gemini_models.add(target_fallback_model.strip().lower())
            fb_meta: Dict[str, Any] = {"_current_stage": "decision"}
            try:
                fb_resp = await gemini_fn(
                    prompt=decision_input,
                    system_prompt=decision_system,
                    history=[],
                    model_name=target_fallback_model,
                    images=None,
                    temperature=0.0,
                    fallback_model=None,
                    timeout=fallback_timeout,
                    fallback_timeout=fallback_timeout,
                    metadata=fb_meta,
                    status_callback=None,
                    max_retries=0
                )
            except Exception as e:
                print(f"Decision fallback model '{target_fallback_model}' raised exception: {e}")
                fb_resp = None

            if fb_resp and not fb_resp.startswith("⚠️"):
                decision = parse_routing_decision(
                    fb_resp,
                    allow_web_search=allow_web_search,
                    has_media=has_media,
                    allow_image_generation=allow_image_generation,
                    has_audio=has_audio,
                    has_video=has_video,
                    allow_audio=allow_audio,
                    allow_video=allow_video,
                    allow_file_output=allow_file_output,
                )
                decision.decision_provider = "GEMINI"
                decision.decision_model_used = target_fallback_model
                decision.decision_fallback_used = True
                decision.decision_fallback_reason = failure_reason
                prior_calls = [
                    dict(c, stage="decision")
                    for c in decision_meta.get("api_calls", [])
                    if isinstance(c, dict)
                ]
                fb_calls = [
                    dict(c, stage="decision", fallback_used=True)
                    for c in fb_meta.get("api_calls", [])
                    if isinstance(c, dict)
                ]
                if not fb_calls:
                    fb_calls = [
                        build_api_call_record(
                            stage="decision",
                            provider="GEMINI",
                            model=target_fallback_model,
                            usage=None,
                            fallback_used=True,
                        )
                    ]
                decision.usage_records = prior_calls + fb_calls
                return _apply_transparency_fallback(decision)

    # 2. Fall back to active provider if Gemini was unavailable or failed
    provider_upper = (active_provider or "").upper()
    if provider_upper == "LMSTUDIO":
        lms_meta: Dict[str, Any] = {"_current_stage": "decision"}
        lms_kwargs: Dict[str, Any] = {
            "prompt": decision_input,
            "system_prompt": decision_system,
            "thinking_enabled": False,
            "history": [],
            "model_name": active_model,
            "images": None,
            "temperature": 0.0,
        }
        if query_lmstudio_fn is None:
            lms_kwargs["metadata"] = lms_meta
        try:
            lms_resp = await lmstudio_fn(**lms_kwargs)
        except Exception as e:
            print(f"Decision fallback to LM Studio raised exception: {e}")
            lms_resp = None

        if lms_resp and not lms_resp.startswith("⚠️"):
            decision = parse_routing_decision(
                lms_resp,
                allow_web_search=allow_web_search,
                has_media=has_media,
                allow_image_generation=allow_image_generation,
                has_audio=has_audio,
                has_video=has_video,
                allow_audio=allow_audio,
                allow_video=allow_video,
                allow_file_output=allow_file_output,
            )
            decision.decision_provider = "LMSTUDIO"
            decision.decision_model_used = active_model or "local-model"
            decision.decision_fallback_used = True
            decision.decision_fallback_reason = failure_reason
            lms_calls = [
                dict(c, stage="decision", fallback_used=True)
                for c in lms_meta.get("api_calls", [])
                if isinstance(c, dict)
            ]
            if not lms_calls:
                lms_calls = [
                    build_api_call_record(
                        stage="decision",
                        provider="LMSTUDIO",
                        model=decision.decision_model_used,
                        usage=None,
                        fallback_used=True,
                    )
                ]
            decision.usage_records = lms_calls
            return _apply_transparency_fallback(decision)

    elif provider_upper == "GEMINI" and active_model and (query_gemini_fn is not None or has_gemini_key):
        if active_model.strip().lower() not in tried_gemini_models:
            active_meta: Dict[str, Any] = {"_current_stage": "decision"}
            try:
                act_resp = await gemini_fn(
                    prompt=decision_input,
                    system_prompt=decision_system,
                    history=[],
                    model_name=active_model,
                    images=None,
                    temperature=0.0,
                    fallback_model=None,
                    timeout=fallback_timeout,
                    fallback_timeout=fallback_timeout,
                    metadata=active_meta,
                    status_callback=None,
                    max_retries=0
                )
            except Exception as e:
                print(f"Decision fallback to active Gemini model '{active_model}' raised exception: {e}")
                act_resp = None

            if act_resp and not act_resp.startswith("⚠️"):
                decision = parse_routing_decision(
                    act_resp,
                    allow_web_search=allow_web_search,
                    has_media=has_media,
                    allow_image_generation=allow_image_generation,
                    has_audio=has_audio,
                    has_video=has_video,
                    allow_audio=allow_audio,
                    allow_video=allow_video,
                    allow_file_output=allow_file_output,
                )
                decision.decision_provider = "GEMINI"
                decision.decision_model_used = active_model
                decision.decision_fallback_used = True
                decision.decision_fallback_reason = failure_reason
                act_calls = [
                    dict(c, stage="decision", fallback_used=True)
                    for c in active_meta.get("api_calls", [])
                    if isinstance(c, dict)
                ]
                if not act_calls:
                    act_calls = [
                        build_api_call_record(
                            stage="decision",
                            provider="GEMINI",
                            model=active_model,
                            usage=None,
                            fallback_used=True,
                        )
                    ]
                decision.usage_records = act_calls
                return _apply_transparency_fallback(decision)

    print("Warning: All decision routing attempts failed; returning None for safe default behavior.")
    return None
