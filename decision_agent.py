# decision_agent.py
import os
import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from llm_client_gemini import get_llm_response as get_gemini_response
from llm_client_lmstudio import get_llm_response as get_lmstudio_response

DEFAULT_DECISION_MODEL = "gemini-decision-1"


@dataclass
class RoutingDecision:
    """Result of the initial routing decision for a user message."""
    needs_web_search: bool = False
    search_query: Optional[str] = None
    needs_image_processing: bool = False
    decision_model_used: Optional[str] = None
    decision_provider: Optional[str] = None
    decision_fallback_used: bool = False
    decision_fallback_reason: Optional[str] = None
    raw_response: Optional[str] = None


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
    embeds = info.get("embeds") or []
    urls = info.get("urls") or []
    snapshot_media = info.get("snapshot_media")

    if attachments:
        lines.append(f"- {label} image attachments ({len(attachments)}): {', '.join(str(a) for a in attachments)}")
    if embeds:
        lines.append(f"- {label} media embeds ({len(embeds)}): {', '.join(str(e) for e in embeds)}")
    if urls:
        lines.append(f"- {label} URLs ({len(urls)}): {', '.join(str(u) for u in urls)}")
    if isinstance(snapshot_media, dict) and snapshot_media.get("has_media"):
        att_c = snapshot_media.get("attachments", 0)
        emb_c = snapshot_media.get("embeds", 0)
        url_c = snapshot_media.get("urls", 0)
        lines.append(
            f"- {label} forwarded snapshot media: {att_c} attachment(s), {emb_c} embed(s), {url_c} URL(s)"
        )
    elif snapshot_media is True:
        lines.append(f"- {label} forwarded snapshot contains media")

    return lines


def format_media_context_summary(media_context: Optional[Dict[str, Any]]) -> str:
    """Formats lightweight metadata (attachments, embeds, URLs, forwarded media) into a concise text block."""
    if not media_context or not isinstance(media_context, dict):
        return "Attached/linked media context: None."

    has_any = bool(media_context.get("has_any_media_candidates"))
    lines: List[str] = []
    lines.extend(_format_single_message_media("Current message", media_context.get("current_message")))
    lines.extend(_format_single_message_media("Referenced/replied-to message", media_context.get("referenced_message")))

    if media_context.get("prompt_is_empty"):
        lines.append("- Current message has no accompanying text prompt.")

    if not lines:
        if has_any:
            return "Attached/linked media context: Media candidates are present."
        return "Attached/linked media context: None."

    return "Attached/linked media context:\n" + "\n".join(lines)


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
    has_media: bool = False
) -> RoutingDecision:
    """
    Parses the decision model's output into a RoutingDecision, enforcing web-search and media invariants.
    """
    raw_str = raw_text or ""
    parsed_dict = _extract_json_object(raw_str)

    needs_web_search = False
    search_query: Optional[str] = None
    needs_image_processing = has_media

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

    # Enforce invariants
    if not allow_web_search:
        needs_web_search = False
        search_query = None
    elif not needs_web_search:
        search_query = None

    if not has_media:
        needs_image_processing = False

    return RoutingDecision(
        needs_web_search=needs_web_search,
        search_query=search_query,
        needs_image_processing=needs_image_processing,
        raw_response=raw_str
    )


def _build_decision_system_prompt(allow_web_search: bool, has_media: bool) -> str:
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
        "image or link preview, or if the URL is a regular non-image text webpage).\n"
        if has_media
        else "- image_processing: MUST be false because no image or media candidates are present.\n"
    )

    return (
        "You are an AI routing decision model. Your job is to decide whether a user message requires "
        "web search and/or image processing.\n"
        "Respond strictly with a single valid JSON object and nothing else (no markdown, no explanation) in this exact schema:\n"
        '{"web_search": true/false, "search_query": "concise query or null", "image_processing": true/false}\n\n'
        "Rules:\n"
        f"{ws_rule}"
        f"{img_rule}"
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
    decision_model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    active_provider: Optional[str] = None,
    active_model: Optional[str] = None,
    timeout: Optional[float] = None,
    fallback_timeout: Optional[float] = None,
    thinking_enabled: bool = False,
    query_gemini_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None,
    query_lmstudio_fn: Optional[Callable[..., Awaitable[Optional[str]]]] = None
) -> Optional[RoutingDecision]:
    """
    Runs the decision model (defaulting to gemini-decision-1) to determine whether
    web search and/or image processing are needed for a message.
    """
    has_media = bool(media_context and media_context.get("has_any_media_candidates"))

    # Short-circuit when neither web search nor media candidates exist
    if not allow_web_search and not has_media:
        return RoutingDecision(
            needs_web_search=False,
            search_query=None,
            needs_image_processing=False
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
    decision_system = _build_decision_system_prompt(allow_web_search=allow_web_search, has_media=has_media)

    tried_gemini_models = set()
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY"))
    failure_reason: Optional[str] = None if (query_gemini_fn is not None or has_gemini_key) else "GEMINI_API_KEY missing"

    # 1. Try Gemini decision model (even when main provider is LMSTUDIO)
    if query_gemini_fn is not None or has_gemini_key:
        decision_meta: Dict[str, Any] = {}
        tried_gemini_models.add(target_decision_model.strip().lower())
        last_exc: Optional[Exception] = None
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
            decision = parse_routing_decision(raw_resp, allow_web_search=allow_web_search, has_media=has_media)
            decision.decision_provider = "GEMINI"
            decision.decision_model_used = decision_meta.get("model") or target_decision_model
            decision.decision_fallback_used = bool(decision_meta.get("fallback_used", False))
            if decision.decision_fallback_used:
                decision.decision_fallback_reason = decision_meta.get("fallback_reason") or "transient error"
            return decision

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
            fb_meta: Dict[str, Any] = {}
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
                decision = parse_routing_decision(fb_resp, allow_web_search=allow_web_search, has_media=has_media)
                decision.decision_provider = "GEMINI"
                decision.decision_model_used = target_fallback_model
                decision.decision_fallback_used = True
                decision.decision_fallback_reason = failure_reason
                return decision

    # 2. Fall back to active provider if Gemini was unavailable or failed
    provider_upper = (active_provider or "").upper()
    if provider_upper == "LMSTUDIO":
        try:
            lms_resp = await lmstudio_fn(
                prompt=decision_input,
                system_prompt=decision_system,
                thinking_enabled=False,
                history=[],
                model_name=active_model,
                images=None,
                temperature=0.0
            )
        except Exception as e:
            print(f"Decision fallback to LM Studio raised exception: {e}")
            lms_resp = None

        if lms_resp and not lms_resp.startswith("⚠️"):
            decision = parse_routing_decision(lms_resp, allow_web_search=allow_web_search, has_media=has_media)
            decision.decision_provider = "LMSTUDIO"
            decision.decision_model_used = active_model or "local-model"
            decision.decision_fallback_used = True
            decision.decision_fallback_reason = failure_reason
            return decision

    elif provider_upper == "GEMINI" and active_model and (query_gemini_fn is not None or has_gemini_key):
        if active_model.strip().lower() not in tried_gemini_models:
            active_meta: Dict[str, Any] = {}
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
                decision = parse_routing_decision(act_resp, allow_web_search=allow_web_search, has_media=has_media)
                decision.decision_provider = "GEMINI"
                decision.decision_model_used = active_model
                decision.decision_fallback_used = True
                decision.decision_fallback_reason = failure_reason
                return decision

    print("Warning: All decision routing attempts failed; returning None for safe default behavior.")
    return None
