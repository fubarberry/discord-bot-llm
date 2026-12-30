# llm_client_gemini.py
import os
import json
import re
import time
import base64
import inspect
import asyncio
import urllib.parse
from contextvars import ContextVar
from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Callable, Awaitable, Tuple, Union

from pricing import build_api_call_record, extract_usage_from_gemini_response
from media_utils import (
    VIDEO_MODE_AGENTIC,
    VIDEO_MODE_AUDIO_ONLY,
    VIDEO_MODE_TRANSCRIPT_ONLY,
    VIDEO_MODE_OFF,
    INLINE_MEDIA_MAX_BYTES,
    MAX_STREAMED_VIDEO_FILE_SIZE,
    infer_video_mime,
    normalize_video_mode,
    parse_google_duration,
)

_ACTIVE_GEMINI_METADATA: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "_ACTIVE_GEMINI_METADATA", default=None
)

DEFAULT_PRIMARY_RETRIES = 2
PRIMARY_RETRY_BACKOFFS = (0.5, 1.5)
GEMINI_DECISIONS_API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_GENERATE_CONTENT_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_STREAM_GENERATE_CONTENT_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
GEMINI_FILES_UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
GEMINI_FILES_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_FILES_UPLOAD_CHUNK_SIZE = 8 * 1024 * 1024
DEFAULT_VIDEO_REQUEST_TIMEOUT = 60.0
MAX_SSE_LINE_BYTES = 16 * 1024 * 1024
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-nano-banana-3"
MAX_IMAGE_GENERATION_SIZE = "1K"
MAX_IMAGE_GENERATION_INPUT_IMAGES = 2
DEFAULT_IMAGE_THINKING_LEVEL = "minimal"
VALID_IMAGE_THINKING_LEVELS = ("minimal", "medium", "high")
DEFAULT_IMAGE_GENERATION_TIMEOUT = 90.0

try:
    import aiohttp
except ImportError:
    aiohttp = None

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


def is_gemini_decisions_api_model(model_name: Optional[str]) -> bool:
    """Returns True if the model targets the Gemini Decisions API (e.g., gemini-decision-1)."""
    if not model_name:
        return False
    normalized = model_name.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    return normalized.startswith("gemini-decision-")


def _get_default_model() -> str:
    """Reads gemini_model from settings.json or falls back to env/default."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_model" in data and data["gemini_model"]:
                return data["gemini_model"]
    except Exception:
        pass
    return os.getenv("GEMINI_MODEL", "gemini-2.0-flash")


def _get_default_fallback_model() -> str:
    """Reads gemini_fallback_model from settings.json or falls back to env/default."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_fallback_model" in data and data["gemini_fallback_model"]:
                return data["gemini_fallback_model"]
            if "fallback_model" in data and data["fallback_model"]:
                return data["fallback_model"]
    except Exception:
        pass
    return os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")


def _get_default_timeout() -> float:
    """Reads gemini_timeout from settings.json or falls back to env/default (in seconds)."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_timeout" in data and data["gemini_timeout"] is not None:
                return float(data["gemini_timeout"])
            if "timeout" in data and data["timeout"] is not None:
                return float(data["timeout"])
    except Exception:
        pass
    try:
        return float(os.getenv("GEMINI_TIMEOUT", 30.0))
    except ValueError:
        return 30.0


def _get_default_fallback_timeout() -> float:
    """Reads gemini_fallback_timeout from settings.json or falls back to env/default (in seconds)."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_fallback_timeout" in data and data["gemini_fallback_timeout"] is not None:
                return float(data["gemini_fallback_timeout"])
            if "fallback_timeout" in data and data["fallback_timeout"] is not None:
                return float(data["fallback_timeout"])
    except Exception:
        pass
    try:
        return float(os.getenv("GEMINI_FALLBACK_TIMEOUT", 30.0))
    except ValueError:
        return 30.0


def _get_default_primary_retries() -> int:
    """Reads gemini_primary_retries from settings.json or env, defaulting to DEFAULT_PRIMARY_RETRIES."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_primary_retries" in data and data["gemini_primary_retries"] is not None:
                return max(0, int(data["gemini_primary_retries"]))
    except Exception:
        pass
    try:
        return max(0, int(os.getenv("GEMINI_PRIMARY_RETRIES", DEFAULT_PRIMARY_RETRIES)))
    except ValueError:
        return DEFAULT_PRIMARY_RETRIES


def _is_fast_retryable_error(error: Exception) -> bool:
    """
    Returns True only for fast transient server overload errors (503/502) where
    retrying the primary model briefly makes sense. Returns False for timeouts and 429s.
    """
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return False

    error_msg = str(error).lower()
    non_retryable_indicators = [
        "timeout",
        "timed out",
        "deadline_exceeded",
        "504",
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
    ]
    if any(ind in error_msg for ind in non_retryable_indicators):
        return False

    retryable_indicators = [
        "503",
        "unavailable",
        "overloaded",
        "high demand",
        "502",
        "bad gateway",
    ]
    return any(ind in error_msg for ind in retryable_indicators)


def _classify_fallback_reason(error: Exception, timeout: Optional[float] = None, retries: int = 0) -> str:
    """Produces a concise human-readable fallback reason for logs, status updates, and Discord footers."""
    error_msg = str(error).lower()
    is_to = isinstance(error, (asyncio.TimeoutError, TimeoutError))

    if is_to:
        if "stream" in error_msg:
            return "stream stalled"
        if timeout is not None:
            return f"timeout after {timeout:g}s"
        return "timeout"

    if any(k in error_msg for k in ("503", "unavailable", "overloaded", "high demand")):
        base = "503 unavailable"
    elif any(k in error_msg for k in ("429", "resource_exhausted", "rate limit", "quota")):
        base = "429 rate limit"
    elif "504" in error_msg or "deadline_exceeded" in error_msg:
        base = "504 deadline exceeded"
    elif "502" in error_msg or "bad gateway" in error_msg:
        base = "502 bad gateway"
    elif "timed out" in error_msg or "timeout" in error_msg:
        return f"timeout after {timeout:g}s" if timeout is not None else "timeout"
    else:
        base = "transient error"

    if retries > 0:
        unit = "retry" if retries == 1 else "retries"
        return f"{base} after {retries} {unit}"
    return base


def _is_transient_or_overload_error(error: Exception) -> bool:
    """Checks if an error represents an overload, rate limit, timeout, or transient server issue."""
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return True

    error_msg = str(error).lower()
    transient_indicators = [
        "503",
        "unavailable",
        "overloaded",
        "high demand",
        "resource_exhausted",
        "429",
        "rate limit",
        "quota",
        "504",
        "deadline_exceeded",
        "502",
        "bad gateway",
        "timed out",
        "timeout",
    ]
    return any(indicator in error_msg for indicator in transient_indicators)


def _format_gemini_error(error: Exception, model_name: str, timeout: Optional[float] = None) -> str:
    """Formats a user-friendly error message for Gemini exceptions."""
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        to_str = f" after {timeout}s" if timeout else ""
        return f"⚠️ **Gemini API Error (Timeout)**: The request to model `{model_name}` timed out{to_str}. The service may be experiencing high demand."

    error_msg = str(error)
    if "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg:
        return f"⚠️ **Gemini API Error (Rate Limit/Quota)**: Quota exceeded or rate limit hit on `{model_name}`. Details: {error_msg}"
    elif "503" in error_msg or "overloaded" in error_msg.lower():
        return f"⚠️ **Gemini API Error (Overloaded)**: The Gemini service is currently overloaded. Please try again in a few moments. Details: {error_msg}"
    elif "NOT_FOUND" in error_msg or "404" in error_msg:
        return f"⚠️ **Gemini API Error (Model Not Found)**: Model '{model_name}' was not found. Use `/model` to set a valid model. Details: {error_msg}"
    elif "API_KEY_INVALID" in error_msg or ("400" in error_msg and "API key" in error_msg):
        return f"⚠️ **Gemini API Error (Invalid Key)**: The provided `GEMINI_API_KEY` is invalid. Details: {error_msg}"
    else:
        return f"⚠️ **Gemini API Error**: {error_msg}"


def _format_fallback_failure(
    primary_model: str,
    primary_err: Exception,
    fallback_model: str,
    fallback_err: Exception,
    timeout: Optional[float] = None,
    fallback_timeout: Optional[float] = None
) -> str:
    """Formats an error message when both primary and fallback models fail."""
    primary_is_to = isinstance(primary_err, (asyncio.TimeoutError, TimeoutError))
    fallback_is_to = isinstance(fallback_err, (asyncio.TimeoutError, TimeoutError))

    to_str = f" after {timeout}s" if timeout else ""
    fb_to_str = f" after {fallback_timeout}s" if fallback_timeout else to_str
    primary_desc = f"timed out{to_str}" if primary_is_to else "overloaded / unavailable"
    fallback_desc = f"timed out{fb_to_str}" if fallback_is_to else f"failed: {fallback_err}"

    if primary_is_to and fallback_is_to:
        if timeout == fallback_timeout or not fallback_timeout:
            return f"⚠️ **Gemini API Error (Timeout)**: Primary model `{primary_model}` and fallback model `{fallback_model}` both timed out{to_str}."
        return f"⚠️ **Gemini API Error (Timeout)**: Primary model `{primary_model}` timed out{to_str} and fallback model `{fallback_model}` timed out{fb_to_str}."

    return (
        f"⚠️ **Gemini API Error (Overloaded)**: Primary model `{primary_model}` was {primary_desc}, "
        f"and fallback model `{fallback_model}` also {fallback_desc}."
    )


def _extract_google_grounding_sources(response: Any) -> Tuple[bool, List[Dict[str, str]], List[str]]:
    """
    Extracts Google Search grounding metadata (queries and source chunks) from a Gemini response.
    Returns (has_grounding_metadata, sources, queries).
    """
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, (list, tuple)) or not candidates:
        return False, [], []

    grounding_meta = getattr(candidates[0], "grounding_metadata", None)
    if grounding_meta is None:
        return False, [], []

    raw_queries = getattr(grounding_meta, "web_search_queries", None)
    queries: List[str] = []
    if isinstance(raw_queries, (list, tuple)):
        for q in raw_queries:
            if isinstance(q, str) and q.strip():
                queries.append(q.strip())

    raw_chunks = getattr(grounding_meta, "grounding_chunks", None)
    sources: List[Dict[str, str]] = []
    seen_uris = set()
    if isinstance(raw_chunks, (list, tuple)):
        for chunk in raw_chunks:
            web = getattr(chunk, "web", None)
            if web is None:
                continue
            uri = getattr(web, "uri", None)
            if not isinstance(uri, str) or not uri.strip():
                continue
            clean_uri = uri.strip()
            if clean_uri in seen_uris:
                continue
            seen_uris.add(clean_uri)

            raw_title = getattr(web, "title", None)
            title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else ""
            if not title:
                try:
                    netloc = urllib.parse.urlparse(clean_uri).netloc
                    title = netloc[4:] if netloc.startswith("www.") else (netloc or "Source")
                except Exception:
                    title = "Source"

            sources.append({"title": title, "uri": clean_uri})
            if len(sources) >= 5:
                break

    has_meta = isinstance(raw_queries, (list, tuple)) or isinstance(raw_chunks, (list, tuple))
    return has_meta, sources, queries


def _append_google_grounding_citations(text: str, sources: List[Dict[str, str]]) -> str:
    """Appends Discord subtext source citations when Google grounding sources were returned."""
    if not text or not sources:
        return text
    if re.search(r"^\s*(?:-#\s*)?Source:\s*", text, re.MULTILINE | re.IGNORECASE):
        return text
    lines = [f"-# Source: [{s['title']}](<{s['uri']}>)" for s in sources]
    return text.rstrip() + "\n\n" + "\n".join(lines)


def _extract_chunk_text(chunk: Any) -> str:
    """Safely extracts non-thought text from a streaming chunk or response."""
    candidates = getattr(chunk, "candidates", None)
    if isinstance(candidates, (list, tuple)) and candidates:
        c = candidates[0]
        content = getattr(c, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if isinstance(parts, (list, tuple)) and parts:
            pieces: List[str] = []
            for p in parts:
                if getattr(p, "thought", False) is True:
                    continue
                txt = getattr(p, "text", None)
                if isinstance(txt, str) and txt:
                    pieces.append(txt)
            if pieces:
                return "".join(pieces)

    try:
        txt = getattr(chunk, "text", None)
        if isinstance(txt, str) and txt:
            return txt
    except Exception:
        pass
    return ""


def _format_empty_response_error(response_obj: Any, model_name: str) -> str:
    """Formats diagnostics when a Gemini response contains no text."""
    candidates = getattr(response_obj, "candidates", None) if response_obj is not None else None
    if isinstance(candidates, (list, tuple)) and candidates:
        c = candidates[0]
        reason = getattr(c, "finish_reason", "UNKNOWN")
        part_details = []
        content = getattr(c, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if isinstance(parts, (list, tuple)):
            for p in parts:
                if hasattr(p, "function_call") and p.function_call:
                    part_details.append(f"FunctionCall({p.function_call.name})")
                elif hasattr(p, "executable_code") and p.executable_code:
                    part_details.append("ExecutableCode")
                else:
                    try:
                        part_details.append(f"Part(model_dump={p.model_dump()})")
                    except Exception:
                        part_details.append("Part")
        dump_info = ", ".join(part_details)
        print(f"Warning: response.text is None for model {model_name}. Finish reason: {reason}. Info: {dump_info}")
        return f"⚠️ **Gemini Error**: Model returned no text. Finish reason: {reason}."

    return "⚠️ **Gemini Error**: No candidate responses received from the model."


async def _execute_gemini_request(
    client: Any,
    model_name: str,
    prompt: str,
    system_prompt: str,
    history: List[Dict[str, str]],
    images: Optional[List[Dict[str, Any]]],
    temperature: Optional[float],
    timeout: Optional[float],
    use_google_search: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
    stream_total_timeout: Optional[float] = None
) -> str:
    """Executes a single Gemini chat request, preferring streaming with a TTFT timeout."""
    if not hasattr(client, 'aio'):
        raise RuntimeError("Async client is not available in the installed google-genai library.")

    # Convert history to Gemini's format
    gemini_history = []
    for message in history:
        role = 'user' if message.get('role') == 'user' else 'model'
        gemini_history.append({'role': role, 'parts': [{'text': message.get('content', '')}]})

    image_count_str = f" with {len(images)} image(s)" if images else ""
    print(f"Sending request to Gemini API (Model: {model_name}){image_count_str}...")

    temp = 0.7 if temperature is None else temperature
    config_kwargs: Dict[str, Any] = {
        "system_instruction": system_prompt,
        "temperature": temp
    }
    if use_google_search:
        config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        print("Google Search Grounding: ON")

    chat = client.aio.chats.create(
        model=model_name,
        config=types.GenerateContentConfig(**config_kwargs),
        history=gemini_history
    )

    if images:
        message_parts = []
        for img in images:
            message_parts.append(
                types.Part.from_bytes(
                    data=img["data"],
                    mime_type=img.get("mime_type", "image/png")
                )
            )
        message_parts.append(types.Part.from_text(text=prompt))
        message_input: Any = message_parts
    else:
        message_input = prompt

    stream_fn = getattr(chat, "send_message_stream", None)

    if callable(stream_fn):
        ttft_timeout = timeout if (timeout and timeout > 0) else None
        total_timeout = (
            stream_total_timeout
            if stream_total_timeout is not None
            else (max(60.0, ttft_timeout * 3.0) if ttft_timeout else None)
        )
        inter_chunk_timeout = max(ttft_timeout, 15.0) if ttft_timeout else None

        ttft_deadline = (time.monotonic() + ttft_timeout) if ttft_timeout else None
        total_deadline = (time.monotonic() + total_timeout) if total_timeout else None

        stream_obj = stream_fn(message_input)
        if inspect.isawaitable(stream_obj):
            if ttft_timeout:
                stream_obj = await asyncio.wait_for(stream_obj, timeout=ttft_timeout)
            else:
                stream_obj = await stream_obj

        collected_text_parts: List[str] = []
        any_grounding_meta = False
        merged_sources: List[Dict[str, str]] = []
        seen_source_uris = set()
        merged_queries: List[str] = []
        seen_queries = set()
        last_chunk = None
        latest_usage: Optional[Dict[str, Any]] = None
        received_first_chunk = False

        aiter = stream_obj.__aiter__()
        try:
            while True:
                if not received_first_chunk:
                    step_timeout = None
                    if ttft_deadline is not None:
                        step_timeout = ttft_deadline - time.monotonic()
                        if step_timeout <= 0:
                            raise asyncio.TimeoutError(f"TTFT timed out after {ttft_timeout}s")
                else:
                    step_timeout = None
                    if total_deadline is not None:
                        rem_total = total_deadline - time.monotonic()
                        if rem_total <= 0:
                            raise asyncio.TimeoutError("Gemini stream stalled mid-response")
                        step_timeout = min(inter_chunk_timeout, rem_total) if inter_chunk_timeout else rem_total

                try:
                    next_coro = aiter.__anext__()
                    if step_timeout is not None:
                        chunk = await asyncio.wait_for(next_coro, timeout=step_timeout)
                    else:
                        chunk = await next_coro
                except StopAsyncIteration:
                    break
                except (asyncio.TimeoutError, TimeoutError):
                    if not received_first_chunk:
                        raise asyncio.TimeoutError(f"TTFT timed out after {ttft_timeout}s")
                    raise asyncio.TimeoutError("Gemini stream stalled mid-response")

                received_first_chunk = True
                last_chunk = chunk

                chunk_usage = extract_usage_from_gemini_response(chunk)
                if chunk_usage is not None:
                    latest_usage = chunk_usage

                piece = _extract_chunk_text(chunk)
                if piece:
                    collected_text_parts.append(piece)

                if use_google_search:
                    has_meta, chunk_sources, chunk_queries = _extract_google_grounding_sources(chunk)
                    if has_meta:
                        any_grounding_meta = True
                    for q in chunk_queries:
                        if q not in seen_queries:
                            seen_queries.add(q)
                            merged_queries.append(q)
                    for s in chunk_sources:
                        uri = s.get("uri")
                        if uri and uri not in seen_source_uris and len(merged_sources) < 5:
                            seen_source_uris.add(uri)
                            merged_sources.append(s)
        finally:
            aclose_fn = getattr(stream_obj, "aclose", None)
            if callable(aclose_fn):
                try:
                    close_res = aclose_fn()
                    if inspect.isawaitable(close_res):
                        await close_res
                except Exception:
                    pass

        print(f"Successfully received response from Gemini API ({model_name}).")
        result_text = "".join(collected_text_parts).strip()
        effective_metadata = metadata if metadata is not None else _ACTIVE_GEMINI_METADATA.get()
        did_search = (
            (bool(merged_queries or merged_sources) if any_grounding_meta else bool(result_text))
            if use_google_search
            else False
        )
        if use_google_search and (result_text or any_grounding_meta) and effective_metadata is not None:
            effective_metadata["grounding_used"] = did_search
            effective_metadata["grounding_method"] = "google"
            if merged_queries:
                effective_metadata["google_search_queries"] = merged_queries
        if effective_metadata is not None:
            effective_metadata.setdefault("api_calls", []).append(
                build_api_call_record(
                    stage=effective_metadata.get("_current_stage", "response"),
                    provider="GEMINI",
                    model=model_name,
                    usage=latest_usage,
                    grounding_used=did_search,
                    grounding_method="google" if did_search else None,
                    grounding_query_count=len(merged_queries) if did_search else 0,
                    input_image_count=len(images) if images else 0,
                )
            )
        if not result_text:
            return _format_empty_response_error(last_chunk, model_name)

        if use_google_search and merged_sources:
            result_text = _append_google_grounding_citations(result_text, merged_sources)

        return result_text

    # Non-streaming fallback if send_message_stream is unavailable
    send_coro = chat.send_message(message_input)

    if timeout and timeout > 0:
        response = await asyncio.wait_for(send_coro, timeout=timeout)
    else:
        response = await send_coro

    print(f"Successfully received response from Gemini API ({model_name}).")
    effective_metadata = metadata if metadata is not None else _ACTIVE_GEMINI_METADATA.get()
    resp_usage = extract_usage_from_gemini_response(response)
    has_meta = False
    sources: List[Dict[str, str]] = []
    queries: List[str] = []
    did_search = False
    if use_google_search:
        has_meta, sources, queries = _extract_google_grounding_sources(response)

    result_text: Optional[str] = None
    if response.text:
        result_text = response.text.strip()
    elif hasattr(response, "candidates") and response.candidates:
        c = response.candidates[0]
        if hasattr(c, "content") and c.content and hasattr(c.content, "parts") and c.content.parts:
            extracted_text = ""
            for p in c.content.parts:
                if getattr(p, "thought", False) is True:
                    continue
                if hasattr(p, "text") and p.text:
                    extracted_text += p.text

            if extracted_text.strip():
                result_text = extracted_text.strip()

        if result_text is None:
            if use_google_search:
                did_search = bool(queries or sources) if has_meta else False
                if has_meta and effective_metadata is not None:
                    effective_metadata["grounding_used"] = did_search
                    effective_metadata["grounding_method"] = "google"
                    if queries:
                        effective_metadata["google_search_queries"] = queries
            if effective_metadata is not None:
                effective_metadata.setdefault("api_calls", []).append(
                    build_api_call_record(
                        stage=effective_metadata.get("_current_stage", "response"),
                        provider="GEMINI",
                        model=model_name,
                        usage=resp_usage,
                        grounding_used=did_search,
                        grounding_method="google" if did_search else None,
                        grounding_query_count=len(queries) if did_search else 0,
                        input_image_count=len(images) if images else 0,
                    )
                )
            return _format_empty_response_error(response, model_name)
    else:
        if effective_metadata is not None:
            effective_metadata.setdefault("api_calls", []).append(
                build_api_call_record(
                    stage=effective_metadata.get("_current_stage", "response"),
                    provider="GEMINI",
                    model=model_name,
                    usage=resp_usage,
                    input_image_count=len(images) if images else 0,
                )
            )
        return "⚠️ **Gemini Error**: No candidate responses received from the model."

    if use_google_search:
        did_search = bool(queries or sources) if has_meta else True
        if effective_metadata is not None:
            effective_metadata["grounding_used"] = did_search
            effective_metadata["grounding_method"] = "google"
            if queries:
                effective_metadata["google_search_queries"] = queries
        if sources:
            result_text = _append_google_grounding_citations(result_text, sources)

    if effective_metadata is not None:
        effective_metadata.setdefault("api_calls", []).append(
            build_api_call_record(
                stage=effective_metadata.get("_current_stage", "response"),
                provider="GEMINI",
                model=model_name,
                usage=resp_usage,
                grounding_used=did_search,
                grounding_method="google" if did_search else None,
                grounding_query_count=len(queries) if did_search else 0,
                input_image_count=len(images) if images else 0,
            )
        )

    return result_text


_AGENTIC_EXCLUDED_SUBSTRINGS = (
    "-image",
    "-tts",
    "-live",
    "-transcribe",
    "decision",
    "embedding",
    "lyria",
    "genie",
    "omni",
    "gemma",
)


def model_supports_agentic_video(model_name: Optional[str]) -> bool:
    """
    Returns True only for Gemini chat models documented to support Agentic Video Understanding
    (Gemini 4 / Helium, Gemini 5+, and Gemini 3.5–3.9 including 3.5 Flash-Lite).
    Fail-closed for older models (3.1, 3-flash, 2.5, 2.0, 1.5), specialized models, and unknowns.
    """
    if not model_name or not isinstance(model_name, str):
        return False
    normalized = model_name.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    if not normalized:
        return False
    if any(tok in normalized for tok in _AGENTIC_EXCLUDED_SUBSTRINGS):
        return False
    if normalized == "gemini-helium" or normalized.startswith("gemini-helium-"):
        return True
    if normalized.startswith(("gemini-4-", "gemini-4.")):
        return True
    if normalized.startswith("gemini-5"):
        return True
    if re.match(r"^gemini-3\.[5-9]-", normalized):
        return True
    return False


def _model_defaults_to_minimal_thinking(model_name: Optional[str]) -> bool:
    """
    Returns True for Gemini 3.x Flash-Lite models (e.g. gemini-3.5-flash-lite,
    gemini-3.1-flash-lite) whose default thinkingLevel is 'minimal', which can
    cause premature termination of Agentic Video Mode's internal process_media tool.
    """
    if not model_name or not isinstance(model_name, str):
        return False
    normalized = model_name.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    return bool(re.match(r"^gemini-3(?:\.\d+)?-flash-lite", normalized))


class _AgenticVideoUnsupportedError(Exception):
    """Raised when the selected model or API endpoint does not support AGENTIC video processing."""


class _AudioOnlyRejectedByApiError(Exception):
    """Raised when the API rejects audio-only videoMetadata.contentLayers extraction."""


class _TranscriptOnlyRejectedByApiError(Exception):
    """Raised when the API rejects transcript-only videoMetadata.contentLayers extraction."""


async def _poll_gemini_file_until_active(
    session: Any,
    file_name: str,
    file_uri: Optional[str],
    state: str,
    file_obj: Dict[str, Any],
    clean_mime: str,
    resolved_key: str,
    deadline: float,
) -> Dict[str, Any]:
    """Polls a Gemini Files API resource until ACTIVE and returns normalized file metadata."""
    poll_headers = {"x-goog-api-key": resolved_key}
    while state in ("", "PROCESSING"):
        if time.monotonic() >= deadline:
            raise asyncio.TimeoutError(f"Timed out waiting for Gemini file '{file_name}' to process.")
        await asyncio.sleep(2.0)
        poll_url = f"{GEMINI_FILES_BASE_URL}/{file_name.lstrip('/')}"
        async with session.get(poll_url, headers=poll_headers) as poll_resp:
            poll_text = await poll_resp.text()
            if poll_resp.status >= 400:
                raise RuntimeError(f"Gemini Files status poll failed ({poll_resp.status}): {poll_text}")
            poll_data = json.loads(poll_text) if poll_text else {}
            file_obj = poll_data.get("file", poll_data) if isinstance(poll_data, dict) else {}
            file_uri = file_obj.get("uri") or file_uri
            state = str(file_obj.get("state") or "").upper()

    if state == "FAILED":
        err_detail = file_obj.get("error") or "File processing failed."
        raise RuntimeError(f"Gemini Files processing failed for '{file_name}': {err_detail}")

    video_meta = file_obj.get("videoMetadata") if isinstance(file_obj.get("videoMetadata"), dict) else {}
    video_dur = parse_google_duration(video_meta.get("videoDuration"))
    return {
        "name": file_name,
        "uri": file_uri,
        "mime_type": file_obj.get("mimeType") or clean_mime,
        "video_duration_seconds": video_dur,
    }


async def upload_gemini_file(
    data: bytes,
    mime_type: str,
    display_name: str = "media",
    api_key: Optional[str] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """
    Uploads binary media via the Gemini Files API resumable upload protocol,
    polls until ACTIVE, and returns {'name', 'uri', 'mime_type', 'video_duration_seconds'}.
    """
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")
    if aiohttp is None:
        raise RuntimeError("aiohttp is not installed.")
    if not data:
        raise ValueError("Cannot upload empty media payload.")

    num_bytes = len(data)
    clean_mime = (mime_type or "application/octet-stream").split(";", 1)[0].strip()
    safe_display = (display_name or "media")[:128]
    start_headers = {
        "x-goog-api-key": resolved_key,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(num_bytes),
        "X-Goog-Upload-Header-Content-Type": clean_mime,
        "Content-Type": "application/json",
    }
    deadline = time.monotonic() + max(10.0, float(timeout))
    client_timeout = aiohttp.ClientTimeout(total=max(10.0, float(timeout)))

    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        async with session.post(
            GEMINI_FILES_UPLOAD_URL,
            headers=start_headers,
            json={"file": {"display_name": safe_display}},
        ) as start_resp:
            if start_resp.status >= 400:
                err_txt = await start_resp.text()
                raise RuntimeError(f"Gemini Files upload start failed ({start_resp.status}): {err_txt}")
            upload_url = start_resp.headers.get("X-Goog-Upload-URL") or start_resp.headers.get("x-goog-upload-url")
            if not upload_url:
                raise RuntimeError("Gemini Files upload start did not return X-Goog-Upload-URL.")

        put_headers = {
            "Content-Length": str(num_bytes),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        async with session.post(upload_url, headers=put_headers, data=data) as fin_resp:
            fin_text = await fin_resp.text()
            if fin_resp.status >= 400:
                raise RuntimeError(f"Gemini Files upload finalize failed ({fin_resp.status}): {fin_text}")
            fin_data = json.loads(fin_text) if fin_text else {}

        file_obj = fin_data.get("file", fin_data) if isinstance(fin_data, dict) else {}
        file_name = file_obj.get("name")
        file_uri = file_obj.get("uri")
        state = str(file_obj.get("state") or "").upper()
        if not file_name:
            raise RuntimeError("Gemini Files upload response missing file name.")

        return await _poll_gemini_file_until_active(
            session=session,
            file_name=file_name,
            file_uri=file_uri,
            state=state,
            file_obj=file_obj,
            clean_mime=clean_mime,
            resolved_key=resolved_key,
            deadline=deadline,
        )


async def upload_gemini_file_from_url(
    source_url: str,
    mime_type: str = "",
    display_name: str = "media",
    max_size: int = MAX_STREAMED_VIDEO_FILE_SIZE,
    api_key: Optional[str] = None,
    timeout: float = 180.0,
    source_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Streams media from source_url directly to the Gemini Files API in bounded
    resumable chunks (default 8 MiB) to keep peak RAM low on hosts like Raspberry Pi 3.
    Zero temporary disk writes.
    """
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")
    if aiohttp is None:
        raise RuntimeError("aiohttp is not installed.")
    if not source_url or not isinstance(source_url, str):
        raise ValueError("Source URL is missing.")

    chunk_size = max(256 * 1024, int(GEMINI_FILES_UPLOAD_CHUNK_SIZE)) if GEMINI_FILES_UPLOAD_CHUNK_SIZE >= 256 * 1024 else int(GEMINI_FILES_UPLOAD_CHUNK_SIZE)
    if chunk_size <= 0:
        raise ValueError("GEMINI_FILES_UPLOAD_CHUNK_SIZE must be positive.")

    safe_display = (display_name or "media")[:128]
    deadline = time.monotonic() + max(10.0, float(timeout))
    client_timeout = aiohttp.ClientTimeout(total=max(10.0, float(timeout)))

    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        async with session.get(source_url, headers=source_headers or {}, allow_redirects=True) as src_resp:
            if src_resp.status != 200:
                raise RuntimeError(f"Source video download failed (HTTP {src_resp.status}).")
            fetched_ct = src_resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if fetched_ct in ("text/html", "application/xhtml+xml", "application/json") or fetched_ct.startswith("image/"):
                raise ValueError("Source link returned a web page or image instead of a downloadable video file.")

            clean_mime = (
                mime_type.split(";", 1)[0].strip()
                if mime_type and mime_type.strip()
                else infer_video_mime(fetched_ct, display_name)
            )

            cl_int: Optional[int] = None
            cl_raw = src_resp.headers.get("Content-Length")
            if cl_raw:
                try:
                    parsed_cl = int(cl_raw)
                    if parsed_cl > max_size:
                        raise ValueError(f"File exceeds the {max_size / (1024 * 1024):.0f}MB limit.")
                    if parsed_cl > 0:
                        cl_int = parsed_cl
                except ValueError as ve:
                    if "limit" in str(ve):
                        raise

            start_headers = {
                "x-goog-api-key": resolved_key,
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Type": clean_mime,
                "Content-Type": "application/json",
            }
            if cl_int is not None:
                start_headers["X-Goog-Upload-Header-Content-Length"] = str(cl_int)

            async with session.post(
                GEMINI_FILES_UPLOAD_URL,
                headers=start_headers,
                json={"file": {"display_name": safe_display}},
            ) as start_resp:
                if start_resp.status >= 400:
                    err_txt = await start_resp.text()
                    raise RuntimeError(f"Gemini Files upload start failed ({start_resp.status}): {err_txt}")
                upload_url = start_resp.headers.get("X-Goog-Upload-URL") or start_resp.headers.get("x-goog-upload-url")
                if not upload_url:
                    raise RuntimeError("Gemini Files upload start did not return X-Goog-Upload-URL.")

            buf = bytearray()
            offset = 0
            total_read = 0

            async def _flush_intermediate(payload: bytes) -> None:
                nonlocal offset
                up_headers = {
                    "Content-Length": str(len(payload)),
                    "X-Goog-Upload-Offset": str(offset),
                    "X-Goog-Upload-Command": "upload",
                }
                async with session.post(upload_url, headers=up_headers, data=payload) as up_resp:
                    if up_resp.status >= 400:
                        err_txt = await up_resp.text()
                        raise RuntimeError(f"Gemini Files chunk upload failed ({up_resp.status}): {err_txt}")
                offset += len(payload)

            async for piece in src_resp.content.iter_chunked(65536):
                if not piece:
                    continue
                if total_read + len(piece) > max_size:
                    raise ValueError(f"File exceeds the {max_size / (1024 * 1024):.0f}MB limit.")
                while len(buf) >= chunk_size:
                    to_send = bytes(buf[:chunk_size])
                    del buf[:chunk_size]
                    await _flush_intermediate(to_send)
                buf.extend(piece)
                total_read += len(piece)

            if total_read == 0:
                raise ValueError("Downloaded file was empty.")

            while len(buf) > chunk_size:
                to_send = bytes(buf[:chunk_size])
                del buf[:chunk_size]
                await _flush_intermediate(to_send)

            final_payload = bytes(buf)
            buf.clear()
            fin_headers = {
                "Content-Length": str(len(final_payload)),
                "X-Goog-Upload-Offset": str(offset),
                "X-Goog-Upload-Command": "upload, finalize",
            }
            async with session.post(upload_url, headers=fin_headers, data=final_payload) as fin_resp:
                fin_text = await fin_resp.text()
                if fin_resp.status >= 400:
                    raise RuntimeError(f"Gemini Files upload finalize failed ({fin_resp.status}): {fin_text}")
                fin_data = json.loads(fin_text) if fin_text else {}

            file_obj = fin_data.get("file", fin_data) if isinstance(fin_data, dict) else {}
            file_name = file_obj.get("name")
            file_uri = file_obj.get("uri")
            state = str(file_obj.get("state") or "").upper()
            if not file_name:
                raise RuntimeError("Gemini Files upload response missing file name.")

            result = await _poll_gemini_file_until_active(
                session=session,
                file_name=file_name,
                file_uri=file_uri,
                state=state,
                file_obj=file_obj,
                clean_mime=clean_mime,
                resolved_key=resolved_key,
                deadline=deadline,
            )
            result["bytes_uploaded"] = total_read
            return result


async def delete_gemini_file(file_name: Optional[str], api_key: Optional[str] = None) -> None:
    """Best-effort deletion of a temporary Gemini Files API resource."""
    if not file_name or aiohttp is None:
        return
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        return
    clean_name = str(file_name).strip().lstrip("/")
    if not clean_name:
        return
    url = f"{GEMINI_FILES_BASE_URL}/{clean_name}"
    headers = {"x-goog-api-key": resolved_key}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0)) as session:
            async with session.delete(url, headers=headers) as resp:
                if resp.status >= 400 and resp.status != 404:
                    print(f"Warning: Failed to delete Gemini file '{clean_name}': HTTP {resp.status}")
    except Exception as exc:
        print(f"Warning: Exception deleting Gemini file '{clean_name}': {exc}")


def _build_audio_part(audio_item: Dict[str, Any]) -> Dict[str, Any]:
    """Builds a Gemini REST Part dict for an audio input (inlineData or fileData)."""
    mime = (audio_item.get("mime_type") or "audio/mp3").split(";", 1)[0].strip()
    file_uri = audio_item.get("gemini_file_uri") or audio_item.get("uri")
    if file_uri:
        part: Dict[str, Any] = {
            "fileData": {
                "fileUri": str(file_uri),
                "mimeType": mime,
            }
        }
    else:
        raw_bytes = audio_item.get("data")
        if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
            raise ValueError("Audio item missing both file URI and raw bytes.")
        part = {
            "inlineData": {
                "mimeType": mime,
                "data": base64.b64encode(bytes(raw_bytes)).decode("ascii"),
            }
        }

    clip_start = audio_item.get("clip_start_seconds")
    clip_end = audio_item.get("clip_end_seconds")
    if (
        isinstance(clip_start, (int, float)) and not isinstance(clip_start, bool)
        and isinstance(clip_end, (int, float)) and not isinstance(clip_end, bool)
        and clip_start >= 0 and clip_end > clip_start
    ):
        part["audioMetadata"] = {
            "startOffset": f"{int(clip_start)}s",
            "endOffset": f"{int(clip_end)}s",
        }
    else:
        max_dur = audio_item.get("max_duration_seconds")
        if isinstance(max_dur, (int, float)) and not isinstance(max_dur, bool) and max_dur > 0:
            part["audioMetadata"] = {
                "startOffset": "0s",
                "endOffset": f"{int(max_dur)}s",
            }
    return part


def _build_video_part(video_item: Dict[str, Any], video_mode: str, model_name: str) -> Dict[str, Any]:
    """
    Builds a Gemini REST Part dict for a video input.
    HARD INVARIANT: Never emits an unguarded static video part!
    Every video part MUST use AGENTIC mode (on supported models), AUDIO-only extraction,
    or TRANSCRIPT-only extraction.
    """
    mode = normalize_video_mode(video_mode)
    if mode == VIDEO_MODE_AGENTIC:
        if not model_supports_agentic_video(model_name):
            raise _AgenticVideoUnsupportedError(
                f"Model '{model_name}' does not support Agentic Video Mode."
            )
        file_uri = video_item.get("gemini_file_uri") or video_item.get("uri")
        mime = (video_item.get("mime_type") or "video/mp4").split(";", 1)[0].strip() or "video/mp4"
        if file_uri:
            # Gemini v1beta requires fileData.mimeType whenever mediaProcessing is specified, including YouTube URLs
            file_data: Dict[str, Any] = {"fileUri": str(file_uri), "mimeType": mime}
            part: Dict[str, Any] = {"fileData": file_data}
        else:
            raw_bytes = video_item.get("data")
            if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
                raise ValueError("Video item missing both URI and raw bytes.")
            part = {
                "inlineData": {
                    "mimeType": mime,
                    "data": base64.b64encode(bytes(raw_bytes)).decode("ascii"),
                }
            }
        part["mediaProcessing"] = "AGENTIC"
        part["mediaResolution"] = {"level": "MEDIA_RESOLUTION_LOW"}
        return part

    if mode in (VIDEO_MODE_AUDIO_ONLY, VIDEO_MODE_TRANSCRIPT_ONLY):
        if mode == VIDEO_MODE_AUDIO_ONLY:
            extracted_audio = video_item.get("extracted_audio")
            if isinstance(extracted_audio, dict) and (
                extracted_audio.get("data") or extracted_audio.get("gemini_file_uri") or extracted_audio.get("uri")
            ):
                audio_payload = dict(extracted_audio)
                for key in ("max_duration_seconds", "clip_start_seconds", "clip_end_seconds"):
                    if video_item.get(key) is not None and audio_payload.get(key) is None:
                        audio_payload[key] = video_item[key]
                return _build_audio_part(audio_payload)

        file_uri = video_item.get("gemini_file_uri") or video_item.get("uri")
        mime = (video_item.get("mime_type") or "video/mp4").split(";", 1)[0].strip() or "video/mp4"
        if file_uri:
            # Gemini v1beta requires fileData.mimeType alongside videoMetadata/mediaProcessing, including YouTube URLs
            file_data = {"fileUri": str(file_uri), "mimeType": mime}
            part = {"fileData": file_data}
        else:
            raw_bytes = video_item.get("data")
            if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
                raise ValueError("Video item missing both URI and raw bytes.")
            part = {
                "inlineData": {
                    "mimeType": mime,
                    "data": base64.b64encode(bytes(raw_bytes)).decode("ascii"),
                }
            }

        layer = "TRANSCRIPT" if mode == VIDEO_MODE_TRANSCRIPT_ONLY else "AUDIO"
        video_meta: Dict[str, Any] = {"contentLayers": [layer]}
        clip_start = video_item.get("clip_start_seconds")
        clip_end = video_item.get("clip_end_seconds")
        if (
            isinstance(clip_start, (int, float)) and not isinstance(clip_start, bool)
            and isinstance(clip_end, (int, float)) and not isinstance(clip_end, bool)
            and clip_start >= 0 and clip_end > clip_start
        ):
            video_meta["startOffset"] = f"{int(clip_start)}s"
            video_meta["endOffset"] = f"{int(clip_end)}s"
        else:
            max_dur = video_item.get("max_duration_seconds")
            if isinstance(max_dur, (int, float)) and not isinstance(max_dur, bool) and max_dur > 0:
                video_meta["startOffset"] = "0s"
                video_meta["endOffset"] = f"{int(max_dur)}s"
        part["videoMetadata"] = video_meta
        return part

    raise ValueError("Refusing to process video without agentic, audio_only, or transcript_only mode.")


def _extract_rest_grounding_sources(data: Dict[str, Any]) -> Tuple[bool, List[Dict[str, str]], List[str]]:
    """Extracts Google Search grounding metadata from a REST generateContent JSON chunk."""
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return False, [], []
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    gm = first.get("groundingMetadata") or first.get("grounding_metadata")
    if not isinstance(gm, dict):
        return False, [], []

    raw_queries = gm.get("webSearchQueries") or gm.get("web_search_queries")
    queries: List[str] = []
    if isinstance(raw_queries, list):
        for q in raw_queries:
            if isinstance(q, str) and q.strip():
                queries.append(q.strip())

    raw_chunks = gm.get("groundingChunks") or gm.get("grounding_chunks")
    sources: List[Dict[str, str]] = []
    seen_uris = set()
    if isinstance(raw_chunks, list):
        for chunk in raw_chunks:
            if not isinstance(chunk, dict):
                continue
            web = chunk.get("web")
            if not isinstance(web, dict):
                continue
            uri = web.get("uri")
            if not isinstance(uri, str) or not uri.strip():
                continue
            clean_uri = uri.strip()
            if clean_uri in seen_uris:
                continue
            seen_uris.add(clean_uri)
            title = str(web.get("title") or "").strip()
            if not title:
                try:
                    netloc = urllib.parse.urlparse(clean_uri).netloc
                    title = netloc[4:] if netloc.startswith("www.") else (netloc or "Source")
                except Exception:
                    title = "Source"
            sources.append({"title": title, "uri": clean_uri})
            if len(sources) >= 5:
                break

    has_meta = isinstance(raw_queries, list) or isinstance(raw_chunks, list)
    return has_meta, sources, queries


def _extract_rest_chunk_text(data: Dict[str, Any]) -> str:
    """Safely extracts non-thought text parts from a REST generateContent JSON chunk."""
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return ""
    pieces: List[str] = []
    for p in parts:
        if not isinstance(p, dict):
            continue
        if p.get("thought") is True:
            continue
        txt = p.get("text")
        if isinstance(txt, str) and txt:
            pieces.append(txt)
    return "".join(pieces)


def _format_rest_api_error_message(status: int, resp_text: str) -> str:
    """Formats a concise HTTP error message from a Gemini REST JSON error body."""
    err_msg = f"{status}: {resp_text}"
    try:
        err_json = json.loads(resp_text)
        err_obj = err_json.get("error", {}) if isinstance(err_json, dict) else {}
        status_str = err_obj.get("status", "")
        message_str = err_obj.get("message", "")
        if status_str or message_str:
            err_msg = f"{status} {status_str}: {message_str}".strip()
    except Exception:
        pass
    return err_msg


def _compute_total_media_duration(
    videos: Optional[List[Dict[str, Any]]],
    audio: Optional[List[Dict[str, Any]]],
) -> Optional[float]:
    total = 0.0
    found = False
    for item in (videos or []):
        if not isinstance(item, dict):
            continue
        d = item.get("clipped_duration_seconds")
        if d is None:
            d = item.get("duration_seconds")
        if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0:
            total += float(d)
            found = True
    for item in (audio or []):
        if not isinstance(item, dict):
            continue
        d = item.get("clipped_duration_seconds")
        if d is None:
            d = item.get("duration_seconds")
        if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0:
            total += float(d)
            found = True
    return total if found else None


async def _execute_gemini_media_request(
    model_name: str,
    prompt: str,
    system_prompt: str,
    history: List[Dict[str, str]],
    images: Optional[List[Dict[str, Any]]] = None,
    audio: Optional[List[Dict[str, Any]]] = None,
    videos: Optional[List[Dict[str, Any]]] = None,
    video_mode: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout: Optional[float] = None,
    use_google_search: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
    stream_total_timeout: Optional[float] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Executes a streaming v1beta REST generateContent request carrying audio and/or video inputs.
    Ensures mediaProcessing='AGENTIC' or videoMetadata.contentLayers=['AUDIO'|'TRANSCRIPT'] is
    strictly enforced and never stripped/degraded to static full-video frame extraction.
    """
    if aiohttp is None:
        raise RuntimeError("aiohttp is not installed, so audio/video requests cannot run.")

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    has_videos = bool(videos)
    effective_video_mode: Optional[str] = None
    if has_videos:
        effective_video_mode = normalize_video_mode(video_mode or VIDEO_MODE_AGENTIC)
        if effective_video_mode not in (VIDEO_MODE_AGENTIC, VIDEO_MODE_AUDIO_ONLY, VIDEO_MODE_TRANSCRIPT_ONLY):
            raise ValueError("Video processing is disabled or invalid.")
        if effective_video_mode == VIDEO_MODE_AGENTIC and not model_supports_agentic_video(model_name):
            raise _AgenticVideoUnsupportedError(
                f"Model '{model_name}' does not support Agentic Video Mode."
            )

    # Convert history to REST contents format (text-only history)
    contents: List[Dict[str, Any]] = []
    for msg in history or []:
        role = "user" if msg.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})

    # Place media parts BEFORE the final text prompt per Gemini video understanding docs
    user_parts: List[Dict[str, Any]] = []
    for vid in (videos or []):
        user_parts.append(_build_video_part(vid, effective_video_mode or VIDEO_MODE_AGENTIC, model_name))
    for aud in (audio or []):
        user_parts.append(_build_audio_part(aud))
    for img in (images or []):
        raw_img = img.get("data") if isinstance(img, dict) else None
        if isinstance(raw_img, (bytes, bytearray)) and raw_img:
            user_parts.append({
                "inlineData": {
                    "mimeType": img.get("mime_type", "image/png"),
                    "data": base64.b64encode(bytes(raw_img)).decode("ascii"),
                }
            })
    user_parts.append({"text": prompt})
    contents.append({"role": "user", "parts": user_parts})

    temp = 0.7 if temperature is None else temperature
    gen_config: Dict[str, Any] = {"temperature": temp}
    if (
        has_videos
        and effective_video_mode == VIDEO_MODE_AGENTIC
        and _model_defaults_to_minimal_thinking(model_name)
    ):
        gen_config["thinkingConfig"] = {"thinkingLevel": "MEDIUM"}

    payload: Dict[str, Any] = {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": system_prompt or ""}]},
        "generationConfig": gen_config,
    }
    if use_google_search:
        payload["tools"] = [{"googleSearch": {}}]
        print("Google Search Grounding: ON")

    clean_model = model_name.strip()
    if clean_model.lower().startswith("models/"):
        clean_model = clean_model[len("models/"):]
    url = GEMINI_STREAM_GENERATE_CONTENT_API_URL_TEMPLATE.format(model=urllib.parse.quote(clean_model, safe=""))
    headers = {
        "x-goog-api-key": resolved_key,
        "Content-Type": "application/json",
    }

    ttft_timeout = timeout if (timeout and timeout > 0) else None
    if has_videos:
        ttft_timeout = max(ttft_timeout or 0.0, DEFAULT_VIDEO_REQUEST_TIMEOUT)
    total_timeout = (
        stream_total_timeout
        if stream_total_timeout is not None
        else (max(120.0, ttft_timeout * 3.0) if ttft_timeout else None)
    )
    inter_chunk_timeout = max(ttft_timeout, 20.0) if ttft_timeout else None
    client_timeout = aiohttp.ClientTimeout(total=total_timeout if total_timeout else None)

    media_desc_bits: List[str] = []
    if videos:
        media_desc_bits.append(f"{len(videos)} video(s) [{effective_video_mode}]")
    if audio:
        media_desc_bits.append(f"{len(audio)} audio clip(s)")
    if images:
        media_desc_bits.append(f"{len(images)} image(s)")
    print(f"Sending media request to Gemini v1beta API (Model: {clean_model}) with {', '.join(media_desc_bits)}...")

    collected_text_parts: List[str] = []
    any_grounding_meta = False
    merged_sources: List[Dict[str, str]] = []
    seen_source_uris = set()
    merged_queries: List[str] = []
    seen_queries = set()
    latest_usage: Optional[Dict[str, Any]] = None
    last_finish_reason: Optional[str] = None
    prompt_block_reason: Optional[str] = None
    received_any_bytes = False
    ttft_deadline = (time.monotonic() + ttft_timeout) if ttft_timeout else None
    total_deadline = (time.monotonic() + total_timeout) if total_timeout else None

    def _sse_limit_error() -> RuntimeError:
        if MAX_SSE_LINE_BYTES >= 1024 * 1024:
            return RuntimeError(f"Gemini SSE event exceeded {MAX_SSE_LINE_BYTES // (1024 * 1024)} MB safety limit.")
        return RuntimeError(f"Gemini SSE event exceeded {MAX_SSE_LINE_BYTES} byte safety limit.")

    def _process_sse_line(raw_line: bytes) -> None:
        nonlocal latest_usage, last_finish_reason, prompt_block_reason, any_grounding_meta
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line or not line.startswith("data:"):
            return
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            return
        try:
            chunk_data = json.loads(payload_str)
        except Exception:
            return
        if not isinstance(chunk_data, dict):
            return

        pf = chunk_data.get("promptFeedback")
        if isinstance(pf, dict):
            br = pf.get("blockReason")
            if br:
                prompt_block_reason = str(br)

        candidates = chunk_data.get("candidates")
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            fr = candidates[0].get("finishReason")
            if fr:
                last_finish_reason = str(fr)
        chunk_usage = extract_usage_from_gemini_response(chunk_data)
        if chunk_usage is not None:
            latest_usage = chunk_usage
        piece = _extract_rest_chunk_text(chunk_data)
        if piece:
            collected_text_parts.append(piece)

        if use_google_search:
            has_meta, chunk_sources, chunk_queries = _extract_rest_grounding_sources(chunk_data)
            if has_meta:
                any_grounding_meta = True
            for q in chunk_queries:
                if q not in seen_queries:
                    seen_queries.add(q)
                    merged_queries.append(q)
            for s in chunk_sources:
                uri = s.get("uri")
                if uri and uri not in seen_source_uris and len(merged_sources) < 5:
                    seen_source_uris.add(uri)
                    merged_sources.append(s)

    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        open_coro = session.post(url, headers=headers, json=payload).__aenter__()
        resp = await (asyncio.wait_for(open_coro, timeout=ttft_timeout) if ttft_timeout else open_coro)
        try:
            if resp.status >= 400:
                resp_text = await resp.text()
                err_msg = _format_rest_api_error_message(resp.status, resp_text)
                lowered_err = err_msg.lower()
                if resp.status == 400 and has_videos:
                    if effective_video_mode == VIDEO_MODE_AGENTIC and any(
                        k in lowered_err
                        for k in ("mediaprocessing", "media_processing", "agentic", "processing mode", "not supported")
                    ):
                        raise _AgenticVideoUnsupportedError(err_msg)
                    if effective_video_mode == VIDEO_MODE_AUDIO_ONLY and any(
                        k in lowered_err
                        for k in ("contentlayers", "content_layers", "videometadata", "video_metadata", "not supported")
                    ):
                        raise _AudioOnlyRejectedByApiError(err_msg)
                    if effective_video_mode == VIDEO_MODE_TRANSCRIPT_ONLY and any(
                        k in lowered_err
                        for k in ("contentlayers", "content_layers", "transcript", "videometadata", "video_metadata", "not supported")
                    ):
                        raise _TranscriptOnlyRejectedByApiError(err_msg)
                raise RuntimeError(err_msg)

            content_stream = resp.content
            readany_fn = getattr(content_stream, "readany", None)
            read_fn = getattr(content_stream, "read", None)
            if callable(readany_fn):
                next_chunk_fn = readany_fn
            elif callable(read_fn):
                next_chunk_fn = lambda: read_fn(65536)
            else:
                next_chunk_fn = content_stream.readline

            line_buf = bytearray()
            while True:
                if not received_any_bytes:
                    step_timeout = None
                    if ttft_deadline is not None:
                        step_timeout = ttft_deadline - time.monotonic()
                        if step_timeout <= 0:
                            raise asyncio.TimeoutError(f"TTFT timed out after {ttft_timeout:g}s")
                else:
                    step_timeout = None
                    if total_deadline is not None:
                        rem_total = total_deadline - time.monotonic()
                        if rem_total <= 0:
                            raise asyncio.TimeoutError("Gemini stream stalled mid-response")
                        step_timeout = min(inter_chunk_timeout, rem_total) if inter_chunk_timeout else rem_total

                try:
                    chunk = await (
                        asyncio.wait_for(next_chunk_fn(), timeout=step_timeout)
                        if step_timeout is not None
                        else next_chunk_fn()
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    if not received_any_bytes:
                        raise asyncio.TimeoutError(f"TTFT timed out after {ttft_timeout:g}s")
                    raise asyncio.TimeoutError("Gemini stream stalled mid-response")

                if not chunk:
                    if line_buf:
                        if len(line_buf) > MAX_SSE_LINE_BYTES:
                            raise _sse_limit_error()
                        _process_sse_line(bytes(line_buf))
                        line_buf.clear()
                    break

                received_any_bytes = True
                line_buf.extend(chunk)
                while True:
                    nl_idx = line_buf.find(b"\n")
                    if nl_idx == -1:
                        break
                    if nl_idx > MAX_SSE_LINE_BYTES:
                        raise _sse_limit_error()
                    raw_line = bytes(line_buf[:nl_idx])
                    del line_buf[:nl_idx + 1]
                    _process_sse_line(raw_line)
                if len(line_buf) > MAX_SSE_LINE_BYTES:
                    raise _sse_limit_error()
        finally:
            await resp.__aexit__(None, None, None)

    print(f"Successfully received media response from Gemini v1beta API ({clean_model}).")
    result_text = "".join(collected_text_parts).strip()
    effective_metadata = metadata if metadata is not None else _ACTIVE_GEMINI_METADATA.get()
    did_search = (
        (bool(merged_queries or merged_sources) if any_grounding_meta else bool(result_text))
        if use_google_search
        else False
    )
    if use_google_search and (result_text or any_grounding_meta) and effective_metadata is not None:
        effective_metadata["grounding_used"] = did_search
        effective_metadata["grounding_method"] = "google"
        if merged_queries:
            effective_metadata["google_search_queries"] = merged_queries

    if effective_metadata is not None:
        total_dur = _compute_total_media_duration(videos, audio)
        effective_metadata.setdefault("api_calls", []).append(
            build_api_call_record(
                stage=effective_metadata.get("_current_stage", "response"),
                provider="GEMINI",
                model=clean_model,
                usage=latest_usage,
                grounding_used=did_search,
                grounding_method="google" if did_search else None,
                grounding_query_count=len(merged_queries) if did_search else 0,
                input_image_count=len(images) if images else 0,
                input_audio_count=len(audio) if audio else 0,
                input_video_count=len(videos) if videos else 0,
                video_processing_mode=effective_video_mode,
                media_duration_seconds=total_dur,
            )
        )

    if not result_text:
        if last_finish_reason:
            return f"⚠️ **Gemini Error**: Model returned no text. Finish reason: {last_finish_reason}."
        if prompt_block_reason:
            return f"⚠️ **Gemini Error**: Request was blocked by Gemini safety/policy filters. Block reason: {prompt_block_reason}."
        return "⚠️ **Gemini Error**: No candidate responses received from the model."

    if use_google_search and merged_sources:
        result_text = _append_google_grounding_citations(result_text, merged_sources)
    return result_text


async def get_llm_response(
    prompt: str,
    system_prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    grounding: bool = False,
    model_name: Optional[str] = None,
    images: Optional[List[Dict[str, Any]]] = None,
    audio: Optional[List[Dict[str, Any]]] = None,
    videos: Optional[List[Dict[str, Any]]] = None,
    video_mode: Optional[str] = None,
    allow_fallback: bool = True,
    temperature: Optional[float] = None,
    fallback_model: Optional[str] = None,
    timeout: Optional[float] = None,
    fallback_timeout: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
    status_callback: Optional[Callable[[str], Awaitable[None]]] = None,
    max_retries: Optional[int] = None
) -> Optional[str]:
    """
    Sends a prompt to the Google Gemini API and gets a response.
    Supports automatic fallback model switching on overload/timeout and configurable request timeout.

    Args:
        prompt (str): The user's prompt to send to the language model.
        system_prompt (str): The system prompt to set the context for the model.
        history (List[Dict[str, str]]): The conversation history.
        grounding (bool): Whether to enable native Google Search grounding.
        model_name (str): The Gemini model to use (e.g. 'gemini-4-hydrogen').
        images (Optional[List[Dict[str, Any]]]): Optional list of image dicts with 'data' and 'mime_type'.
        audio (Optional[List[Dict[str, Any]]]): Optional list of audio dicts ('data' or 'gemini_file_uri').
        videos (Optional[List[Dict[str, Any]]]): Optional list of video dicts ('uri', 'data', or 'gemini_file_uri').
        video_mode (Optional[str]): 'agentic' or 'audio_only' (never static full video).
        allow_fallback (bool): Whether to switch to fallback_model on transient errors.
        temperature (Optional[float]): Model temperature (defaults to 0.7).
        fallback_model (Optional[str]): Gemini model to fall back to if primary model is overloaded/times out.
        timeout (Optional[float]): Timeout in seconds for the primary model request.
        fallback_timeout (Optional[float]): Timeout in seconds for the fallback model request.
        metadata (Optional[Dict[str, Any]]): Dict to record execution details (model used, fallback_used, etc.).
        status_callback (Optional[Callable]): Async callback for progress notifications.

    Returns:
        Optional[str]: The text response from the model, or an error description string.
    """
    if history is None:
        history = []

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in .env file.")
        return "⚠️ **Gemini Configuration Error**: The `GEMINI_API_KEY` is missing. Please ask the bot administrator to configure it."

    active_model = model_name or _get_default_model()
    active_fallback = fallback_model or _get_default_fallback_model()
    active_timeout = timeout if timeout is not None else _get_default_timeout()
    active_fallback_timeout = fallback_timeout if fallback_timeout is not None else _get_default_fallback_timeout()

    has_videos = bool(videos)
    has_audio = bool(audio)
    use_media_rest = has_videos or has_audio
    effective_video_mode: Optional[str] = None

    if has_videos:
        effective_video_mode = normalize_video_mode(video_mode or VIDEO_MODE_AGENTIC)
        if effective_video_mode == VIDEO_MODE_OFF:
            return "🚫 **Video Processing Disabled**: Video processing is currently turned off by an administrator."
        if metadata is not None:
            metadata["video_processing_mode"] = effective_video_mode
        if active_timeout and active_timeout > 0:
            active_timeout = max(active_timeout, DEFAULT_VIDEO_REQUEST_TIMEOUT)
        if active_fallback_timeout and active_fallback_timeout > 0:
            active_fallback_timeout = max(active_fallback_timeout, DEFAULT_VIDEO_REQUEST_TIMEOUT)

    # Check if a previous step in this response interaction already switched to fallback.
    # If so, do NOT attempt the primary model again; use the fallback model directly with fallback_timeout.
    already_fallen_back = bool(metadata and metadata.get("fallback_used"))

    def _set_agentic_fallback_signal(stage: str, reason: str, target_primary: str, target_fb: Optional[str]) -> str:
        fb_supports = bool(target_fb and model_supports_agentic_video(target_fb))
        if metadata is not None:
            metadata["provider"] = "GEMINI"
            metadata["model"] = target_primary
            metadata["primary_model"] = target_primary
            metadata["fallback_model"] = target_fb
            metadata["video_processing_mode"] = effective_video_mode
            metadata["agentic_fallback_required"] = {
                "stage": stage,
                "primary_model": target_primary,
                "fallback_model": target_fb,
                "fallback_supports_agentic": fb_supports,
                "reason": reason,
            }
            if stage == "fallback_unsupported":
                metadata["fallback_reason"] = reason
        if stage == "fallback_unsupported":
            return (
                f"⚠️ Primary model `{target_primary}` failed ({reason}), and fallback model `{target_fb}` "
                "does not support **Agentic Video Mode**. Full static video processing is disabled to protect API costs.\n"
                "Choose whether to process **Audio Only** or **Retry** on the preferred model."
            )
        if stage == "api_rejected_agentic":
            return (
                f"⚠️ Model `{target_primary}` rejected **Agentic Video Mode** ({reason}). "
                "Full static video processing is disabled to protect API costs.\n"
                "Choose whether to process **Audio Only** instead."
            )
        return (
            f"⚠️ Selected model `{target_primary}` does not support **Agentic Video Mode**. "
            "Full static video processing is disabled to protect API costs.\n"
            "Choose whether to process **Audio Only** instead."
        )

    # Pre-check agentic support BEFORE any file uploads or API calls
    if has_videos and effective_video_mode == VIDEO_MODE_AGENTIC:
        check_target = (
            (metadata.get("fallback_model") or metadata.get("model") or active_fallback)
            if (already_fallen_back and active_fallback)
            else active_model
        )
        if not model_supports_agentic_video(check_target):
            stage = "fallback_unsupported" if (already_fallen_back and active_fallback) else "primary_unsupported"
            return _set_agentic_fallback_signal(
                stage=stage,
                reason=f"`{check_target}` does not support Agentic Video Mode",
                target_primary=active_model,
                target_fb=active_fallback,
            )

    client: Any = None
    if not use_media_rest:
        try:
            client = genai.Client(api_key=api_key)
        except Exception as e:
            print(f"Error initializing Gemini client: {e}")
            return f"⚠️ **Gemini Client Error**: {e}"

    extra_exec_kwargs: Dict[str, Any] = {}
    if grounding:
        extra_exec_kwargs["use_google_search"] = True
        extra_exec_kwargs["metadata"] = metadata

    uploaded_file_names: List[str] = []
    meta_token = _ACTIVE_GEMINI_METADATA.set(metadata)
    try:
        # Upload oversized local audio/video items via Gemini Files API (avoiding >20MB inline payloads)
        if use_media_rest:
            for item_list, default_name in ((videos, "video"), (audio, "audio")):
                for idx, item in enumerate(item_list or []):
                    if not isinstance(item, dict):
                        continue
                    # Skip upload if already uploaded, external URI (e.g. YouTube), or audio-only extracted clip
                    if item.get("gemini_file_uri") or item.get("uri"):
                        continue
                    if item_list is videos and effective_video_mode == VIDEO_MODE_AUDIO_ONLY:
                        ext_aud = item.get("extracted_audio")
                        if isinstance(ext_aud, dict) and (ext_aud.get("data") or ext_aud.get("gemini_file_uri")):
                            ext_data = ext_aud.get("data")
                            if (
                                isinstance(ext_data, (bytes, bytearray))
                                and len(ext_data) > INLINE_MEDIA_MAX_BYTES
                                and not ext_aud.get("gemini_file_uri")
                            ):
                                uploaded = await upload_gemini_file(
                                    bytes(ext_data),
                                    ext_aud.get("mime_type", "audio/mp3"),
                                    display_name=ext_aud.get("filename") or f"{default_name}_{idx}",
                                    api_key=api_key,
                                )
                                ext_aud["gemini_file_uri"] = uploaded["uri"]
                                ext_aud["gemini_file_name"] = uploaded["name"]
                                ext_aud.pop("data", None)
                                uploaded_file_names.append(uploaded["name"])
                            continue
                    raw_data = item.get("data")
                    if isinstance(raw_data, (bytes, bytearray)) and len(raw_data) > INLINE_MEDIA_MAX_BYTES:
                        try:
                            uploaded = await upload_gemini_file(
                                bytes(raw_data),
                                item.get("mime_type") or ("video/mp4" if item_list is videos else "audio/mp3"),
                                display_name=item.get("filename") or f"{default_name}_{idx}",
                                api_key=api_key,
                            )
                            item["gemini_file_uri"] = uploaded["uri"]
                            item["gemini_file_name"] = uploaded["name"]
                            item.pop("data", None)
                            if uploaded.get("video_duration_seconds") and not item.get("duration_seconds"):
                                item["duration_seconds"] = uploaded["video_duration_seconds"]
                            uploaded_file_names.append(uploaded["name"])
                        except Exception as up_err:
                            print(f"Gemini Files API upload error: {up_err}")
                            return f"⚠️ **Gemini Files Upload Error**: {up_err}"

        async def _call_target(target_model: str, target_timeout: Optional[float]) -> str:
            if use_media_rest:
                return await _execute_gemini_media_request(
                    model_name=target_model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    history=history,
                    images=images,
                    audio=audio,
                    videos=videos,
                    video_mode=effective_video_mode,
                    temperature=temperature,
                    timeout=target_timeout,
                    use_google_search=bool(grounding),
                    metadata=metadata,
                    api_key=api_key,
                )
            return await _execute_gemini_request(
                client=client,
                model_name=target_model,
                prompt=prompt,
                system_prompt=system_prompt,
                history=history,
                images=images,
                temperature=temperature,
                timeout=target_timeout,
                **extra_exec_kwargs
            )

        if already_fallen_back and active_fallback:
            target_model = metadata.get("fallback_model") or metadata.get("model") or active_fallback
            print(f"Subsequent request step: Using fallback model '{target_model}' directly (Timeout: {active_fallback_timeout}s).")
            try:
                return await _call_target(target_model, active_fallback_timeout)
            except _AgenticVideoUnsupportedError as ag_err:
                return _set_agentic_fallback_signal("api_rejected_agentic", str(ag_err), active_model, active_fallback)
            except _AudioOnlyRejectedByApiError as ao_err:
                return f"⚠️ **Audio-Only Video Error**: Model `{target_model}` rejected audio-only layer extraction ({ao_err})."
            except _TranscriptOnlyRejectedByApiError as tr_err:
                return (
                    f"⚠️ **Transcript-Only Video Error**: Model `{target_model}` rejected transcript-only extraction "
                    f"({tr_err}). Full static video processing is disabled to protect API costs."
                )
            except Exception as fallback_exc:
                print(f"Gemini fallback model '{target_model}' failed on subsequent step: {fallback_exc}")
                return _format_gemini_error(fallback_exc, target_model, active_fallback_timeout)

        if metadata is not None:
            metadata["provider"] = "GEMINI"
            metadata["model"] = active_model
            metadata["primary_model"] = active_model
            metadata["fallback_model"] = active_fallback
            metadata["fallback_used"] = False
            metadata["fallback_reason"] = None
            metadata["primary_retries"] = 0
            if temperature is not None:
                metadata["temperature"] = temperature

        active_max_retries = max(0, max_retries) if max_retries is not None else _get_default_primary_retries()
        start_time = time.monotonic()
        total_budget = active_timeout if (active_timeout and active_timeout > 0) else None
        attempt_timeout = active_timeout
        retries_attempted = 0
        primary_exc: Optional[Exception] = None

        while True:
            try:
                res = await _call_target(active_model, attempt_timeout)
                if metadata is not None:
                    metadata["primary_retries"] = retries_attempted
                return res
            except _AgenticVideoUnsupportedError as ag_err:
                return _set_agentic_fallback_signal("api_rejected_agentic", str(ag_err), active_model, active_fallback)
            except _AudioOnlyRejectedByApiError as ao_err:
                return (
                    f"⚠️ **Audio-Only Video Error**: Model `{active_model}` rejected audio-only video extraction "
                    f"({ao_err}). Full static video processing is disabled to protect API costs."
                )
            except _TranscriptOnlyRejectedByApiError as tr_err:
                return (
                    f"⚠️ **Transcript-Only Video Error**: Model `{active_model}` rejected transcript-only video extraction "
                    f"({tr_err}). Full static video processing is disabled to protect API costs."
                )
            except Exception as exc:
                error_msg = str(exc)
                print(f"Gemini API Exception ({active_model}): {error_msg}")

                if _is_fast_retryable_error(exc) and retries_attempted < active_max_retries:
                    backoff = PRIMARY_RETRY_BACKOFFS[min(retries_attempted, len(PRIMARY_RETRY_BACKOFFS) - 1)]
                    if total_budget is not None:
                        elapsed = time.monotonic() - start_time
                        if elapsed + backoff >= total_budget:
                            primary_exc = exc
                            break

                    retries_attempted += 1
                    print(f"Transient overload on '{active_model}'; retrying primary ({retries_attempted}/{active_max_retries}) in {backoff}s...")
                    await asyncio.sleep(backoff)
                    if total_budget is not None:
                        remaining_budget = total_budget - (time.monotonic() - start_time)
                        attempt_timeout = max(1.0, remaining_budget)
                    continue

                primary_exc = exc
                break

        assert primary_exc is not None
        can_fallback = (
            bool(allow_fallback)
            and bool(active_fallback)
            and active_fallback.strip().lower() != active_model.strip().lower()
            and _is_transient_or_overload_error(primary_exc)
        )

        if can_fallback:
            short_reason = _classify_fallback_reason(primary_exc, timeout=active_timeout, retries=retries_attempted)

            # Never silently fall back from agentic video mode to a non-agentic model!
            if (
                has_videos
                and effective_video_mode == VIDEO_MODE_AGENTIC
                and not model_supports_agentic_video(active_fallback)
            ):
                return _set_agentic_fallback_signal(
                    stage="fallback_unsupported",
                    reason=short_reason,
                    target_primary=active_model,
                    target_fb=active_fallback,
                )

            print(f"Primary model '{active_model}' failed ({short_reason}). Attempting fallback to '{active_fallback}' (Timeout: {active_fallback_timeout}s)...")

            if status_callback:
                try:
                    await status_callback(f"⚠️ Primary model `{active_model}` failed ({short_reason}). Switching to fallback model `{active_fallback}`...")
                except Exception as cb_err:
                    print(f"Error calling status_callback: {cb_err}")

            pre_fb_len = len(metadata.get("api_calls", [])) if metadata is not None else 0
            try:
                fallback_res = await _call_target(active_fallback, active_fallback_timeout)

                if metadata is not None:
                    metadata["model"] = active_fallback
                    metadata["fallback_used"] = True
                    metadata["fallback_model"] = active_fallback
                    metadata["fallback_reason"] = short_reason
                    metadata["primary_retries"] = retries_attempted
                    api_calls = metadata.get("api_calls")
                    if isinstance(api_calls, list) and len(api_calls) > pre_fb_len:
                        api_calls[-1]["fallback_used"] = True

                print(f"Successfully received response from fallback Gemini model '{active_fallback}'.")
                return fallback_res

            except _AgenticVideoUnsupportedError as ag_err:
                return _set_agentic_fallback_signal("fallback_unsupported", short_reason or str(ag_err), active_model, active_fallback)
            except _AudioOnlyRejectedByApiError as ao_err:
                return (
                    f"⚠️ **Audio-Only Video Error**: Fallback model `{active_fallback}` rejected audio-only extraction "
                    f"({ao_err}). Full static video processing is disabled to protect API costs."
                )
            except _TranscriptOnlyRejectedByApiError as tr_err:
                return (
                    f"⚠️ **Transcript-Only Video Error**: Fallback model `{active_fallback}` rejected transcript-only extraction "
                    f"({tr_err}). Full static video processing is disabled to protect API costs."
                )
            except Exception as fallback_exc:
                print(f"Gemini fallback model '{active_fallback}' also failed: {fallback_exc}")
                return _format_fallback_failure(
                    primary_model=active_model,
                    primary_err=primary_exc,
                    fallback_model=active_fallback,
                    fallback_err=fallback_exc,
                    timeout=active_timeout,
                    fallback_timeout=active_fallback_timeout
                )

        return _format_gemini_error(primary_exc, active_model, active_timeout)
    finally:
        if uploaded_file_names:
            if metadata is not None and metadata.get("agentic_fallback_required"):
                pending = metadata.setdefault("pending_gemini_files", [])
                for fn in uploaded_file_names:
                    if fn not in pending:
                        pending.append(fn)
            else:
                for fn in uploaded_file_names:
                    await delete_gemini_file(fn, api_key=api_key)
        _ACTIVE_GEMINI_METADATA.reset(meta_token)


async def get_gemini_decisions_response(
    input_text: str,
    questions: Dict[str, Dict[str, Any]],
    model_name: str = "gemini-decision-1",
    timeout: Optional[float] = None,
    api_key: Optional[str] = None,
) -> Union[Dict[str, Any], str]:
    """
    Calls the Gemini Decisions API (v1beta/decisions) for zero-output-token routing models
    such as `gemini-decision-1`.

    Returns the parsed JSON response dict on success, or a formatted `⚠️ ...` error string on failure.
    """
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        print("Error: GEMINI_API_KEY not found in .env file.")
        return "⚠️ **Gemini Configuration Error**: The `GEMINI_API_KEY` is missing. Please ask the bot administrator to configure it."

    if aiohttp is None:
        return "⚠️ **Gemini Client Error**: `aiohttp` is not installed, so the Gemini Decisions API cannot be called."

    clean_model = (model_name or "gemini-decision-1").strip()
    if clean_model.lower().startswith("models/"):
        clean_model = clean_model[len("models/"):]

    active_timeout = timeout if timeout is not None else _get_default_timeout()
    client_timeout = (
        aiohttp.ClientTimeout(total=active_timeout)
        if (active_timeout and active_timeout > 0)
        else aiohttp.ClientTimeout(total=None)
    )

    payload = {
        "model": clean_model,
        "input": input_text,
        "questions": questions,
    }
    headers = {
        "x-goog-api-key": resolved_key,
        "Content-Type": "application/json",
    }

    print(f"Sending request to Gemini Decisions API (Model: {clean_model})...")
    try:
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(
                GEMINI_DECISIONS_API_URL,
                headers=headers,
                json=payload,
            ) as resp:
                resp_text = await resp.text()
                if resp.status >= 400:
                    err_msg = f"{resp.status}: {resp_text}"
                    try:
                        err_json = json.loads(resp_text)
                        err_obj = err_json.get("error", {}) if isinstance(err_json, dict) else {}
                        status_str = err_obj.get("status", "")
                        message_str = err_obj.get("message", "")
                        if status_str or message_str:
                            err_msg = f"{resp.status} {status_str}: {message_str}".strip()
                    except Exception:
                        pass
                    print(f"Gemini Decisions API HTTP Error ({clean_model}): {err_msg}")
                    return _format_gemini_error(Exception(err_msg), clean_model, active_timeout)

                data = json.loads(resp_text)
                if not isinstance(data, dict):
                    return f"⚠️ **Gemini API Error**: Unexpected Decisions API response type: {type(data).__name__}"
                print(f"Successfully received response from Gemini Decisions API ({clean_model}).")
                return data
    except (asyncio.TimeoutError, TimeoutError) as exc:
        print(f"Gemini Decisions API Timeout ({clean_model}): {exc}")
        return _format_gemini_error(exc, clean_model, active_timeout)
    except Exception as exc:
        print(f"Gemini Decisions API Exception ({clean_model}): {exc}")
        return _format_gemini_error(exc, clean_model, active_timeout)


@dataclass
class ImageGenerationResult:
    """Result from a Gemini image generation or editing request."""
    image_bytes: Optional[bytes] = None
    mime_type: str = "image/png"
    text: Optional[str] = None
    model_used: Optional[str] = None
    image_size: str = MAX_IMAGE_GENERATION_SIZE
    thinking_level: str = DEFAULT_IMAGE_THINKING_LEVEL
    transparent_background: bool = False
    error: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    input_image_count: int = 0

    @property
    def success(self) -> bool:
        return bool(self.image_bytes) and not self.error


def normalize_image_thinking_level(level: Optional[str]) -> str:
    """Normalizes image generation thinking level to 'minimal', 'medium', or 'high' (default: 'minimal')."""
    if not level or not isinstance(level, str):
        return DEFAULT_IMAGE_THINKING_LEVEL
    cleaned = level.strip().lower()
    if cleaned in VALID_IMAGE_THINKING_LEVELS:
        return cleaned
    return DEFAULT_IMAGE_THINKING_LEVEL


def cap_image_generation_size(size: Optional[str]) -> str:
    """Enforces the hard 1K resolution cap for image generation."""
    # Always cap at 1K regardless of requested higher resolution (2K, 4K, 8K, etc.)
    return MAX_IMAGE_GENERATION_SIZE


def _model_supports_transparent_background(model_name: str) -> bool:
    """Returns True if the model supports native RGBA transparent background via imageConfig.background."""
    normalized = (model_name or "").strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    return "nano-banana-3" in normalized


def _model_supports_image_thinking_level(model_name: str) -> bool:
    """Returns True if the image model supports thinkingConfig.thinkingLevel."""
    normalized = (model_name or "").strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    return "nano-banana-3" in normalized or "gemini-3" in normalized or "gemini-4" in normalized


def _get_default_image_model() -> str:
    """Reads gemini_image_model from settings.json or falls back to env/default."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "gemini_image_model" in data and data["gemini_image_model"]:
                return str(data["gemini_image_model"])
    except Exception:
        pass
    return os.getenv("GEMINI_IMAGE_MODEL", DEFAULT_GEMINI_IMAGE_MODEL)


def _extract_image_from_generate_content_response(data: Dict[str, Any]) -> Tuple[Optional[bytes], str, Optional[str], Optional[str]]:
    """
    Extracts the first generated image, mime type, optional non-thought caption text, and finish reason
    from a Gemini REST generateContent response dict.
    """
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        block_reason = None
        prompt_fb = data.get("promptFeedback")
        if isinstance(prompt_fb, dict):
            block_reason = prompt_fb.get("blockReason")
        return None, "image/png", None, str(block_reason) if block_reason else None

    first = candidates[0] if isinstance(candidates[0], dict) else {}
    finish_reason = first.get("finishReason")
    content = first.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None

    image_bytes: Optional[bytes] = None
    mime_type = "image/png"
    text_pieces: List[str] = []

    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data") and image_bytes is None:
                try:
                    raw_data = inline["data"]
                    if isinstance(raw_data, bytes):
                        image_bytes = raw_data
                    else:
                        image_bytes = base64.b64decode(raw_data)
                    mime_type = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                except Exception as exc:
                    print(f"Error decoding generated image base64 data: {exc}")
            txt = part.get("text")
            if isinstance(txt, str) and txt.strip():
                text_pieces.append(txt.strip())

    caption = "\n".join(text_pieces).strip() if text_pieces else None
    return image_bytes, mime_type, caption, str(finish_reason) if finish_reason else None


async def generate_gemini_image(
    prompt: str,
    input_image: Optional[Any] = None,
    input_images: Optional[List[Dict[str, Any]]] = None,
    model_name: Optional[str] = None,
    thinking_level: Optional[str] = None,
    image_size: Optional[str] = None,
    transparent_background: bool = False,
    timeout: Optional[float] = DEFAULT_IMAGE_GENERATION_TIMEOUT,
    api_key: Optional[str] = None,
) -> ImageGenerationResult:
    """
    Generates or edits an image using the Gemini REST generateContent API (default: gemini-nano-banana-3).

    Enforces:
    - Hard 1K max resolution cap.
    - Default 'minimal' thinking level (configurable).
    - Up to MAX_IMAGE_GENERATION_INPUT_IMAGES (2) input images maximum (no conversation history).
    - Optional native alpha transparency (RGBA PNG) on Nano Banana 3.
    """
    clean_model = (model_name or _get_default_image_model() or DEFAULT_GEMINI_IMAGE_MODEL).strip()
    if clean_model.lower().startswith("models/"):
        clean_model = clean_model[len("models/"):]

    capped_size = cap_image_generation_size(image_size)
    active_thinking = normalize_image_thinking_level(thinking_level)

    # Hard structural guard: allow at most MAX_IMAGE_GENERATION_INPUT_IMAGES (2) input images
    normalized_images: List[Dict[str, Any]] = []
    if input_images is not None:
        if isinstance(input_images, (list, tuple)):
            normalized_images.extend(img for img in input_images if img is not None)
        else:
            normalized_images.append(input_images)
    if input_image is not None:
        if isinstance(input_image, (list, tuple)):
            normalized_images.extend(img for img in input_image if img is not None)
        else:
            normalized_images.append(input_image)

    if len(normalized_images) > MAX_IMAGE_GENERATION_INPUT_IMAGES:
        return ImageGenerationResult(
            model_used=clean_model,
            image_size=capped_size,
            thinking_level=active_thinking,
            transparent_background=bool(transparent_background),
            error=(
                f"⚠️ **Image Editing Limit**: At most **{MAX_IMAGE_GENERATION_INPUT_IMAGES}** input images "
                f"can be submitted for image generation/editing (received **{len(normalized_images)}**)."
            ),
        )

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        print("Error: GEMINI_API_KEY not found in .env file.")
        return ImageGenerationResult(
            model_used=clean_model,
            image_size=capped_size,
            thinking_level=active_thinking,
            transparent_background=bool(transparent_background),
            error="⚠️ **Gemini Configuration Error**: The `GEMINI_API_KEY` is missing. Please ask the bot administrator to configure it.",
        )

    if aiohttp is None:
        return ImageGenerationResult(
            model_used=clean_model,
            image_size=capped_size,
            thinking_level=active_thinking,
            transparent_background=bool(transparent_background),
            error="⚠️ **Gemini Client Error**: `aiohttp` is not installed, so image generation cannot run.",
        )

    effective_prompt = (prompt or "").strip()
    if not effective_prompt:
        return ImageGenerationResult(
            model_used=clean_model,
            image_size=capped_size,
            thinking_level=active_thinking,
            transparent_background=bool(transparent_background),
            error="⚠️ **Image Generation Error**: Please provide a prompt describing the image to generate or edit.",
        )

    if transparent_background and not re.search(r"\b(transparent|translucent|alpha|cutout|no background|remove(?: the)? background)\b", effective_prompt, re.IGNORECASE):
        effective_prompt = f"{effective_prompt}\n\nRender with a transparent background (RGBA PNG alpha channel)."

    parts: List[Dict[str, Any]] = []
    for img in normalized_images:
        img_bytes = img.get("data") if isinstance(img, dict) else None
        if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
            return ImageGenerationResult(
                model_used=clean_model,
                image_size=capped_size,
                thinking_level=active_thinking,
                transparent_background=bool(transparent_background),
                error="⚠️ **Image Editing Error**: One of the submitted input images could not be read.",
            )
        parts.append({
            "inlineData": {
                "mimeType": img.get("mime_type", "image/png"),
                "data": base64.b64encode(bytes(img_bytes)).decode("ascii"),
            }
        })
    parts.append({"text": effective_prompt})

    image_config: Dict[str, Any] = {"imageSize": capped_size}
    if transparent_background and _model_supports_transparent_background(clean_model):
        image_config["background"] = "transparent"

    generation_config: Dict[str, Any] = {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": image_config,
    }
    if _model_supports_image_thinking_level(clean_model):
        generation_config["thinkingConfig"] = {
            "thinkingLevel": active_thinking.upper(),
        }

    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": generation_config,
    }

    url = GEMINI_GENERATE_CONTENT_API_URL_TEMPLATE.format(model=urllib.parse.quote(clean_model, safe=""))
    headers = {
        "x-goog-api-key": resolved_key,
        "Content-Type": "application/json",
    }
    active_timeout = timeout if (timeout and timeout > 0) else DEFAULT_IMAGE_GENERATION_TIMEOUT
    client_timeout = aiohttp.ClientTimeout(total=active_timeout)

    mode_str = f"edit ({len(normalized_images)} image(s))" if normalized_images else "generate"
    print(
        f"Sending image {mode_str} request to Gemini API "
        f"(Model: {clean_model}, Size: {capped_size}, Thinking: {active_thinking}, Transparent: {bool(transparent_background)})..."
    )

    try:
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            for attempt in range(2):
                async with session.post(url, headers=headers, json=payload) as resp:
                    resp_text = await resp.text()
                    if resp.status >= 400:
                        err_msg = f"{resp.status}: {resp_text}"
                        try:
                            err_json = json.loads(resp_text)
                            err_obj = err_json.get("error", {}) if isinstance(err_json, dict) else {}
                            status_str = err_obj.get("status", "")
                            message_str = err_obj.get("message", "")
                            if status_str or message_str:
                                err_msg = f"{resp.status} {status_str}: {message_str}".strip()
                        except Exception:
                            pass

                        # On HTTP 400 for an unsupported optional config field (e.g. older selected image model),
                        # strip only the rejected optional field(s) and retry once.
                        if resp.status == 400 and attempt == 0:
                            lowered_err = err_msg.lower()
                            modified = False
                            gen_cfg = payload.get("generationConfig", {})
                            img_cfg = gen_cfg.get("imageConfig")
                            if isinstance(img_cfg, dict):
                                removed_sub = False
                                if "background" in img_cfg and "background" in lowered_err:
                                    img_cfg.pop("background", None)
                                    modified = True
                                    removed_sub = True
                                if "imageSize" in img_cfg and ("imagesize" in lowered_err or "image_size" in lowered_err):
                                    img_cfg.pop("imageSize", None)
                                    modified = True
                                    removed_sub = True
                                if not removed_sub and ("imageconfig" in lowered_err or "image_config" in lowered_err):
                                    gen_cfg.pop("imageConfig", None)
                                    modified = True
                                if isinstance(gen_cfg.get("imageConfig"), dict) and not gen_cfg["imageConfig"]:
                                    gen_cfg.pop("imageConfig", None)
                            if "thinkingConfig" in gen_cfg and any(
                                k in lowered_err for k in ("thinking", "thinkinglevel", "thinking_level", "thinking_config")
                            ):
                                gen_cfg.pop("thinkingConfig", None)
                                modified = True
                            if modified:
                                print(f"Gemini image model '{clean_model}' rejected optional config ({err_msg}); retrying with compatible config...")
                                continue

                        print(f"Gemini Image API HTTP Error ({clean_model}): {err_msg}")
                        return ImageGenerationResult(
                            model_used=clean_model,
                            image_size=capped_size,
                            thinking_level=active_thinking,
                            transparent_background=bool(transparent_background),
                            error=_format_gemini_error(Exception(err_msg), clean_model, active_timeout),
                        )

                    data = json.loads(resp_text)
                    if not isinstance(data, dict):
                        return ImageGenerationResult(
                            model_used=clean_model,
                            image_size=capped_size,
                            thinking_level=active_thinking,
                            transparent_background=bool(transparent_background),
                            error=f"⚠️ **Gemini Image Error**: Unexpected response type: {type(data).__name__}",
                        )

                    img_usage = extract_usage_from_gemini_response(data)
                    out_bytes, out_mime, out_text, finish_reason = _extract_image_from_generate_content_response(data)
                    if not out_bytes:
                        detail = out_text or (f"Finish reason: {finish_reason}" if finish_reason else "No image returned by the model.")
                        print(f"Gemini Image API returned no image ({clean_model}): {detail}")
                        return ImageGenerationResult(
                            text=out_text,
                            model_used=clean_model,
                            image_size=capped_size,
                            thinking_level=active_thinking,
                            transparent_background=bool(transparent_background),
                            error=f"⚠️ **Image Generation Failed**: {detail}",
                            usage=img_usage,
                            input_image_count=len(normalized_images),
                        )

                    print(f"Successfully generated image from Gemini API ({clean_model}, {len(out_bytes)} bytes, {out_mime}).")
                    return ImageGenerationResult(
                        image_bytes=out_bytes,
                        mime_type=out_mime,
                        text=out_text,
                        model_used=clean_model,
                        image_size=capped_size,
                        thinking_level=active_thinking,
                        transparent_background=bool(transparent_background),
                        error=None,
                        usage=img_usage,
                        input_image_count=len(normalized_images),
                    )
    except (asyncio.TimeoutError, TimeoutError) as exc:
        print(f"Gemini Image API Timeout ({clean_model}): {exc}")
        return ImageGenerationResult(
            model_used=clean_model,
            image_size=capped_size,
            thinking_level=active_thinking,
            transparent_background=bool(transparent_background),
            error=_format_gemini_error(exc, clean_model, active_timeout),
        )
    except Exception as exc:
        print(f"Gemini Image API Exception ({clean_model}): {exc}")
        return ImageGenerationResult(
            model_used=clean_model,
            image_size=capped_size,
            thinking_level=active_thinking,
            transparent_background=bool(transparent_background),
            error=_format_gemini_error(exc, clean_model, active_timeout),
        )

    return ImageGenerationResult(
        model_used=clean_model,
        image_size=capped_size,
        thinking_level=active_thinking,
        transparent_background=bool(transparent_background),
        error="⚠️ **Image Generation Failed**: No response received from the model.",
    )

