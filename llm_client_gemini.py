# llm_client_gemini.py
import os
import json
import re
import time
import inspect
import asyncio
import urllib.parse
from typing import List, Dict, Optional, Any, Callable, Awaitable, Tuple, Union

DEFAULT_PRIMARY_RETRIES = 2
PRIMARY_RETRY_BACKOFFS = (0.5, 1.5)
GEMINI_DECISIONS_API_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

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
        if not result_text:
            return _format_empty_response_error(last_chunk, model_name)

        if use_google_search:
            did_search = bool(merged_queries or merged_sources) if any_grounding_meta else True
            if metadata is not None:
                metadata["grounding_used"] = did_search
                metadata["grounding_method"] = "google"
                if merged_queries:
                    metadata["google_search_queries"] = merged_queries
            if merged_sources:
                result_text = _append_google_grounding_citations(result_text, merged_sources)

        return result_text

    # Non-streaming fallback if send_message_stream is unavailable
    send_coro = chat.send_message(message_input)

    if timeout and timeout > 0:
        response = await asyncio.wait_for(send_coro, timeout=timeout)
    else:
        response = await send_coro

    print(f"Successfully received response from Gemini API ({model_name}).")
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
            return _format_empty_response_error(response, model_name)
    else:
        return "⚠️ **Gemini Error**: No candidate responses received from the model."

    if use_google_search:
        has_meta, sources, queries = _extract_google_grounding_sources(response)
        did_search = bool(queries or sources) if has_meta else True
        if metadata is not None:
            metadata["grounding_used"] = did_search
            metadata["grounding_method"] = "google"
            if queries:
                metadata["google_search_queries"] = queries
        if sources:
            result_text = _append_google_grounding_citations(result_text, sources)

    return result_text


async def get_llm_response(
    prompt: str,
    system_prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    grounding: bool = False,
    model_name: Optional[str] = None,
    images: Optional[List[Dict[str, Any]]] = None,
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
        grounding (bool): Kept for backwards compatibility.
        model_name (str): The Gemini model to use (e.g. 'gemini-2.5-flash').
        images (Optional[List[Dict[str, Any]]]): Optional list of image dicts with 'data' and 'mime_type'.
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

    # Check if a previous step in this response interaction already switched to fallback.
    # If so, do NOT attempt the primary model again; use the fallback model directly with fallback_timeout.
    already_fallen_back = bool(metadata and metadata.get("fallback_used"))

    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        print(f"Error initializing Gemini client: {e}")
        return f"⚠️ **Gemini Client Error**: {e}"

    extra_exec_kwargs: Dict[str, Any] = {}
    if grounding:
        extra_exec_kwargs["use_google_search"] = True
        extra_exec_kwargs["metadata"] = metadata

    if already_fallen_back and active_fallback:
        target_model = metadata.get("fallback_model") or metadata.get("model") or active_fallback
        print(f"Subsequent request step: Using fallback model '{target_model}' directly (Timeout: {active_fallback_timeout}s).")
        try:
            res = await _execute_gemini_request(
                client=client,
                model_name=target_model,
                prompt=prompt,
                system_prompt=system_prompt,
                history=history,
                images=images,
                temperature=temperature,
                timeout=active_fallback_timeout,
                **extra_exec_kwargs
            )
            return res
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
            res = await _execute_gemini_request(
                client=client,
                model_name=active_model,
                prompt=prompt,
                system_prompt=system_prompt,
                history=history,
                images=images,
                temperature=temperature,
                timeout=attempt_timeout,
                **extra_exec_kwargs
            )
            if metadata is not None:
                metadata["primary_retries"] = retries_attempted
            return res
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
        bool(active_fallback)
        and active_fallback.strip().lower() != active_model.strip().lower()
        and _is_transient_or_overload_error(primary_exc)
    )

    if can_fallback:
        short_reason = _classify_fallback_reason(primary_exc, timeout=active_timeout, retries=retries_attempted)
        print(f"Primary model '{active_model}' failed ({short_reason}). Attempting fallback to '{active_fallback}' (Timeout: {active_fallback_timeout}s)...")

        if status_callback:
            try:
                await status_callback(f"⚠️ Primary model `{active_model}` failed ({short_reason}). Switching to fallback model `{active_fallback}`...")
            except Exception as cb_err:
                print(f"Error calling status_callback: {cb_err}")

        try:
            fallback_res = await _execute_gemini_request(
                client=client,
                model_name=active_fallback,
                prompt=prompt,
                system_prompt=system_prompt,
                history=history,
                images=images,
                temperature=temperature,
                timeout=active_fallback_timeout,
                **extra_exec_kwargs
            )

            if metadata is not None:
                metadata["model"] = active_fallback
                metadata["fallback_used"] = True
                metadata["fallback_model"] = active_fallback
                metadata["fallback_reason"] = short_reason
                metadata["primary_retries"] = retries_attempted

            print(f"Successfully received response from fallback Gemini model '{active_fallback}'.")
            return fallback_res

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

