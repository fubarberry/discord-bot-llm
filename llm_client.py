# llm_client.py
import os
import json
from typing import List, Dict, Callable, Awaitable, Optional, Any
from llm_client_lmstudio import get_llm_response as get_lmstudio_response
from llm_client_gemini import get_llm_response as get_gemini_response
from search_agent import run_search_augmented_generation
from decision_agent import decide_message_routing, get_default_decision_model

GROUNDING_MODE_OFF = "off"
GROUNDING_MODE_WEBSEARCH = "websearch"
GROUNDING_MODE_GOOGLE = "google"
VALID_GROUNDING_MODES = (GROUNDING_MODE_OFF, GROUNDING_MODE_WEBSEARCH, GROUNDING_MODE_GOOGLE)


def normalize_grounding_mode(value: Any) -> str:
    """Normalizes legacy boolean or string grounding settings into 'google', 'websearch', or 'off'."""
    if isinstance(value, bool):
        return GROUNDING_MODE_WEBSEARCH if value else GROUNDING_MODE_OFF
    if value is None:
        return GROUNDING_MODE_OFF
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("google", "native", "builtin", "built-in", "built_in", "model"):
            return GROUNDING_MODE_GOOGLE
        if cleaned in ("websearch", "web_search", "search", "agent", "duckduckgo", "ddg", "true", "1", "yes", "on"):
            return GROUNDING_MODE_WEBSEARCH
        if cleaned in ("off", "none", "disabled", "false", "0", "no", ""):
            return GROUNDING_MODE_OFF
    return GROUNDING_MODE_OFF


def format_grounding_mode(mode: Any) -> str:
    """Returns a human-readable label for a grounding mode."""
    normalized = normalize_grounding_mode(mode)
    if normalized == GROUNDING_MODE_GOOGLE:
        return "Google Built-in Grounding"
    if normalized == GROUNDING_MODE_WEBSEARCH:
        return "Bot Web Search (DuckDuckGo + Jina)"
    return "Off (No Web Access)"


def _get_default_provider() -> str:
    """Reads llm_provider from settings.json or falls back to env."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "llm_provider" in data and data["llm_provider"]:
                return data["llm_provider"].upper()
    except Exception:
        pass
    return os.getenv("LLM_PROVIDER", "LMSTUDIO").upper()


def _get_default_model(provider: str) -> Optional[str]:
    """Reads default model from settings.json or falls back to env."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if provider == "GEMINI" and "gemini_model" in data and data["gemini_model"]:
                return data["gemini_model"]
    except Exception:
        pass
    return os.getenv("GEMINI_MODEL", "gemini-2.0-flash") if provider == "GEMINI" else None


def _get_default_temperature() -> float:
    """Reads default temperature from settings.json or falls back to 0.7."""
    try:
        with open("settings.json", "r") as f:
            data = json.load(f)
            if "temperature" in data and data["temperature"] is not None:
                return float(data["temperature"])
    except Exception:
        pass
    return 0.7


def _get_default_fallback_model(provider: str) -> Optional[str]:
    """Reads default fallback model from settings.json or falls back to env."""
    if provider != "GEMINI":
        return None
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


def _get_default_timeout(provider: str) -> Optional[float]:
    """Reads default timeout from settings.json or falls back to env."""
    if provider != "GEMINI":
        return None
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


def _get_default_fallback_timeout(provider: str) -> Optional[float]:
    """Reads default fallback timeout from settings.json or falls back to env."""
    if provider != "GEMINI":
        return None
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


async def query_llm(
    prompt: str,
    system_prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    thinking_enabled: bool = False,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    images: Optional[List[Dict[str, Any]]] = None,
    audio: Optional[List[Dict[str, Any]]] = None,
    videos: Optional[List[Dict[str, Any]]] = None,
    video_mode: Optional[str] = None,
    allow_fallback: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    fallback_model: Optional[str] = None,
    timeout: Optional[float] = None,
    fallback_timeout: Optional[float] = None,
    status_callback: Optional[Callable[[str], Awaitable[None]]] = None,
    use_google_search: bool = False
) -> Optional[str]:
    """
    Sends a request to the configured LLM provider (Gemini or LM Studio).
    """
    if history is None:
        history = []

    active_provider = (provider or _get_default_provider()).upper()
    active_model = model or _get_default_model(active_provider)
    active_temperature = temperature if temperature is not None else _get_default_temperature()

    if metadata is not None:
        metadata["provider"] = active_provider
        metadata["model"] = active_model or ("gemini-2.0-flash" if active_provider == "GEMINI" else "local-model")
        metadata["temperature"] = active_temperature

    if active_provider != "GEMINI" and (videos or audio):
        return (
            f"⚠️ **Media Processing Unavailable**: Audio and video processing requires the **Google Gemini** provider "
            f"(currently using `{active_provider}`). An administrator can switch providers with `/provider Gemini`."
        )

    if active_provider == "GEMINI":
        active_fallback = fallback_model or _get_default_fallback_model(active_provider)
        active_timeout = timeout if timeout is not None else _get_default_timeout(active_provider)
        active_fallback_timeout = fallback_timeout if fallback_timeout is not None else _get_default_fallback_timeout(active_provider)
        print(f"Using Gemini API as the LLM provider (Model: {active_model}, Fallback: {active_fallback}, Temp: {active_temperature}, Timeout: {active_timeout}s, Fallback Timeout: {active_fallback_timeout}s).")
        gemini_kwargs: Dict[str, Any] = {
            "grounding": use_google_search,
            "model_name": active_model,
            "images": images,
            "temperature": active_temperature,
            "fallback_model": active_fallback,
            "timeout": active_timeout,
            "fallback_timeout": active_fallback_timeout,
            "metadata": metadata,
            "status_callback": status_callback,
        }
        if audio or videos or video_mode is not None or not allow_fallback:
            gemini_kwargs["audio"] = audio
            gemini_kwargs["videos"] = videos
            gemini_kwargs["video_mode"] = video_mode
            gemini_kwargs["allow_fallback"] = allow_fallback
        return await get_gemini_response(
            prompt,
            system_prompt,
            history,
            **gemini_kwargs
        )
    elif active_provider == "LMSTUDIO":
        print(f"Using LM Studio as the LLM provider (Model: {active_model or 'local-model'}, Temp: {active_temperature}).")
        return await get_lmstudio_response(prompt, system_prompt, thinking_enabled, history, model_name=active_model, images=images, temperature=active_temperature, metadata=metadata)
    else:
        print(f"Error: Unknown LLM_PROVIDER '{active_provider}'. Defaulting to LMSTUDIO.")
        return await get_lmstudio_response(prompt, system_prompt, thinking_enabled, history, model_name=active_model, images=images, temperature=active_temperature, metadata=metadata)


async def get_llm_response(
    prompt: str,
    system_prompt: str,
    thinking_enabled: bool = False,
    history: Optional[List[Dict[str, str]]] = None,
    grounding: Any = False,
    status_callback: Optional[Callable[[str], Awaitable[None]]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    images: Optional[List[Dict[str, Any]]] = None,
    audio: Optional[List[Dict[str, Any]]] = None,
    videos: Optional[List[Dict[str, Any]]] = None,
    video_mode: Optional[str] = None,
    allow_fallback: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    fallback_model: Optional[str] = None,
    timeout: Optional[float] = None,
    fallback_timeout: Optional[float] = None,
    routing_decision: Optional[Any] = None,
    decision_model: Optional[str] = None,
    grounding_mode: Optional[str] = None
) -> Optional[str]:
    """
    Gets a response from the configured LLM provider, optionally using web search grounding.

    Args:
        prompt (str): The user's input prompt.
        system_prompt (str): The system prompt/personality.
        thinking_enabled (bool): Whether to show thinking tags (LM Studio).
        history (List[Dict[str, str]]): Conversation history.
        grounding (bool | str): Grounding mode ('google', 'websearch', 'off') or legacy bool.
        status_callback: Optional async callback to send progress updates (e.g. to Discord).
        provider (str): Optional override for LLM provider ('GEMINI' or 'LMSTUDIO').
        model (str): Optional override for model name.
        images (Optional[List[Dict[str, Any]]]): Optional images to include with the prompt.
        audio (Optional[List[Dict[str, Any]]]): Optional audio items to include (Gemini only).
        videos (Optional[List[Dict[str, Any]]]): Optional video items to include (Gemini only).
        video_mode (Optional[str]): 'agentic' or 'audio_only' video processing mode.
        allow_fallback (bool): Whether to allow switching to fallback_model on transient errors.
        metadata (Optional[Dict[str, Any]]): Optional dictionary to capture execution metadata (provider, model, grounding_used, temperature).
        temperature (Optional[float]): Optional override for model temperature (e.g. 0.7).
        fallback_model (Optional[str]): Optional fallback model name for Gemini.
        timeout (Optional[float]): Optional request timeout in seconds for primary Gemini model.
        fallback_timeout (Optional[float]): Optional request timeout in seconds for fallback Gemini model.
        routing_decision (Optional[Any]): Pre-computed RoutingDecision from decision_agent.
        decision_model (Optional[str]): Optional decision model name when running routing internally.
        grounding_mode (Optional[str]): Explicit grounding mode override ('google', 'websearch', or 'off').

    Returns:
        Optional[str]: Generated response string or error message.
    """
    if history is None:
        history = []

    active_provider = (provider or _get_default_provider()).upper()
    active_model = model or _get_default_model(active_provider)
    active_temperature = temperature if temperature is not None else _get_default_temperature()

    if active_provider != "GEMINI" and (videos or audio):
        return (
            f"⚠️ **Media Processing Unavailable**: Audio and video processing requires the **Google Gemini** provider "
            f"(currently using `{active_provider}`). An administrator can switch providers with `/provider Gemini`."
        )

    effective_mode = normalize_grounding_mode(grounding_mode if grounding_mode is not None else grounding)
    if effective_mode == GROUNDING_MODE_GOOGLE and active_provider != "GEMINI":
        print(f"Grounding mode 'google' requested while provider is '{active_provider}'; falling back to 'websearch'.")
        resolved_mode = GROUNDING_MODE_WEBSEARCH
    else:
        resolved_mode = effective_mode

    if metadata is not None:
        metadata["provider"] = active_provider
        metadata["model"] = active_model or ("gemini-2.0-flash" if active_provider == "GEMINI" else "local-model")
        metadata["grounding_mode"] = effective_mode
        metadata["grounding_resolved_mode"] = resolved_mode
        metadata["grounding_enabled"] = effective_mode != GROUNDING_MODE_OFF
        metadata["grounding_used"] = False
        metadata["temperature"] = active_temperature

    session_metadata = metadata if metadata is not None else {}
    session_metadata.setdefault("api_calls", [])

    if routing_decision is None and decision_model is not None and resolved_mode != GROUNDING_MODE_OFF:
        routing_decision = await decide_message_routing(
            prompt=prompt,
            history=history,
            media_context={"has_any_media_candidates": bool(images)},
            allow_web_search=True,
            decision_model=decision_model,
            fallback_model=fallback_model,
            active_provider=active_provider,
            active_model=active_model,
            timeout=timeout,
            fallback_timeout=fallback_timeout,
            thinking_enabled=thinking_enabled
        )

    if routing_decision is not None and metadata is not None:
        metadata["decision_model"] = getattr(routing_decision, "decision_model_used", None)
        metadata["decision_provider"] = getattr(routing_decision, "decision_provider", None)
        metadata["decision_fallback_used"] = bool(getattr(routing_decision, "decision_fallback_used", False))
        metadata["decision_fallback_reason"] = getattr(routing_decision, "decision_fallback_reason", None)
        metadata["decision_web_search"] = bool(getattr(routing_decision, "needs_web_search", False))
        metadata["decision_image_processing"] = bool(getattr(routing_decision, "needs_image_processing", False))
        dec_aud = getattr(routing_decision, "needs_audio_processing", None)
        if dec_aud is not None:
            metadata["decision_audio_processing"] = bool(dec_aud)
        dec_vid = getattr(routing_decision, "needs_video_processing", None)
        if dec_vid is not None:
            metadata["decision_video_processing"] = bool(dec_vid)
        metadata["decision_search_query"] = getattr(routing_decision, "search_query", None)
        dec_records = getattr(routing_decision, "usage_records", None)
        if dec_records and not any(
            isinstance(c, dict) and c.get("stage") == "decision"
            for c in session_metadata["api_calls"]
        ):
            session_metadata["api_calls"].extend(dict(c) for c in dec_records if isinstance(c, dict))

    if resolved_mode == GROUNDING_MODE_GOOGLE:
        should_use_google = bool(getattr(routing_decision, "needs_web_search", False)) if routing_decision is not None else True
        if should_use_google:
            if status_callback:
                try:
                    await status_callback("🌐 Searching with Google Grounding...")
                except Exception as cb_err:
                    print(f"Error calling status_callback: {cb_err}")
            session_metadata["_current_stage"] = "response"
            return await query_llm(
                prompt,
                system_prompt,
                history=history,
                thinking_enabled=thinking_enabled,
                provider=provider,
                model=model,
                images=images,
                audio=audio,
                videos=videos,
                video_mode=video_mode,
                allow_fallback=allow_fallback,
                metadata=metadata,
                temperature=active_temperature,
                fallback_model=fallback_model,
                timeout=timeout,
                fallback_timeout=fallback_timeout,
                status_callback=status_callback,
                use_google_search=True
            )

        session_metadata["grounding_used"] = False
        session_metadata["_current_stage"] = "response"
        if status_callback:
            try:
                await status_callback("⏳ Generating response...")
            except Exception as cb_err:
                print(f"Error calling status_callback: {cb_err}")
        return await query_llm(
            prompt,
            system_prompt,
            history=history,
            thinking_enabled=thinking_enabled,
            provider=provider,
            model=model,
            images=images,
            audio=audio,
            videos=videos,
            video_mode=video_mode,
            allow_fallback=allow_fallback,
            metadata=metadata,
            temperature=active_temperature,
            fallback_model=fallback_model,
            timeout=timeout,
            fallback_timeout=fallback_timeout,
            status_callback=status_callback,
            use_google_search=False
        )

    if resolved_mode == GROUNDING_MODE_WEBSEARCH:
        if routing_decision is not None and not getattr(routing_decision, "needs_web_search", False):
            session_metadata["grounding_used"] = False
            session_metadata["_current_stage"] = "response"
            if status_callback:
                try:
                    await status_callback("⏳ Generating response...")
                except Exception as cb_err:
                    print(f"Error calling status_callback: {cb_err}")
            return await query_llm(
                prompt,
                system_prompt,
                history=history,
                thinking_enabled=thinking_enabled,
                provider=provider,
                model=model,
                images=images,
                audio=audio,
                videos=videos,
                video_mode=video_mode,
                allow_fallback=allow_fallback,
                metadata=metadata,
                temperature=active_temperature,
                fallback_model=fallback_model,
                timeout=timeout,
                fallback_timeout=fallback_timeout,
                status_callback=status_callback
            )

        async def _query_helper(
            p: str,
            s: str,
            h: Optional[List[Dict[str, str]]],
            imgs: Optional[List[Dict[str, Any]]] = None,
            audio_in: Optional[List[Dict[str, Any]]] = None,
            videos_in: Optional[List[Dict[str, Any]]] = None,
        ) -> Optional[str]:
            step_model = model
            step_fallback = fallback_model
            step_timeout = timeout
            step_fallback_timeout = fallback_timeout

            # If a prior step during this response already triggered fallback,
            # bypass the primary model and directly use the fallback model with fallback timeout
            if session_metadata.get("fallback_used"):
                step_model = session_metadata.get("fallback_model") or fallback_model or model
                step_fallback = None
                active_fb_to = fallback_timeout if fallback_timeout is not None else _get_default_fallback_timeout(active_provider)
                if active_fb_to is not None:
                    step_timeout = active_fb_to

            return await query_llm(
                p, s, h if h is not None else [],
                thinking_enabled=thinking_enabled,
                provider=provider,
                model=step_model,
                images=imgs,
                audio=audio_in,
                videos=videos_in,
                video_mode=video_mode if videos_in else None,
                allow_fallback=allow_fallback,
                metadata=session_metadata,
                temperature=active_temperature,
                fallback_model=step_fallback,
                timeout=step_timeout,
                fallback_timeout=step_fallback_timeout,
                status_callback=status_callback
            )

        sa_kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "history": history,
            "query_llm_fn": _query_helper,
            "status_callback": status_callback,
            "images": images,
            "metadata": session_metadata,
            "routing_decision": routing_decision,
        }
        if audio or videos:
            sa_kwargs["audio"] = audio
            sa_kwargs["videos"] = videos
        return await run_search_augmented_generation(**sa_kwargs)

    session_metadata["_current_stage"] = "response"
    return await query_llm(
        prompt,
        system_prompt,
        history=history,
        thinking_enabled=thinking_enabled,
        provider=provider,
        model=model,
        images=images,
        audio=audio,
        videos=videos,
        video_mode=video_mode,
        allow_fallback=allow_fallback,
        metadata=metadata,
        temperature=active_temperature,
        fallback_model=fallback_model,
        timeout=timeout,
        fallback_timeout=fallback_timeout,
        status_callback=status_callback
    )
