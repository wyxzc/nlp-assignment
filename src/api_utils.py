"""Shared API utilities for DeepSeek Chat Completions and OpenAI-compatible Responses API.

Reads credentials from environment variables first, with optional fallback to a local
`private.py` file (which is never included in final submission packages).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _try_import_private(attr: str) -> str | None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import private  # type: ignore

        return getattr(private, attr, None)
    except Exception:
        return None


def get_deepseek_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY") or _try_import_private("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY not found. Set the DEEPSEEK_API_KEY environment variable."
        )
    return key


def get_openai_api_key() -> str:
    key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("CHATGPT_API_KEY")
        or _try_import_private("CHATGPT_API_KEY")
    )
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY (or CHATGPT_API_KEY) not found. Set the environment variable."
        )
    return key


def call_deepseek_chat(
    messages: list[dict],
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    max_retries: int = 5,
    timeout: int = 90,
) -> str:
    url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {get_deepseek_api_key()}",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            last_err = e
            if attempt == max_retries - 1:
                raise
            time.sleep(min(15.0, 1.8 * (attempt + 1)))
    raise RuntimeError(f"DeepSeek API failed: {last_err}")


def _extract_responses_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()
    texts = []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str):
                    texts.append(c["text"])
    if texts:
        return "\n".join(texts).strip()
    # Fallback for chat-completions style relay
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg.get("content"), str):
            return msg["content"].strip()
    raise ValueError(f"Could not extract text from OpenAI response keys: {list(data.keys())}")


def call_openai_responses(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_output_tokens: int = 1024,
    max_retries: int = 5,
    timeout: int = 120,
) -> str:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/responses"
    model_name = model or os.environ.get("OPENAI_MODEL", "gpt-6.3-astra")
    effort = reasoning_effort or os.environ.get("OPENAI_REASONING_EFFORT", "medium")

    body: dict = {
        "model": model_name,
        "instructions": system_prompt,
        "input": [{"role": "user", "content": user_prompt}],
        "max_output_tokens": max_output_tokens,
    }
    if effort:
        body["reasoning"] = {"effort": effort}

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {get_openai_api_key()}",
    }
    extra_hdrs_raw = os.environ.get("OPENAI_EXTRA_HEADERS_JSON")
    if extra_hdrs_raw:
        try:
            extra_hdrs = json.loads(extra_hdrs_raw)
            if isinstance(extra_hdrs, dict):
                headers.update({str(k): str(v) for k, v in extra_hdrs.items()})
        except json.JSONDecodeError:
            pass

    payload = json.dumps(body).encode("utf-8")
    last_err: Exception | None = None
    import random as _rnd

    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return _extract_responses_text(data)
        except urllib.error.HTTPError as e:
            last_err = e
            if attempt == max_retries - 1:
                raise
            if e.code == 429 or e.code >= 500:
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait = float(ra) if ra else min(60.0, (2.5 ** attempt) * 3.0)
                except ValueError:
                    wait = min(60.0, (2.5 ** attempt) * 3.0)
                time.sleep(wait + _rnd.uniform(0.5, 2.5))
            else:
                time.sleep(min(20.0, 2.5 * (attempt + 1)))
        except Exception as e:
            last_err = e
            if attempt == max_retries - 1:
                raise
            time.sleep(min(30.0, 3.0 * (attempt + 1)) + _rnd.uniform(0.2, 1.5))
    raise RuntimeError(f"OpenAI Responses API failed: {last_err}")


def parse_json_object(text: str) -> dict:
    """Robustly parse a JSON object from model output (stripping markdown fences if any)."""
    s = text.strip()
    if s.startswith("```"):
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
        if m:
            s = m.group(1)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Failed to parse JSON object from: {text[:300]}")
