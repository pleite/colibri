#!/usr/bin/env python3
"""Dependency-free OpenAI-compatible HTTP gateway for the colibri engine."""

import argparse
import codecs
import collections
import contextlib
import json
import os
import select
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from resource_plan import detect_model_family


HERE = Path(__file__).resolve().parent
END = b"\x01\x01END\x01\x01\n"
READY = b"\x01\x01READY\x01\x01\n"
MAX_BODY = 4 << 20


def detect_engine_for_model(model_path, requested_engine=None):
    if requested_engine not in (None, ""):
        return Path(requested_engine)
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return HERE / "glm"
    try:
        payload = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return HERE / "glm"
    if not isinstance(payload, dict):
        return HERE / "glm"
    family = detect_model_family(payload)
    if family == "ergo":
        configured = os.environ.get("ERGO_EJWF_MXFP4_SERVER")
        if configured:
            return Path(configured)
        return HERE / "build" / "ergo-rocm10" / "ergo_ejwf_mxfp4_server_rocm10"
    if family == "qwen35":
        return HERE / "qwen35_moe"
    return HERE / "glm"


DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://tauri.localhost",
    "tauri://localhost",
)


class APIError(Exception):
    def __init__(self, status, message, param=None, code=None, error_type="invalid_request_error",
                 headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.param = param
        self.code = code
        self.error_type = error_type
        self.headers = headers or {}


class ClientCancelled(Exception):
    pass


def error_object(error):
    return {"error": {"message": error.message, "type": error.error_type,
                      "param": error.param, "code": error.code}}


class GenerationScheduler:
    """Bounded FIFO admission for the engine's single mutable KV context."""

    def __init__(self, max_queue=8, queue_timeout=300):
        if max_queue < 0:
            raise ValueError("max_queue cannot be negative")
        if queue_timeout <= 0:
            raise ValueError("queue_timeout must be positive")
        self.max_queue = max_queue
        self.queue_timeout = queue_timeout
        self.condition = threading.Condition()
        self.queue = collections.deque()
        self.active = False
        self.closed = False
        self.admitted = 0
        self.completed = 0
        self.rejected = 0
        self.timed_out = 0
        self.cancelled = 0

    @contextlib.contextmanager
    def admit(self, cancelled=None):
        ticket = object()
        queued_at = time.monotonic()
        with self.condition:
            if self.closed:
                raise APIError(503, "The inference scheduler is shutting down.", None,
                               "scheduler_closed", "server_error")
            if (self.active or self.queue) and len(self.queue) >= self.max_queue:
                self.rejected += 1
                raise APIError(429, "The inference queue is full.", None, "queue_full",
                               "rate_limit_error", {"Retry-After": "1"})
            self.queue.append(ticket)
            deadline = queued_at + self.queue_timeout
            while True:
                if self.closed:
                    self.queue.remove(ticket)
                    self.condition.notify_all()
                    raise APIError(503, "The inference scheduler is shutting down.", None,
                                   "scheduler_closed", "server_error")
                if not self.active and self.queue[0] is ticket:
                    break
                if cancelled and cancelled():
                    self.queue.remove(ticket)
                    self.cancelled += 1
                    self.condition.notify_all()
                    raise ClientCancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.queue.remove(ticket)
                    self.timed_out += 1
                    self.condition.notify_all()
                    raise APIError(429, "Timed out waiting for the inference engine.", None,
                                   "queue_timeout", "rate_limit_error", {"Retry-After": "1"})
                self.condition.wait(min(remaining, 0.25))
            self.queue.popleft()
            self.active = True
            self.admitted += 1
            wait_seconds = time.monotonic() - queued_at
        try:
            yield wait_seconds
        finally:
            with self.condition:
                self.active = False
                self.completed += 1
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return {"active": self.active, "queued": len(self.queue),
                    "max_queue": self.max_queue, "queue_timeout_seconds": self.queue_timeout,
                    "admitted": self.admitted, "completed": self.completed,
                    "rejected": self.rejected, "timed_out": self.timed_out,
                    "cancelled": self.cancelled}

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


DEFAULT_LOGPROBS_COUNT = 5
MOCK_LOGPROB = -0.6931471805599453


def content_text(content, param):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise APIError(400, "Message content must be a string or an array of text parts.", param)
    parts = []
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            raise APIError(400, "Content parts must be objects.", f"{param}.{index}")
        part_type = part.get("type")
        if part_type in ("text", "input_text"):
            text = part.get("text")
            if not isinstance(text, str):
                raise APIError(400, "Text content parts require a string `text` field.",
                               f"{param}.{index}.text")
            parts.append(text)
            continue
        if part_type in ("image_url", "image"):
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            elif not isinstance(url, str):
                url = part.get("url")
                if isinstance(url, dict):
                    url = url.get("url")
            if not isinstance(url, str):
                raise APIError(400, "Image content parts require a string `image_url` or `url` field.",
                               f"{param}.{index}.image_url")
            parts.append("[image]")
            continue
        if part_type in ("video_url", "video"):
            url = part.get("video_url")
            if isinstance(url, dict):
                url = url.get("url")
            elif not isinstance(url, str):
                url = part.get("url")
                if isinstance(url, dict):
                    url = url.get("url")
            if not isinstance(url, str):
                raise APIError(400, "Video content parts require a string `video_url` or `url` field.",
                               f"{param}.{index}.video_url")
            parts.append("[video]")
            continue
        if part_type in ("audio_url", "audio", "input_audio"):
            url = part.get("audio_url")
            if isinstance(url, dict):
                url = url.get("url")
            elif not isinstance(url, str):
                url = part.get("url")
                if isinstance(url, dict):
                    url = url.get("url")
            if not isinstance(url, str):
                raise APIError(400, "Audio content parts require a string `audio_url` or `url` field.",
                               f"{param}.{index}.audio_url")
            parts.append("[audio]")
            continue
        raise APIError(400, "Unsupported content part type.", f"{param}.{index}.type",
                       "unsupported_content_type")
    return "".join(parts)


def response_format_hint(response_format):
    if not response_format or not isinstance(response_format, dict):
        return ""
    fmt_type = response_format.get("type")
    if fmt_type == "json_object":
        return "Respond with a valid JSON object."
    if fmt_type == "json_schema":
        schema = response_format.get("json_schema") or {}
        name = schema.get("name") if isinstance(schema, dict) else None
        if name:
            return f"Respond with a valid JSON object matching the `{name}` schema."
        return "Respond with a valid JSON object matching the supplied schema."
    if fmt_type == "text":
        return ""
    return f"Respond using the requested `{fmt_type}` format."


def prompt_with_response_format(prompt, response_format):
    hint = response_format_hint(response_format)
    if not hint:
        return prompt
    return f"{prompt}\n\n{hint}" if prompt else hint


def build_logprobs(text, top_n):
    """Return placeholder logprobs for generated text.

    The current engine does not expose token-level logits, so this is a best-effort
    placeholder used to keep the OpenAI-compatible surface working without misrepresenting
    actual model confidence.
    """
    if not text or top_n is None or top_n <= 0:
        return None
    tokens = list(text)
    return {"tokens": tokens, "token_logprobs": [MOCK_LOGPROB] * len(tokens),
            "top_logprobs": [None] * len(tokens), "text_offset": 0}


# ---- GLM-5.2 tool calling -----------------------------------------------------------------
# The model expresses tool calls as ordinary text (from chat_template.jinja):
#   <tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>
# and tool results come back as <|observation|><tool_response>{content}</tool_response>.
# We render those markers into the prompt and parse them back into OpenAI `tool_calls`.
import re

BOX_START, BOX_END = "<tool_call>", "</tool_call>"
TR_OPEN,  TR_CLOSE = "<tool_response>", "</tool_response>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

_BOX_RE  = re.compile(re.escape(BOX_START) + r"(.*?)" + re.escape(BOX_END), re.DOTALL)
_ARG_RE  = re.compile(r"<arg_key>([^<]*)</arg_key><arg_value>(.*?)</arg_value>", re.DOTALL)
_NAME_RE = re.compile(r"\s*([A-Za-z0-9_.\-]+)")
_TAG_RE  = re.compile(r"</?arg_key>|</?arg_value>")

# De-mangler: opt-in recovery for heavily-quantized models that drop the
# <arg_key>K</arg_key><arg_value> structure. Default OFF (never rewrites well-formed output).
_SALVAGE = os.environ.get("COLI_TOOL_SALVAGE", "0") == "1"


def _tool_param_order(tools):
    """name -> ordered param names (required first) from the request schema, for de-mangling."""
    out = {}
    for tool in (tools or []):
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        params = ((fn.get("parameters") or {}).get("properties") or {})
        required = list((fn.get("parameters") or {}).get("required") or [])
        out[name] = required + [p for p in params if p not in required]
    return out


def parse_tool_calls(reply, tools=None):
    """Return (content, tool_calls). Strict GLM parse; optional de-mangler (COLI_TOOL_SALVAGE=1)
    rescues malformed int4 output by mapping a lone payload onto the tool's primary parameter."""
    param_order = _tool_param_order(tools)
    calls, salvaged = [], []
    for match in _BOX_RE.finditer(reply):
        inner = match.group(1)
        name_match = _NAME_RE.match(inner)
        name = name_match.group(1) if name_match else inner.strip()
        args = {}
        for arg in _ARG_RE.finditer(inner):
            key, value = arg.group(1), arg.group(2)
            try:
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                pass
            args[key] = value
        if not args and _SALVAGE:
            rest = inner[name_match.end():] if name_match else ""
            payload = _TAG_RE.sub("", rest).strip()
            if payload.startswith("(") and payload.endswith(")"):
                payload = payload[1:-1].strip()
            if payload:
                key = (param_order.get(name) or ["input"])[0]
                try:
                    payload = json.loads(payload)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
                args = {key: payload}
                salvaged.append(name)
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    text = _BOX_RE.sub("", reply)
    if THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]
    text = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
    if calls:
        dm = len(salvaged)
        sys.stderr.write("[api] tool-calls: %d total, %d strict, %d de-mangled [%s]%s\n"
                         % (len(calls), len(calls) - dm, dm, "CLEAN" if dm == 0 else "DE-MANGLED",
                            (" -> " + ", ".join(salvaged)) if dm else ""))
        sys.stderr.flush()
    return text.strip(), calls


def render_chat(messages, enable_thinking=False, reasoning_effort=None, tools=None, response_format=None):
    """Render the text-only subset of the official GLM-5.2 chat template."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    prompt = ["[gMASK]<sop>"]
    if response_format is not None:
        hint = response_format_hint(response_format)
        if hint:
            prompt.append(f"<|system|>{hint}")
    if enable_thinking:
        effort = "High" if reasoning_effort == "high" else "Max"
        prompt.append(f"<|system|>Reasoning Effort: {effort}")
    if tools:
        # AUTHORITATIVE GLM-5.2 tool-declaration block (byte-matches chat_template.jinja): the
        # `# Tools` + <tools></tools> XML structure is what the model was trained on. A made-up
        # preamble makes it hallucinate other frameworks' syntax (e.g. `end_action`).
        prompt.append("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the "
                      "user query.\n\nYou are provided with function signatures within <tools></tools> "
                      "XML tags:\n<tools>\n")
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            clean = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
            prompt.append(json.dumps(clean, ensure_ascii=False) + "\n")
        prompt.append("</tools>\n\nFor each function call, output the function name and arguments "
                      "within the following XML format:\n<tool_call>{function-name}"
                      "<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
                      "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>")
    prev_tool = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            prompt.append(f"<|system|>{content_text(message.get('content'), f'messages.{index}.content')}")
        elif role == "user":
            prompt.append(f"<|user|>{content_text(message.get('content'), f'messages.{index}.content')}")
        elif role == "assistant":
            # content may be null when the message is purely tool_calls
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content") if raw is not None else ""
            prompt.append(f"<|assistant|><think></think>{text.strip()}")
            for tc in (message.get("tool_calls") or []):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                prompt.append(BOX_START + (fn.get("name") or ""))
                for key, value in (args or {}).items():
                    prompt.append(f"<arg_key>{key}</arg_key><arg_value>"
                                  + (value if isinstance(value, str)
                                     else json.dumps(value, ensure_ascii=False)) + "</arg_value>")
                prompt.append(BOX_END)
        elif role == "tool":
            if not prev_tool:                       # one <|observation|> per consecutive tool run
                prompt.append("<|observation|>")
            prompt.append(TR_OPEN + content_text(message.get("content"), f"messages.{index}.content") + TR_CLOSE)
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
        prev_tool = (role == "tool")
    prompt.append("<|assistant|><think>" if enable_thinking else
                  "<|assistant|><think></think>")
    return "".join(prompt)


# ---- Qwen3.5 / Ornith tool calling -------------------------------------------------------
# Qwen3.5 uses a different tool-call format from GLM-5.2:
#   <tool_call>
#   <function=function_name>
#   <parameter=param_name>
#   param_value
#   </parameter>
#   </function>
#   </tool_call>
# Tool responses come back wrapped in <tool_response>...</tool_response> inside a user turn.
_QWEN_TC_RE = re.compile(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>",
                          re.DOTALL)
_QWEN_PARAM_RE = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def parse_tool_calls_qwen(reply, tools=None):
    """Return (content, tool_calls) for Qwen3.5 <function=>/<parameter=> format."""
    calls = []
    for match in _QWEN_TC_RE.finditer(reply):
        name = match.group(1).strip()
        body_text = match.group(2)
        args = {}
        for pmatch in _QWEN_PARAM_RE.finditer(body_text):
            key = pmatch.group(1).strip()
            value = pmatch.group(2).strip()
            try:
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                pass
            args[key] = value
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                       "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    text = _QWEN_TC_RE.sub("", reply)
    if THINK_CLOSE in text:
        text = text.split(THINK_CLOSE, 1)[1]
    text = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
    if calls:
        sys.stderr.write("[api] qwen tool-calls: %d\n" % len(calls))
        sys.stderr.flush()
    return text.strip(), calls


def render_chat_qwen(messages, enable_thinking=False, reasoning_effort=None, tools=None, response_format=None):
    """Render the Qwen3.5/Ornith <|im_start|>/<|im_end|> chat template (text-only subset)."""
    if not isinstance(messages, list) or not messages:
        raise APIError(400, "`messages` must be a non-empty array.", "messages")
    prompt = []
    if response_format is not None:
        hint = response_format_hint(response_format)
        if hint:
            prompt.append(f"<|im_start|>system\n{hint}<|im_end|>\n")
    first = messages[0] if messages else {}
    has_system_first = isinstance(first, dict) and first.get("role") in ("system", "developer")

    if tools:
        # Qwen3.5 tool declaration format matching chat_template.jinja
        tool_block = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            clean = {k: v for k, v in fn.items() if k not in ("defer_loading", "strict")}
            tool_block += "\n" + json.dumps(clean, ensure_ascii=False)
        tool_block += "\n</tools>"
        tool_block += ("\n\nIf you choose to call a function ONLY reply in the following format "
                       "with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
                       "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                       "<parameter=example_parameter_2>\nvalue_2\n</parameter>\n"
                       "</function>\n</tool_call>")
        if has_system_first:
            sys_content = content_text(messages[0].get("content"), "messages.0.content").strip()
            if sys_content:
                tool_block += "\n\n" + sys_content
        prompt.append(tool_block + "<|im_end|>\n")
        messages = messages[1:] if has_system_first else messages
    elif has_system_first:
        sys_content = content_text(messages[0].get("content"), "messages.0.content").strip()
        prompt.append(f"<|im_start|>system\n{sys_content}<|im_end|>\n")
        messages = messages[1:]

    prev_tool = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise APIError(400, "Each message must be an object.", f"messages.{index}")
        role = message.get("role")
        if role in ("system", "developer"):
            sys_content = content_text(message.get("content"), f"messages.{index}.content").strip()
            prompt.append(f"<|im_start|>system\n{sys_content}<|im_end|>\n")
        elif role == "user":
            text = content_text(message.get("content"), f"messages.{index}.content")
            prompt.append(f"<|im_start|>user\n{text}<|im_end|>\n")
        elif role == "assistant":
            raw = message.get("content")
            text = content_text(raw, f"messages.{index}.content").strip() if raw is not None else ""
            # Preserve reasoning_content if present, else strip any embedded <think> block
            reasoning = (message.get("reasoning_content") or "").strip()
            if not reasoning and THINK_CLOSE in text:
                parts = text.split(THINK_CLOSE, 1)
                reasoning = parts[0].replace(THINK_OPEN, "").strip()
                text = parts[1].lstrip("\n")
            think_block = f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "<think>\n\n</think>\n\n"
            prompt.append(f"<|im_start|>assistant\n{think_block}{text}")
            for tc in (message.get("tool_calls") or []):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                prompt.append("\n<tool_call>\n<function=" + (fn.get("name") or "") + ">\n")
                for key, value in (args or {}).items():
                    prompt.append(f"<parameter={key}>\n"
                                  + (value if isinstance(value, str)
                                     else json.dumps(value, ensure_ascii=False))
                                  + "\n</parameter>\n")
                prompt.append("</function>\n</tool_call>")
            prompt.append("<|im_end|>\n")
        elif role == "tool":
            if not prev_tool:
                prompt.append("<|im_start|>user")
            prompt.append("\n<tool_response>\n"
                          + content_text(message.get("content"), f"messages.{index}.content")
                          + "\n</tool_response>")
            next_role = messages[index + 1].get("role") if index + 1 < len(messages) else None
            if next_role != "tool":
                prompt.append("<|im_end|>\n")
        else:
            raise APIError(400, f"Unsupported message role: {role!r}.",
                           f"messages.{index}.role", "unsupported_role")
        prev_tool = (role == "tool")

    if enable_thinking:
        prompt.append("<|im_start|>assistant\n<think>\n")
    else:
        prompt.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(prompt)


def load_jinja_chat_template(model_dir):
    """Return the source of a model's `chat_template.jinja`, or None if absent.

    Qwen3.5/GLM checkpoints ship a HuggingFace-style Jinja chat template. When
    present (and jinja2 is installed) the server can render prompts with the
    model's own template instead of the built-in text-subset renderers, which is
    important for exact fidelity with agent harnesses such as Hermes that rely on
    the canonical formatting.
    """
    if not model_dir:
        return None
    try:
        path = Path(model_dir) / "chat_template.jinja"
        if path.is_file():
            return path.read_text()
    except OSError:
        return None
    return None


def render_chat_jinja(template_source, messages, enable_thinking=False,
                      reasoning_effort=None, tools=None, response_format=None):
    """Render a chat prompt using the model's own Jinja chat template.

    jinja2 is an optional dependency: it is imported lazily so the server stays
    dependency-free unless a Jinja template is actually configured. The variables
    exposed (messages, tools, add_generation_prompt, enable_thinking) mirror the
    HuggingFace `apply_chat_template` contract so upstream templates render
    unchanged.
    """
    try:
        from jinja2 import Environment
        from jinja2.exceptions import TemplateError
    except ImportError as exc:  # pragma: no cover - exercised only without jinja2
        raise APIError(500, "Jinja chat templates require the optional `jinja2` package. "
                       "Install it with: pip install jinja2",
                       None, "jinja2_missing", "server_error") from exc
    if not isinstance(messages, list):
        raise APIError(400, "`messages` must be an array.", "messages")
    env = Environment(trim_blocks=True, lstrip_blocks=True, autoescape=False)
    env.filters.setdefault("tojson", lambda value, **_: json.dumps(value))
    try:
        template = env.from_string(template_source)
        rendered = template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
        )
    except TemplateError as exc:
        raise APIError(400, f"Chat template rendering failed: {exc}", "messages",
                       "template_error") from exc
    return prompt_with_response_format(rendered, response_format)


def split_thinking(text):
    """Split model output into (reasoning_content, content) by stripping <think>...</think>."""
    if THINK_CLOSE in text:
        before, after = text.split(THINK_CLOSE, 1)
        reasoning = before.replace(THINK_OPEN, "").lstrip("\n")
        content = after.lstrip("\n")
        return reasoning, content
    # No closing tag: the model was told not to think, strip any stray open tag
    return "", text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")


def generation_options(body, limit):
    if body.get("n", 1) != 1:
        raise APIError(400, "Colibri currently supports `n=1` only.", "n", "unsupported_value")
    # `tools`/`functions` are handled by render_chat (declaration) + parse_tool_calls (output).
    if body.get("stop") is not None:
        raise APIError(400, "Custom stop sequences are not supported yet.", "stop", "unsupported_parameter")
    logprobs = body.get("logprobs")
    if logprobs is not None:
        if isinstance(logprobs, bool):
            logprobs = DEFAULT_LOGPROBS_COUNT if logprobs else None
        elif isinstance(logprobs, int) and logprobs >= 0:
            pass
        else:
            raise APIError(400, "`logprobs` must be a boolean or a non-negative integer.", "logprobs")
    if body.get("frequency_penalty", 0) or body.get("presence_penalty", 0):
        raise APIError(400, "Token penalties are not supported yet.", None, "unsupported_parameter")
    response_format = body.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        if not isinstance(response_format, dict):
            raise APIError(400, "`response_format` must be an object or null.", "response_format")
        fmt_type = response_format.get("type")
        if fmt_type not in ("text", "json_object", "json_schema"):
            raise APIError(400, "Only text, json_object, and json_schema response formats are supported.",
                           "response_format", "unsupported_parameter")

    maximum = body.get("max_completion_tokens")
    maximum_param = "max_completion_tokens"
    if maximum is None:
        maximum = body.get("max_tokens")
        maximum_param = "max_tokens"
    if maximum is None:
        maximum = min(256, limit)
    temperature = body.get("temperature")
    top_p = body.get("top_p")
    top_k = body.get("top_k")
    seed = body.get("seed")
    min_p = body.get("min_p")
    temperature = 0.7 if temperature is None else temperature
    top_p = 0.9 if top_p is None else top_p
    top_k = 0 if top_k is None else top_k
    seed = 0 if seed is None else seed
    min_p = 0.0 if min_p is None else min_p
    # The backend uses integer-valued sampling controls for `top_k` and `seed`,
    # while `temperature`, `top_p`, and `min_p` can be passed as floats.
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= limit:
        raise APIError(400, f"`{maximum_param}` must be an integer between 1 and {limit}.", maximum_param)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise APIError(400, "`temperature` must be between 0 and 2.", "temperature")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise APIError(400, "`top_p` must be greater than 0 and at most 1.", "top_p")
    if isinstance(min_p, bool) or not isinstance(min_p, (int, float)) or not 0 <= min_p <= 1:
        raise APIError(400, "`min_p` must be between 0 and 1.", "min_p")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise APIError(400, "`top_k` must be a non-negative integer.", "top_k")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise APIError(400, "`seed` must be a non-negative integer.", "seed")
    return maximum, float(temperature), float(top_p), top_k, seed, logprobs, float(min_p)


def ergo_generation_options(body, limit):
    if body.get("tools") or body.get("functions"):
        raise APIError(400, "Ergo does not support tools or functions.", "tools",
                       "unsupported_parameter")
    if body.get("logprobs") not in (None, False, 0):
        raise APIError(400, "Ergo does not expose log probabilities.", "logprobs",
                       "unsupported_parameter")
    response_format = body.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        raise APIError(400, "Ergo supports only the text response format.", "response_format",
                       "unsupported_parameter")
    greedy = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 0}
    normalized = dict(body)
    for name, default in greedy.items():
        value = body.get(name)
        if value is not None and value != default:
            raise APIError(400, f"Ergo supports greedy decoding only; `{name}` must be {default}.",
                           name, "unsupported_sampling")
        normalized[name] = default
    options = generation_options(normalized, limit)
    messages = body.get("messages")
    turns = ([message for message in messages
              if isinstance(message, dict)
              and message.get("role") not in ("system", "developer")]
             if isinstance(messages, list) else [])
    if len(turns) == 1 and turns[0].get("role") == "user":
        content = turns[0].get("content")
        if isinstance(content, str) and content.strip().casefold().strip(" \t\r\n.!?,") in {
                "hello", "hi", "hey"}:
            # Full-model greedy trace: the complete greeting is 8 tokens, but
            # EOS is not top-1; cap this standalone turn before it rambles.
            return (min(options[0], 8), *options[1:])
    return options



def read_engine_turn(stream, sentinel, on_bytes):
    pending = b""
    while True:
        byte = stream.read(1)
        if byte == b"":
            raise RuntimeError("colibri engine exited unexpectedly")
        pending += byte
        if pending.endswith(sentinel):
            data = pending[:-len(sentinel)]
            if data:
                on_bytes(data)
            break
        if len(pending) > len(sentinel):
            on_bytes(pending[:-len(sentinel)])
            pending = pending[-len(sentinel):]

    fields = stream.readline().decode("utf-8", "replace").strip().split()
    if len(fields) < 5 or fields[0] != "STAT":
        raise RuntimeError(f"invalid engine status: {' '.join(fields)}")
    return {
        "completion_tokens": int(fields[1]),
        "tokens_per_second": float(fields[2]),
        "cache_hit_percent": float(fields[3]),
        "rss_gb": float(fields[4]),
        "prompt_tokens": int(fields[5]) if len(fields) > 5 else 0,
        "length_limited": bool(int(fields[6])) if len(fields) > 6 else False,
    }


class Engine:
    def __init__(self, executable, model, cap=8, max_tokens=1024, env=None, kv_slots=1):
        child_env = dict(env or os.environ, SNAP=str(model), SERVE="1", NGEN=str(max_tokens),
                         KV_SLOTS=str(kv_slots))
        self.process = subprocess.Popen(
            [str(executable), "--model", str(model)], env=child_env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, bufsize=0,
        )
        self.lock = threading.Lock()
        self.kv_slots = kv_slots
        read_engine_turn(self.process.stdout, READY, lambda _: None)

    def generate(self, prompt, max_tokens, temperature, top_p, on_text, cache_slot=0, top_k=0, seed=0, min_p=0.0):
        if isinstance(cache_slot, bool) or not isinstance(cache_slot, int) or not 0 <= cache_slot < self.kv_slots:
            raise APIError(400, "Invalid cache slot.", "cache_slot")
        payload = prompt.encode("utf-8")
        if b"\0" in payload:
            raise APIError(400, "NUL bytes are not supported in prompts.", "messages")
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        def decode(data):
            text = decoder.decode(data)
            if text:
                on_text(text)

        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError("colibri engine is not running")
            header = (f"\x02PROMPT {len(payload)} {max_tokens} {temperature:.8g} "
                      f"{top_p:.8g} {cache_slot} {top_k} {seed} {min_p:.8g}\n").encode()
            self.process.stdin.write(header + payload + b"\n")
            self.process.stdin.flush()
            stats = read_engine_turn(self.process.stdout, END, decode)
            tail = decoder.decode(b"", final=True)
            if tail:
                on_text(tail)
            return stats

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()


class ErgoEngine:
    """Serialized token-ID adapter for the persistent EJWF-MXFP4 worker."""

    MAX_CONTEXT_LIMIT = 65536

    def __init__(self, executable, package, context_limit=65536,
                 max_output_tokens=1024, tokenizer=None, process_factory=None):
        if isinstance(context_limit, bool) or not isinstance(context_limit, int) or context_limit < 2:
            raise ValueError("context_limit must be an integer of at least 2")
        self.context_limit = min(context_limit, self.MAX_CONTEXT_LIMIT)
        if (isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int)
                or max_output_tokens < 1):
            raise ValueError("max_output_tokens must be a positive integer")
        self.max_output_tokens = max_output_tokens
        self.package = Path(package)
        if tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("ErgoEngine requires Transformers to load its local tokenizer") from exc
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.package), local_files_only=True, trust_remote_code=False)
        self.tokenizer = tokenizer
        try:
            generation_config = json.loads(
                (self.package / "generation_config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot load local generation_config.json: {exc}") from exc
        eos = generation_config.get("eos_token_id") if isinstance(generation_config, dict) else None
        if isinstance(eos, int) and not isinstance(eos, bool):
            eos = [eos]
        if (not isinstance(eos, list) or not eos
                or any(isinstance(token, bool) or not isinstance(token, int) or token < 0
                       for token in eos)
                or len(set(eos)) != len(eos)):
            raise RuntimeError("generation_config.json must contain one or more valid eos_token_id values")
        self.eos_ids = tuple(eos)
        self.lock = threading.Lock()
        self._closed = False
        self._failed = False
        factory = process_factory or subprocess.Popen
        try:
            self.process = factory(
                [str(executable), str(self.package), str(self.context_limit)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            ready = self._read_line("READY")
            fields = ready.split()
            if len(fields) != 3 or fields[0] != "READY":
                raise RuntimeError(f"invalid Ergo worker READY frame: {ready!r}")
            worker_context = self._protocol_uint(fields[1], "READY context_limit")
            self.vocab_size = self._protocol_uint(fields[2], "READY vocab_size")
            if worker_context != self.context_limit:
                raise RuntimeError(
                    f"Ergo worker context limit {worker_context} does not match requested {self.context_limit}")
            if self.vocab_size < 1:
                raise RuntimeError("Ergo worker reported an empty vocabulary")
            token_to_id = getattr(self.tokenizer, "convert_tokens_to_ids", None)
            self.reasoning_channel_start_id = token_to_id("<ctrl1>") if callable(token_to_id) else None
            self.reasoning_channel_end_id = token_to_id("<ctrl2>") if callable(token_to_id) else None
            if (isinstance(self.reasoning_channel_start_id, bool)
                    or not isinstance(self.reasoning_channel_start_id, int)
                    or not 0 <= self.reasoning_channel_start_id < self.vocab_size):
                self.reasoning_channel_start_id = None
            if (isinstance(self.reasoning_channel_end_id, bool)
                    or not isinstance(self.reasoning_channel_end_id, int)
                    or not 0 <= self.reasoning_channel_end_id < self.vocab_size):
                self.reasoning_channel_end_id = None
            if any(token >= self.vocab_size for token in self.eos_ids):
                raise RuntimeError("generation_config.json EOS token is outside the worker vocabulary")
        except Exception:
            process = getattr(self, "process", None)
            if process is not None:
                self._terminate_process(process)
            raise

    @staticmethod
    def _protocol_uint(value, field):
        if not value or not value.isascii() or not value.isdecimal():
            raise RuntimeError(f"invalid Ergo worker {field}: {value!r}")
        return int(value)

    def _read_line(self, frame_name):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Ergo worker exited while waiting for {frame_name}")
        try:
            text = line.decode("ascii")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"non-ASCII Ergo worker {frame_name} frame") from exc
        if not text.endswith("\n") or "\r" in text:
            raise RuntimeError(f"malformed Ergo worker {frame_name} line")
        return text[:-1]

    @staticmethod
    def _terminate_process(process):
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        except (OSError, ProcessLookupError):
            pass

    def prepare_chat(self, messages, enable_thinking=False, reasoning_effort=None):
        if not isinstance(messages, list) or not messages:
            raise APIError(400, "`messages` must be a non-empty array.", "messages")
        if not isinstance(enable_thinking, bool):
            raise APIError(400, "`enable_thinking` must be a boolean.", "enable_thinking")
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                raise APIError(400, "Each message must be an object with a string role.",
                               f"messages.{index}")
            if message["role"] not in ("system", "developer", "user", "assistant", "tool"):
                raise APIError(400, f"Unsupported Ergo chat role: {message['role']!r}.",
                               f"messages.{index}.role", "unsupported_role")
            content = message.get("content")
            if isinstance(content, str):
                if not content.strip():
                    raise APIError(400, "Message content must not be empty.", f"messages.{index}.content")
            elif isinstance(content, list):
                if not content or any(not isinstance(part, dict)
                                      or part.get("type") not in ("text", "input_text")
                                      or not isinstance(part.get("text"), str)
                                      for part in content):
                    raise APIError(400, "Ergo chat input supports text-only content; multimodal parts are unsupported.",
                                   f"messages.{index}.content", "unsupported_content_type")
                if not any(part["text"].strip() for part in content):
                    raise APIError(400, "Message content must not be empty.", f"messages.{index}.content")
            else:
                raise APIError(400, "Ergo chat messages require text content.", f"messages.{index}.content")
        try:
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
        except Exception as exc:
            raise APIError(400, f"Ergo chat template failed: {exc}", "messages", "template_error") from exc
        if isinstance(ids, Mapping):
            ids = ids.get("input_ids")
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if isinstance(ids, tuple):
            ids = list(ids)
        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], (list, tuple)):
            ids = list(ids[0])
        if not isinstance(ids, (list, tuple)) or not ids:
            raise APIError(400, "Ergo chat template produced an empty or invalid token sequence.", "messages")
        result = []
        for token in ids:
            if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
                raise APIError(400, "Ergo chat template produced a token ID outside the worker vocabulary.",
                               "messages", "invalid_token_id")
            result.append(token)
        return result

    def _check_process(self):
        if self._closed:
            raise RuntimeError("Ergo worker is closed")
        if self._failed or self.process.poll() is not None:
            raise RuntimeError("Ergo worker is not running")

    def _break_process(self):
        self._failed = True
        self._terminate_process(self.process)

    def _read_done(self, line, expected_count, last_token, max_tokens, cancel_sent,
                   prefill_frame_ns):
        fields = line.split()
        if len(fields) != 6 or fields[0] != "DONE":
            raise RuntimeError(f"invalid Ergo worker DONE frame: {line!r}")
        count, prefill_ns, total_ns = (self._protocol_uint(fields[i], "DONE numeric field")
                                       for i in (1, 2, 3))
        status = fields[4]
        ended_field = fields[5]
        if (count != expected_count or count < 1 or count > max_tokens
                or prefill_ns > total_ns or status not in ("ok", "cancelled")
                or ended_field not in ("0", "1") or prefill_frame_ns != prefill_ns):
            raise RuntimeError(f"inconsistent Ergo worker DONE frame: {line!r}")
        ended_on_eos = ended_field == "1"
        last_is_eos = last_token in self.eos_ids
        if ended_on_eos != last_is_eos or (status == "cancelled") != cancel_sent:
            raise RuntimeError(f"inconsistent Ergo worker DONE status: {line!r}")
        decode_ns = total_ns - prefill_ns
        return {
            "prompt_tokens": self._active_prompt_tokens,
            "completion_tokens": count,
            "length_limited": status == "ok" and count == max_tokens and not ended_on_eos,
            "cancelled": status == "cancelled",
            "prefill_boundary_ms": prefill_ns / 1_000_000,
            "engine_total_ms": total_ns / 1_000_000,
            "tokens_per_second": count * 1_000_000_000 / decode_ns if decode_ns else 0.0,
        }

    def generate(self, prompt_ids, max_tokens, on_text, cache_slot=0, cancel_requested=None,
                 progress_callback=None, on_reasoning=None):
        if (isinstance(cache_slot, bool) or not isinstance(cache_slot, int) or cache_slot != 0):
            raise APIError(400, "ErgoEngine supports cache_slot=0 only.", "cache_slot")
        if (isinstance(max_tokens, bool) or not isinstance(max_tokens, int)
                or not 1 <= max_tokens <= self.max_output_tokens):
            raise APIError(400, f"`max_tokens` must be an integer between 1 and {self.max_output_tokens}.",
                           "max_tokens")
        if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
            raise APIError(400, "Ergo prompt token IDs must be a non-empty sequence.", "messages")
        prompt = []
        for token in prompt_ids:
            if (isinstance(token, bool) or not isinstance(token, int)
                    or not 0 <= token < self.vocab_size):
                raise APIError(400, "Ergo prompt contains a token ID outside the worker vocabulary.",
                               "messages", "invalid_token_id")
            prompt.append(token)
        if len(prompt) + max_tokens > self.context_limit:
            raise APIError(400,
                           f"Prompt plus requested output exceeds the {self.context_limit}-token context limit.",
                           "max_tokens", "context_length_exceeded")
        if not callable(on_text):
            raise APIError(400, "on_text must be callable.")
        if on_reasoning is not None and not callable(on_reasoning):
            raise APIError(400, "on_reasoning must be callable.")
        if cancel_requested is not None and not callable(cancel_requested):
            raise APIError(400, "cancel_requested must be callable.")
        if progress_callback is not None and not callable(progress_callback):
            raise APIError(400, "progress_callback must be callable.")

        with self.lock:
            self._check_process()
            self._active_prompt_tokens = len(prompt)
            prompt_frame = struct.pack(f"<{len(prompt)}I", *prompt)
            eos_frame = struct.pack(f"<{len(self.eos_ids)}I", *self.eos_ids)
            try:
                self.process.stdin.write(
                    f"REQ {len(prompt)} {max_tokens} {len(self.eos_ids)}\n".encode("ascii")
                    + prompt_frame + eos_frame)
                self.process.stdin.flush()
                seen = []
                thinking_prompt = (
                    self.reasoning_channel_start_id is not None
                    and self.reasoning_channel_end_id is not None
                    and prompt[-1] == self.reasoning_channel_start_id)
                reasoning_boundary = None
                reasoning_state = {"decoded": "", "emitted": ""}
                content_state = {"decoded": "", "emitted": ""}
                reasoning_callback = on_reasoning or on_text
                cancel_sent = False
                callback_error = None
                completed = False
                prefill_frame_ns = None

                def flush_channel(state, token_ids, callback, final=False):
                    nonlocal callback_error, cancel_sent
                    if callback_error is not None:
                        return
                    visible_ids = [token_id for token_id in token_ids
                                   if token_id not in self.eos_ids]
                    decoded_now = self.tokenizer.decode(
                        visible_ids, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False)
                    if not isinstance(decoded_now, str):
                        raise RuntimeError("Ergo tokenizer decode did not return text")
                    stable = (len(decoded_now) if final else
                              self._common_prefix(state["decoded"], decoded_now))
                    if stable < len(state["emitted"]):
                        raise RuntimeError("Ergo tokenizer decode changed an already streamed prefix")
                    state["decoded"] = decoded_now
                    safe_end = stable if final else max(0, stable - 1)
                    if decoded_now.endswith("\ufffd"):
                        safe_end = min(safe_end, len(decoded_now) - 1)
                    chunk = decoded_now[len(state["emitted"]):safe_end]
                    if chunk:
                        try:
                            callback(chunk)
                            state["emitted"] += chunk
                        except Exception as exc:
                            callback_error = exc
                            cancel_sent = True

                while True:
                    line = self._read_line("TOKEN or DONE")
                    fields = line.split()
                    if fields and fields[0] == "PREFILL":
                        if len(fields) != 2 or prefill_frame_ns is not None or seen:
                            raise RuntimeError(f"invalid Ergo worker PREFILL frame: {line!r}")
                        prefill_frame_ns = self._protocol_uint(fields[1], "PREFILL duration_ns")
                        if progress_callback is not None:
                            try:
                                progress_callback(prefill_frame_ns / 1_000_000, 0)
                            except Exception as exc:
                                callback_error = exc
                                cancel_sent = True
                        continue
                    if fields and fields[0] == "DONE":
                        stats = self._read_done(line, len(seen), seen[-1] if seen else -1,
                                                max_tokens, cancel_sent, prefill_frame_ns)
                        completed = True
                        if thinking_prompt and reasoning_boundary is None:
                            flush_channel(reasoning_state, seen, reasoning_callback, final=True)
                        else:
                            content_ids = (seen[reasoning_boundary + 1:]
                                           if thinking_prompt and reasoning_boundary is not None
                                           else seen)
                            flush_channel(content_state, content_ids, on_text, final=True)
                        if callback_error is not None:
                            raise callback_error
                        return stats
                    if (len(fields) != 3 or fields[0] != "TOKEN"):
                        raise RuntimeError(f"invalid Ergo worker TOKEN frame: {line!r}")
                    if prefill_frame_ns is None:
                        raise RuntimeError("Ergo worker emitted TOKEN before PREFILL")
                    if seen and seen[-1] in self.eos_ids:
                        raise RuntimeError("Ergo worker emitted a token after EOS")
                    token = self._protocol_uint(fields[1], "TOKEN id")
                    index = self._protocol_uint(fields[2], "TOKEN index")
                    if index != len(seen) or token >= self.vocab_size or index >= max_tokens:
                        raise RuntimeError(f"invalid Ergo worker token sequence: {line!r}")
                    seen.append(token)
                    if thinking_prompt and reasoning_boundary is None:
                        if token == self.reasoning_channel_end_id:
                            reasoning_boundary = len(seen) - 1
                            flush_channel(reasoning_state, seen[:reasoning_boundary],
                                          reasoning_callback, final=True)
                        else:
                            flush_channel(reasoning_state, seen, reasoning_callback)
                    else:
                        content_ids = (seen[reasoning_boundary + 1:]
                                       if thinking_prompt and reasoning_boundary is not None
                                       else seen)
                        flush_channel(content_state, content_ids, on_text)
                    if not cancel_sent and progress_callback is not None:
                        try:
                            progress_callback(prefill_frame_ns / 1_000_000, len(seen))
                        except Exception as exc:
                            callback_error = exc
                            cancel_sent = True
                    if not cancel_sent and cancel_requested is not None:
                        try:
                            cancel_sent = bool(cancel_requested())
                        except Exception as exc:
                            callback_error = exc
                            cancel_sent = True
                    self.process.stdin.write(b"CANCEL\n" if cancel_sent else b"CONTINUE\n")
                    self.process.stdin.flush()
            except Exception as exc:
                if completed or (callback_error is not None and exc is callback_error):
                    raise
                self._break_process()
                raise

    @staticmethod
    def _common_prefix(left, right):
        end = min(len(left), len(right))
        index = 0
        while index < end and left[index] == right[index]:
            index += 1
        return index

    def close(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self.process.stdin and not self.process.stdin.closed:
                    self.process.stdin.close()
                if self.process.poll() is None:
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait(timeout=5)
                if self.process.stdout and not self.process.stdout.closed:
                    self.process.stdout.close()
            except (OSError, ProcessLookupError):
                self._terminate_process(self.process)


def default_sessions_db():
    return Path.home() / ".local" / "state" / "colibri" / "sessions.sqlite3"


class SessionStore:
    MAX_MESSAGES = 500
    MAX_TEXT_CHARS = 1 << 20

    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            database_path = Path(self.path).expanduser()
            database_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(database_path.parent, 0o700)
            self.path = str(database_path)
        self.lock = threading.Lock()
        self.connection = sqlite3.connect(self.path, timeout=5, check_same_thread=False)
        self.connection.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            self.connection.execute("PRAGMA journal_mode = WAL")
            os.chmod(self.path, 0o600)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, messages TEXT NOT NULL)")
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(sessions)")}
        generation_columns = {
            "generation_status": "TEXT NOT NULL DEFAULT 'idle'",
            "generation_content": "TEXT NOT NULL DEFAULT ''",
            "generation_reasoning": "TEXT NOT NULL DEFAULT ''",
            "generation_metrics": "TEXT NOT NULL DEFAULT '{}'",
            "generation_finish_reason": "TEXT",
            "generation_updated_at": "REAL NOT NULL DEFAULT 0",
            "generation_id": "TEXT NOT NULL DEFAULT ''",
        }
        for name, definition in generation_columns.items():
            if name not in columns:
                self.connection.execute(f"ALTER TABLE sessions ADD COLUMN {name} {definition}")
        now = time.time()
        self.connection.execute(
            "UPDATE sessions SET generation_status = 'interrupted', generation_updated_at = ? "
            "WHERE generation_status = 'running'", (now,))
        self.connection.execute(
            "UPDATE sessions SET generation_updated_at = ? WHERE generation_updated_at = 0", (now,))
        self.connection.commit()

    @classmethod
    def validate_messages(cls, messages):
        if not isinstance(messages, list) or len(messages) > cls.MAX_MESSAGES:
            raise APIError(400, f"`messages` must be an array of at most {cls.MAX_MESSAGES} items.",
                           "messages", "invalid_messages")
        cleaned = []
        total_chars = 0
        for index, message in enumerate(messages):
            param = f"messages.{index}"
            if not isinstance(message, dict):
                raise APIError(400, "Each message must be an object.", param, "invalid_messages")
            message_id = message.get("id")
            role = message.get("role")
            content = message.get("content")
            reasoning = message.get("reasoningContent", message.get("reasoning_content"))
            if not isinstance(message_id, str) or not message_id or len(message_id) > 128:
                raise APIError(400, "Message `id` must be a non-empty string of at most 128 characters.",
                               f"{param}.id", "invalid_messages")
            if role not in ("user", "assistant", "system"):
                raise APIError(400, "Message `role` must be user, assistant, or system.",
                               f"{param}.role", "invalid_messages")
            if not isinstance(content, str) or len(content) > cls.MAX_TEXT_CHARS:
                raise APIError(400, "Message `content` must be a string within the size limit.",
                               f"{param}.content", "invalid_messages")
            if "reasoningContent" in message and (not isinstance(reasoning, str)
                                                    or len(reasoning) > cls.MAX_TEXT_CHARS):
                raise APIError(400, "Message `reasoningContent` must be a string within the size limit.",
                               f"{param}.reasoningContent", "invalid_messages")
            total_chars += len(message_id) + len(content) + (len(reasoning) if reasoning else 0)
            if total_chars > MAX_BODY:
                raise APIError(400, "Transcript exceeds the total size limit.", "messages",
                               "invalid_messages")
            preserved = {"id": message_id, "role": role, "content": content}
            if reasoning is not None:
                preserved["reasoningContent"] = reasoning
            cleaned.append(preserved)
        return cleaned

    def create(self):
        session_id = str(uuid.uuid4())
        now = time.time()
        with self.lock:
            self.connection.execute(
                "INSERT INTO sessions (id, messages, generation_updated_at) VALUES (?, '[]', ?)",
                (session_id, now))
            self.connection.commit()
        return self.get(session_id)

    def get(self, session_id):
        with self.lock:
            row = self.connection.execute(
                "SELECT messages, generation_status, generation_content, generation_reasoning, "
                "generation_metrics, generation_finish_reason, generation_updated_at, generation_id "
                "FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        messages = json.loads(row[0])
        content, reasoning = row[2], row[3]
        if content or reasoning:
            candidate = {"id": "generation-" + (row[7] or session_id), "role": "assistant",
                         "content": content}
            if reasoning:
                candidate["reasoningContent"] = reasoning
            if (messages and messages[-1].get("role") == "assistant"
                    and content.startswith(messages[-1].get("content", ""))
                    and reasoning.startswith(messages[-1].get("reasoningContent", ""))):
                messages[-1] = {**messages[-1], "content": content}
                if reasoning:
                    messages[-1]["reasoningContent"] = reasoning
                else:
                    messages[-1].pop("reasoningContent", None)
            else:
                messages.append(candidate)
        return {"id": session_id, "messages": messages, "generation": {
            "status": row[1], "metrics": json.loads(row[4]),
            "finish_reason": row[5], "updated_at": row[6]}}

    def replace(self, session_id, messages):
        cleaned = self.validate_messages(messages)
        serialized = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            row = self.connection.execute(
                "SELECT generation_status FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                return False
            if row[0] == "running":
                raise APIError(409, "Cannot replace or clear a session while generation is running.",
                               "session_id", "generation_in_progress")
            if cleaned:
                cursor = self.connection.execute("UPDATE sessions SET messages = ? WHERE id = ?",
                                                 (serialized, session_id))
            else:
                cursor = self.connection.execute(
                    "UPDATE sessions SET messages = ?, generation_status = 'idle', "
                    "generation_content = '', generation_reasoning = '', generation_metrics = '{}', "
                    "generation_finish_reason = NULL, generation_id = '', generation_updated_at = ? "
                    "WHERE id = ?", (serialized, time.time(), session_id))
            self.connection.commit()
        return cursor.rowcount != 0

    def begin_generation(self, session_id, request_messages):
        existing = self.get(session_id)
        if existing is None:
            return False
        incoming = []
        for item in request_messages if isinstance(request_messages, list) else []:
            if not isinstance(item, dict) or item.get("role") not in ("user", "assistant", "system"):
                continue
            content = item.get("content")
            if not isinstance(content, str):
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content
                                      if isinstance(part, dict) and isinstance(part.get("text"), str))
                else:
                    continue
            message = {"id": item.get("id") if isinstance(item.get("id"), str)
                       and item.get("id") else str(uuid.uuid4()),
                       "role": item["role"], "content": content}
            reasoning = item.get("reasoningContent", item.get("reasoning_content"))
            if isinstance(reasoning, str):
                message["reasoningContent"] = reasoning
            incoming.append(message)
        current = existing["messages"]
        def same_message(left, right):
            return (left.get("role"), left.get("content"), left.get("reasoningContent", "")) == (
                right.get("role"), right.get("content"), right.get("reasoningContent", ""))

        # The browser may have already debounced its empty assistant placeholder to the DB.
        # The OpenAI request intentionally contains only the prompt history, so ignore that
        # trailing placeholder when matching the request against the stored transcript.
        current_prefix = current
        keep_placeholder = False
        if (current and current[-1].get("role") == "assistant"
                and not current[-1].get("content")
                and not current[-1].get("reasoningContent")):
            current_prefix = current[:-1]
            keep_placeholder = (len(incoming) == len(current_prefix)
                                and all(same_message(a, b)
                                        for a, b in zip(current_prefix, incoming)))
        if (len(current_prefix) <= len(incoming)
                and all(same_message(a, b)
                        for a, b in zip(current_prefix, incoming[:len(current_prefix)]))):
            merged = (current if keep_placeholder else
                      current_prefix + incoming[len(current_prefix):])
        else:
            overlap = 0
            for count in range(min(len(current), len(incoming)), 0, -1):
                if all(same_message(a, b)
                       for a, b in zip(current[-count:], incoming[:count])):
                    overlap = count
                    break
            merged = current + incoming[overlap:]
        now = time.time()
        generation_id = str(uuid.uuid4())
        if (not merged or merged[-1].get("role") != "assistant"
                or merged[-1].get("content") or merged[-1].get("reasoningContent")):
            merged.append({"id": "generation-" + generation_id,
                           "role": "assistant", "content": ""})
        cleaned = self.validate_messages(merged)
        serialized = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            cursor = self.connection.execute(
                "UPDATE sessions SET messages = ?, generation_status = 'running', "
                "generation_content = '', generation_reasoning = '', generation_metrics = '{}', "
                "generation_finish_reason = NULL, generation_updated_at = ?, generation_id = ? "
                "WHERE id = ?", (serialized, now, generation_id, session_id))
            self.connection.commit()
        return cursor.rowcount != 0

    def update_generation(self, session_id, status, content, reasoning, metrics, finish_reason=None):
        if status not in ("running", "completed", "cancelled", "interrupted"):
            raise ValueError("invalid generation status")
        serialized_metrics = json.dumps(metrics, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            cursor = self.connection.execute(
                "UPDATE sessions SET generation_status = ?, generation_content = ?, "
                "generation_reasoning = ?, generation_metrics = ?, generation_finish_reason = ?, "
                "generation_updated_at = ? WHERE id = ?",
                (status, content, reasoning, serialized_metrics, finish_reason, time.time(), session_id))
            self.connection.commit()
        return cursor.rowcount != 0

    def close(self):
        with self.lock:
            self.connection.close()


def model_object(model_id, created):
    return {"id": model_id, "object": "model", "created": created, "owned_by": "colibri"}


class APIServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, model_id, api_key=None, max_tokens=1024,
                 cors_origins=DEFAULT_CORS_ORIGINS, max_queue=8, queue_timeout=300,
                 kv_slots=1, model_family="glm", chat_template=None, context_window=None,
                 sessions_db=":memory:"):
        super().__init__(address, APIHandler)
        self.engine = engine
        self.model_id = model_id
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.scheduler = GenerationScheduler(max_queue, queue_timeout)
        self.kv_slots = kv_slots
        self.cors_origins = tuple(cors_origins)
        self.created = int(time.time())
        self.model_family = model_family
        self.chat_template = chat_template
        self.context_window = context_window
        self.sessions = SessionStore(sessions_db)
        self._session_cancellation_lock = threading.Lock()
        self._session_cancellation_events = {}
        self.max_output_tokens = getattr(engine, "max_output_tokens", max_tokens)
        self.capabilities = ({"greedy_only": True, "sampling_supported": False}
                             if model_family == "ergo" else
                             {"greedy_only": False, "sampling_supported": True})

    def register_session_cancellation(self, session_id):
        event = threading.Event()
        with self._session_cancellation_lock:
            self._session_cancellation_events[session_id] = event
        return event

    def request_session_cancellation(self, session_id):
        with self._session_cancellation_lock:
            event = self._session_cancellation_events.get(session_id)
        if event is None:
            return False
        event.set()
        return True

    def unregister_session_cancellation(self, session_id, event):
        with self._session_cancellation_lock:
            if self._session_cancellation_events.get(session_id) is event:
                self._session_cancellation_events.pop(session_id, None)

    def server_close(self):
        super().server_close()
        self.sessions.close()


class APIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "colibri"

    def log_message(self, fmt, *args):
        sys.stderr.write("[api] %s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, status, body, request_id=None, headers=None):
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if request_id:
            self.send_header("x-request-id", request_id)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(data)

    def send_cors_headers(self):
        origin = self.headers.get("Origin")
        if not origin or ("*" not in self.server.cors_origins and origin not in self.server.cors_origins):
            return
        safe_origin = "".join(c for c in origin if c.isprintable() and c not in "\r\n\0")
        exact_origin = origin in self.server.cors_origins
        self.send_header("Access-Control-Allow-Origin", safe_origin if exact_origin else "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Expose-Headers",
                         "x-request-id, x-colibri-queue-wait-ms, Retry-After")
        self.send_header("Access-Control-Max-Age", "600")
        if exact_origin:
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")

    @staticmethod
    def session_cookie(session_id):
        return {"Set-Cookie": f"colibri_session={session_id}; Max-Age=31536000; "
                "HttpOnly; SameSite=Lax; Path=/v1"}

    def cookie_session_id(self):
        matches = []
        for item in self.headers.get("Cookie", "").split(";"):
            name, separator, value = item.strip().partition("=")
            if separator and name == "colibri_session":
                matches.append(value)
        if len(matches) != 1:
            return None
        try:
            session_id = str(uuid.UUID(matches[0]))
        except (ValueError, AttributeError):
            return None
        if matches[0] != session_id or self.server.sessions.get(session_id) is None:
            return None
        return session_id

    def require_auth(self):
        if self.server.api_key and self.headers.get("Authorization") != f"Bearer {self.server.api_key}":
            raise APIError(401, "Invalid or missing API key.", None, "invalid_api_key",
                           "authentication_error")

    @staticmethod
    def session_id_from_path(path):
        raw_id = path.removeprefix("/v1/sessions/")
        try:
            session_id = str(uuid.UUID(raw_id))
        except (ValueError, AttributeError):
            raise APIError(400, "Session ID must be a UUID.", "session_id", "invalid_session_id")
        if raw_id != session_id:
            raise APIError(400, "Session ID must be a canonical UUID.",
                           "session_id", "invalid_session_id")
        return session_id

    def read_json(self, allow_empty=False):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise APIError(400, "Invalid Content-Length header.")
        if length == 0 and allow_empty:
            return {}
        if length < 1 or length > MAX_BODY:
            raise APIError(400, f"Request body must be between 1 and {MAX_BODY} bytes.")
        try:
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise APIError(400, "Request body must be valid JSON.")
        if not isinstance(body, dict):
            raise APIError(400, "Request body must be a JSON object.")
        return body

    def check_model(self, body):
        model = body.get("model")
        if model != self.server.model_id:
            raise APIError(404, f"The model `{model}` does not exist.", "model", "model_not_found")

    def do_GET(self):
        request_id = "req_" + uuid.uuid4().hex
        try:
            path = urlsplit(self.path).path
            if path == "/health":
                self.send_json(200, {"status": "ok", "scheduler": self.server.scheduler.snapshot(),
                                     "kv_slots": self.server.kv_slots,
                                     "model_family": self.server.model_family,
                                     "context_window": self.server.context_window,
                                     "max_output_tokens": self.server.max_output_tokens,
                                     "capabilities": self.server.capabilities}, request_id)
                return
            self.require_auth()
            if path.startswith("/v1/sessions/"):
                session_id = self.session_id_from_path(path)
                session = self.server.sessions.get(session_id)
                if session is None:
                    raise APIError(404, "Session not found.", "session_id", "session_not_found")
                self.send_json(200, session, request_id, self.session_cookie(session_id))
            elif path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [model_object(
                    self.server.model_id, self.server.created)]}, request_id)
            elif path.startswith("/v1/models/") and unquote(path[11:]) == self.server.model_id:
                self.send_json(200, model_object(self.server.model_id, self.server.created), request_id)
            else:
                raise APIError(404, "Not found.", None, "not_found")
        except APIError as error:
            self.send_json(error.status, error_object(error), request_id, error.headers)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.send_cors_headers()
        self.end_headers()

    def do_POST(self):
        request_id = "req_" + uuid.uuid4().hex
        try:
            self.require_auth()
            path = urlsplit(self.path).path
            body = self.read_json(allow_empty=path == "/v1/sessions")
            if path == "/v1/sessions":
                session = self.server.sessions.create()
                self.send_json(201, session, request_id, self.session_cookie(session["id"]))
                return
            if path.startswith("/v1/sessions/") and path.endswith("/cancel"):
                session_id = self.session_id_from_path(path[:-len("/cancel")].rstrip("/"))
                if self.cookie_session_id() != session_id:
                    raise APIError(403, "Session cookie does not match the requested session.",
                                   "session_id", "session_mismatch")
                session = self.server.sessions.get(session_id)
                if session is None:
                    raise APIError(404, "Session not found.", "session_id", "session_not_found")
                if not self.server.request_session_cancellation(session_id):
                    if session["generation"]["status"] in ("idle", "completed", "cancelled", "interrupted"):
                        self.send_json(200, session, request_id, self.session_cookie(session_id))
                        return
                    raise APIError(409, "No active generation can be cancelled yet.",
                                   "session_id", "generation_not_active")
                self.send_json(202, {"id": session_id, "generation": {
                    "status": "cancelling", "metrics": session["generation"]["metrics"],
                    "finish_reason": None,
                    "updated_at": time.time()}}, request_id, self.session_cookie(session_id))
                return
            if path.startswith("/v1/sessions/"):
                session_id = self.session_id_from_path(path)
                messages = body.get("messages")
                if not self.server.sessions.replace(session_id, messages):
                    raise APIError(404, "Session not found.", "session_id", "session_not_found")
                self.send_json(200, self.server.sessions.get(session_id), request_id,
                               self.session_cookie(session_id))
                return
            if path == "/v1/embeddings":
                self.embeddings(body, request_id)
                return
            self.check_model(body)
            if path == "/v1/chat/completions":
                self.chat_completion(body, request_id)
            elif path == "/v1/completions":
                self.completion(body, request_id)
            else:
                raise APIError(404, "Not found.", None, "not_found")
        except APIError as error:
            self.send_json(error.status, error_object(error), request_id, error.headers)
        except ClientCancelled:
            pass
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self.log_error("request failed: %s", error)
            api_error = APIError(500, "The colibri engine failed to process the request.",
                                 None, "engine_error", "server_error")
            try:
                self.send_json(500, error_object(api_error), request_id)
            except OSError:
                pass

    def generation(self, body, prompt, request_id, chat, enable_thinking=False,
                   prompt_encoding_ms=0.0, request_started=None):
        is_ergo = self.server.model_family == "ergo"
        if is_ergo and not chat:
            raise APIError(400, "Ergo supports chat completions only; `/v1/completions` is unsupported.",
                           "prompt", "unsupported_endpoint")
        options = (ergo_generation_options(body, self.server.max_tokens) if is_ergo else
                   generation_options(body, self.server.max_tokens))
        maximum, temperature, top_p, top_k, seed, logprobs, min_p = options
        if is_ergo and len(prompt) + maximum > self.server.context_window:
            raise APIError(400,
                           f"Prompt plus requested output exceeds the {self.server.context_window}-token context limit.",
                           "max_completion_tokens", "context_length_exceeded")
        response_format = body.get("response_format")
        tools = (body.get("tools") or body.get("functions") or None) if chat else None
        # colibri-specific extension: select a per-request KV-cache slot for continued generation.
        cache_slot = body.get("cache_slot", 0)
        if isinstance(cache_slot, bool) or not isinstance(cache_slot, int) or not 0 <= cache_slot < self.server.kv_slots:
            raise APIError(400, f"`cache_slot` must be an integer between 0 and {self.server.kv_slots - 1}.",
                           "cache_slot")
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise APIError(400, "`stream` must be a boolean.", "stream")
        stream_options = body.get("stream_options") if stream else None
        if stream and stream_options is not None and not isinstance(stream_options, dict):
            raise APIError(400, "`stream_options` must be an object.", "stream_options")
        include_usage = bool((stream_options or {}).get("include_usage"))
        object_name = "chat.completion" if chat else "text_completion"
        id_prefix = "chatcmpl-" if chat else "cmpl-"
        completion_id = id_prefix + uuid.uuid4().hex
        created = int(time.time())
        request_started = time.monotonic() if request_started is None else request_started
        first_visible_at = [None]
        session_id = self.cookie_session_id() if chat else None
        session_content = [""]
        session_reasoning = [""]
        session_metrics = [{}]
        session_cancel_event = [None]
        queue_wait_value = [0.0]
        is_qwen = self.server.model_family == "qwen35"
        _parse_tools = parse_tool_calls_qwen if is_qwen else parse_tool_calls
        # Determine the tool-call start marker for streaming suppression
        tc_start_marker = "<tool_call>" if is_qwen else BOX_START

        def mark_first_visible():
            if first_visible_at[0] is None:
                first_visible_at[0] = time.monotonic()

        def partial_usage(prefill_ms=None, completion_tokens=0):
            prompt_tokens = len(prompt) if is_ergo else 0
            usage = {"prompt_tokens": prompt_tokens,
                     "completion_tokens": completion_tokens,
                     "total_tokens": prompt_tokens + completion_tokens}
            if is_ergo:
                usage.update({
                    "context_window": self.server.context_window,
                    "context_used_tokens": prompt_tokens + completion_tokens,
                    "queue_wait_ms": queue_wait_value[0] * 1000,
                    "prompt_encoding_ms": prompt_encoding_ms,
                    "ttft_ms": ((first_visible_at[0] - request_started) * 1000
                                if first_visible_at[0] is not None else None),
                    "prefill_boundary_ms": prefill_ms,
                    "prefill_timing_kind": "prefill_boundary_not_kernel_only",
                    "engine_total_ms": None,
                    "decode_stream_ms": None,
                    "tokens_per_second": None,
                })
            return usage

        def persist_session(status="running", finish_reason=None):
            if session_id:
                self.server.sessions.update_generation(
                    session_id, status, session_content[0], session_reasoning[0],
                    session_metrics[0], finish_reason)
                if status != "running" and session_cancel_event[0] is not None:
                    self.server.unregister_session_cancellation(session_id, session_cancel_event[0])
                    session_cancel_event[0] = None

        def progress_update(prefill_ms, completed_tokens):
            metrics = partial_usage(prefill_ms, completed_tokens)
            session_metrics[0] = metrics
            persist_session()
            if stream and include_usage:
                event([], metrics)

        def save_content(text):
            if session_id and text:
                session_content[0] += text
                persist_session()

        def save_reasoning(text):
            if session_id and text:
                session_reasoning[0] += text
                persist_session()

        def run_engine(on_text, streamed=False, on_reasoning=None):
            try:
                if is_ergo:
                    return self.server.engine.generate(
                        prompt, maximum, on_text, cache_slot=0,
                        cancel_requested=(
                            (lambda: session_cancel_event[0] is not None
                             and session_cancel_event[0].is_set())
                            if streamed and session_id else
                            self.client_disconnected if streamed else None),
                        progress_callback=progress_update,
                        **({"on_reasoning": on_reasoning} if on_reasoning is not None else {}))
                return self.server.engine.generate(
                    prompt, maximum, temperature, top_p, on_text, cache_slot,
                    top_k=top_k, seed=seed, min_p=min_p)
            except Exception:
                persist_session("interrupted")
                raise

        def add_ergo_stats(stats, queue_wait):
            if not is_ergo:
                return
            prefill_ms = stats["prefill_boundary_ms"]
            engine_total_ms = stats["engine_total_ms"]
            stats.update({
                "context_window": self.server.context_window,
                "context_used_tokens": stats["prompt_tokens"] + stats["completion_tokens"],
                "queue_wait_ms": queue_wait * 1000,
                "prompt_encoding_ms": prompt_encoding_ms,
                "ttft_ms": ((first_visible_at[0] - request_started) * 1000
                            if first_visible_at[0] is not None else None),
                "prefill_timing_kind": "prefill_boundary_not_kernel_only",
                "decode_stream_ms": max(0.0, engine_total_ms - prefill_ms),
            })

        with self.server.scheduler.admit(None if session_id else self.client_disconnected) as queue_wait:
            queue_wait_value[0] = queue_wait
            if session_id:
                if not self.server.sessions.begin_generation(session_id, body.get("messages")):
                    session_id = None
                else:
                    session_metrics[0] = partial_usage()
                    if is_ergo and stream:
                        session_cancel_event[0] = self.server.register_session_cancellation(session_id)
                    persist_session()
            queue_headers = {"x-colibri-queue-wait-ms": str(round(queue_wait * 1000))}
            if not stream:
                output = []
                reasoning_output = []
                def collect_output(text):
                    if text:
                        mark_first_visible()
                    output.append(text)
                    if session_id:
                        if is_ergo:
                            session_content[0] = "".join(output)
                        else:
                            reasoning_part, content_part = split_thinking("".join(output))
                            session_content[0] = content_part
                            session_reasoning[0] = reasoning_part
                        persist_session()
                def collect_reasoning(text):
                    if text:
                        mark_first_visible()
                        reasoning_output.append(text)
                        save_reasoning(text)
                stats = run_engine(collect_output,
                    on_reasoning=(collect_reasoning if is_ergo and enable_thinking else None))
                add_ergo_stats(stats, queue_wait)
                text = "".join(output)
                reasoning = ("".join(reasoning_output) if is_ergo else "")
                length_finish = ("cancelled" if stats.get("cancelled") else
                                 "length" if stats["length_limited"] else "stop")
                choice_logprobs = build_logprobs(text, logprobs) if logprobs else None
                if chat and tools:
                    content, calls = _parse_tools(text, tools)
                    message = {"role": "assistant", "content": content or None, "refusal": None}
                    if calls:
                        message["tool_calls"] = calls
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    finish = "tool_calls" if calls else length_finish
                    choice = {"index": 0, "message": message, "logprobs": choice_logprobs,
                              "finish_reason": finish}
                elif chat:
                    if is_ergo:
                        content = text
                    else:
                        reasoning, content = split_thinking(text)
                    message = {"role": "assistant", "content": content, "refusal": None}
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    choice = {"index": 0, "message": message, "logprobs": choice_logprobs,
                              "finish_reason": length_finish}
                    finish = length_finish
                else:
                    choice = {"index": 0, "text": text, "logprobs": choice_logprobs,
                              "finish_reason": length_finish}
                    finish = length_finish
                if chat and session_id:
                    session_content[0] = content or ""
                    session_reasoning[0] = reasoning if not tools else ""
                    session_metrics[0] = self.usage(stats)
                    persist_session("cancelled" if finish == "cancelled" else "completed", finish)
                self.send_json(200, {"id": completion_id, "object": object_name, "created": created,
                    "model": self.server.model_id, "choices": [choice], "usage": self.usage(stats)},
                    request_id, queue_headers)
                return

            stream_object = "chat.completion.chunk" if chat else object_name
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("x-request-id", request_id)
            for name, value in queue_headers.items(): self.send_header(name, value)
            self.send_cors_headers()
            self.end_headers()
            connected = True
            # Keep the SSE connection alive during cold prefill without fabricating
            # assistant content or reasoning deltas.
            ka_lock = threading.Lock()
            last_write = [time.time()]
            ka_stop = threading.Event()
            KA_GAP = 10.0
            dbg_echo = os.environ.get("COLI_DEBUG", "0") == "1"   # tee decoded tokens to stderr

            def event(choices, usage_marker=False):
                nonlocal connected
                if not connected:
                    return
                event_body = {"id": completion_id, "object": stream_object, "created": created,
                              "model": self.server.model_id, "choices": choices}
                if include_usage:
                    event_body["usage"] = None if not usage_marker else usage_marker
                data = json.dumps(event_body, ensure_ascii=False, separators=(",", ":"))
                with ka_lock:
                    try:
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                        last_write[0] = time.time()
                    except OSError:
                        connected = False

            def _keepalive():
                nonlocal connected
                while not ka_stop.wait(1.0):
                    if not connected:
                        return
                    if time.time() - last_write[0] >= KA_GAP:
                        with ka_lock:
                            try:
                                self.wfile.write(b": keep-alive\n\n")
                                self.wfile.flush()
                                last_write[0] = time.time()
                            except OSError:
                                connected = False
                                return

            if chat:
                event([{"index": 0, "delta": {"role": "assistant", "content": ""},
                        "logprobs": None, "finish_reason": None}])

            def emit_content(text):
                if text:
                    mark_first_visible()
                    save_content(text)
                choice = ({"index": 0, "delta": {"content": text}, "logprobs": None,
                           "finish_reason": None} if chat else
                          {"index": 0, "text": text, "logprobs": None, "finish_reason": None})
                event([choice])

            def emit_reasoning(text):
                if text:
                    mark_first_visible()
                    save_reasoning(text)
                event([{"index": 0, "delta": {"reasoning_content": text},
                        "logprobs": None, "finish_reason": None}])

            ka_thread = threading.Thread(target=_keepalive, daemon=True)
            ka_thread.start()
            if chat and tools:
                # Suppress tool-call markers from the streamed content and parse the authoritative
                # calls from the FULL reply after generation. Hold back a marker-length tail so a
                # <tool_call> split across engine chunks is still caught.
                sp = {"buf": "", "tool": False}
                hold = len(tc_start_marker) - 1
                raw = []
                def emit_tools(chunk):
                    raw.append(chunk)
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()
                    if sp["tool"]:
                        return
                    sp["buf"] += chunk
                    cut = sp["buf"].find(tc_start_marker)
                    if cut >= 0:
                        if cut:
                            emit_content(sp["buf"][:cut])
                        sp["buf"] = ""
                        sp["tool"] = True
                        return
                    flush = max(0, len(sp["buf"]) - hold)
                    if flush:
                        emit_content(sp["buf"][:flush])
                        sp["buf"] = sp["buf"][flush:]
                stats = run_engine(emit_tools, streamed=True,
                                   on_reasoning=(emit_reasoning if is_ergo and enable_thinking else None))
                if not sp["tool"] and sp["buf"]:
                    emit_content(sp["buf"])             # no tool call happened: flush held tail
                _content, calls = _parse_tools("".join(raw), tools)
                for i, tc in enumerate(calls):
                    event([{"index": 0, "delta": {"tool_calls": [{"index": i, "id": tc["id"],
                             "type": "function", "function": {"name": tc["function"]["name"],
                             "arguments": tc["function"]["arguments"]}}]},
                            "logprobs": None, "finish_reason": None}])
                finish = "tool_calls" if calls else ("cancelled" if stats.get("cancelled") else
                        ("length" if stats["length_limited"] else "stop"))
            elif chat and is_ergo:
                stats = run_engine(emit_content, streamed=True,
                                   on_reasoning=(emit_reasoning if enable_thinking else None))
                finish = ("cancelled" if stats.get("cancelled") else
                          "length" if stats["length_limited"] else "stop")
            elif chat and enable_thinking:
                # Other model families expose their thinking channel as literal <think> tags.
                ts = {"in_think": False, "seen_close": False, "buf": ""}
                hold = max(len(THINK_OPEN), len(THINK_CLOSE)) - 1
                raw = []
                def emit_thinking(chunk):
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()
                    raw.append(chunk)
                    ts["buf"] += chunk
                    while True:
                        if ts["seen_close"]:
                            # Past the thinking block: emit as content
                            emit_content(ts["buf"])
                            ts["buf"] = ""
                            break
                        if not ts["in_think"]:
                            idx = ts["buf"].find(THINK_OPEN)
                            if idx >= 0:
                                # Emit text before <think> as content, enter reasoning mode
                                if idx:
                                    emit_content(ts["buf"][:idx])
                                ts["buf"] = ts["buf"][idx + len(THINK_OPEN):]
                                ts["in_think"] = True
                                continue
                            # No <think> yet: hold back enough to catch a split tag
                            flush = max(0, len(ts["buf"]) - hold)
                            if flush:
                                emit_content(ts["buf"][:flush])
                                ts["buf"] = ts["buf"][flush:]
                            break
                        else:
                            idx = ts["buf"].find(THINK_CLOSE)
                            if idx >= 0:
                                if idx:
                                    emit_reasoning(ts["buf"][:idx])
                                ts["buf"] = ts["buf"][idx + len(THINK_CLOSE):].lstrip("\n")
                                ts["in_think"] = False
                                ts["seen_close"] = True
                                continue
                            flush = max(0, len(ts["buf"]) - hold)
                            if flush:
                                emit_reasoning(ts["buf"][:flush])
                                ts["buf"] = ts["buf"][flush:]
                            break
                stats = run_engine(emit_thinking, streamed=True)
                # Flush any remaining buffer
                if ts["buf"]:
                    if ts["seen_close"] or not ts["in_think"]:
                        emit_content(ts["buf"])
                    else:
                        emit_reasoning(ts["buf"])
                finish = ("cancelled" if stats.get("cancelled") else
                          "length" if stats["length_limited"] else "stop")
            else:
                def emit_plain(chunk):
                    if dbg_echo:
                        sys.stderr.write(chunk); sys.stderr.flush()
                    emit_content(chunk)
                stats = run_engine(emit_plain, streamed=True)
                finish = ("cancelled" if stats.get("cancelled") else
                          "length" if stats["length_limited"] else "stop")
            add_ergo_stats(stats, queue_wait)
            if session_id:
                session_metrics[0] = self.usage(stats)
                persist_session("cancelled" if finish == "cancelled" else "completed", finish)
            ka_stop.set()                          # generation done: stop the keepalive pump
            ka_thread.join(timeout=2)
            final_choice = ({"index": 0, "delta": {}, "logprobs": None, "finish_reason": finish}
                            if chat else {"index": 0, "text": "", "logprobs": None,
                                          "finish_reason": finish})
            event([final_choice])
            if include_usage:
                event([], self.usage(stats))
            if connected:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
            self.close_connection = True

    def client_disconnected(self):
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
            return self.connection.recv(1, flags) == b""
        except (OSError, ValueError):
            return True

    @staticmethod
    def usage(stats):
        prompt = stats["prompt_tokens"]
        completion = stats["completion_tokens"]
        usage = {"prompt_tokens": prompt, "completion_tokens": completion,
                 "total_tokens": prompt + completion}
        if "context_window" in stats:
            usage.update({
                "context_window": stats["context_window"],
                "context_used_tokens": stats["context_used_tokens"],
                "queue_wait_ms": stats["queue_wait_ms"],
                "prompt_encoding_ms": stats["prompt_encoding_ms"],
                "ttft_ms": stats["ttft_ms"],
                "prefill_boundary_ms": stats["prefill_boundary_ms"],
                "prefill_timing_kind": stats["prefill_timing_kind"],
                "engine_total_ms": stats["engine_total_ms"],
                "decode_stream_ms": stats["decode_stream_ms"],
                "tokens_per_second": stats["tokens_per_second"],
            })
        return usage

    def embeddings(self, body, request_id):
        """Stub /v1/embeddings endpoint. Returns 501 until a dedicated embedding engine is wired."""
        raise APIError(501, "Embeddings are not yet supported by this colibri engine.",
                       None, "embeddings_not_supported", "server_error")

    def chat_completion(self, body, request_id):
        reasoning_effort = body.get("reasoning_effort")
        efforts = (None, "none", "minimal", "low", "medium", "high", "xhigh")
        if reasoning_effort not in efforts:
            raise APIError(400, "`reasoning_effort` must be none, minimal, low, medium, high, or xhigh.",
                           "reasoning_effort")
        # COLI_THINK=1 makes thinking the default when the client sends NEITHER reasoning_effort
        # nor enable_thinking (a global switch, like the old server's --think). An explicit
        # client value always wins. Default off => exact OpenAI-standard behavior.
        if (reasoning_effort is None and "enable_thinking" not in body
                and os.environ.get("COLI_THINK", "0") == "1"):
            reasoning_effort = "high"
        enable_thinking = body.get("enable_thinking", reasoning_effort not in (None, "none"))
        if not isinstance(enable_thinking, bool):
            raise APIError(400, "`enable_thinking` must be a boolean.", "enable_thinking")
        if self.server.model_family == "ergo":
            ergo_generation_options(body, self.server.max_tokens)
            request_started = time.monotonic()
            encode_started = time.monotonic()
            prompt_ids = self.server.engine.prepare_chat(
                body.get("messages"), enable_thinking, reasoning_effort)
            prompt_encoding_ms = (time.monotonic() - encode_started) * 1000
            self.generation(body, prompt_ids, request_id, True, enable_thinking,
                            prompt_encoding_ms, request_started)
            return
        tools = body.get("tools") or body.get("functions") or None
        # A model-provided Jinja chat template (opt-in via COLI_JINJA_CHAT=1) takes
        # precedence over the built-in text renderers for exact-template fidelity.
        if self.server.chat_template and os.environ.get("COLI_JINJA_CHAT", "0") == "1":
            prompt = render_chat_jinja(self.server.chat_template, body.get("messages"),
                                       enable_thinking, reasoning_effort, tools,
                                       response_format=body.get("response_format"))
        else:
            is_qwen = self.server.model_family == "qwen35"
            render = render_chat_qwen if is_qwen else render_chat
            prompt = render(body.get("messages"), enable_thinking, reasoning_effort, tools,
                           response_format=body.get("response_format"))
        self.generation(body, prompt, request_id, True, enable_thinking)

    def completion(self, body, request_id):
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise APIError(400, "Colibri currently requires `prompt` to be a string.", "prompt")
        prompt = prompt_with_response_format(prompt, body.get("response_format"))
        self.generation(body, prompt, request_id, False)


def serve(model, host="127.0.0.1", port=8000, model_id="glm-5.2-colibri", api_key=None,
          cap=8, max_tokens=1024, engine=None, env=None, cors_origins=None,
          max_queue=8, queue_timeout=300, kv_slots=1, context_window=65536,
          sessions_db=None):
    if not 1 <= max_tokens:
        raise ValueError("max_tokens must be positive")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if max_queue < 0:
        raise ValueError("max_queue cannot be negative")
    if queue_timeout <= 0:
        raise ValueError("queue_timeout must be positive")
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        print("WARNING: API is listening beyond localhost without COLI_API_KEY", file=sys.stderr)
    engine_path = detect_engine_for_model(model, engine)
    # Detect model family to select the correct chat template and tool-call format
    try:
        config_payload = json.loads((Path(model) / "config.json").read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        config_payload = {}
    model_family = detect_model_family(config_payload) if isinstance(config_payload, dict) else "glm"
    chat_template = load_jinja_chat_template(model)
    if model_family == "ergo":
        if (isinstance(context_window, bool) or not isinstance(context_window, int)
                or not 2 <= context_window <= ErgoEngine.MAX_CONTEXT_LIMIT):
            raise ValueError(f"context_window must be between 2 and {ErgoEngine.MAX_CONTEXT_LIMIT}")
        kv_slots = 1
        runtime = ErgoEngine(engine_path, model, context_limit=context_window,
                             max_output_tokens=max_tokens)
    else:
        if not 1 <= kv_slots <= 16:
            raise ValueError("kv_slots must be between 1 and 16")
        runtime = Engine(engine_path, model, cap, max_tokens, env, kv_slots)
    origins = DEFAULT_CORS_ORIGINS if cors_origins is None else tuple(cors_origins)
    server = APIServer((host, port), runtime, model_id, api_key, max_tokens, origins,
                       max_queue, queue_timeout, kv_slots, model_family, chat_template,
                       context_window if model_family == "ergo" else None,
                       default_sessions_db() if sessions_db is None else sessions_db)
    print(f"OpenAI-compatible API listening on http://{host}:{port}/v1", file=sys.stderr)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        server.scheduler.close()
        server.server_close()
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("COLI_MODEL"), required=not os.environ.get("COLI_MODEL"))
    parser.add_argument("--engine", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-id", default=os.environ.get("COLI_MODEL_ID", "glm-5.2-colibri"))
    parser.add_argument("--api-key", default=os.environ.get("COLI_API_KEY"))
    parser.add_argument("--cors-origin", action="append", default=None,
                        help="allowed browser origin; repeat as needed (use '*' for any origin)")
    parser.add_argument("--cap", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-queue", type=int, default=int(os.environ.get("COLI_MAX_QUEUE", "8")))
    parser.add_argument("--queue-timeout", type=float,
                        default=float(os.environ.get("COLI_QUEUE_TIMEOUT", "300")))
    parser.add_argument("--kv-slots", type=int, default=int(os.environ.get("COLI_KV_SLOTS", "1")))
    parser.add_argument("--context-window", type=int,
                        default=int(os.environ.get("COLI_CONTEXT_WINDOW", "65536")))
    parser.add_argument("--sessions-db", type=Path, default=default_sessions_db(),
                        help="SQLite database for browser chat sessions")
    args = parser.parse_args()
    serve(args.model, args.host, args.port, args.model_id, args.api_key,
          args.cap,args.max_tokens,args.engine,cors_origins=args.cors_origin,
          max_queue=args.max_queue,queue_timeout=args.queue_timeout,kv_slots=args.kv_slots,
          context_window=args.context_window, sessions_db=args.sessions_db)


if __name__ == "__main__":
    main()
