"""Turn Jupyter outputs into text (and images) an LLM can actually read."""

from __future__ import annotations

import base64
import itertools
import re
from typing import Any

from fastmcp.utilities.types import Image

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
MAX_TEXT = 20_000
MAX_IMAGES = 4


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def _collapse_cr(text: str) -> str:
    """Emulate carriage returns so tqdm progress bars don't produce 1000 lines."""
    out = []
    for line in text.split("\n"):
        if "\r" in line:
            parts = [p for p in line.split("\r") if p.strip()]
            line = parts[-1] if parts else ""
        out.append(line)
    return _collapse_repeats(out)


def _collapse_repeats(lines: list[str]) -> str:
    """Fold runs of 3+ identical lines (e.g. the same warning every step)."""
    out: list[str] = []
    for line, run in itertools.groupby(lines):
        count = len(list(run))
        if count > 2 and line.strip():
            out += [line, f"[previous line repeated {count - 1} more times]"]
        else:
            out += [line] * count
    return "\n".join(out)


def truncate(text: str, limit: int = MAX_TEXT) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit * 2 // 3]
    tail = text[-limit // 3 :]
    return f"{head}\n\n... [{len(text) - len(head) - len(tail)} characters truncated] ...\n\n{tail}"


def _join(v: Any) -> str:
    return "".join(v) if isinstance(v, list) else str(v)


def output_to_text(out: dict[str, Any]) -> str:
    t = out.get("output_type")
    if t == "stream":
        text = _collapse_cr(strip_ansi(_join(out.get("text", ""))))
        return f"[stderr]\n{text}" if out.get("name") == "stderr" else text
    if t == "error":
        tb = strip_ansi("\n".join(out.get("traceback") or []))
        return tb or f"{out.get('ename')}: {out.get('evalue')}"
    if t in ("execute_result", "display_data"):
        data = out.get("data") or {}
        if "text/plain" in data:
            return strip_ansi(_join(data["text/plain"]))
        if "text/markdown" in data:
            return _join(data["text/markdown"])
        if "text/html" in data:
            return "[HTML output] " + truncate(_join(data["text/html"]), 2000)
        if "image/png" in data or "image/jpeg" in data:
            return ""
        kinds = ", ".join(data.keys())
        return f"[rich output: {kinds}]" if kinds else ""
    return ""


def images_from_outputs(outputs: list[dict[str, Any]]) -> list[Image]:
    images: list[Image] = []
    for out in outputs:
        data = out.get("data") or {}
        for mime, fmt in (("image/png", "png"), ("image/jpeg", "jpeg")):
            if mime in data and len(images) < MAX_IMAGES:
                try:
                    raw = base64.b64decode(_join(data[mime]).strip())
                except ValueError:
                    continue
                images.append(Image(data=raw, format=fmt))
                break
    return images


def outputs_to_text(outputs: list[dict[str, Any]]) -> str:
    parts = [p for p in (output_to_text(o) for o in outputs) if p.strip()]
    return truncate("\n".join(parts).rstrip())


def error_summary(outputs: list[dict[str, Any]]) -> str | None:
    for out in outputs:
        if out.get("output_type") == "error":
            return f"{out.get('ename')}: {strip_ansi(str(out.get('evalue')))}"
    return None


def last_lines(outputs: list[dict[str, Any]], n: int) -> list[str]:
    rows = [r for r in outputs_to_text(outputs).splitlines() if r.strip()]
    return [r[:300] for r in rows[-n:]]
