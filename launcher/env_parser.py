"""Minimal Bash-compatible cluster.env parser (pure stdlib, Python 3.7+).

Supports:
- Blank lines and '#' comments (including inline comments outside quotes)
- Optional leading 'export '
- Scalar assignments: KEY="val", KEY='val', KEY=val, KEY=""
- Single-line and multi-line Bash arrays: P_IPS=("10.0.0.11" "10.0.0.12")
- Basic variable interpolation ($VAR, ${VAR}, ${VAR:-default}) in unquoted and double-quoted values
"""
from __future__ import annotations

import os
import re
import shlex
from typing import Dict, List, Mapping, Optional, Tuple


class EnvParseError(ValueError):
    """Raised when a cluster.env file has invalid syntax."""


_ASSIGN_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _strip_inline_comment(text: str) -> str:
    """Strip unquoted '#' comments from a line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or text[idx - 1].isspace():
                return text[:idx].rstrip()
    return text.rstrip()


def _interpolate(value: str, env: Mapping[str, str]) -> str:
    """Expand $VAR, ${VAR}, and ${VAR:-default} against env."""
    def _repl(match: "re.Match[str]") -> str:
        name = match.group(1) or match.group(3)
        default = match.group(2)
        val = env.get(name, "")
        if val:
            return val
        if default is not None:
            return _interpolate(default, env)
        return ""

    return _VAR_RE.sub(_repl, value)


def _parse_scalar(raw: str, env: Mapping[str, str]) -> str:
    s = raw.strip()
    if not s:
        return ""
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1]
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return _interpolate(inner, env)
    return _interpolate(s, env)


def _parse_array_items(body: str, env: Mapping[str, str]) -> List[str]:
    """Tokenize items inside Bash (...) array literal."""
    items: List[str] = []
    # Strip comments line-by-line before tokenizing
    cleaned_lines = [_strip_inline_comment(line) for line in body.splitlines()]
    cleaned = "\n".join(cleaned_lines).strip()
    if not cleaned:
        return items

    lexer = shlex.shlex(cleaned, posix=False)
    lexer.whitespace_split = True
    for tok in lexer:
        items.append(_parse_scalar(tok, env))
    return items


def parse_env_text(
    text: str,
    base_env: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Parse Bash-style cluster.env content into (scalars, arrays)."""
    scalars: Dict[str, str] = {}
    arrays: Dict[str, List[str]] = {}
    lookup: Dict[str, str] = dict(base_env) if base_env is not None else {}

    lines = text.splitlines()
    idx = 0
    total = len(lines)
    while idx < total:
        raw_line = lines[idx]
        stripped = _strip_inline_comment(raw_line).strip()
        idx += 1
        if not stripped:
            continue

        m = _ASSIGN_RE.match(stripped)
        if not m:
            raise EnvParseError("Line %d: unsupported syntax: %r" % (idx, raw_line))
        key, rhs = m.group(1), m.group(2).strip()

        if rhs.startswith("("):
            # Single-line or multi-line array literal
            buf = rhs[1:]
            found_close = False
            parts: List[str] = []
            while True:
                # Look for unquoted ')'
                in_s = False
                in_d = False
                esc = False
                close_pos = -1
                for pos, ch in enumerate(buf):
                    if esc:
                        esc = False
                        continue
                    if ch == "\\" and not in_s:
                        esc = True
                        continue
                    if ch == "'" and not in_d:
                        in_s = not in_s
                    elif ch == '"' and not in_s:
                        in_d = not in_d
                    elif ch == ")" and not in_s and not in_d:
                        close_pos = pos
                        break
                if close_pos != -1:
                    parts.append(buf[:close_pos])
                    found_close = True
                    break
                parts.append(buf)
                if idx >= total:
                    break
                buf = _strip_inline_comment(lines[idx])
                idx += 1
            if not found_close:
                raise EnvParseError("Unterminated array literal for %s" % key)
            arr_items = _parse_array_items("\n".join(parts), lookup)
            arrays[key] = arr_items
            # Also expose space-joined value for any later $VAR reference
            lookup[key] = " ".join(arr_items)
        else:
            val = _parse_scalar(rhs, lookup)
            scalars[key] = val
            lookup[key] = val

    return scalars, arrays


def parse_env_file(
    path: str,
    base_env: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Read and parse a cluster.env file from disk."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "missing %s (copy pd/cluster.env.example to %s first)" % (path, path)
        )
    with open(path, "r", encoding="utf-8") as fh:
        return parse_env_text(fh.read(), base_env=base_env)
