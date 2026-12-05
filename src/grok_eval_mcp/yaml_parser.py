"""Dependency-free lightweight YAML subset parser for evaluation suites."""

from __future__ import annotations

import json
import re
from typing import Any


class YamlParseError(ValueError):
    """Raised when YAML text violates supported subset syntax."""


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_key_value(text: str, line_no: int) -> tuple[str, str]:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(text) or text[idx + 1].isspace():
                key = text[:idx].strip()
                val = text[idx + 1 :].strip()
                if not key:
                    raise YamlParseError(f"Line {line_no}: empty mapping key")
                if (key.startswith('"') and key.endswith('"')) or (
                    key.startswith("'") and key.endswith("'")
                ):
                    key = _parse_scalar(key, line_no)
                return str(key), val
    raise YamlParseError(f"Line {line_no}: expected 'key: value' mapping entry")


def _split_top_level(text: str, sep: str, line_no: int) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth < 0:
                    raise YamlParseError(f"Line {line_no}: mismatched brackets")
            elif ch == sep and depth == 0:
                parts.append("".join(buf))
                buf = []
                continue
        buf.append(ch)
    if in_single or in_double or depth != 0:
        raise YamlParseError(f"Line {line_no}: unclosed quote or bracket")
    parts.append("".join(buf))
    return parts


def _parse_inline_collection(raw: str, line_no: int) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(p.strip(), line_no) for p in _split_top_level(inner, ",", line_no)]

    if raw.startswith("{") and raw.endswith("}"):
        inner = raw[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for entry in _split_top_level(inner, ",", line_no):
            k, v = _split_key_value(entry.strip(), line_no)
            out[k] = _parse_scalar(v, line_no)
        return out

    raise YamlParseError(f"Line {line_no}: unclosed inline collection")


def _parse_scalar(raw: str, line_no: int) -> Any:
    val = raw.strip()
    if val == "" or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if val.startswith("[") or val.startswith("{"):
        return _parse_inline_collection(val, line_no)
    if val.startswith('"'):
        if len(val) < 2 or not val.endswith('"'):
            raise YamlParseError(f"Line {line_no}: unclosed double-quoted string")
        try:
            return json.loads(val)
        except json.JSONDecodeError as exc:
            raise YamlParseError(
                f"Line {line_no}: invalid double-quoted string: {exc}"
            ) from exc
    if val.startswith("'"):
        if len(val) < 2 or not val.endswith("'"):
            raise YamlParseError(f"Line {line_no}: unclosed single-quoted string")
        return val[1:-1].replace("''", "'")
    if re.fullmatch(r"[+-]?\d+", val):
        return int(val)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", val):
        return float(val)
    return val


def parse_simple_yaml(text: str) -> Any:
    """Parse a safe subset of YAML (mappings, sequences, scalars, block strings)."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, int, str]] = []
    for idx, raw in enumerate(raw_lines, start=1):
        if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
            raise YamlParseError(f"Line {idx}: tabs are not allowed for YAML indentation")
        stripped = _strip_comment(raw)
        if not stripped.strip() or stripped.strip() in ("---", "..."):
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        tokens.append((idx, indent, stripped[indent:]))

    if not tokens:
        raise YamlParseError("YAML document is empty")

    pos = 0

    def parse_block_scalar(parent_indent: int, style: str, start_idx: int) -> tuple[str, int]:
        collected: list[str] = []
        base_indent: int | None = None
        cursor = start_idx
        while cursor < len(raw_lines):
            raw_line = raw_lines[cursor]
            if not raw_line.strip():
                collected.append("")
                cursor += 1
                continue
            cur_indent = len(raw_line) - len(raw_line.lstrip(" "))
            if cur_indent <= parent_indent:
                break
            if base_indent is None:
                base_indent = cur_indent
            collected.append(raw_line[min(base_indent, cur_indent) :])
            cursor += 1
        while collected and collected[-1] == "":
            collected.pop()
        if style == "|":
            return "\n".join(collected), cursor
        return " ".join(line if line else "\n" for line in collected), cursor

    def advance_past_raw_line(target_raw_line_1based: int) -> None:
        nonlocal pos
        while pos < len(tokens) and tokens[pos][0] <= target_raw_line_1based:
            pos += 1

    def parse_node(expected_indent: int) -> Any:
        _, indent, content = tokens[pos]
        if indent < expected_indent:
            return None
        if content.startswith("- ") or content == "-":
            return parse_seq(indent)
        return parse_map(indent)

    def parse_seq(seq_indent: int) -> list[Any]:
        nonlocal pos
        items: list[Any] = []
        while pos < len(tokens):
            line_no, indent, content = tokens[pos]
            if indent < seq_indent:
                break
            if indent > seq_indent:
                raise YamlParseError(f"Line {line_no}: unexpected indentation inside sequence")
            if not (content.startswith("- ") or content == "-"):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            pos += 1
            if not rest:
                if pos < len(tokens) and tokens[pos][1] > seq_indent:
                    items.append(parse_node(tokens[pos][1]))
                else:
                    items.append(None)
            elif rest in ("|", ">"):
                block, next_raw = parse_block_scalar(seq_indent, rest, line_no)
                advance_past_raw_line(next_raw)
                items.append(block)
            elif ":" in rest and not rest.startswith(('"', "'", "[", "{")):
                item_indent = seq_indent + 2
                key, val_str = _split_key_value(rest, line_no)
                entry: dict[str, Any] = {}
                if val_str in ("|", ">"):
                    block, next_raw = parse_block_scalar(item_indent, val_str, line_no)
                    advance_past_raw_line(next_raw)
                    entry[key] = block
                elif val_str:
                    entry[key] = _parse_scalar(val_str, line_no)
                elif pos < len(tokens) and tokens[pos][1] > item_indent:
                    entry[key] = parse_node(tokens[pos][1])
                else:
                    entry[key] = None
                if pos < len(tokens) and tokens[pos][1] >= item_indent:
                    entry.update(parse_map(tokens[pos][1]))
                items.append(entry)
            else:
                items.append(_parse_scalar(rest, line_no))
        return items

    def parse_map(map_indent: int) -> dict[str, Any]:
        nonlocal pos
        mapping: dict[str, Any] = {}
        while pos < len(tokens):
            line_no, indent, content = tokens[pos]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise YamlParseError(f"Line {line_no}: unexpected indentation inside mapping")
            if content.startswith("- ") or content == "-":
                break
            key, val_str = _split_key_value(content, line_no)
            pos += 1
            if val_str in ("|", ">"):
                block, next_raw = parse_block_scalar(map_indent, val_str, line_no)
                advance_past_raw_line(next_raw)
                mapping[key] = block
            elif val_str:
                mapping[key] = _parse_scalar(val_str, line_no)
            elif pos < len(tokens) and tokens[pos][1] > map_indent:
                mapping[key] = parse_node(tokens[pos][1])
            else:
                mapping[key] = None
        return mapping

    result = parse_node(tokens[0][1])
    if pos < len(tokens):
        raise YamlParseError(f"Line {tokens[pos][0]}: unexpected trailing YAML content")
    return result
