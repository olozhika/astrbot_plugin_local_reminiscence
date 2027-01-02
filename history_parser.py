"""Shared parsing, fingerprinting and merging helpers for native AstrBot history.

Both the live history watcher and ``chat_history_extract.py`` must turn native
OpenAI-style conversation messages into APLR dialog entries in exactly the same
way so that their output can be de-duplicated by content fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone as dt_timezone, tzinfo
from typing import Any

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover - platform dependent
    ZoneInfo = None

COMPRESSION_SUMMARY_USER_PREFIX = "Our previous history conversation summary:"
COMPRESSION_SUMMARY_ASSISTANT_PREFIX = (
    "Acknowledged the summary of our previous conversation history."
)
COMPRESSION_SUMMARY_ROLE = "上下文压缩摘要"
COMPRESSION_SUMMARY_ENTRY_FLAG = "compression_summary"
LAST_TASK_RESULT_PROMPT = "Output your last task result below."
CRON_JOB_NOTE_PREFIX = "[CronJob]"

_SYSTEM_REMINDER_RE = re.compile(
    r"<system_reminder>.*?</system_reminder>", re.DOTALL | re.IGNORECASE
)
_TIMESTAMP_RE = re.compile(r"Current datetime:\s*([0-9:\-\sT\.]+)\s*\((.*?)\)")
_TRIGGERED_RE = re.compile(r"triggered at\s*([0-9:\-\sT\.\+]+)")
_NICKNAME_RE = re.compile(r"Nickname:\s*([^\n\r,<>]+)", re.IGNORECASE)
_GROUP_NAME_RE = re.compile(r"Group name:\s*([^\n\r,<>]+)", re.IGNORECASE)

_ERROR_KEYWORDS = [
    "permission denied",
    "cannot open directory",
    "unable to",
    "command not found",
    "no such file",
    "is a directory",
    "not a directory",
    "invalid",
    "exception",
    "traceback",
    "error",
    "fail",
    "denied",
]
_ERROR_RE = re.compile("|".join(re.escape(kw) for kw in _ERROR_KEYWORDS), re.IGNORECASE)


def decode_unicode_escapes(value: Any) -> Any:
    """Decode literal ``\\uXXXX`` escapes that sometimes survive inside tool args."""
    if not isinstance(value, str):
        return value

    def _replace(match: re.Match) -> str:
        code_str = match.group(1)
        try:
            code = int(code_str, 16)
            if 0xD800 <= code <= 0xDFFF:
                return match.group(0)
            return chr(code)
        except ValueError:
            return match.group(0)

    return re.sub(r"\\u([0-9a-fA-F]{4})", _replace, value)


def decode_json_unicode(value: Any) -> Any:
    try:
        return json.loads(value)
    except Exception:
        return value


def to_plain_data(value: Any) -> Any:
    """Convert pydantic-like objects into JSON-safe plain data."""
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return to_plain_data(value.model_dump())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): to_plain_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_data(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_json(value: Any) -> str:
    return json.dumps(
        to_plain_data(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def resolve_timezone(
    timezone_name: str | tzinfo | None = None,
) -> tzinfo | None:
    """Resolve an AstrBot timezone name, falling back to system local time.

    AstrBot's global ``timezone`` config is an IANA name such as
    ``Asia/Shanghai``.  When it is empty or invalid, behave like AstrBot core
    and use the host's local timezone.
    """
    if isinstance(timezone_name, tzinfo):
        return timezone_name
    if timezone_name:
        name = str(timezone_name).strip()
        if name and ZoneInfo is not None:
            try:
                return ZoneInfo(name)
            except Exception:
                pass
    try:
        return datetime.now().astimezone().tzinfo
    except Exception:
        return None


def now_in_timezone(
    timezone_name: str | tzinfo | None = None,
) -> datetime:
    """Return the current time in the configured AstrBot timezone.

    Falls back to the host local timezone when the configured name is empty or
    invalid, matching AstrBot's own timezone handling.
    """
    tz = resolve_timezone(timezone_name)
    if tz is not None:
        return datetime.now(tz)
    return datetime.now()


def to_local_datetime(
    dt: datetime,
    timezone_name: str | tzinfo | None = None,
) -> datetime:
    """Convert an aware datetime to the configured timezone.

    Naive datetimes are treated as already expressed in the configured local
    timezone, mirroring :func:`normalize_timestamp`, and are returned as-is.
    """
    if dt.tzinfo is None:
        return dt
    tz = resolve_timezone(timezone_name)
    if tz is not None:
        return dt.astimezone(tz)
    return dt


def logical_date_from_datetime(
    dt: datetime,
    boundary_hour: int = 0,
    boundary_minute: int = 0,
    timezone_name: str | tzinfo | None = None,
) -> str:
    """Return the logical date of a datetime using the configured boundary."""
    local_dt = to_local_datetime(dt, timezone_name)
    boundary_dt = local_dt.replace(
        hour=boundary_hour,
        minute=boundary_minute,
        second=0,
        microsecond=0,
    )
    if local_dt < boundary_dt:
        t_start = boundary_dt - timedelta(days=1)
    else:
        t_start = boundary_dt
    t_mid = t_start + timedelta(hours=12)
    return t_mid.strftime("%Y-%m-%d")


def is_in_exclusion_window(
    dt: datetime,
    boundary_hour: int = 0,
    boundary_minute: int = 0,
    timezone_name: str | tzinfo | None = None,
) -> bool:
    """Return whether a datetime is in [boundary, boundary + 10min)."""
    local_dt = to_local_datetime(dt, timezone_name)
    boundary_mins = boundary_hour * 60 + boundary_minute
    dt_mins = local_dt.hour * 60 + local_dt.minute
    diff = (dt_mins - boundary_mins) % 1440
    return 0 <= diff < 10


def _parse_iso_datetime(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text.replace(" ", "T"))
    except Exception:
        return None


def normalize_timestamp(
    ts: str | None,
    timezone_name: str | tzinfo | None = None,
) -> str | None:
    """Convert timezone-aware timestamps to local ``YYYY-MM-DD HH:MM:SS``.

    Naive timestamps already represent local time (for example AstrBot's
    ``Current datetime`` reminder and APLR's own realtime log timestamps) and
    are returned unchanged.
    """
    if ts is None:
        return None
    raw = str(ts).strip()
    if not raw:
        return raw
    dt = _parse_iso_datetime(raw)
    if dt is None or dt.tzinfo is None:
        return raw
    tz = resolve_timezone(timezone_name)
    if tz is not None:
        dt = dt.astimezone(tz)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def extract_timestamp(
    text: str | None,
    timezone_name: str | tzinfo | None = None,
) -> str | None:
    if not text:
        return None
    match = _TIMESTAMP_RE.search(text)
    if match:
        value = match.group(1).strip()
        marker = ""
        if match.lastindex and match.lastindex >= 2:
            marker = (match.group(2) or "").strip().upper()
        if marker in ("UTC", "GMT", "Z", "UCT"):
            dt = _parse_iso_datetime(value)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=dt_timezone.utc)
                tz = resolve_timezone(timezone_name)
                if tz is not None:
                    dt = dt.astimezone(tz)
                return dt.strftime("%Y-%m-%d %H:%M:%S")
        return normalize_timestamp(value, timezone_name)
    match = _TRIGGERED_RE.search(text)
    if match:
        return normalize_timestamp(match.group(1).strip(), timezone_name)
    return None


def normalize_message_timestamps(
    messages: list[dict] | None,
    timezone_name: str | tzinfo | None = None,
) -> list[dict]:
    """Return copies of dialog messages with timestamps converted to local time."""
    if not messages:
        return []
    tz = resolve_timezone(timezone_name)
    result: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        item = dict(msg)
        if "timestamp" in item:
            item["timestamp"] = normalize_timestamp(item.get("timestamp"), tz)
        result.append(item)
    return result


def extract_nickname(text: str | None) -> str | None:
    if not text:
        return None
    match = _NICKNAME_RE.search(text)
    return match.group(1).strip() if match else None


def extract_group_name(text: str | None) -> str | None:
    if not text:
        return None
    match = _GROUP_NAME_RE.search(text)
    return match.group(1).strip() if match else None


def strip_system_reminder(text: str) -> str:
    return _SYSTEM_REMINDER_RE.sub("", text or "")


def parse_timestamp(
    ts: str | None,
    timezone_name: str | tzinfo | None = None,
) -> datetime | None:
    if not ts:
        return None
    dt = _parse_iso_datetime(str(ts))
    if dt is None:
        return None
    if dt.tzinfo is not None:
        tz = resolve_timezone(timezone_name)
        if tz is not None:
            dt = dt.astimezone(tz)
    return dt


def get_date_key(
    ts: str | None,
    timezone_name: str | tzinfo | None = None,
) -> str:
    if ts is None:
        return "unknown_date"
    dt = parse_timestamp(ts, timezone_name)
    if dt is not None:
        return dt.date().isoformat()
    return str(ts).split(" ")[0].split("T")[0]


def compute_logical_date(
    ts: str | None,
    boundary_hour: int = 0,
    boundary_minute: int = 0,
    has_boundary: bool = False,
    timezone_name: str | tzinfo | None = None,
) -> tuple[str, bool]:
    """Return ``(logical_date, is_excluded)`` using the configured day boundary."""
    if not ts:
        return "unknown_date", False
    dt = parse_timestamp(ts, timezone_name)
    if dt is None:
        return get_date_key(ts), False

    excluded = False
    if has_boundary:
        dt_mins = dt.hour * 60 + dt.minute
        boundary_mins = boundary_hour * 60 + boundary_minute
        diff = (dt_mins - boundary_mins) % 1440
        if 0 <= diff < 10:
            excluded = True

    boundary_dt = dt.replace(
        hour=boundary_hour,
        minute=boundary_minute,
        second=0,
        microsecond=0,
    )
    if dt < boundary_dt:
        t_start = boundary_dt - timedelta(days=1)
    else:
        t_start = boundary_dt
    t_mid = t_start + timedelta(hours=12)
    return t_mid.date().isoformat(), excluded


def _turn_text_for_detection(turn: dict) -> str:
    contents = turn.get("content")
    parts = []
    if isinstance(contents, str):
        parts.append(contents)
    elif isinstance(contents, list):
        for item in contents:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type in ("text", "plain"):
                    parts.append(str(item.get("text", "")))
                elif item_type == "think":
                    parts.append(str(item.get("think", "")))
    return "\n".join(parts)


def is_compression_summary_turn(turn: dict) -> bool:
    role = turn.get("role")
    text = _turn_text_for_detection(turn).strip()
    if role == "user" and COMPRESSION_SUMMARY_USER_PREFIX in text:
        return True
    if role == "assistant" and COMPRESSION_SUMMARY_ASSISTANT_PREFIX in text:
        return True
    return False


def history_has_compression_summary(history: Any) -> bool:
    """Return True when native history contains a context-compression pair."""
    return any(is_compression_summary_turn(turn) for turn in tracked_turns(history))


def is_compression_summary_entry(entry: dict) -> bool:
    role = str(entry.get("role", "")).lower()
    content = str(entry.get("content", "")).strip()
    if role == "user" and COMPRESSION_SUMMARY_USER_PREFIX in content:
        return True
    if COMPRESSION_SUMMARY_ASSISTANT_PREFIX in content:
        return True
    return False


def is_synthetic_compression_summary_entry(entry: object) -> bool:
    """Whether ``entry`` is an APLR-shaped summary imported from compression."""
    return isinstance(entry, dict) and bool(
        entry.get(COMPRESSION_SUMMARY_ENTRY_FLAG)
    )


def tracked_turns(history: Any) -> list[dict]:
    """Return native turns that participate in watcher snapshots.

    Checkpoint and system messages are persisted by AstrBot but are not dialog
    content. Excluding them prevents internal bookkeeping changes from looking
    like user/assistant edits.
    """
    if not isinstance(history, list):
        return []
    result = []
    for raw_turn in history:
        turn = to_plain_data(raw_turn)
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        if role in ("system", "_checkpoint") or not role:
            continue
        result.append(turn)
    return result


def turn_fingerprint(turn: dict) -> str:
    payload = {
        "role": turn.get("role"),
        "content": turn.get("content"),
        "tool_calls": turn.get("tool_calls"),
        "tool_call_id": turn.get("tool_call_id"),
    }
    raw = canonical_json(payload)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def entry_fingerprint(role: str, content: str) -> str:
    raw = f"{role}\x1f{content}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def message_key(message: dict) -> str:
    """Return the occurrence-aware merge key.

    Timestamp is deliberately excluded: realtime hooks and core-history
    parsing can record the same message with slightly different second-level
    timestamps. The content fingerprint identifies the message, and
    :func:`merge_message_lists` keeps the maximum occurrence count per key so
    genuinely repeated identical messages are not collapsed. The conversation
    id is included when present so identical role/content utterances from
    different sub-conversations are never collapsed into one another.
    """
    fingerprint = message.get("fingerprint")
    if not fingerprint:
        fingerprint = entry_fingerprint(
            str(message.get("role", "")), str(message.get("content", ""))
        )
    conversation_id = message.get("conversation_id")
    if conversation_id:
        return f"{conversation_id}\x1e{fingerprint}"
    return str(fingerprint)


class HistoryMessageParser:
    """Turn native history messages into APLR dialog entries + metadata."""

    def __init__(
        self,
        *,
        username: str,
        ai_name: str,
        max_user_chars: int | None = None,
        max_assistant_chars: int | None = None,
        skip_cron_notes: bool = False,
        include_compression_summary: bool = False,
        timezone: str | None = None,
    ) -> None:
        self.username = username
        self.ai_name = ai_name
        self.max_user_chars = max_user_chars
        self.max_assistant_chars = max_assistant_chars
        self.skip_cron_notes = skip_cron_notes
        self.include_compression_summary = include_compression_summary
        self.timezone = timezone
        self.timestamp: str | None = None

    def reset(self, initial_timestamp: str | None = None) -> None:
        self.timestamp = normalize_timestamp(initial_timestamp, self.timezone)

    def _record_text_meta(
        self, text: str, meta: dict, *, allow_timestamp_update: bool = True
    ) -> None:
        if not text:
            return
        ts = extract_timestamp(text, self.timezone)
        if ts:
            if allow_timestamp_update:
                self.timestamp = ts
            meta["timestamp"] = ts
        nick = extract_nickname(text)
        if nick:
            meta["nickname"] = nick
        group_name = extract_group_name(text)
        if group_name:
            meta["group_name"] = group_name

    def parse_turn(self, raw_turn: Any) -> tuple[list[dict], dict]:
        turn = to_plain_data(raw_turn)
        meta = {
            "timestamp": self.timestamp,
            "nickname": None,
            "group_name": None,
        }
        if not isinstance(turn, dict):
            return [], meta

        role = turn.get("role")
        if role not in ("user", "assistant", "tool"):
            return [], meta
        contents = turn.get("content")
        tool_calls = turn.get("tool_calls")
        if contents is None and not tool_calls:
            return [], meta

        if is_compression_summary_turn(turn):
            if not self.include_compression_summary or role != "user":
                return [], meta
            summary_text = strip_system_reminder(
                _turn_text_for_detection(turn)
            ).strip()
            if COMPRESSION_SUMMARY_USER_PREFIX in summary_text:
                summary_text = summary_text.split(
                    COMPRESSION_SUMMARY_USER_PREFIX, 1
                )[1].strip()
            if not summary_text:
                return [], meta
            entry = {
                "timestamp": self.timestamp,
                "role": COMPRESSION_SUMMARY_ROLE,
                "content": summary_text,
                COMPRESSION_SUMMARY_ENTRY_FLAG: True,
            }
            return [entry], meta

        if (
            self.skip_cron_notes
            and role == "assistant"
            and CRON_JOB_NOTE_PREFIX in _turn_text_for_detection(turn)
        ):
            return [], meta

        if role == "user" and isinstance(contents, str):
            if contents.strip() == LAST_TASK_RESULT_PROMPT:
                return [], meta
        elif role == "user" and isinstance(contents, list):
            plain_parts = [
                str(item.get("text", ""))
                for item in contents
                if isinstance(item, dict)
                and item.get("type") in ("text", "plain")
                and strip_system_reminder(str(item.get("text", ""))).strip()
            ]
            if (
                len(plain_parts) == 1
                and plain_parts[0].strip() == LAST_TASK_RESULT_PROMPT
            ):
                return [], meta

        text_parts: list[str] = []
        think_parts: list[str] = []
        tool_action_entries: list[dict] = []

        def add_text_piece(piece: str, *, is_think: bool = False) -> None:
            cleaned = strip_system_reminder(piece).strip()
            if not cleaned:
                return
            marker = "I finished this job, here is the result:"
            if not is_think and marker in cleaned:
                cleaned = cleaned.split(marker, 1)[1].strip()
            if not cleaned:
                return
            if is_think:
                think_parts.append(cleaned)
            else:
                text_parts.append(cleaned)

        def process_item(item: Any) -> None:
            if isinstance(item, str):
                self._record_text_meta(item, meta)
                add_text_piece(item)
                return
            if not isinstance(item, dict):
                return
            item_type = item.get("type")
            if item_type in ("text", "plain"):
                text = str(item.get("text", ""))
                self._record_text_meta(text, meta)
                add_text_piece(text)
            elif item_type == "think":
                text = str(item.get("think", ""))
                self._record_text_meta(text, meta)
                add_text_piece(text, is_think=True)
            elif item_type == "image_url":
                text_parts.append("[图片]")
            elif item_type in ("audio_url", "input_audio"):
                text_parts.append("[语音消息]")
            elif item_type == "video_url":
                text_parts.append("[视频]")
            elif item_type in ("file", "file_url"):
                file_name = (
                    item.get("name")
                    or item.get("filename")
                    or item.get("text")
                    or item.get("path")
                    or item.get("url")
                    or ""
                )
                if isinstance(file_name, dict):
                    file_name = file_name.get("name") or file_name.get("url") or ""
                text_parts.append(f"[文件: {file_name}]" if file_name else "[文件]")
            elif item_type == "mention":
                mention = item.get("user_id") or item.get("id") or ""
                text_parts.append(f"@{mention}" if mention else "@")

        if isinstance(contents, list):
            for item in contents:
                process_item(item)
        elif isinstance(contents, str):
            process_item(contents)

        final_text = "\n".join(text_parts).strip()
        thought_text = "\n".join(think_parts).strip()
        if role == "assistant" and final_text:
            marker = "I finished this job, here is the result:"
            if marker in final_text:
                final_text = final_text.split(marker, 1)[1].strip()

        if role == "assistant" and isinstance(tool_calls, list):
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                func = call.get("function") or {}
                name = func.get("name", "unknown")
                args_str = decode_unicode_escapes(func.get("arguments", "{}"))
                if not isinstance(args_str, str):
                    args_str = json.dumps(args_str, ensure_ascii=False)
                if len(args_str) > 200:
                    args_preview = args_str[:200] + "..."
                else:
                    args_preview = args_str
                action_desc = f"(操作: 调用函数: {name}({args_preview}))"
                if (
                    self.max_assistant_chars is None
                    or len(action_desc) <= self.max_assistant_chars
                ):
                    tool_action_entries.append(
                        {
                            "timestamp": self.timestamp,
                            "role": self.ai_name,
                            "content": action_desc,
                        }
                    )

        if role == "tool":
            tool_content = ""
            if isinstance(contents, str):
                tool_content = contents
            elif isinstance(contents, list):
                parts = []
                for block in contents:
                    if isinstance(block, str):
                        parts.append(block)
                    elif isinstance(block, dict):
                        if block.get("type") in ("text", "plain"):
                            parts.append(str(block.get("text", "")))
                        elif block.get("type") == "image_url":
                            parts.append("[图片]")
                        elif block.get("type") in ("audio_url", "input_audio"):
                            parts.append("[语音消息]")
                tool_content = "\n".join(parts)
            if tool_content:
                match = _ERROR_RE.search(tool_content)
                if match:
                    error_msg = f"(操作失败: {match.group(0).strip()})"
                    if (
                        self.max_assistant_chars is None
                        or len(error_msg) <= self.max_assistant_chars
                    ):
                        entries = [
                            {
                                "timestamp": self.timestamp,
                                "role": self.ai_name,
                                "content": error_msg,
                            }
                        ]
                        return entries, meta
            return [], meta

        entries: list[dict] = []
        if role == "user" and final_text:
            if final_text == LAST_TASK_RESULT_PROMPT:
                return [], meta
            display_name = meta.get("nickname") or self.username
            if self.max_user_chars is None or len(final_text) <= self.max_user_chars:
                entries.append(
                    {
                        "timestamp": self.timestamp,
                        "role": display_name,
                        "content": final_text,
                    }
                )
        elif role == "assistant":
            if thought_text:
                think_entry = {
                    "timestamp": self.timestamp,
                    "role": self.ai_name,
                    "content": f"(思考: {thought_text})",
                }
                if (
                    self.max_assistant_chars is None
                    or len(think_entry["content"]) <= self.max_assistant_chars
                ):
                    entries.append(think_entry)
            if final_text and (
                self.max_assistant_chars is None
                or len(final_text) <= self.max_assistant_chars
            ):
                entries.append(
                    {
                        "timestamp": self.timestamp,
                        "role": self.ai_name,
                        "content": final_text,
                    }
                )
            entries.extend(tool_action_entries)

        return entries, meta


def parse_history_rows(
    history: Any,
    *,
    username: str,
    ai_name: str,
    initial_timestamp: str | None = None,
    max_user_chars: int | None = None,
    max_assistant_chars: int | None = None,
    skip_cron_notes: bool = False,
    include_compression_summary: bool = False,
    timezone: str | None = None,
) -> tuple[list[dict], dict]:
    """Parse a full native history list with shared timestamp inheritance."""
    parser = HistoryMessageParser(
        username=username,
        ai_name=ai_name,
        max_user_chars=max_user_chars,
        max_assistant_chars=max_assistant_chars,
        skip_cron_notes=skip_cron_notes,
        include_compression_summary=include_compression_summary,
        timezone=timezone,
    )
    parser.reset(initial_timestamp)
    entries: list[dict] = []
    meta: dict = {
        "nickname": None,
        "group_name": None,
        "timestamp": parser.timestamp,
    }
    for turn in tracked_turns(history):
        turn_entries, turn_meta = parser.parse_turn(turn)
        entries.extend(turn_entries)
        if turn_meta.get("nickname"):
            meta["nickname"] = turn_meta["nickname"]
        if turn_meta.get("group_name"):
            meta["group_name"] = turn_meta["group_name"]
        if turn_meta.get("timestamp"):
            meta["timestamp"] = turn_meta["timestamp"]
    return entries, meta


def anchor_matches(entry: dict, anchor: dict, cid: str | None) -> bool:
    if not isinstance(entry, dict) or not isinstance(anchor, dict):
        return False
    entry_cid = entry.get("conversation_id")
    if cid and entry_cid not in (None, "", str(cid)):
        return False
    anchor_fp = anchor.get("fingerprint")
    if not anchor_fp:
        anchor_fp = entry_fingerprint(
            str(anchor.get("role", "")), str(anchor.get("content", ""))
        )
    if entry.get("fingerprint"):
        return entry.get("fingerprint") == anchor_fp
    return entry.get("role") == anchor.get("role") and entry.get(
        "content"
    ) == anchor.get("content")


def find_insert_index(
    conversations: list[dict],
    cid: str | None,
    prev_anchor: dict | None,
    next_anchor: dict | None,
) -> int:
    """Locate the insertion point between the closest matching native anchors."""
    prev_indices: list[int] = []
    next_indices: list[int] = []
    if prev_anchor:
        prev_indices = [
            idx
            for idx, msg in enumerate(conversations)
            if anchor_matches(msg, prev_anchor, cid)
        ]
    if next_anchor:
        next_indices = [
            idx
            for idx, msg in enumerate(conversations)
            if anchor_matches(msg, next_anchor, cid)
        ]

    if prev_indices and next_indices:
        best_pair = None
        best_span = None
        next_pos = 0
        for p_idx in prev_indices:
            while next_pos < len(next_indices) and next_indices[next_pos] <= p_idx:
                next_pos += 1
            if next_pos >= len(next_indices):
                break
            n_idx = next_indices[next_pos]
            span = n_idx - p_idx
            if (
                best_span is None
                or span < best_span
                or (span == best_span and p_idx > best_pair[0])
            ):
                best_pair = (p_idx, n_idx)
                best_span = span
        if best_pair is not None:
            return best_pair[0] + 1
    if prev_indices:
        return prev_indices[-1] + 1
    if next_indices:
        return next_indices[0]
    return len(conversations)


def group_conversations_by_session(
    conversations: list[dict],
) -> list[tuple[str | None, list[dict]]]:
    """Group contiguous conversation_id runs while preserving time order."""
    if not conversations:
        return []
    groups: list[tuple[str | None, list[dict]]] = []
    current_cid = None
    current: list[dict] = []
    has_current = False
    for msg in conversations:
        cid = msg.get("conversation_id") if isinstance(msg, dict) else None
        if not has_current:
            current_cid = cid
            current = [msg]
            has_current = True
        elif cid == current_cid:
            current.append(msg)
        else:
            groups.append((current_cid, current))
            current_cid = cid
            current = [msg]
    if has_current:
        groups.append((current_cid, current))
    return groups


def _is_valid_message(message: Any) -> bool:
    return isinstance(message, dict) and not is_compression_summary_entry(message)


def _find_insert_position(result: list[dict], message: dict) -> int:
    ts = str(message.get("timestamp", "") or "")
    if not ts:
        return len(result)
    for idx, existing in enumerate(result):
        existing_ts = str(existing.get("timestamp", "") or "")
        if existing_ts and existing_ts > ts:
            return idx
    return len(result)


def merge_message_lists(*message_lists: list[dict] | None) -> list[dict]:
    """Merge message lists without reordering the primary list.

    Deduplication is multiplicity-aware: identical repeated utterances are
    preserved when they genuinely occur more than once, while overlapping
    copies from the primary and fallback sources collapse to the maximum count
    per ``(conversation_id, role, content)`` fingerprint key.
    """
    cleaned_lists: list[list[dict]] = []
    for messages in message_lists:
        if not messages:
            cleaned_lists.append([])
            continue
        cleaned_lists.append([msg for msg in messages if _is_valid_message(msg)])
    if not cleaned_lists:
        return []
    primary = cleaned_lists[0]
    if len(cleaned_lists) == 1:
        return list(primary)

    key_counts: list[Counter] = [
        Counter(message_key(msg) for msg in messages) for messages in cleaned_lists
    ]
    desired = Counter()
    for counts in key_counts:
        for key, count in counts.items():
            if count > desired[key]:
                desired[key] = count

    result = list(primary)
    remaining_deficit = {
        key: desired[key] - key_counts[0].get(key, 0) for key in desired
    }

    extras: list[dict] = []
    for messages in cleaned_lists[1:]:
        for msg in messages:
            key = message_key(msg)
            if remaining_deficit.get(key, 0) > 0:
                extras.append(msg)
                remaining_deficit[key] -= 1

    if extras:

        def _sort_key(msg: dict):
            ts = str(msg.get("timestamp", "") or "")
            return (ts == "", ts)

        extras_sorted = sorted(extras, key=_sort_key)
        # Insert extras in reverse timestamp order only when we can keep the
        # primary list untouched. Inserting forward with a fresh scan preserves
        # relative order for equal timestamps.
        for msg in extras_sorted:
            pos = _find_insert_position(result, msg)
            result.insert(pos, msg)
    return result


__all__ = [
    "COMPRESSION_SUMMARY_USER_PREFIX",
    "COMPRESSION_SUMMARY_ASSISTANT_PREFIX",
    "COMPRESSION_SUMMARY_ROLE",
    "COMPRESSION_SUMMARY_ENTRY_FLAG",
    "HistoryMessageParser",
    "anchor_matches",
    "canonical_json",
    "compute_logical_date",
    "decode_json_unicode",
    "decode_unicode_escapes",
    "entry_fingerprint",
    "extract_group_name",
    "extract_nickname",
    "extract_timestamp",
    "find_insert_index",
    "get_date_key",
    "is_in_exclusion_window",
    "group_conversations_by_session",
    "history_has_compression_summary",
    "is_compression_summary_entry",
    "is_compression_summary_turn",
    "is_synthetic_compression_summary_entry",
    "merge_message_lists",
    "message_key",
    "normalize_message_timestamps",
    "logical_date_from_datetime",
    "normalize_timestamp",
    "now_in_timezone",
    "parse_history_rows",
    "parse_timestamp",
    "resolve_timezone",
    "strip_system_reminder",
    "to_local_datetime",
    "to_plain_data",
    "tracked_turns",
    "turn_fingerprint",
]
