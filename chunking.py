"""Budgeted, session-aware chunking for daily dialog summaries.

Chunks are built from a target character budget with a soft safety tolerance
(up to 20% above target), stay inside one logical session, and keep a complete
scene header on every chunk.  Time gaps only provide preferred split
boundaries when a chunk must be split; segments that fit together are still
packed into the same chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .history_parser import parse_timestamp

# Sentence-ending punctuation: Chinese/English marks and newlines.  A period
# only ends a sentence when followed by whitespace or end-of-text so decimals
# and filenames stay intact.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？!?；;])|(?<=\n)|(?<=\.)(?=\s|$)")

# Soft budget tolerance: H = floor(B * 1.2).
_TOLERANCE_NUMERATOR = 6
_TOLERANCE_DENOMINATOR = 5
# Trade-off in the internal split score.  A 1.0 score unit corresponds to one
# average block length of size deviation; a gap equal to the configured time
# threshold can compensate up to this fraction of an average block.
_GAP_PREFERENCE_WEIGHT = 0.25


@dataclass(frozen=True)
class _DialogUnit:
    line: str
    timestamp: datetime | None


def split_text_by_sentence(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into pieces no longer than ``max_chars``.

    Sentence boundaries are preferred.  A single sentence longer than the
    budget is hard-sliced so no chunk can exceed the limit.
    """
    text = text or ""
    if not text:
        return []
    max_chars = max(1, int(max_chars))
    if len(text) <= max_chars:
        return [text]

    sentences = [piece for piece in _SENTENCE_BOUNDARY_RE.split(text) if piece]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars])
            continue
        if len(current) + len(sentence) <= max_chars:
            current += sentence
        else:
            if current:
                pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def build_scene_header(
    scene_info: str,
    session_id: str,
    date_str: str,
    *,
    sub_cid: str | None = None,
    multi_session: bool = False,
    index: int = 1,
    total: int = 1,
    continuation: bool = False,
) -> str:
    session_tag = f" | 子会话: {sub_cid}" if multi_session and sub_cid else ""
    suffix = " (续)" if continuation else ""
    return (
        f"\n=== 对话场景: [{scene_info}] "
        f"(会话ID: {session_id}{session_tag}) 日期: {date_str} | "
        f"分块: {index}/{total}{suffix} ===\n"
    )


def _message_prefix(msg: dict[str, Any]) -> str:
    timestamp = msg.get("timestamp", "")
    role = msg.get("role", "unknown")
    return f"[{timestamp}] {role}: "


def _timestamp_value(msg: dict[str, Any]) -> datetime | None:
    try:
        return parse_timestamp(msg.get("timestamp"))
    except Exception:
        return None


def _gap_seconds(
    left: datetime | None, right: datetime | None
) -> float | None:
    if left is None or right is None:
        return None
    try:
        return (right - left).total_seconds()
    except TypeError:
        # Mixed naive/aware timestamps are not comparable; treat as unknown.
        return None


def _split_message_units(
    msg: dict[str, Any], body_hard: int
) -> list[_DialogUnit]:
    content = str(msg.get("content", ""))
    prefix = _message_prefix(msg)
    timestamp = _timestamp_value(msg)
    full_line = f"{prefix}{content}\n"
    if len(full_line) <= body_hard:
        return [_DialogUnit(full_line, timestamp)]

    # Oversized single message: split its content on sentence boundaries.
    # Every piece keeps the timestamp/role prefix so the LLM can still
    # attribute it to the original speaker.
    available = max(1, body_hard - len(prefix) - 1)
    pieces = split_text_by_sentence(content, available)
    if not pieces:
        pieces = [content]
    units: list[_DialogUnit] = []
    for piece in pieces:
        piece_line = f"{prefix}{piece}\n"
        if len(piece_line) > body_hard:
            # Pathological prefix longer than the whole hard budget; hard split
            # the complete line rather than exceeding the cap.
            for start in range(0, len(piece_line), body_hard):
                units.append(
                    _DialogUnit(piece_line[start : start + body_hard], timestamp)
                )
        else:
            units.append(_DialogUnit(piece_line, timestamp))
    return units


def _partition_segment(
    units: list[_DialogUnit],
    *,
    body_hard: int,
    gap_threshold: float,
) -> list[list[_DialogUnit]]:
    """Split one time segment into balanced blocks no longer than ``body_hard``.

    Boundaries are message boundaries.  Within each balanced split point, a
    boundary is selected with a score that balances the block size and prefers
    a larger adjacent time gap.
    """
    if not units:
        return []
    prefix = [0]
    for unit in units:
        prefix.append(prefix[-1] + len(unit.line))
    total = prefix[-1]
    if total <= body_hard:
        return [units]

    count = len(units)
    # Greedy maximum packing gives the minimum number of blocks whose lengths
    # each fit the hard cap.  It equals ceil(total / cap) unless indivisible
    # message lines force one or more extra blocks.
    greedy_end = [0] * (count + 1)
    end = 0
    for start in range(count):
        if end < start:
            end = start
        while end < count and prefix[end + 1] - prefix[start] <= body_hard:
            end += 1
        greedy_end[start] = end

    min_blocks = [0] * (count + 1)
    for start in range(count - 1, -1, -1):
        next_start = greedy_end[start]
        if next_start <= start:
            next_start = start + 1
        min_blocks[start] = 1 + min_blocks[next_start]

    gaps: list[float | None] = [None] * count
    for index in range(1, count):
        gaps[index] = _gap_seconds(
            units[index - 1].timestamp, units[index].timestamp
        )

    blocks: list[list[_DialogUnit]] = []
    start = 0
    remaining_blocks = min_blocks[0]
    while start < count:
        remaining_len = prefix[count] - prefix[start]
        if remaining_len <= body_hard:
            blocks.append(units[start:])
            break

        ideal_block_len = remaining_len / max(1, remaining_blocks)
        best_index: int | None = None
        best_key: tuple[float, float, int] | None = None
        for index in range(start + 1, count):
            block_len = prefix[index] - prefix[start]
            if block_len > body_hard:
                break
            if min_blocks[index] > remaining_blocks - 1:
                continue
            distance = abs(block_len - ideal_block_len) / max(
                1.0, float(ideal_block_len)
            )
            gap = gaps[index]
            gap_score = 0.0
            if gap_threshold > 0 and gap is not None and gap > 0:
                gap_score = min(1.0, gap / gap_threshold)
            score = -distance + _GAP_PREFERENCE_WEIGHT * gap_score
            key = (score, -distance, -index)
            if best_key is None or key > best_key:
                best_key = key
                best_index = index

        if best_index is None or best_index <= start:
            # Defensive fallback: always make progress within the hard cap.
            best_index = greedy_end[start]
            if best_index <= start:
                best_index = start + 1

        blocks.append(units[start:best_index])
        start = best_index
        remaining_blocks -= 1

    return blocks


def chunk_session_messages(
    messages: list[dict[str, Any]],
    *,
    scene_info: str,
    session_id: str,
    date_str: str,
    sub_cid: str | None = None,
    multi_session: bool = False,
    max_chars: int = 12000,
    time_gap_hours: float = 1.0,
) -> list[str]:
    """Build budgeted chunks for one session stream.

    ``max_chars`` is the target character budget including the scene header;
    chunks may exceed it by up to 20% (``H = floor(max_chars * 1.2)``).
    ``time_gap_hours`` is the preferred time-gap split threshold, used only
    when a segment must be split.
    """
    if not messages:
        return []

    max_chars = max(200, int(max_chars))
    hard_cap = max_chars * _TOLERANCE_NUMERATOR // _TOLERANCE_DENOMINATOR
    try:
        gap_hours = float(time_gap_hours)
    except (TypeError, ValueError):
        gap_hours = 1.0
    gap_threshold = max(0.0, gap_hours) * 3600.0

    scene_info = str(scene_info or "")
    session_id = str(session_id or "")
    date_str = str(date_str or "")
    if sub_cid:
        sub_cid = str(sub_cid)

    # Reserve enough room for the largest possible header shape (continuation
    # and multi-digit chunk counters) so adding the real header cannot overflow
    # the hard cap.
    def header_reserve_len(si: str, sid: str, scid: str | None) -> int:
        return max(
            len(
                build_scene_header(
                    si,
                    sid,
                    date_str,
                    sub_cid=scid,
                    multi_session=multi_session,
                    index=9999,
                    total=9999,
                    continuation=False,
                )
            ),
            len(
                build_scene_header(
                    si,
                    sid,
                    date_str,
                    sub_cid=scid,
                    multi_session=multi_session,
                    index=9999,
                    total=9999,
                    continuation=True,
                )
            ),
        )

    header_reserve = header_reserve_len(scene_info, session_id, sub_cid)
    # Keep at least 80 characters of room under the target budget. Extremely
    # long scene names or session ids are truncated in the header instead of
    # letting every emitted chunk exceed the configured budget.
    max_header_len = max_chars - 80
    if header_reserve > max_header_len:
        while header_reserve > max_header_len:
            excess = header_reserve - max_header_len
            fields = [("scene_info", scene_info), ("session_id", session_id)]
            if multi_session and sub_cid:
                fields.append(("sub_cid", sub_cid))
            name, value = max(fields, key=lambda item: len(item[1]))
            if not value:
                break
            cut = min(len(value), max(1, excess))
            keep = len(value) - cut
            if keep <= 0:
                trimmed = ""
            elif keep == 1:
                trimmed = "…"
            else:
                trimmed = value[: keep - 1] + "…"
            if name == "scene_info":
                scene_info = trimmed
            elif name == "session_id":
                session_id = trimmed
            else:
                sub_cid = trimmed
            header_reserve = header_reserve_len(scene_info, session_id, sub_cid)
    body_hard = max(1, hard_cap - header_reserve)

    units: list[_DialogUnit] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        units.extend(_split_message_units(msg, body_hard))
    if not units:
        return []

    # Time gaps mark preferred boundaries.  They are not forced groups: all
    # resulting blocks are repacked below whenever they fit together.
    segments: list[list[_DialogUnit]] = []
    current_segment: list[_DialogUnit] = []
    for index, unit in enumerate(units):
        if index > 0:
            previous = units[index - 1]
            gap = _gap_seconds(previous.timestamp, unit.timestamp)
            if gap is not None and gap > gap_threshold:
                if current_segment:
                    segments.append(current_segment)
                current_segment = []
        current_segment.append(unit)
    if current_segment:
        segments.append(current_segment)

    blocks: list[list[_DialogUnit]] = []
    for segment in segments:
        blocks.extend(
            _partition_segment(
                segment,
                body_hard=body_hard,
                gap_threshold=gap_threshold,
            )
        )

    body_chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    for block in blocks:
        block_len = sum(len(unit.line) for unit in block)
        if current_parts and current_len + block_len > body_hard:
            body_chunks.append("".join(current_parts))
            current_parts = []
            current_len = 0
        for unit in block:
            current_parts.append(unit.line)
            current_len += len(unit.line)
    if current_parts:
        body_chunks.append("".join(current_parts))

    total = len(body_chunks)
    result: list[str] = []
    for idx, body in enumerate(body_chunks, start=1):
        header = build_scene_header(
            scene_info,
            session_id,
            date_str,
            sub_cid=sub_cid,
            multi_session=multi_session,
            index=idx,
            total=total,
            continuation=idx > 1,
        )
        result.append(header + body)
    return result
