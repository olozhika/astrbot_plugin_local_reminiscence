"""Delta watcher for native AstrBot conversation histories.

The watcher receives notifications whenever AstrBot (or a plugin) writes a
conversation history. It compares the latest native snapshot against the last
observed one, extracts only newly appended or inserted messages, and hands the
result to the plugin's realtime log writer. Deletions, truncations and context
compression never remove already-recorded APLR messages.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Awaitable, Callable

from .history_parser import (
    HistoryMessageParser,
    entry_fingerprint,
    extract_timestamp,
    normalize_timestamp,
    parse_history_rows,
    resolve_timezone,
    strip_system_reminder,
    tracked_turns,
    turn_fingerprint,
)

_DEFAULT_MAX_REMOVED_FINGERPRINTS = 2000


@dataclass
class DeltaRun:
    start_index: int
    end_index: int
    prev_anchor: dict | None
    next_anchor: dict | None
    entries: list[dict]


@dataclass
class PreparedUpdate:
    cid: str
    umo: str
    changed: bool
    runs: list[DeltaRun]
    meta: dict
    next_state: dict


def _collect_removed(
    old_fps: list[str], new_fps: list[str], mid_info: dict
) -> list[str]:
    return list(mid_info.get("removed", []))


def _diff_fingerprints(
    old_fps: list[str], new_fps: list[str]
) -> tuple[list[dict], list[str]]:
    """Return ``(runs, removed_fps)`` describing how to turn old into new.

    Runs only describe additions (including replacement of edited turns).
    Removed fingerprints are reported separately so undo/offline-deletion can
    be remembered without deleting anything from the APLR log.
    """
    if old_fps == new_fps:
        return [], []
    n_old = len(old_fps)
    n_new = len(new_fps)
    if n_old == 0:
        if n_new == 0:
            return [], []
        return (
            [
                {
                    "start": 0,
                    "end": n_new,
                    "equal_blocks": [(n_new, n_new)] if n_new else [],
                }
            ],
            [],
        )

    max_prefix = min(n_old, n_new)
    prefix = 0
    while prefix < max_prefix and old_fps[prefix] == new_fps[prefix]:
        prefix += 1
    max_suffix = min(n_old - prefix, n_new - prefix)
    suffix = 0
    while (
        suffix < max_suffix
        and old_fps[n_old - 1 - suffix] == new_fps[n_new - 1 - suffix]
    ):
        suffix += 1

    mid_old = old_fps[prefix : n_old - suffix]
    mid_new = new_fps[prefix : n_new - suffix]

    runs: list[dict] = []
    removed: list[str] = []
    equal_blocks: list[tuple[int, int]] = []
    if prefix > 0:
        equal_blocks.append((0, prefix))
    if suffix > 0:
        equal_blocks.append((n_new - suffix, n_new))

    if not mid_old and not mid_new:
        return [], []
    if not mid_old:
        runs.append({"start": prefix, "end": n_new - suffix})
    elif not mid_new:
        removed.extend(mid_old)
    else:
        matcher = SequenceMatcher(None, mid_old, mid_new, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            abs_j1 = prefix + j1
            abs_j2 = prefix + j2
            if tag == "equal":
                equal_blocks.append((abs_j1, abs_j2))
            elif tag == "delete":
                removed.extend(mid_old[i1:i2])
            elif tag == "insert":
                runs.append({"start": abs_j1, "end": abs_j2})
            elif tag == "replace":
                removed.extend(mid_old[i1:i2])
                runs.append({"start": abs_j1, "end": abs_j2})

    equal_blocks.sort()
    for run in runs:
        start = run["start"]
        end = run["end"]
        prev_idx = None
        next_idx = None
        for block_start, block_end in equal_blocks:
            if block_end <= start and block_end > 0:
                prev_idx = block_end - 1
            if block_start >= end:
                if next_idx is None or block_start < next_idx:
                    next_idx = block_start
        run["prev_index"] = prev_idx
        run["next_index"] = next_idx
    return runs, removed


def _find_nearest_timestamp(
    turns: list[dict],
    start_index: int,
    fallback: str | None,
    timezone: str | None = None,
) -> str | None:
    for idx in range(start_index - 1, -1, -1):
        raw = json.dumps(turns[idx], ensure_ascii=False, sort_keys=True)
        ts = extract_timestamp(raw, timezone_name=timezone)
        if ts:
            return ts
    return normalize_timestamp(fallback, timezone)


def _parse_anchor(
    turns: list[dict],
    index: int | None,
    parser_kwargs: dict,
    *,
    take_last: bool,
) -> dict | None:
    if index is None or index < 0 or index >= len(turns):
        return None
    entries, _ = parse_history_rows([turns[index]], **parser_kwargs)
    if not entries:
        return None
    entry = entries[-1] if take_last else entries[0]
    return {
        "role": entry.get("role"),
        "content": entry.get("content"),
        "fingerprint": entry_fingerprint(
            str(entry.get("role", "")), str(entry.get("content", ""))
        ),
    }


class HistoryWatcher:
    def __init__(
        self,
        *,
        username: str,
        ai_name: str,
        state_path: Path | str | None = None,
        emit_callback: Callable[[PreparedUpdate], Awaitable[None]] | None = None,
        load_conversation: Callable[[str], Awaitable[tuple[str, Any] | None]]
        | None = None,
        logger: Any = None,
        timezone: str | None = None,
    ) -> None:
        self.username = username
        self.ai_name = ai_name
        self.timezone = timezone
        self.state_path = Path(state_path) if state_path else None
        self.emit_callback = emit_callback
        self.load_conversation = load_conversation
        self.logger = logger
        self._state: dict = {"version": 1, "conversations": {}}
        self._state_lock = threading.RLock()
        self._save_lock = threading.RLock()
        self._state_dirty = False
        self._dirty: set[str] = set()
        self._wake = asyncio.Event()
        self._stop = asyncio.Event()
        self._baseline_done = False

    # ------------------------------------------------------------------ state
    def load_state_sync(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            conversations = data.get("conversations")
            if not isinstance(conversations, dict):
                return
            with self._state_lock:
                self._state = {"version": 1, "conversations": conversations}
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"[APLR] 读取实时监听状态失败，将重建基线: {exc}")
            with self._state_lock:
                self._state = {"version": 1, "conversations": {}}

    async def load_state(self) -> None:
        await asyncio.to_thread(self.load_state_sync)

    def save_state_sync(self) -> None:
        if not self.state_path:
            return
        with self._save_lock:
            with self._state_lock:
                payload = json.dumps(
                    self._state,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(temp_path, self.state_path)
            with self._state_lock:
                self._state_dirty = False

    async def save_state(self) -> None:
        await asyncio.to_thread(self.save_state_sync)

    def _parser_kwargs(self) -> dict:
        return {
            "username": self.username,
            "ai_name": self.ai_name,
            "skip_cron_notes": True,
            "timezone": self.timezone,
        }

    @staticmethod
    def _prune_removed(removed: dict) -> dict:
        if len(removed) <= _DEFAULT_MAX_REMOVED_FINGERPRINTS:
            return removed
        items = list(removed.items())
        return dict(items[-_DEFAULT_MAX_REMOVED_FINGERPRINTS:])

    def prime_baseline_sync(
        self,
        rows: list[tuple[str, str, Any]],
        *,
        default_timestamp: str | None = None,
    ) -> None:
        """Record the initial native snapshot without writing old messages.

        Rows whose conversation already has a persisted watcher state are left
        untouched; their first polled change is processed as a normal delta so
        messages written while the plugin was offline can still be captured.
        """
        parser_kwargs = self._parser_kwargs()
        for cid, umo, history in rows:
            if not cid:
                continue
            cid = str(cid)
            if cid in self._state["conversations"]:
                continue
            turns = tracked_turns(history)
            fps = [turn_fingerprint(turn) for turn in turns]
            tail = turns[-20:] if turns else []
            _, meta = parse_history_rows(
                tail,
                initial_timestamp=default_timestamp,
                **parser_kwargs,
            )
            last_ts = default_timestamp
            if turns:
                last_ts = _find_nearest_timestamp(
                    turns, len(turns), default_timestamp, self.timezone
                )
            self._state["conversations"][cid] = {
                "umo": umo,
                "fingerprints": fps,
                "last_timestamp": last_ts,
                "nickname": meta.get("nickname"),
                "group_name": meta.get("group_name"),
                "removed": {},
            }
        self._baseline_done = True
        self._state_dirty = True

    # --------------------------------------------------------------- diffing
    def prepare(
        self,
        cid: str,
        umo: str,
        history: Any,
        *,
        default_timestamp: str,
    ) -> PreparedUpdate:
        cid = str(cid)
        turns = tracked_turns(history)
        new_fps = [turn_fingerprint(turn) for turn in turns]
        with self._state_lock:
            old_entry = self._state["conversations"].get(cid)
            if isinstance(old_entry, dict):
                old_entry = dict(old_entry)
                if isinstance(old_entry.get("removed"), dict):
                    old_entry["removed"] = dict(old_entry["removed"])
                if isinstance(old_entry.get("suppressed"), dict):
                    old_entry["suppressed"] = dict(old_entry["suppressed"])
                if isinstance(old_entry.get("fingerprints"), list):
                    old_entry["fingerprints"] = list(old_entry["fingerprints"])

        if old_entry is None:
            if not self._baseline_done:
                # Baseline scan was not performed yet; behave conservatively
                # and establish the snapshot without replaying old history.
                tail = turns[-20:] if turns else []
                _, meta = parse_history_rows(
                    tail,
                    initial_timestamp=default_timestamp,
                    **self._parser_kwargs(),
                )
                last_ts = (
                    _find_nearest_timestamp(
                        turns, len(turns), default_timestamp, self.timezone
                    )
                    if turns
                    else normalize_timestamp(default_timestamp, self.timezone)
                )
                next_state = {
                    "umo": umo,
                    "fingerprints": new_fps,
                    "last_timestamp": last_ts,
                    "nickname": meta.get("nickname"),
                    "group_name": meta.get("group_name"),
                    "removed": {},
                }
                return PreparedUpdate(
                    cid=cid,
                    umo=umo,
                    changed=True,
                    runs=[],
                    meta=meta,
                    next_state=next_state,
                )
            # A conversation created after the watcher baseline: all of its
            # messages are new and should be logged.
            old_fps: list[str] = []
            old_state = {}
        else:
            old_fps = list(old_entry.get("fingerprints") or [])
            old_state = old_entry

        diff_runs, removed_fps = _diff_fingerprints(old_fps, new_fps)
        removed_map = dict(old_state.get("removed") or {})
        for fp in removed_fps:
            removed_map[fp] = removed_map.get(fp, 0) + 1
        suppressed_map = dict(old_state.get("suppressed") or {})

        parser_kwargs = self._parser_kwargs()
        runs: list[DeltaRun] = []
        aggregate_meta = {
            "nickname": old_state.get("nickname"),
            "group_name": old_state.get("group_name"),
            "timestamp": old_state.get("last_timestamp"),
            "chat_type": "group" if "GroupMessage" in (umo or "") else "private",
        }
        last_timestamp = old_state.get("last_timestamp")

        for run_info in diff_runs:
            start = run_info["start"]
            end = run_info["end"]
            if start >= end:
                continue
            # Filter turns that were previously observed then removed (for
            # example an enhanced_groupchat rolling-buffer undo followed by a
            # re-flush). They must not be logged twice.
            effective_indices: list[int] = []
            for idx in range(start, end):
                fp = new_fps[idx]
                if suppressed_map.get(fp, 0) > 0:
                    suppressed_map[fp] -= 1
                    if suppressed_map[fp] <= 0:
                        suppressed_map.pop(fp, None)
                    continue
                if removed_map.get(fp, 0) > 0:
                    removed_map[fp] -= 1
                    if removed_map[fp] <= 0:
                        removed_map.pop(fp, None)
                    continue
                effective_indices.append(idx)
            if not effective_indices:
                continue

            if start >= len(old_fps):
                initial_ts = old_state.get("last_timestamp")
            else:
                initial_ts = _find_nearest_timestamp(
                    turns,
                    start,
                    old_state.get("last_timestamp"),
                    self.timezone,
                )
            parser = HistoryMessageParser(**parser_kwargs)
            parser.reset(initial_ts or default_timestamp)
            run_entries: list[dict] = []
            for idx in effective_indices:
                turn_entries, turn_meta = parser.parse_turn(turns[idx])
                for entry in turn_entries:
                    entry = dict(entry)
                    if not entry.get("timestamp"):
                        entry["timestamp"] = default_timestamp
                    entry["conversation_id"] = cid
                    entry["fingerprint"] = entry_fingerprint(
                        str(entry.get("role", "")),
                        str(entry.get("content", "")),
                    )
                    run_entries.append(entry)
                if turn_meta.get("nickname"):
                    aggregate_meta["nickname"] = turn_meta["nickname"]
                if turn_meta.get("group_name"):
                    aggregate_meta["group_name"] = turn_meta["group_name"]

            prev_anchor = _parse_anchor(
                turns,
                run_info.get("prev_index"),
                parser_kwargs,
                take_last=True,
            )
            next_anchor = _parse_anchor(
                turns,
                run_info.get("next_index"),
                parser_kwargs,
                take_last=False,
            )
            if prev_anchor is None and run_info.get("prev_index") is not None:
                # Anchor turn may itself have been filtered (e.g. compression
                # summary); scan outwards for the nearest parseable neighbour.
                for idx in range(run_info["prev_index"], -1, -1):
                    prev_anchor = _parse_anchor(
                        turns, idx, parser_kwargs, take_last=True
                    )
                    if prev_anchor:
                        break
            if next_anchor is None and run_info.get("next_index") is not None:
                for idx in range(run_info["next_index"], len(turns)):
                    next_anchor = _parse_anchor(
                        turns, idx, parser_kwargs, take_last=False
                    )
                    if next_anchor:
                        break
            if run_entries:
                runs.append(
                    DeltaRun(
                        start_index=start,
                        end_index=end,
                        prev_anchor=prev_anchor,
                        next_anchor=next_anchor,
                        entries=run_entries,
                    )
                )
            if parser.timestamp:
                if end >= len(new_fps) or start >= len(old_fps):
                    last_timestamp = parser.timestamp
            if parser.timestamp and aggregate_meta.get("timestamp") is None:
                aggregate_meta["timestamp"] = parser.timestamp

        # Keep timestamp progression for append-only histories even when the
        # final run was filtered out by compression-summary detection.
        if not new_fps:
            last_timestamp = old_state.get("last_timestamp")
        elif new_fps[-1] != (old_fps[-1] if old_fps else None):
            if last_timestamp is None:
                last_timestamp = _find_nearest_timestamp(
                    turns,
                    len(turns),
                    old_state.get("last_timestamp") or default_timestamp,
                    self.timezone,
                )
        next_state = {
            "umo": umo,
            "fingerprints": new_fps,
            "last_timestamp": last_timestamp,
            "nickname": aggregate_meta.get("nickname"),
            "group_name": aggregate_meta.get("group_name"),
            "removed": self._prune_removed(removed_map),
        }
        if suppressed_map:
            next_state["suppressed"] = self._prune_removed(suppressed_map)
        meta = {
            "nickname": aggregate_meta.get("nickname"),
            "group_name": aggregate_meta.get("group_name"),
            "timestamp": aggregate_meta.get("timestamp"),
            "chat_type": aggregate_meta.get("chat_type"),
        }
        changed = bool(
            runs
            or new_fps != old_fps
            or removed_map != (old_state.get("removed") or {})
            or suppressed_map != (old_state.get("suppressed") or {})
        )
        return PreparedUpdate(
            cid=cid,
            umo=umo,
            changed=changed,
            runs=runs,
            meta=meta,
            next_state=next_state,
        )

    def commit(self, update: PreparedUpdate) -> None:
        with self._state_lock:
            self._state["conversations"][update.cid] = update.next_state
            self._state_dirty = True

    def suppress_turns(self, cid: str, turns: list[dict]) -> None:
        """Mark self-written turns as already recorded by APLR hooks.

        The official history still contains these turns (for example APLR's
        optional cron history insert), but the watcher must advance its
        snapshot without emitting them a second time.
        """
        fps: list[str] = []
        for turn in turns or []:
            plain = turn if isinstance(turn, dict) else None
            if plain is None or plain.get("role") not in ("user", "assistant", "tool"):
                continue
            fps.append(turn_fingerprint(plain))
        if not fps:
            return
        cid = str(cid)
        with self._state_lock:
            entry = self._state["conversations"].get(cid)
            if entry is None:
                entry = {
                    "umo": "",
                    "fingerprints": [],
                    "last_timestamp": None,
                    "nickname": None,
                    "group_name": None,
                    "removed": {},
                }
                self._state["conversations"][cid] = entry
            suppressed = dict(entry.get("suppressed") or {})
            for fp in fps:
                suppressed[fp] = suppressed.get(fp, 0) + 1
            if len(suppressed) > _DEFAULT_MAX_REMOVED_FINGERPRINTS:
                suppressed = dict(
                    list(suppressed.items())[-_DEFAULT_MAX_REMOVED_FINGERPRINTS:]
                )
            entry["suppressed"] = suppressed
            self._state_dirty = True

    # -------------------------------------------------------------- runner
    def enqueue(self, cid: str | None) -> None:
        if not cid:
            return
        self._dirty.add(str(cid))
        self._wake.set()

    def enqueue_many(self, cids) -> None:
        changed = False
        for cid in cids:
            if cid:
                self._dirty.add(str(cid))
                changed = True
        if changed:
            self._wake.set()

    def request_stop(self) -> None:
        self._stop.set()
        self._wake.set()

    @staticmethod
    def _now_timestamp(timezone: str | None = None) -> str:
        from datetime import datetime

        tz = resolve_timezone(timezone)
        if tz is not None:
            return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    async def process_cid(self, cid: str) -> None:
        if not self.load_conversation:
            return
        loaded = await self.load_conversation(cid)
        if not loaded:
            return
        umo, history = loaded
        if not umo:
            return
        update = await asyncio.to_thread(
            self.prepare,
            cid,
            umo,
            history,
            default_timestamp=self._now_timestamp(self.timezone),
        )
        if not update.changed:
            if self._state_dirty:
                await self.save_state()
            return
        if update.runs and self.emit_callback:
            await self.emit_callback(update)
        self.commit(update)
        await self.save_state()

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                await self._wake.wait()
                if self._stop.is_set():
                    break
                self._wake.clear()
                while self._dirty and not self._stop.is_set():
                    cid = self._dirty.pop()
                    try:
                        await self.process_cid(cid)
                    except Exception as exc:
                        if self.logger:
                            self.logger.error(
                                f"[APLR] 处理会话 {cid} 的历史变更失败: {exc}"
                            )
                        if not self._stop.is_set():
                            # Retry failed deltas rather than silently dropping
                            # transient read/write errors.
                            self._dirty.add(cid)
                            await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self.logger:
                    self.logger.error(f"[APLR] 实时历史监听循环异常: {exc}")
        if self.state_path:
            try:
                await self.save_state()
            except Exception:
                pass
