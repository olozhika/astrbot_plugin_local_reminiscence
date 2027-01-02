import json
import os
import shutil
import sqlite3
import threading
import tempfile
import time as _time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .history_parser import (
    HistoryMessageParser,
    canonical_json,
    compute_logical_date,
    decode_json_unicode,
    extract_timestamp,
    history_has_compression_summary,
    is_synthetic_compression_summary_entry,
    merge_message_lists,
    normalize_message_timestamps,
    tracked_turns,
)


def _open_db_readonly(db_path):
    """Open a read-only sqlite3 connection with multi-strategy fallback.

    The AstrBot core database runs in WAL mode. Opening a second connection
    can trigger ``disk I/O error`` on some filesystems (network mounts,
    containers) because WAL mode requires a shared-memory file (``-shm``).

    ``timeout=`` only helps with ``SQLITE_BUSY``, NOT ``SQLITE_IOERR``.
    This helper tries: 1) read-only URI, 2) immutable URI, 3) copy-and-read.
    """
    p = Path(db_path)
    if not p.exists():
        raise FileNotFoundError(f"❌ 数据库不存在: {p}")

    # Strategy 1: read-only URI (reads WAL if accessible)
    conn = None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=35)
        conn.execute("SELECT 1").fetchone()
        return conn, None
    except Exception:
        _close_db_conn(conn, None)

    # Strategy 2: immutable URI (bypasses WAL, reads main file only)
    conn = None
    try:
        conn = sqlite3.connect(f"file:{p}?immutable=1", uri=True)
        conn.execute("SELECT 1").fetchone()
        return conn, None
    except Exception:
        _close_db_conn(conn, None)

    # Strategy 3: copy the database file and read the copy
    conn = None
    tmp_db = None
    try:
        tmp_dir = Path(tempfile.gettempdir())
        fd, tmp_name = tempfile.mkstemp(
            prefix="aplr_core_copy_", suffix=".db", dir=str(tmp_dir)
        )
        os.close(fd)
        tmp_db = Path(tmp_name)
        shutil.copy2(p, tmp_db)
        wal_src = Path(str(p) + "-wal")
        if wal_src.exists():
            shutil.copy2(wal_src, Path(str(tmp_db) + "-wal"))
        shm_src = Path(str(p) + "-shm")
        if shm_src.exists():
            shutil.copy2(shm_src, Path(str(tmp_db) + "-shm"))

        conn = sqlite3.connect(str(tmp_db), timeout=35)
        conn.execute("SELECT 1").fetchone()
        return conn, tmp_db
    except Exception as e:
        _close_db_conn(conn, tmp_db)
        raise RuntimeError(f"❌ 无法读取数据库 (tried ro/immutable/copy): {e}")


def _close_db_conn(conn, tmp_path=None):
    """Close a connection and clean up temp copy if any."""
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    if tmp_path:
        for path in (
            Path(tmp_path),
            Path(str(tmp_path) + "-wal"),
            Path(str(tmp_path) + "-shm"),
        ):
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass


def find_historical_group_name(
    output_dir: Path,
    target_date: str,
    target_user_id: str,
    exclude_path: Path = None,
) -> str:
    """Find the nearest non-empty group name for the same session from dialog files.

    Some third-party reminder paths omit ``Group name:``, so the extracted
    dialog metadata ends up with ``group_name=None``.  Historical files for the
    same group session usually still contain the name; reuse it read-only.
    """
    if not target_user_id:
        return None
    folder = Path(output_dir)
    if not folder.exists():
        return None

    safe_id = target_user_id.replace(":", "_")
    exclude = None
    if exclude_path is not None:
        try:
            exclude = Path(exclude_path).resolve()
        except Exception:
            exclude = None

    paths = []
    seen_paths = set()
    patterns = [
        f"*_dialog_{safe_id}.json",
        f"*_proactive_{safe_id}.json",
    ]
    for pattern in patterns:
        for path in folder.glob(pattern):
            try:
                resolved = path.resolve()
            except Exception:
                resolved = path
            if resolved in seen_paths or (exclude and resolved == exclude):
                continue
            seen_paths.add(resolved)
            paths.append(path)

    if not paths:
        return None

    def read_group_name(path: Path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            metadata = data.get("metadata") if isinstance(data, dict) else None
            if not isinstance(metadata, dict):
                return None
            session_id = metadata.get("session_id")
            if session_id and session_id != target_user_id:
                return None
            group_name = metadata.get("group_name")
            if not isinstance(group_name, str) or not group_name.strip():
                return None
            file_date = metadata.get("date") or path.name.split("_", 1)[0]
            return str(file_date), group_name.strip()
        except Exception:
            return None

    if not target_date:
        for path in sorted(paths, key=lambda item: item.name):
            found = read_group_name(path)
            if found:
                return found[1]
        return None

    # File names start with the logical date. Scan newest first and stop at
    # the first valid group name on or before target_date, avoiding reading
    # every historical JSON file on each summary.
    fallback = None
    for path in sorted(paths, key=lambda item: item.name, reverse=True):
        found = read_group_name(path)
        if not found:
            continue
        file_date, group_name = found
        if file_date <= target_date:
            return group_name
        if fallback is None or file_date < fallback[0]:
            fallback = (file_date, group_name)
    return fallback[1] if fallback else None


def _read_conversation_rows(conn, target_user_id):
    cursor = conn.cursor()
    try:
        if target_user_id:
            cursor.execute(
                "SELECT conversation_id, content FROM conversations WHERE user_id = ?",
                (target_user_id,),
            )
        else:
            cursor.execute("SELECT conversation_id, content FROM conversations")
    except sqlite3.OperationalError:
        # Older core DB schemas/tests may not have conversation_id yet.
        if target_user_id:
            cursor.execute(
                "SELECT NULL AS conversation_id, content FROM conversations WHERE user_id = ?",
                (target_user_id,),
            )
        else:
            cursor.execute("SELECT NULL AS conversation_id, content FROM conversations")
    return cursor.fetchall()


def clean_dialogue_with_different_limits(
    db_path: Path,
    output_dir: Path,
    username="olozhika",
    ai_name="Lanya",
    max_user_chars=1000,
    max_assistant_chars=2000,
    platform="AstrBot",
    target_date=None,
    target_user_id=None,
    day_boundary_config: dict = None,
    merge_existing: bool = False,
    timezone: str | None = None,
    include_compression_summary: bool = False,
):
    """从 AstrBot 核心数据库提取对话并按日期输出 dialog 文件。

    返回值: int —— 实际输出到文件的消息条数（0 表示该用户在该日无记录）。
    异常: db_path 不存在或 SQL 执行失败时抛出异常，绝不静默失败。
    ``include_compression_summary`` 仅在未开启实时记录时使用，将压缩摘要
    作为带标记的合成对话条目保留，避免每日总结缺失被压缩的信息。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    h, m = 0, 0
    has_boundary = False
    if day_boundary_config:
        boundary_cron = day_boundary_config.get("boundary_cron", "0 0 * * *")
        try:
            parts = boundary_cron.strip().split()
            if len(parts) >= 2:
                mm = int(parts[0])
                hh = int(parts[1])
                if 0 <= mm < 60 and 0 <= hh < 24:
                    h, m = hh, mm
                    has_boundary = True
        except Exception:
            pass

    if not db_path.exists():
        raise FileNotFoundError(f"❌ 数据库不存在: {db_path}")

    conn, tmp_db_path = _open_db_readonly(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = _read_conversation_rows(conn, target_user_id)
    except Exception as e:
        raise RuntimeError(f"❌ 读取数据库失败: {e}")
    finally:
        _close_db_conn(conn, tmp_db_path)

    if not rows:
        print(f"⚠️ 没有找到用户 {target_user_id} 的聊天记录")
        return 0

    daily_json = defaultdict(list)
    daily_meta = defaultdict(dict)

    for row in rows:
        cid = row["conversation_id"] if "conversation_id" in row.keys() else None
        row_content = decode_json_unicode(row["content"])
        if isinstance(row_content, str):
            try:
                row_content = json.loads(row_content)
            except Exception:
                continue
        if not isinstance(row_content, list):
            continue

        row_compressed = history_has_compression_summary(row_content)
        if row_compressed and target_date:
            daily_meta[target_date]["compression_summary_detected"] = True
        initial_timestamp = extract_timestamp(
            canonical_json(row_content), timezone_name=timezone
        )
        parser = HistoryMessageParser(
            username=username,
            ai_name=ai_name,
            max_user_chars=max_user_chars,
            max_assistant_chars=max_assistant_chars,
            skip_cron_notes=True,
            include_compression_summary=include_compression_summary,
            timezone=timezone,
        )
        parser.reset(initial_timestamp)

        for turn in tracked_turns(row_content):
            entries, turn_meta = parser.parse_turn(turn)
            if entries and all(
                is_synthetic_compression_summary_entry(entry)
                for entry in entries
            ):
                for entry in entries:
                    entry = dict(entry)
                    if not entry.get("timestamp"):
                        if not target_date:
                            continue
                        entry["timestamp"] = f"{target_date} 00:00:00"
                        entry_date_key = target_date
                        entry_excluded = False
                    else:
                        entry_date_key, entry_excluded = compute_logical_date(
                            entry.get("timestamp"),
                            h,
                            m,
                            has_boundary,
                            timezone_name=timezone,
                        )
                    if entry_excluded:
                        continue
                    if target_date and entry_date_key != target_date:
                        continue
                    if cid:
                        entry["conversation_id"] = str(cid)
                    daily_json[entry_date_key].append(entry)
                    if row_compressed:
                        daily_meta[entry_date_key][
                            "compression_summary_detected"
                        ] = True
                continue

            turn_ts = turn_meta.get("timestamp") or parser.timestamp
            turn_date_key, turn_excluded = compute_logical_date(
                turn_ts, h, m, has_boundary, timezone_name=timezone
            )
            if turn_excluded:
                continue
            if target_date and turn_date_key != target_date:
                continue
            if turn_meta.get("nickname"):
                daily_meta[turn_date_key]["nickname"] = turn_meta["nickname"]
            if turn_meta.get("group_name"):
                daily_meta[turn_date_key]["group_name"] = turn_meta["group_name"]

            for entry in entries:
                entry = dict(entry)
                entry_date_key, entry_excluded = compute_logical_date(
                    entry.get("timestamp"),
                    h,
                    m,
                    has_boundary,
                    timezone_name=timezone,
                )
                if entry_excluded:
                    continue
                if target_date and entry_date_key != target_date:
                    continue
                if cid:
                    entry["conversation_id"] = str(cid)
                daily_json[entry_date_key].append(entry)
                if row_compressed:
                    daily_meta[entry_date_key]["compression_summary_detected"] = True

    extracted_count = 0
    date_keys = list(daily_json.keys())
    if (
        merge_existing
        and target_date
        and target_date not in daily_json
        and daily_meta.get(target_date, {}).get("compression_summary_detected")
    ):
        date_keys.append(target_date)

    for date_key in date_keys:
        new_messages = daily_json.get(date_key, [])

        safe_user_id = target_user_id.replace(":", "_") if target_user_id else ""
        output_txt = output_dir / f"{date_key}_dialog_{safe_user_id}.txt"
        output_json = output_dir / f"{date_key}_dialog_{safe_user_id}.json"

        if not new_messages:
            # No new core messages for this date, but a compressed core history
            # row still affects an existing realtime dialog file (pre-compression
            # messages may only survive there). Persist the warning flag.
            if merge_existing and output_json.exists():
                try:
                    with open(output_json, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                    if isinstance(existing_data, dict):
                        metadata = existing_data.get("metadata")
                        if not isinstance(metadata, dict):
                            metadata = {}
                        metadata["compression_summary_detected"] = True
                        existing_data["metadata"] = metadata
                        existing_conversations = normalize_message_timestamps(
                            existing_data.get("conversations") or [],
                            timezone,
                        )
                        if not include_compression_summary:
                            existing_conversations = [
                                msg
                                for msg in existing_conversations
                                if not is_synthetic_compression_summary_entry(msg)
                            ]
                        existing_data["conversations"] = existing_conversations
                        with open(
                            output_json, "w", encoding="utf-8", errors="replace"
                        ) as f:
                            json.dump(existing_data, f, ensure_ascii=False, indent=2)
                except Exception as e:
                    print(f"⚠️ 更新压缩标记失败 ({output_json}): {e}")
            continue

        existing_data = None
        existing_messages = []
        base_meta = {}
        if merge_existing and output_json.exists():
            try:
                with open(output_json, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                if isinstance(existing_data, dict):
                    existing_messages = existing_data.get("conversations") or []
                    if not isinstance(existing_messages, list):
                        existing_messages = []
                    base_meta = existing_data.get("metadata") or {}
                    if not isinstance(base_meta, dict):
                        base_meta = {}
                    existing_messages = normalize_message_timestamps(
                        existing_messages, timezone
                    )
            except Exception:
                existing_data = None
                existing_messages = []
                base_meta = {}

        new_summary_cids = {
            msg.get("conversation_id")
            for msg in new_messages
            if is_synthetic_compression_summary_entry(msg)
        }
        filtered_existing = []
        for msg in existing_messages:
            if is_synthetic_compression_summary_entry(msg):
                if not include_compression_summary:
                    continue
                if msg.get("conversation_id") in new_summary_cids:
                    continue
            filtered_existing.append(msg)
        existing_messages = filtered_existing
        merged_messages = merge_message_lists(existing_messages, new_messages)

        meta_info = daily_meta.get(date_key, {})
        group_name = (
            base_meta.get("group_name")
            if isinstance(base_meta, dict) and base_meta.get("group_name")
            else meta_info.get("group_name")
        )
        nickname = (
            base_meta.get("nickname")
            if isinstance(base_meta, dict) and base_meta.get("nickname")
            else meta_info.get("nickname")
        )

        # Session ID 格式为: connector:chat_type:specific_id
        # chat_type 包含 GroupMessage (群聊) 或 FriendMessage (私聊)
        is_group_by_session = "GroupMessage" in (target_user_id or "")
        is_friend_by_session = "FriendMessage" in (target_user_id or "")
        specific_id = (
            target_user_id.split(":")[-1]
            if target_user_id and ":" in target_user_id
            else (target_user_id or "")
        )

        if not group_name and is_group_by_session:
            group_name = find_historical_group_name(
                output_dir,
                date_key,
                target_user_id,
                exclude_path=output_json,
            )

        if group_name:
            chat_type_desc = f"群聊 - {group_name}"
            chat_type_val = "group"
        elif is_group_by_session:
            chat_type_desc = f"群聊 - ID: {specific_id}"
            chat_type_val = "group"
        elif nickname:
            chat_type_desc = f"私聊 - {nickname}"
            chat_type_val = "private"
        elif is_friend_by_session:
            chat_type_desc = f"私聊 - ID: {specific_id}"
            chat_type_val = "private"
        elif base_meta.get("chat_type") in ("group", "private"):
            chat_type_val = base_meta.get("chat_type")
            chat_type_desc = "未提供场景元数据的对话记录"
        else:
            chat_type_desc = "未提供场景元数据的对话记录"
            chat_type_val = "private"

        header_lines = [
            "==================================================",
            f"对话场景: [{chat_type_desc}]",
            f"对话标识: {target_user_id}",
            "==================================================",
            "",
            "",
        ]

        txt_lines = [
            f"[{msg.get('timestamp', '')}] {msg.get('role', 'unknown')}: {msg.get('content', '')}"
            for msg in merged_messages
        ]
        with open(output_txt, "w", encoding="utf-8", errors="replace") as f:
            f.write("".join(header_lines) + "\n".join(txt_lines))

        metadata = dict(base_meta) if isinstance(base_meta, dict) else {}
        metadata.update(
            {
                "date": date_key,
                "total_messages": len(merged_messages),
                "platform": base_meta.get("platform") or platform,
                "compression_summary_detected": bool(
                    meta_info.get("compression_summary_detected")
                    or base_meta.get("compression_summary_detected")
                ),
                "session_id": base_meta.get("session_id") or target_user_id,
                "chat_type": chat_type_val,
                "group_name": group_name,
                "nickname": nickname,
            }
        )
        metadata.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))

        json_output = {"metadata": metadata, "conversations": merged_messages}

        with open(output_json, "w", encoding="utf-8", errors="replace") as f:
            json.dump(json_output, f, ensure_ascii=False, indent=2)

        extracted_count += len(new_messages)
        print(f"📄 已输出：{output_json}")

    return extracted_count
