"""Regression tests for multi-session isolation in realtime dialog collection (issue #32)."""

import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace


def _load_plugin_class():
    # Stub heavy external/AstrBot modules so main.py can be imported in isolation.
    def _ensure_mod(name: str, attrs: dict | None = None):
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        return mod

    if "astrbot" not in sys.modules:
        _ensure_mod("jieba")
        _ensure_mod("jieba.analyse")
        _ensure_mod("numpy")
        _ensure_mod("astrbot")
        _ensure_mod("astrbot.api", {"logger": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None, debug=lambda *a, **k: None), "llm_tool": lambda *a, **k: (lambda fn: fn)})

        class _Filter:
            PermissionType = SimpleNamespace(ADMIN="admin", MEMBER="member")

            def __getattr__(self, _):
                def _dec(*a, **k):
                    def _wrap(fn):
                        fn.command = lambda *ca, **ck: (lambda cf: cf)
                        return fn
                    return _wrap
                return _dec

        _ensure_mod("astrbot.api.event", {"filter": _Filter(), "AstrMessageEvent": object})
        _ensure_mod(
            "astrbot.api.star",
            {
                "Context": object,
                "Star": type("Star", (), {"__init__": lambda self, ctx=None: None}),
                "register": lambda *a, **k: (lambda cls: cls),
                "StarTools": object,
            },
        )
        _ensure_mod("astrbot.api.provider", {"ProviderRequest": object})
        _ensure_mod("astrbot.core")
        _ensure_mod("astrbot.core.conversation_mgr", {"Conversation": object})

    repo_root = Path(__file__).resolve().parent.parent
    pkg_name = "aplr_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(repo_root)]
        sys.modules[pkg_name] = pkg
        _ensure_mod(f"{pkg_name}.database", {"MemoryDB": object})
        _ensure_mod(f"{pkg_name}.summarizer", {"DailySummarizer": object, "extract_json": lambda x: x})
        _ensure_mod(f"{pkg_name}.memory_consolidation", {"ThematicConsolidator": object})
        _ensure_mod(f"{pkg_name}.chat_history_extract", {"clean_dialogue_with_different_limits": lambda **k: 0})

    mod = importlib.import_module(f"{pkg_name}.main")
    return mod.LocalReminiscencePlugin


LocalReminiscencePlugin = _load_plugin_class()


def _make_stub_plugin(tmp_path: Path):
    plugin = object.__new__(LocalReminiscencePlugin)
    plugin.config = {"realtime_recording": True, "day_boundary_config": {}}
    plugin.dialog_folder = tmp_path
    plugin.ai_name = "AI"
    plugin.username = "User"
    plugin.context = SimpleNamespace(conversation_manager=None)
    plugin._is_in_exclusion_window = lambda now: False
    plugin._get_logical_date = lambda now: "2026-06-15"
    return plugin


def test_realtime_log_records_conversation_id(tmp_path: Path):
    plugin = _make_stub_plugin(tmp_path)
    umo = "default:FriendMessage:F5708849EB052DF467101C70A8284054"

    ev_a = SimpleNamespace(
        unified_msg_origin=umo,
        get_extra=lambda k, d=None: "conv-aaa" if k == "conversation_id" else d,
    )
    ev_b = SimpleNamespace(
        unified_msg_origin=umo,
        conversation_id="conv-bbb",
    )

    plugin._append_to_realtime_log(umo, "User", "Session A msg 1", event=ev_a)
    plugin._append_to_realtime_log(umo, "User", "Session B msg 1", event=ev_b)
    plugin._append_to_realtime_log(umo, "AI", "Session A reply 1", event=ev_a, conversation_id="conv-aaa")

    dialog_file = tmp_path / "2026-06-15_dialog_default_FriendMessage_F5708849EB052DF467101C70A8284054.json"
    assert dialog_file.exists()
    saved = json.loads(dialog_file.read_text(encoding="utf-8"))
    convs = saved["conversations"]
    assert len(convs) == 3
    assert convs[0]["conversation_id"] == "conv-aaa"
    assert convs[1]["conversation_id"] == "conv-bbb"
    assert convs[2]["conversation_id"] == "conv-aaa"


def test_group_conversations_separates_interleaved_sessions():
    interleaved = [
        {"timestamp": "2026-06-15 10:00:00", "role": "User", "content": "A1", "conversation_id": "conv-a"},
        {"timestamp": "2026-06-15 10:00:05", "role": "User", "content": "B1", "conversation_id": "conv-b"},
        {"timestamp": "2026-06-15 10:00:10", "role": "AI", "content": "A2", "conversation_id": "conv-a"},
        {"timestamp": "2026-06-15 10:00:15", "role": "AI", "content": "B2", "conversation_id": "conv-b"},
    ]
    groups = LocalReminiscencePlugin._group_conversations_by_session(interleaved)
    assert len(groups) == 2
    assert groups[0][0] == "conv-a"
    assert [m["content"] for m in groups[0][1]] == ["A1", "A2"]
    assert groups[1][0] == "conv-b"
    assert [m["content"] for m in groups[1][1]] == ["B1", "B2"]

    # Legacy entries without conversation_id stay in a single group in original order
    legacy = [
        {"timestamp": "2026-06-15 10:00:00", "role": "User", "content": "L1"},
        {"timestamp": "2026-06-15 10:00:10", "role": "AI", "content": "L2"},
    ]
    legacy_groups = LocalReminiscencePlugin._group_conversations_by_session(legacy)
    assert len(legacy_groups) == 1
    assert legacy_groups[0][0] is None
    assert [m["content"] for m in legacy_groups[0][1]] == ["L1", "L2"]


def test_get_conversation_id_async_fallback(tmp_path: Path):
    plugin = _make_stub_plugin(tmp_path)

    async def _get_curr(umo):
        return f"mgr-{umo}"

    plugin.context = SimpleNamespace(
        conversation_manager=SimpleNamespace(get_curr_conversation_id=_get_curr)
    )
    req_with_cid = SimpleNamespace(conversation=SimpleNamespace(cid="req-cid-1"))
    cid1 = asyncio.run(plugin._get_conversation_id(SimpleNamespace(), "u1", req=req_with_cid))
    assert cid1 == "req-cid-1"

    cid2 = asyncio.run(plugin._get_conversation_id(SimpleNamespace(), "u1", req=None))
    assert cid2 == "mgr-u1"
