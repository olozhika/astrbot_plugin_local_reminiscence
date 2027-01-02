import os
import asyncio
import contextvars
import functools
import hashlib
import inspect
import json
import math
import re
import sqlite3
import threading
import time
import jieba
import jieba.analyse
from datetime import datetime
from pathlib import Path
from typing import List
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register, StarTools
from astrbot.api import logger, llm_tool
from astrbot.api.provider import ProviderRequest
from astrbot.core.conversation_mgr import Conversation

_has_on_agent_done = False
try:
    from astrbot.core.star.register import (
        register_on_agent_done as _register_on_agent_done,
    )
    from astrbot.cli import __version__ as _astrbot_version
    from astrbot.core.utils.version_comparator import VersionComparator

    if VersionComparator.compare_version(_astrbot_version, "4.23.2") >= 0:
        _has_on_agent_done = True
except Exception:
    pass
from .database import MemoryDB
from .summarizer import DailySummarizer, extract_json
from .memory_consolidation import ThematicConsolidator
from .chat_history_extract import (
    clean_dialogue_with_different_limits,
    find_historical_group_name,
)
from .history_parser import (
    anchor_matches,
    compute_logical_date,
    decode_json_unicode,
    entry_fingerprint,
    extract_group_name,
    find_insert_index,
    group_conversations_by_session,
    is_compression_summary_entry,
    is_in_exclusion_window,
    is_synthetic_compression_summary_entry,
    logical_date_from_datetime,
    merge_message_lists,
    normalize_message_timestamps,
    normalize_timestamp,
    now_in_timezone,
    parse_timestamp,
)
from .history_watcher import HistoryWatcher, PreparedUpdate
from .chunking import chunk_session_messages
import random
import shutil
import subprocess
import sys
import numpy as np

# Marks core conversation-history writes initiated by APLR itself so the
# in-process history tap does not feed them back into the realtime watcher.
_APLR_SELF_HISTORY_WRITE = contextvars.ContextVar(
    "aplr_self_history_write", default=False
)

# 自指代词：句子里出现这些词时，说明用户在问与说话人本人有关的经历，
# 此时才把说话人作为检索信号附加到查询上。
# 与向量化时的替换规则保持一致，用 (?<!自) 排除“自我”这类复合词；
# 但不排除“我们”，因为“我们”同样是自指，需要触发门控。
_SELF_REFERENCE = re.compile(r"(?<!自)我|咱们|咱")
# 查询是否包含中文字符；纯非中文查询不走 FTS 组合门控。
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


@register(
    "local_reminiscence", "olozhika", "基于定时总结和向量化的本地记忆插件", "1.4.4"
)
class LocalReminiscencePlugin(Star):
    _bg_tasks = []
    _last_summary_run_time = None
    _last_close_run_time = None
    _active_cron_records = {}
    _active_cron_umos = {}
    _last_cron_key = None
    _running_summaries = set()
    _daily_summary_locks = {}

    def __init__(self, context: Context, config: any = None):
        super().__init__(context)
        self.context = context
        self.config = config if config else {}
        self._history_watcher = None
        self._history_watcher_task = None
        self._history_poller_task = None
        self._history_tap_records = []
        self._history_poll_hashes = {}
        self._history_poll_stat = None
        self._dialog_file_locks = {}
        self._realtime_watcher_ready = False
        self._history_watcher_initializing = False
        self._startup_hook_fingerprints = {}
        self._data_dir = None

        # 兼容旧版默认配置：v1.4.3 把 auto_recall_threshold 的语义从“逐条过滤”
        # 改为“查询级组合阈值”，默认值从 45.0 提到 66.0。旧配置文件中保留的
        # 45.0 在新语义下会导致门控几乎不弃权，检测到该旧默认值时自动迁移。
        try:
            threshold_val = self.config.get("auto_recall_threshold", 66.0)
            if isinstance(threshold_val, (int, float)) and abs(
                float(threshold_val) - 45.0
            ) < 1e-6:
                self.config["auto_recall_threshold"] = 66.0
                save_config = getattr(self.config, "save_config", None)
                if callable(save_config):
                    save_config()
                logger.info(
                    "[APLR] 检测到旧版 auto_recall_threshold=45.0，已自动迁移为 66.0"
                )
        except Exception as e:
            logger.warning(f"[APLR] 自动迁移 auto_recall_threshold 失败: {e}")

        # 预先获取离线模式和镜像设置，确保后续操作（包括依赖检查）尊重这些设置
        def to_bool(value, default=False):
            if isinstance(value, bool):
                return value
            if value is None:
                return default
            if isinstance(value, str):
                return value.strip().lower() in ["1", "true", "yes", "on"]
            return bool(value)

        self.offline_mode = to_bool(self.config.get("offline_mode", False))
        self.hf_endpoint = self.config.get(
            "hf_endpoint", "https://hf-mirror.com"
        ).strip()

        if self.offline_mode:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            os.environ.pop("HF_HUB_OFFLINE", None)
            if self.hf_endpoint:
                os.environ["HF_ENDPOINT"] = self.hf_endpoint
            else:
                os.environ.pop("HF_ENDPOINT", None)

        # 动态检测并安装 torch (CPU版)
        try:
            import torch
            import sentence_transformers
            import chromadb
            import sklearn

            logger.info("[APLR] 已检测到 AI 相关依赖，跳过安装。")
        except ImportError:
            if self.offline_mode:
                logger.warning(
                    "[APLR] 离线模式已开启，但未检测到 AI 依赖。请先关闭离线模式以安装依赖。"
                )
            else:
                logger.info(
                    "[APLR] 未检测到 AI 依赖，正在后台安装 CPU 版 torch 及相关库 (这可能需要几分钟)..."
                )
                try:
                    # 1. 先安装 torch CPU 版
                    subprocess.check_call(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "install",
                            "torch",
                            "--index-url",
                            "https://download.pytorch.org/whl/cpu",
                        ]
                    )
                    # 2. 再安装 sentence-transformers, chromadb, scikit-learn
                    pip_cmd = [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "sentence-transformers",
                        "chromadb",
                        "scikit-learn",
                    ]
                    if self.hf_endpoint:
                        # 如果配置了 hf_endpoint (通常是境内镜像)，则使用国内 PyPI 镜像加速依赖安装
                        pip_cmd.extend(
                            ["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
                        )
                    subprocess.check_call(pip_cmd)
                    logger.info("[APLR] AI 依赖安装成功！")
                except Exception as e:
                    logger.error(f"[APLR] AI 依赖安装失败: {e}")

        # 在确保 torch 可能已安装后，再导入依赖 torch 的模块
        from .vector_db import VectorDB

        # 获取配置项
        dialog_folder_rel = self.config.get("dialog_folder", "APLR_chat_history")
        memory_db_path_rel = self.config.get("memory_db_path", "APLR_DailyReview.db")
        vector_db_path_rel = self.config.get("vector_db_path", "APLR_VectorDB")

        data_dir = StarTools.get_data_dir("astrbot_plugin_local_reminiscence")
        self._data_dir = data_dir

        # AstrBot 核心数据库 (data_v4.db) 定位：
        # 插件数据目录位于 <AstrBot>/data/plugin_data/<插件名>，向上两级即 AstrBot 的 data 根目录。
        # 不能依赖 Path.cwd()：指令由聊天触发时进程 cwd 是沙盒 workspaces 目录而非 AstrBot 根目录。
        data_root = data_dir.parent.parent
        core_db_candidates = [
            data_root / "data_v4.db",
            Path.cwd() / "data" / "data_v4.db",
        ]
        self.core_db_path = next(
            (p for p in core_db_candidates if p.exists()), core_db_candidates[0]
        )
        self.data_root = data_root

        # 路径解析逻辑：优先考虑绝对路径，否则相对于插件数据目录
        def resolve_path(path_str, data_path):
            p = Path(path_str)
            if p.is_absolute():
                return p
            return (data_path / p).resolve()

        self.dialog_folder = resolve_path(dialog_folder_rel, data_dir)
        self.db_path = resolve_path(memory_db_path_rel, data_dir)
        self.vector_db_path = resolve_path(vector_db_path_rel, data_dir)
        self.target_user_id_list = self.config.get(
            "target_user_id_list", ["Lanya_QQ:FriendMessage:947628188"]
        )
        self.username = self.config.get("username", "olozhika")
        self.ai_name = self.config.get("ai_name", "Lanya")
        embedding_model = self.config.get(
            "embedding_model", "paraphrase-multilingual-MiniLM-L12-v2"
        )
        embedding_cache_dir_rel = self.config.get(
            "embedding_cache_dir", "APLR_ModelCache"
        )

        embedding_trust_remote_code = to_bool(
            self.config.get("embedding_trust_remote_code", False)
        )
        embedding_cache_dir = None
        if embedding_cache_dir_rel:
            embedding_cache_dir = resolve_path(embedding_cache_dir_rel, data_dir)

        # 确保目录存在
        self.dialog_folder.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        if embedding_cache_dir:
            embedding_cache_dir.mkdir(parents=True, exist_ok=True)

        # 初始化数据库
        self.db = MemoryDB(str(self.db_path))
        self.vector_db = VectorDB(
            str(self.vector_db_path),
            model_name=embedding_model,
            model_cache_dir=str(embedding_cache_dir) if embedding_cache_dir else None,
            hf_endpoint=self.hf_endpoint,
            trust_remote_code=embedding_trust_remote_code,
            offline_mode=self.offline_mode,
            ai_name=self.ai_name,
            idle_timeout=self.config.get("model_idle_timeout", -1),
            db=self.db,
        )

        # 启动背景检测任务并且管理旧任务防止热重载重复运行
        try:
            curr_task = asyncio.current_task()
            for task in asyncio.all_tasks():
                if task == curr_task:
                    continue
                try:
                    t_name = task.get_name()
                    if t_name and t_name.startswith("APLR_"):
                        task.cancel()
                        logger.debug(
                            f"[APLR] 检测并通过全局 event loop 取消已存在的后台任务: {t_name}"
                        )
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"[APLR] 扫描并取消全局残留后台任务时异常: {e}")

        while self.__class__._bg_tasks:
            old_task = self.__class__._bg_tasks.pop()
            if not old_task.done():
                old_task.cancel()
                logger.debug(
                    f"[APLR] 已取消热重载前的旧后台任务: {old_task.get_name() if hasattr(old_task, 'get_name') else old_task}"
                )

        t1 = asyncio.create_task(
            self._model_idle_check_loop(), name="APLR_model_idle_check"
        )
        t2 = asyncio.create_task(
            self._auto_summary_check_loop(), name="APLR_auto_summary_check"
        )
        self.__class__._bg_tasks.extend([t1, t2])

        # 启动时检测旧格式事件向量（v1.4.3 之前 id 直接是 event_id 且无 metadata）
        # 或缺失向量的事件，发现后在后台自动重建为分块格式，不需要手动执行
        # vectorize all。
        try:
            legacy_count = self.vector_db.count_legacy_event_vectors()
            missing_count = (
                self._count_missing_event_vectors() if legacy_count == 0 else 0
            )
            if legacy_count > 0 or missing_count > 0:
                logger.info(
                    f"[APLR] 检测到 {legacy_count} 条旧格式向量、{missing_count} 条缺失向量，"
                    "后台自动重新向量化全部事件..."
                )
                t3 = asyncio.create_task(
                    self._auto_repair_event_vectors(),
                    name="APLR_auto_repair_event_vectors",
                )
                self.__class__._bg_tasks.append(t3)
        except Exception as _e:
            logger.warning(f"[APLR] 启动时检查向量格式失败: {_e}")

        # 延迟初始化固化器，因为需要 LLM 函数
        self.consolidator = None

        # 启动时自动回填：如果已有节点和事件但没有任何关联，自动执行一次全量回填
        try:
            if (
                self.db.has_any_node_relations() is False
                and self.db.get_event_count() > 0
                and self.db.get_node_count() > 0
            ):
                logger.info(
                    "[APLR] 检测到节点与事件均存在但无关联，自动执行首次回填..."
                )
                updated = self.db.backfill_node_relations(ai_name=self.ai_name)
                logger.info(f"[APLR] 首次自动回填完成，更新了 {updated} 个节点。")
        except Exception as _e:
            logger.warning(f"[APLR] 启动时自动回填失败: {_e}")

        # 兼容旧版本：如果 last_threshold 已存在但 last_consolidation_event_count 缺失，
        # 自动用当前事件数补上，使聚类提醒翻倍检测恢复正常。
        try:
            if (
                self.db.get_consolidation_config("last_threshold") is not None
                and self.db.get_consolidation_config("last_consolidation_event_count")
                is None
            ):
                count = self.db.get_event_count()
                self.db.set_consolidation_config(
                    "last_consolidation_event_count", str(count)
                )
                logger.info(
                    f"[APLR] 旧版本兼容：补充 last_consolidation_event_count = {count}"
                )
        except Exception as _e:
            logger.warning(f"[APLR] 补充 consolidation 配置失败: {_e}")

        try:
            from astrbot.core.star.star_handler import star_handlers_registry
            from astrbot.core.star.star import star_map

            my_module = self.__class__.__module__
            my_handlers = star_handlers_registry.get_handlers_by_module_name(my_module)
            logger.info(
                f"[APLR] Plugin loaded. module={my_module}, "
                f"handlers_in_registry={len(my_handlers)}, "
                f"star_map_active={star_map.get(my_module, None) and star_map[my_module].activated}"
            )
        except Exception as _diag_e:
            logger.warning(f"[APLR] Plugin load log failed: {_diag_e}")

    def _parse_cron_time(self, cron_str: str) -> tuple[int, int]:
        """从 cron 字符串中解析出小时和分钟。
        假定格式为 'm h * * *' (例如 '0 4 * * *')。如果是其他复杂/不合法格式，兜底返回 (4, 0) 代表凌晨4点。
        """
        try:
            parts = cron_str.strip().split()
            if len(parts) >= 2:
                minute = int(parts[0])
                hour = int(parts[1])
                if 0 <= minute < 60 and 0 <= hour < 24:
                    return hour, minute
        except Exception as e:
            logger.error(f"[APLR] 解析 cron 发生异常 '{cron_str}': {e}")
        return 4, 0  # 默认凌晨 4:00

    def _get_bot_timezone(self) -> str | None:
        """读取 AstrBot 全局时区配置（如 Asia/Shanghai）。"""
        try:
            if self.context is not None and hasattr(self.context, "get_config"):
                bot_config = self.context.get_config()
                if bot_config is not None and hasattr(bot_config, "get"):
                    tz_value = bot_config.get("timezone")
                    if tz_value:
                        tz_name = str(tz_value).strip()
                        if tz_name:
                            return tz_name
        except Exception:
            pass
        return None

    def _now_local(self) -> datetime:
        """获取 AstrBot 配置时区下的当前时间。"""
        return now_in_timezone(self._get_bot_timezone())

    def _get_logical_date(self, dt: datetime) -> str:
        """获取给定时间的逻辑日期（按 AstrBot 配置时区解释）。"""
        boundary_conf = self.config.get("day_boundary_config", {})
        boundary_cron = boundary_conf.get("boundary_cron", "0 4 * * *")
        h, m = self._parse_cron_time(boundary_cron)
        return logical_date_from_datetime(
            dt,
            h,
            m,
            timezone_name=self._get_bot_timezone(),
        )

    def _get_completed_logical_date(self) -> str:
        """获取刚刚结束的逻辑日期。如果是自动总结，应该针对此日期进行。"""
        # 稍微拨回 5 分钟
        from datetime import timedelta

        past_time = self._now_local() - timedelta(minutes=5)
        return self._get_logical_date(past_time)

    def _is_in_exclusion_window(self, dt: datetime) -> bool:
        """检查给定时间是否在 [boundary_time, boundary_time + 10min) 的排除窗口内"""
        boundary_conf = self.config.get("day_boundary_config", {})
        boundary_cron = boundary_conf.get("boundary_cron", "0 4 * * *")
        h, m = self._parse_cron_time(boundary_cron)
        return is_in_exclusion_window(
            dt,
            h,
            m,
            timezone_name=self._get_bot_timezone(),
        )

    async def _auto_summary_check_loop(self):
        """自动后台任务（每日总结和会话结束重置）触发检测循环（每分钟检查一次）"""
        while True:
            try:
                await asyncio.sleep(60)

                # 读取配置
                boundary_conf = self.config.get("day_boundary_config", {})
                auto_summary = boundary_conf.get("auto_summary_enabled", False)
                auto_end = boundary_conf.get("auto_end_session", False)
                if not auto_summary and not auto_end:
                    continue

                boundary_cron = boundary_conf.get("boundary_cron", "0 4 * * *")
                h, m = self._parse_cron_time(boundary_cron)
                now = self._now_local()

                # 1. 自动每日总结 (+1 分钟)
                if auto_summary:
                    target_h = h
                    target_m = m + 1
                    if target_m >= 60:
                        target_m %= 60
                        target_h = (target_h + 1) % 24

                    if now.hour == target_h and now.minute == target_m:
                        current_trigger_key = (now.date(), target_h, target_m)
                        if self.__class__._last_summary_run_time != current_trigger_key:
                            self.__class__._last_summary_run_time = current_trigger_key
                            logger.info(
                                f"[APLR] 触发自动每日总结：当前时间符合{boundary_cron} + 1min 时间点 ({target_h:02d}:{target_m:02d})"
                            )
                            target_date = self._get_completed_logical_date()
                            await self._run_automatic_daily_summary(target_date)

                # 2. 自动关闭所有激活会话 (+9 分钟)
                if auto_end:
                    target_h = h
                    target_m = m + 9
                    if target_m >= 60:
                        target_m %= 60
                        target_h = (target_h + 1) % 24

                    if now.hour == target_h and now.minute == target_m:
                        current_trigger_key = (now.date(), target_h, target_m)
                        if self.__class__._last_close_run_time != current_trigger_key:
                            self.__class__._last_close_run_time = current_trigger_key
                            logger.info(
                                f"[APLR] 触发自动结束/重置上下文会话：当前时间符合{boundary_cron} + 9min 时间点 ({target_h:02d}:{target_m:02d})"
                            )
                            await self._close_all_active_sessions()
            except Exception as e:
                logger.error(f"[APLR] 自动后台任务检测循环发生异常: {e}")

    async def _close_all_active_sessions(self):
        """关闭/重置所有当前有记录的活页 Session (通过清空内存缓存和 sel_conv_id 实现下一次说话自动切换新会话)"""
        logger.info("[APLR] 自动结束/重置所有激活中的对话上下文任务开始运行...")
        try:
            from astrbot.core import sp
            from astrbot.core.utils.active_event_registry import active_event_registry

            conv_mgr = self.context.conversation_manager

            # Helper to robustly extract properties regardless of object structure (dict, obj, tuple)
            def get_val(obj, attr_name, default=None):
                if obj is None:
                    return default
                if isinstance(obj, dict):
                    return obj.get(attr_name, default)
                if hasattr(obj, attr_name):
                    return getattr(obj, attr_name, default)
                if isinstance(obj, (tuple, list)):
                    if len(obj) == 1:
                        return get_val(obj[0], attr_name, default)
                    cols = [
                        "user_id",
                        "cid",
                        "created_at",
                        "updated_at",
                        "title",
                        "persona_id",
                    ]
                    if attr_name in cols and len(obj) == len(cols):
                        return obj[cols.index(attr_name)]
                return default

            # 1. 搜集所有当前的会话 UMO (除了拉取 DB, 也需要包含内存中那些未同步或在活动中的 session)
            res = await conv_mgr.db.get_all_conversations(page=1, page_size=2000)
            if isinstance(res, tuple):
                convs = res[0]
            else:
                convs = res

            # 使用集合去重
            umos = {
                get_val(conv, "user_id") for conv in convs if get_val(conv, "user_id")
            }

            # 把内存中 session_conversations 里的 session UMO 也合并进来
            for umo in list(conv_mgr.session_conversations.keys()):
                umos.add(umo)

            closed_count = 0
            for umo in umos:
                if not umo:
                    continue

                # 获取当前的对话 ID 并进行状态验证
                curr_cid = await conv_mgr.get_curr_conversation_id(umo)
                if not curr_cid:
                    continue

                # 查询当前对话的详细内容，只有存在内容(不为空)的活跃会话才会被处理重置
                conv = await conv_mgr.db.get_conversation_by_id(curr_cid)
                conv_content = get_val(conv, "content")
                if conv and conv_content and len(conv_content) > 0:
                    # 停止对该 UMO 正在后台运行的所有事件
                    active_event_registry.request_agent_stop_all(umo)

                    # 关键操作：清除内存对该 UMO 当前 selected 对话的缓存指向
                    conv_mgr.session_conversations.pop(umo, None)

                    # 关键操作：移去偏好设置，切断关联。下次说话触发 _get_session_conv 会由于 get_curr_conversation_id(umo) 为空而触发全新 new_conversation
                    await sp.session_remove(umo, "sel_conv_id")

                    closed_count += 1

            logger.info(
                f"[APLR] 自动结束/重置所有旧会话上下文执行完毕。共安全移除了 {closed_count} 个活跃会话的当前指针 (历史数据完好保留在数据库中)。"
            )
        except Exception as e:
            logger.error(
                f"[APLR] 自动结束/重置所有会话上下文时发生异常: {e}", exc_info=True
            )

    async def _run_automatic_daily_summary(self, target_date: str):
        logger.info(f"[APLR] 开始执行自动每日总结，日期: {target_date}")
        try:
            async for result in self._daily_summary_logic(
                event=None, date_str=target_date
            ):
                # 消费生成器
                pass
            logger.info(f"[APLR] 自动每日总结执行完毕，日期: {target_date}")
        except Exception as e:
            logger.error(f"[APLR] 自动每日总结执行遭遇异常: {e}", exc_info=True)

    async def _model_idle_check_loop(self):
        """向量模型闲置检测循环"""
        while True:
            try:
                await asyncio.sleep(600)  # 每 10 分钟检查一次
                if hasattr(self, "vector_db"):
                    self.vector_db.check_and_unload_model()
            except Exception as e:
                logger.error(f"[APLR] 向量模型闲置检测任务异常: {e}")

    def _is_session_matching(self, unified_id: str) -> bool:
        """检查会话ID是否匹配监测配置"""
        if not unified_id:
            return False
        target_list = (
            list(self.target_user_id_list)
            if isinstance(self.target_user_id_list, list)
            else [self.target_user_id_list]
        )
        if len(target_list) == 1 and str(target_list[0]).strip().lower() == "all":
            return True
        return unified_id in target_list

    def _open_core_db_readonly(self, db_path):
        """Open a read-only sqlite3 connection to the AstrBot core database.

        The core database runs in WAL mode, and the main AstrBot process holds
        it open for read/write. Opening a second connection from within the
        plugin can trigger ``disk I/O error`` on some filesystems (network
        mounts, containers, FUSE) because WAL mode requires a shared-memory
        file (``-shm``) that may be inaccessible.

        ``timeout=`` only helps with ``SQLITE_BUSY`` (lock contention); it does
        NOT help with ``SQLITE_IOERR`` (disk I/O error). This helper tries
        multiple strategies in order:

        1. Read-only URI mode (``mode=ro``) — still needs ``-shm`` for WAL.
        2. Immutable URI mode (``immutable=1``) — bypasses WAL entirely, reads
           only the main ``.db`` file. May miss uncheckpointed WAL data, but
           for historical daily summaries this is acceptable.
        3. Copy the ``.db`` (and ``-wal``/``-shm`` if present) to a temp file
           and read the copy — fully decouples from the main process's locks.

        Returns ``(conn, tmp_path)`` where ``tmp_path`` is ``None`` unless the
        connection was opened from a temp copy. The caller must pass both to
        ``_close_core_db_conn`` so the temp copy can be cleaned up.
        """
        import sqlite3
        import tempfile
        import time as _time

        p = Path(db_path)
        if not p.exists():
            raise FileNotFoundError(f"❌ 数据库不存在: {p}")

        # Strategy 1: read-only URI (reads WAL if accessible)
        conn = None
        try:
            conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=35)
            conn.execute("SELECT 1").fetchone()
            return conn, None
        except Exception as e1:
            self._close_core_db_conn(conn, None)
            logger.warning(
                f"[APLR] read-only DB open failed ({e1}), trying immutable mode..."
            )

        # Strategy 2: immutable URI (bypasses WAL, reads main file only)
        conn = None
        try:
            conn = sqlite3.connect(f"file:{p}?immutable=1", uri=True)
            conn.execute("SELECT 1").fetchone()
            logger.info("[APLR] Opened core DB in immutable mode (bypassing WAL).")
            return conn, None
        except Exception as e2:
            self._close_core_db_conn(conn, None)
            logger.warning(
                f"[APLR] immutable DB open failed ({e2}), trying copy strategy..."
            )

        # Strategy 3: copy the database file and read the copy
        import shutil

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
        except Exception as e3:
            self._close_core_db_conn(conn, tmp_db)
            raise RuntimeError(
                f"❌ 无法读取核心数据库 (tried ro/immutable/copy): {e3}"
            )
        logger.info(f"[APLR] Opened core DB from temp copy: {tmp_db}")
        return conn, tmp_db

    @staticmethod
    def _close_core_db_conn(conn, tmp_path=None):
        """Close a connection opened by _open_core_db_readonly and clean up temp copy."""
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if tmp_path:
            tmp = Path(tmp_path)
            for path in (
                tmp,
                Path(str(tmp) + "-wal"),
                Path(str(tmp) + "-shm"),
            ):
                try:
                    path.unlink(missing_ok=True)
                except Exception:
                    pass

    def _get_effective_user_ids(self, date_str: str = None) -> List[str]:
        """获取需要导出的实际会话ID列表，当配置为['all']时自动检索所有用户的ID"""
        target_list = (
            list(self.target_user_id_list)
            if isinstance(self.target_user_id_list, list)
            else [self.target_user_id_list]
        )
        if len(target_list) == 1 and str(target_list[0]).strip().lower() == "all":
            effective_user_ids = []

            # 1. 扫描本地文件夹中的现有 JSON 会话记录（针对该日期已录制的情况）
            if date_str:
                try:
                    for filepath in self.dialog_folder.glob(
                        f"{date_str}_dialog_*.json"
                    ):
                        filename = filepath.name
                        prefix_len = len(f"{date_str}_dialog_")
                        suffix_len = len(".json")
                        safe_id = filename[prefix_len:-suffix_len]
                        if safe_id and safe_id not in effective_user_ids:
                            effective_user_ids.append(safe_id)
                    for filepath in self.dialog_folder.glob(
                        f"{date_str}_proactive_*.json"
                    ):
                        try:
                            with open(filepath, "r", encoding="utf-8") as f:
                                data = json.load(f)
                            session_id = (data.get("metadata") or {}).get("session_id")
                            if session_id:
                                safe_session_id = session_id.replace(":", "_")
                                if safe_session_id in effective_user_ids:
                                    effective_user_ids.remove(safe_session_id)
                                if session_id not in effective_user_ids:
                                    effective_user_ids.append(session_id)
                        except Exception as e:
                            logger.error(
                                f"[APLR] 读取主动消息日志发现会话ID失败 ({filepath}): {e}"
                            )
                except Exception as e:
                    logger.error(f"[APLR] 扫描本地 JSON 发现用户ID失败: {e}")

            # 2. 从核心数据库获取所有用户 ID（用于未开启实时录制但需提取全部的情况）
            try:
                core_db_path = self.core_db_path
                if core_db_path.exists():
                    conn, tmp_db = self._open_core_db_readonly(core_db_path)
                    try:
                        cursor = conn.cursor()
                        cursor.execute("SELECT DISTINCT user_id FROM conversations")
                        db_user_ids = [row[0] for row in cursor.fetchall() if row[0]]
                    finally:
                        self._close_core_db_conn(conn, tmp_db)
                    for db_uid in db_user_ids:
                        # 为了避免带有冒号的真正 ID 与从文件名解析的下划线 ID 重复，
                        # 如果发现它的规范化下划线版本已在列表中，先将其移除，然后追加带冒号的真实 ID
                        db_safe = db_uid.replace(":", "_")
                        if db_safe in effective_user_ids:
                            effective_user_ids.remove(db_safe)
                        if db_uid not in effective_user_ids:
                            effective_user_ids.append(db_uid)
            except Exception as e:
                logger.error(f"[APLR] 从核心数据库获取所有用户ID失败: {e}")

            if not effective_user_ids:
                effective_user_ids = ["all"]
            return effective_user_ids
        else:
            return target_list

    def _get_dialog_file_lock(self, path: Path) -> asyncio.Lock:
        key = str(path)
        lock = self._dialog_file_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._dialog_file_locks[key] = lock
        return lock

    @staticmethod
    def _load_dialog_json_sync(path: Path) -> dict:
        data = {"metadata": {}, "conversations": []}
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
                else:
                    raise ValueError("dialog json root is not an object")
            except Exception as e:
                logger.error(
                    f"[APLR] 读取实时 JSON 失败，可能存在破损 (已备份容错): {e}"
                )
                try:
                    path.rename(path.with_suffix(".json.corrupted"))
                except Exception:
                    pass
                data = {"metadata": {}, "conversations": []}
        if not isinstance(data.get("metadata"), dict):
            data["metadata"] = {}
        if not isinstance(data.get("conversations"), list):
            data["conversations"] = []
        return data

    @staticmethod
    def _read_dialog_for_summary_sync(path: Path) -> tuple[dict, bool]:
        default = {"metadata": {}, "conversations": []}
        if not path.exists():
            return default, False
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError("dialog json root is not an object")
        if not isinstance(loaded.get("metadata"), dict):
            loaded["metadata"] = {}
        if not isinstance(loaded.get("conversations"), list):
            loaded["conversations"] = []
        return loaded, True

    @staticmethod
    def _write_dialog_json_sync(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = path.with_suffix(".json.tmp")
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            temp_file.replace(path)
        except Exception as e:
            logger.error(f"[APLR] 写入实时 JSON 失败: {e}")
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except Exception:
                pass
            raise

    @staticmethod
    def _anchor_matches(entry: dict, anchor: dict, cid: str | None) -> bool:
        return anchor_matches(entry, anchor, cid)

    def _find_insert_index(
        self,
        conversations: list[dict],
        cid: str | None,
        prev_anchor: dict | None,
        next_anchor: dict | None,
    ) -> int:
        return find_insert_index(conversations, cid, prev_anchor, next_anchor)

    def _apply_dialog_delta_sync(
        self,
        dialog_file: Path,
        date_str: str,
        unified_id: str,
        conversation_id: str | None,
        entries: list[dict],
        meta: dict | None,
        prev_anchor: dict | None,
        next_anchor: dict | None,
        timezone: str | None = None,
    ) -> None:
        data = self._load_dialog_json_sync(dialog_file)
        conversations = normalize_message_timestamps(data["conversations"], timezone)
        data["conversations"] = conversations
        meta = meta if isinstance(meta, dict) else {}

        existing_proactive_keys = {
            (
                str(msg.get("timestamp", "")),
                str(msg.get("role", "")),
                str(msg.get("content", "")),
                str(msg.get("conversation_id", "")),
            )
            for msg in conversations
            if isinstance(msg, dict) and msg.get("source") == "proactive"
        }
        filtered_entries = []
        for raw_entry in entries:
            if not isinstance(raw_entry, dict):
                continue
            if is_compression_summary_entry(raw_entry):
                continue
            entry = dict(raw_entry)
            role = str(entry.get("role", ""))
            content = str(entry.get("content", ""))
            if not role or not content:
                continue
            if conversation_id and not entry.get("conversation_id"):
                entry["conversation_id"] = str(conversation_id)
            if not entry.get("fingerprint"):
                entry["fingerprint"] = entry_fingerprint(role, content)
            if entry.get("source") == "proactive":
                key = (
                    str(entry.get("timestamp", "")),
                    role,
                    content,
                    str(entry.get("conversation_id", "")),
                )
                if key in existing_proactive_keys:
                    continue
                existing_proactive_keys.add(key)
            filtered_entries.append(entry)

        if filtered_entries:
            insert_at = self._find_insert_index(
                conversations, conversation_id, prev_anchor, next_anchor
            )
            conversations[insert_at:insert_at] = filtered_entries

        metadata = data["metadata"]
        metadata["date"] = date_str
        metadata["platform"] = metadata.get("platform") or "AstrBot"
        if unified_id:
            metadata["session_id"] = unified_id
        fallback_chat_type = (
            "group" if "GroupMessage" in (unified_id or "") else "private"
        )
        metadata["chat_type"] = (
            meta.get("chat_type")
            or metadata.get("chat_type")
            or fallback_chat_type
        )
        if meta.get("group_name"):
            metadata["group_name"] = meta["group_name"]
        if meta.get("nickname"):
            metadata["nickname"] = meta["nickname"]
        metadata["total_messages"] = len(conversations)
        metadata.setdefault(
            "created_at",
            now_in_timezone(timezone)
            .replace(tzinfo=None)
            .isoformat(timespec="seconds"),
        )
        self._write_dialog_json_sync(dialog_file, data)

    async def _apply_dialog_delta(
        self,
        unified_id: str,
        conversation_id: str | None,
        entries: list[dict],
        meta: dict | None = None,
        prev_anchor: dict | None = None,
        next_anchor: dict | None = None,
    ) -> None:
        if not entries:
            return
        boundary_conf = self.config.get("day_boundary_config", {})
        h, m = self._parse_cron_time(boundary_conf.get("boundary_cron", "0 4 * * *"))
        grouped: dict[str, list[dict]] = {}
        now = self._now_local()
        timezone = self._get_bot_timezone()
        for raw_entry in entries:
            if not isinstance(raw_entry, dict):
                continue
            entry = dict(raw_entry)
            raw_ts = entry.get("timestamp") or now.strftime("%Y-%m-%d %H:%M:%S")
            ts = normalize_timestamp(raw_ts, timezone) or raw_ts
            entry["timestamp"] = ts
            if conversation_id and not entry.get("conversation_id"):
                entry["conversation_id"] = str(conversation_id)
            if not entry.get("fingerprint"):
                entry["fingerprint"] = entry_fingerprint(
                    str(entry.get("role", "")), str(entry.get("content", ""))
                )
            date_key, excluded = compute_logical_date(
                ts, h, m, True, timezone_name=timezone
            )
            if excluded:
                continue
            grouped.setdefault(date_key, []).append(entry)
        for date_key, date_entries in grouped.items():
            safe_id = unified_id.replace(":", "_") if unified_id else "unknown"
            dialog_file = self.dialog_folder / f"{date_key}_dialog_{safe_id}.json"
            lock = self._get_dialog_file_lock(dialog_file)
            async with lock:
                await asyncio.to_thread(
                    self._apply_dialog_delta_sync,
                    dialog_file,
                    date_key,
                    unified_id,
                    conversation_id,
                    date_entries,
                    meta,
                    prev_anchor,
                    next_anchor,
                    timezone,
                )

    async def _append_to_realtime_log(
        self,
        unified_id: str,
        role: str,
        content: str,
        event: any = None,
        conversation_id: str | None = None,
    ):
        """将消息追加到实时日志文件 (JSON)"""
        try:
            if event:
                actual_event = getattr(event, "event", event)
                is_cron = actual_event.__class__.__name__ == "CronMessageEvent"
                if is_cron and self.config.get("day_boundary_config", {}).get(
                    "insert_cron_to_chat_history", False
                ):
                    cron_key = id(actual_event)
                    if cron_key not in self.__class__._active_cron_records:
                        self.__class__._active_cron_records[cron_key] = []
                    # Store umo for fallback flush when on_agent_done is unavailable
                    if cron_key not in self.__class__._active_cron_umos:
                        _umo = getattr(actual_event, "unified_msg_origin", None)
                        if _umo:
                            self.__class__._active_cron_umos[cron_key] = _umo
                    self.__class__._active_cron_records[cron_key].append(
                        {
                            "role": "user"
                            if role not in ["assistant", self.ai_name]
                            else "assistant",
                            "content": content
                            if role not in ["assistant", self.ai_name]
                            else f"{role}: {content}",
                        }
                    )

            if not self.config.get("realtime_recording", True):
                return

            now = self._now_local()
            if self._is_in_exclusion_window(now):
                return

            timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
            resolved_cid = conversation_id or self._extract_conversation_id_sync(event)
            entry = {
                "timestamp": timestamp,
                "role": role,
                "content": content,
                "fingerprint": entry_fingerprint(str(role), str(content)),
            }
            if resolved_cid:
                entry["conversation_id"] = str(resolved_cid)
            self._record_startup_hook_entry(entry)
            meta = {
                "chat_type": "group"
                if "GroupMessage" in (unified_id or "")
                else "private"
            }
            if role not in ("assistant", self.ai_name):
                meta["nickname"] = role
            group_name = extract_group_name(content)
            if group_name:
                meta["group_name"] = group_name
            await self._apply_dialog_delta(
                unified_id,
                resolved_cid,
                [entry],
                meta=meta,
                prev_anchor=None,
                next_anchor=None,
            )
        except Exception as e:
            logger.error(
                f"[APLR] _append_to_realtime_log 遭遇不可期异常 (不影响聊天进程): {e}"
            )

    def _record_startup_hook_entry(self, entry: dict) -> None:
        if not self._history_watcher_initializing:
            return
        try:
            fingerprint = entry.get("fingerprint") or entry_fingerprint(
                str(entry.get("role", "")), str(entry.get("content", ""))
            )
            self._startup_hook_fingerprints.setdefault(
                str(fingerprint), []
            ).append(time.monotonic())
        except Exception:
            pass

    def _prepare_startup_suppression(
        self, entries: list[dict]
    ) -> tuple[list[dict], dict[str, int]]:
        if not self._startup_hook_fingerprints:
            return list(entries), {}
        now = time.monotonic()
        ttl = 120.0
        for fp in list(self._startup_hook_fingerprints.keys()):
            times = [
                ts
                for ts in self._startup_hook_fingerprints.get(fp, [])
                if now - ts <= ttl
            ]
            if times:
                self._startup_hook_fingerprints[fp] = times
            else:
                self._startup_hook_fingerprints.pop(fp, None)
        if not self._startup_hook_fingerprints:
            return list(entries), {}
        consumed: dict[str, int] = {}
        kept: list[dict] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            fingerprint = entry.get("fingerprint") or entry_fingerprint(
                str(entry.get("role", "")), str(entry.get("content", ""))
            )
            fp = str(fingerprint)
            times = self._startup_hook_fingerprints.get(fp) or []
            used = consumed.get(fp, 0)
            if used < len(times):
                consumed[fp] = used + 1
                continue
            kept.append(entry)
        return kept, consumed

    def _consume_startup_suppression(self, consumed: dict[str, int]) -> None:
        for fp, count in consumed.items():
            times = self._startup_hook_fingerprints.get(fp)
            if not times:
                continue
            if count >= len(times):
                self._startup_hook_fingerprints.pop(fp, None)
            else:
                del times[:count]

    @staticmethod
    def _set_event_extra(event: any, key: str, value: any) -> None:
        if event is None:
            return
        actual_event = getattr(event, "event", event)
        try:
            setter = getattr(actual_event, "set_extra", None)
            if callable(setter):
                setter(key, value)
                return
        except Exception:
            pass
        try:
            extras = getattr(actual_event, "_extras", None)
            if isinstance(extras, dict):
                extras[key] = value
        except Exception:
            pass

    @staticmethod
    def _get_event_extra(event: any, key: str, default=None):
        if event is None:
            return default
        actual_event = getattr(event, "event", event)
        try:
            getter = getattr(actual_event, "get_extra", None)
            if callable(getter):
                return getter(key, default)
        except Exception:
            pass
        try:
            extras = getattr(actual_event, "_extras", None)
            if isinstance(extras, dict):
                return extras.get(key, default)
        except Exception:
            pass
        return default

    def _event_uses_watcher_primary(self, event: any, cid: str | None = None) -> bool:
        if not self.config.get("realtime_recording", True):
            return False
        if not self._realtime_watcher_ready:
            return False
        flag = self._get_event_extra(event, "aplr_watcher_primary", None)
        if flag is not None:
            return bool(flag)
        # No request-phase decision was recorded (for example a direct
        # third-party/no-conversation hook invocation). Prefer the hook
        # fallback so the message is not lost if the official history is
        # never written.
        return False

    @staticmethod
    def _extract_conversation_id_sync(event: any = None, req: any = None) -> str | None:
        """同步尝试从 req 或 event 中提取当前子会话 conversation_id (cid)"""
        if req is not None:
            conv = getattr(req, "conversation", None)
            cid = getattr(conv, "cid", None) if conv is not None else None
            if cid:
                return str(cid)
        if event is None:
            return None
        actual_event = getattr(event, "event", event)
        if hasattr(actual_event, "get_extra"):
            for key in ("aplr_conversation_id", "conversation_id"):
                try:
                    cid = actual_event.get_extra(key)
                    if cid:
                        return str(cid)
                except Exception:
                    pass
        cid = getattr(actual_event, "conversation_id", None)
        if cid:
            return str(cid)
        return None

    async def _get_conversation_id(
        self, event: any, unified_id: str | None, req: any = None
    ) -> str | None:
        """获取当前消息所属的子会话 conversation_id，兼容多会话渠道"""
        cid = self._extract_conversation_id_sync(event, req=req)
        if cid:
            return cid
        if unified_id and getattr(self, "context", None) is not None:
            conv_mgr = getattr(self.context, "conversation_manager", None)
            if conv_mgr is not None and hasattr(conv_mgr, "get_curr_conversation_id"):
                try:
                    cid = await conv_mgr.get_curr_conversation_id(unified_id)
                    if cid:
                        return str(cid)
                except Exception:
                    pass
        return None

    async def _get_session_conversation_id(self, unified_id: str | None) -> str | None:
        if not unified_id or getattr(self, "context", None) is None:
            return None
        conv_mgr = getattr(self.context, "conversation_manager", None)
        if conv_mgr is None or not hasattr(conv_mgr, "get_curr_conversation_id"):
            return None
        try:
            cid = await conv_mgr.get_curr_conversation_id(unified_id)
            return str(cid) if cid else None
        except Exception:
            return None

    @staticmethod
    def _group_conversations_by_session(
        conversations: list[dict],
    ) -> list[tuple[str | None, list[dict]]]:
        return group_conversations_by_session(conversations)

    def _proactive_log_path(self, date_str: str, unified_id: str) -> Path:
        safe_id = unified_id.replace(":", "_") if unified_id else "unknown"
        return self.dialog_folder / f"{date_str}_proactive_{safe_id}.json"

    def _append_proactive_message_sync(
        self,
        log_file: Path,
        date_str: str,
        unified_id: str,
        role: str,
        content: str,
        timestamp: str,
        conversation_id: str | None,
    ) -> None:
        data = self._load_dialog_json_sync(log_file)
        entry = {
            "timestamp": timestamp,
            "role": role,
            "content": content,
            "source": "proactive",
        }
        if conversation_id:
            entry["conversation_id"] = str(conversation_id)
        key = (
            str(entry["timestamp"]),
            str(entry["role"]),
            str(entry["content"]),
        )
        existing_keys = {
            (
                str(m.get("timestamp", "")),
                str(m.get("role", "")),
                str(m.get("content", "")),
            )
            for m in data["conversations"]
            if isinstance(m, dict)
        }
        if key not in existing_keys:
            data["conversations"].append(entry)

        metadata = data["metadata"]
        metadata.setdefault("date", date_str)
        metadata["platform"] = "AstrBot"
        metadata["session_id"] = unified_id
        metadata["source"] = "proactive"
        metadata["chat_type"] = (
            "group" if "GroupMessage" in unified_id else "private"
        )
        metadata["total_messages"] = len(data["conversations"])
        metadata.setdefault(
            "created_at",
            self._now_local()
            .replace(tzinfo=None)
            .isoformat(timespec="seconds"),
        )
        self._write_dialog_json_sync(log_file, data)

    async def _append_proactive_message_log(
        self,
        unified_id: str,
        role: str,
        content: str,
        conversation_id: str | None = None,
    ):
        """Record a successful proactive send into the target session's log.

        With realtime recording enabled the message is appended directly to
        the target session's dialog JSON (which may differ from the current
        session). With realtime recording disabled it is kept in the separate
        per-date proactive outbox so daily summaries can still include it.
        """
        try:
            if not unified_id or not content:
                return
            now = self._now_local()
            date_str = self._get_logical_date(now)
            timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
            if self.config.get("realtime_recording", True):
                entry = {
                    "timestamp": timestamp,
                    "role": role,
                    "content": content,
                    "source": "proactive",
                    "fingerprint": entry_fingerprint(str(role), str(content)),
                }
                if conversation_id:
                    entry["conversation_id"] = str(conversation_id)
                meta = {
                    "chat_type": (
                        "group" if "GroupMessage" in unified_id else "private"
                    )
                }
                await self._apply_dialog_delta(
                    unified_id,
                    conversation_id,
                    [entry],
                    meta=meta,
                )
                return
            folder = self.dialog_folder
            folder.mkdir(parents=True, exist_ok=True)
            log_file = self._proactive_log_path(date_str, unified_id)
            lock = self._get_dialog_file_lock(log_file)
            async with lock:
                await asyncio.to_thread(
                    self._append_proactive_message_sync,
                    log_file,
                    date_str,
                    unified_id,
                    role,
                    content,
                    timestamp,
                    conversation_id,
                )
        except Exception as e:
            logger.error(
                f"[APLR] _append_proactive_message_log 遭遇不可期异常 (不影响聊天进程): {e}"
            )

    def _load_proactive_messages(self, date_str: str, unified_id: str) -> list:
        path = self._proactive_log_path(date_str, unified_id)
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            conversations = data.get("conversations", [])
            if isinstance(conversations, list):
                return [m for m in conversations if isinstance(m, dict)]
        except Exception as e:
            logger.error(f"[APLR] 读取主动消息日志失败 ({path}): {e}")
        return []

    @staticmethod
    def _merge_dialog_messages(*message_lists) -> list:
        return merge_message_lists(*message_lists)

    def _resolve_scene_info(
        self,
        target_user_id: str,
        meta: dict,
        date_str: str,
        exclude_path: Path = None,
    ) -> str:
        """Build the scene label for a dialog header, with safe group fallback."""
        meta = meta if isinstance(meta, dict) else {}
        g_name = meta.get("group_name")
        n_name = meta.get("nickname")
        c_type = meta.get("chat_type")

        is_group_by_session = "GroupMessage" in (target_user_id or "")
        is_friend_by_session = "FriendMessage" in (target_user_id or "")
        is_group_scene = c_type == "group" or is_group_by_session
        is_private_scene = c_type == "private" or is_friend_by_session
        specific_id = (
            target_user_id.split(":")[-1]
            if target_user_id and ":" in target_user_id
            else (target_user_id or "")
        )

        if not g_name and is_group_scene:
            g_name = find_historical_group_name(
                self.dialog_folder,
                date_str,
                target_user_id,
                exclude_path=exclude_path,
            )

        if is_group_scene:
            return f"群聊：{g_name}" if g_name else f"群聊 (ID: {specific_id})"
        if is_private_scene:
            return f"与 {n_name} 的私聊" if n_name else f"私聊 (ID: {specific_id})"
        if g_name:
            return f"群聊：{g_name}"
        if n_name:
            return f"与 {n_name} 的私聊"
        return f"私聊：{target_user_id}"

    def _get_unified_id(self, event: any) -> str:
        """从各种可能的事件对象中安全获取 unified_id"""
        # 如果是包装事件 (OnLLMRequestEvent, OnLLMResponseEvent, etc.)
        actual_event = getattr(event, "event", event)

        # 尝试直接获取属性
        uid = getattr(actual_event, "unified_id", None)
        if uid:
            return uid

        # 尝试从消息源获取
        uid = getattr(actual_event, "unified_msg_origin", None)
        if uid:
            return uid

        # 尝试调用方法
        if hasattr(actual_event, "get_unified_id"):
            try:
                return actual_event.get_unified_id()
            except:
                pass

        # 尝试从 message_obj 构造 (AstrBot v4 常见结构)
        try:
            msg_obj = getattr(actual_event, "message_obj", None)
            if msg_obj:
                platform = getattr(msg_obj, "platform", "")
                sender = getattr(msg_obj, "sender", None)
                if sender and hasattr(sender, "user_id"):
                    return f"{platform}:{sender.user_id}"
        except:
            pass

        return None

    def _get_sender_nickname(self, event: any) -> str:
        """多重回退获取发送者昵称"""
        actual_event = getattr(event, "event", event)

        # 1. 尝试 get_sender_name()
        if hasattr(actual_event, "get_sender_name"):
            try:
                name = actual_event.get_sender_name()
                if name:
                    return name
            except:
                pass

        # 2. 尝试从 message_obj 获取
        try:
            msg_obj = getattr(actual_event, "message_obj", None)
            if msg_obj and hasattr(msg_obj, "sender"):
                sender = msg_obj.sender
                # 尝试常见字段
                for attr in ["nickname", "name", "card", "user_id"]:
                    val = getattr(sender, attr, None)
                    if val:
                        return str(val)
        except:
            pass

        # 3. 实在没有就用配置里的
        return self.username or "User"

    def _inject_memory_to_req(self, req, memory_text: str):
        """注入记忆到 LLM 请求，优先使用 extra_user_content_parts（缓存友好），回退到 system_prompt。"""
        try:
            from astrbot.core.agent.message import TextPart

            _has_temp = hasattr(TextPart, "mark_as_temp")
        except ImportError:
            _has_temp = False

        if _has_temp:
            req.extra_user_content_parts.append(
                TextPart(text=memory_text).mark_as_temp()
            )
        else:
            req.system_prompt += memory_text

    @filter.on_llm_request()
    async def on_llm_request(self, event: any, *args, **kwargs):
        """在生成回复前注入历史记忆，帮助 AI 维持长期记忆"""
        # 如果未开启实时记录且不需要注入逻辑，理论上可以跳过大半，但注入逻辑是核心功能，所以只在记录处检查。

        # 记录用户消息（实时记录兜底模式）
        try:
            unified_id = self._get_unified_id(event) or "system"
            actual_event = getattr(event, "event", event)
            is_cron = (
                (actual_event.__class__.__name__ == "CronMessageEvent")
                if event
                else False
            )

            is_realtime_enabled = self.config.get("realtime_recording", True)
            is_cron_history_enabled = self.config.get("day_boundary_config", {}).get(
                "insert_cron_to_chat_history", False
            )

            if is_realtime_enabled or (is_cron_history_enabled and is_cron):
                _req_hint = kwargs.get("req")
                if not _req_hint:
                    for arg in args:
                        if isinstance(arg, ProviderRequest):
                            _req_hint = arg
                            break
                if _req_hint is None and args:
                    _req_hint = args[0] if isinstance(args[0], ProviderRequest) else None
                if self._is_session_matching(unified_id):
                    conv_id = await self._get_conversation_id(
                        event, unified_id, req=_req_hint
                    )
                    req_has_conversation = True
                    if _req_hint is not None and hasattr(_req_hint, "conversation"):
                        req_has_conversation = (
                            getattr(_req_hint, "conversation", None) is not None
                        )
                    watcher_primary = bool(
                        is_realtime_enabled
                        and self._realtime_watcher_ready
                        and conv_id
                        and not is_cron
                        and req_has_conversation
                    )
                    self._set_event_extra(event, "aplr_conversation_id", conv_id)
                    self._set_event_extra(
                        event, "aplr_watcher_primary", watcher_primary
                    )
                    if not watcher_primary:
                        nickname = self._get_sender_nickname(event)
                        text = (
                            actual_event.get_plain_text()
                            if hasattr(actual_event, "get_plain_text")
                            else getattr(actual_event, "message_str", "")
                        )
                        if text:
                            await self._append_to_realtime_log(
                                unified_id,
                                nickname,
                                text,
                                event=event,
                                conversation_id=conv_id,
                            )
        except Exception as e:
            logger.error(f"[APLR] 实时记录用户消息异常 (不影响聊天): {e}")

        unified_id = self._get_unified_id(event) or "system"
        # 提取 req (ProviderRequest)
        req = kwargs.get("req") or (
            args[0] if args and isinstance(args[0], ProviderRequest) else None
        )
        if not req:
            # 尝试从 args 中找
            for arg in args:
                if isinstance(arg, ProviderRequest):
                    req = arg
                    break

        if not req:
            return

        try:
            actual_event = getattr(event, "event", event)
            message_str = getattr(actual_event, "message_str", "")
            if not message_str:
                return

            # 1. 检测是否为新对话开启
            uid = getattr(actual_event, "unified_msg_origin", None)
            if not uid:
                uid = unified_id

            if not uid:
                return  # 无法识别会话来源，跳过注入

            conv_mgr = self.context.conversation_manager
            curr_cid = await conv_mgr.get_curr_conversation_id(uid)

            is_new_session = False
            if curr_cid is None:
                is_new_session = True
            else:
                conversation: Conversation = await conv_mgr.get_conversation(
                    uid, curr_cid
                )
                # 下面这行这么写纯粹是因为作者olozhika不熟悉json格式...
                history_json_empty = False
                if conversation and conversation.history:
                    try:
                        history_json_empty = json.loads(conversation.history) == []
                    except Exception:
                        history_json_empty = True
                if (
                    not conversation
                    or not conversation.history
                    or conversation.history == "[]"
                    or history_json_empty
                ):
                    is_new_session = True

            # 如果是新对话开启，则注入历史摘要
            if is_new_session:
                # 2. 获取最近3天的总结
                summaries = self.db.get_summaries(3)
                # 3. 获取最近7天的感悟
                reflections = self.db.get_reflections(7)

                if summaries or reflections:
                    memory_text = "\n\n【历史记忆 - 对过去几天的回忆】\n"

                    if summaries:
                        memory_text += "### 最近3天的深度回忆\n"
                        now = self._now_local()
                        for s in summaries:
                            # 计算日期差距
                            try:
                                event_date = datetime.strptime(s["date"], "%Y-%m-%d")
                                days_diff = (now.date() - event_date.date()).days
                            except Exception:
                                days_diff = 999

                            # 确定阈值
                            if days_diff <= 1:  # 今天和昨天 (2天内)
                                threshold = 24
                            elif days_diff <= 2:  # 前天 (3天内)
                                threshold = 30
                            else:
                                threshold = 999

                            memory_text += f"📅 日期: {s['date']}\n"
                            memory_text += f"💭 当时的感悟: {s['reflection']}\n"

                            # 过滤事件
                            filtered_events = []
                            if s["events"]:
                                for e in s["events"]:
                                    importance = e.get("importance", 0)
                                    intensity = e.get("emotional_intensity", 0)
                                    if importance * intensity >= threshold:
                                        filtered_events.append(e)

                            if filtered_events:
                                memory_text += "📍 发生的重要事件:\n"
                                for e in filtered_events:
                                    tags_str = (
                                        f" #{' #'.join(e['tags'])}" if e["tags"] else ""
                                    )
                                    memory_text += f"  - {e['narrative']} ({e['emotion']}) [ID: {e['event_id']}]\n"
                                if self.config.get("encourage_deep_recall", False):
                                    memory_text += "注：若想进一步回忆某个事件的细节或感想，可以使用 `deep_recall_tool` 并传入对应的 事件ID、主题ID或日期来深度回想；如果觉得回忆还不够充分，可以使用 `recall_memory_tool` 对刚想起的片段进行联想）\n"
                            memory_text += "---\n"

                    if reflections:
                        summary_dates = {s["date"] for s in summaries}
                        other_reflections = [
                            r for r in reflections if r["date"] not in summary_dates
                        ]

                        if other_reflections:
                            memory_text += "### 过去7天的感悟片段\n"
                            for r in other_reflections:
                                memory_text += (
                                    f"📅 {r['date']} | 感悟: {r['reflection']}\n"
                                )

                    # 注入记忆（缓存友好）
                    self._inject_memory_to_req(req, memory_text)
                    logger.info(
                        f"[APLR] 检测到新对话开启，已为会话注入历史记忆，长度: {len(memory_text)}"
                    )

            # 0. 提取当前用户的 Nickname 与群名称 Group Name (增强版多路融合提取逻辑)
            current_nickname = None
            current_group_name = None

            # 路径 A：优先收集所有相关的文本搜索空间，以便优先定位 <system_reminder> 标签（前置插件修改常存留于此）
            texts_to_search = []
            if message_str:
                texts_to_search.append(message_str)

            if req:
                # 扫描 extra_user_content_parts
                extra_parts = getattr(req, "extra_user_content_parts", [])
                if isinstance(extra_parts, list):
                    for part in extra_parts:
                        part_text = getattr(part, "text", "") or (
                            part.get("text", "") if isinstance(part, dict) else ""
                        )
                        if part_text:
                            texts_to_search.append(part_text)

                # 扫描 user_content_parts
                user_parts = getattr(req, "user_content_parts", [])
                if isinstance(user_parts, list):
                    for part in user_parts:
                        part_text = getattr(part, "text", "") or (
                            part.get("text", "") if isinstance(part, dict) else ""
                        )
                        if part_text:
                            texts_to_search.append(part_text)

            # 1. 第一级优先级：优先从 <system_reminder> 标签中获取（前置插件最常通过该标签写入最新/已被修改的用户昵称）
            for text_val in texts_to_search:
                if not isinstance(text_val, str):
                    continue
                tag_match = re.search(
                    r"<system_reminder>(.*?)</system_reminder>",
                    text_val,
                    re.IGNORECASE | re.DOTALL,
                )
                if tag_match:
                    tag_content = tag_match.group(1)
                    if not current_nickname:
                        nick_match = re.search(
                            r"Nickname:\s*([^\n\r,<>]+)", tag_content, re.IGNORECASE
                        )
                        if nick_match:
                            current_nickname = nick_match.group(1).strip()
                            logger.info(
                                f"[APLR] 优先从 system_reminder 标签提取 Nickname 成功: {current_nickname}"
                            )
                    if not current_group_name:
                        group_match = re.search(
                            r"Group name:\s*([^\n\r,<>]+)", tag_content, re.IGNORECASE
                        )
                        if group_match:
                            current_group_name = group_match.group(1).strip()
                            logger.info(
                                f"[APLR] 优先从 system_reminder 标签提取 Group Name 成功: {current_group_name}"
                            )

            # 2. 第二级优先级：如果 <system_reminder> 中没有提取到，作为备用方案从 AstrBot 原生 message_obj 实体中提取
            if not current_nickname or not current_group_name:
                actual_event = getattr(event, "event", event)
                message_obj = getattr(actual_event, "message_obj", None)
                if message_obj:
                    if not current_nickname:
                        sender = getattr(message_obj, "sender", None)
                        if sender:
                            for attr in ["nickname", "card", "name"]:
                                val = getattr(sender, attr, None)
                                if val and str(val).strip():
                                    current_nickname = str(val).strip()
                                    logger.debug(
                                        f"[APLR] 作为备用从 message_obj 提取 Nickname 成功: {current_nickname}"
                                    )
                                    break
                            if not current_nickname and hasattr(sender, "user_id"):
                                current_nickname = str(sender.user_id).strip()
                                logger.debug(
                                    f"[APLR] 作为备用从 user_id 提取 Nickname 成功: {current_nickname}"
                                )

                    if not current_group_name:
                        group = getattr(message_obj, "group", None)
                        if group and hasattr(group, "group_name"):
                            g_name = getattr(group, "group_name", None)
                            if g_name and str(g_name).strip():
                                current_group_name = str(g_name).strip()
                                logger.debug(
                                    f"[APLR] 作为备用从 message_obj 提取 Group Name 成功: {current_group_name}"
                                )

            # 3. 第三级优先级：最末级全文正则表达式兜底（防止未包裹在 system_reminder 标签中的普通文本）
            if not current_nickname or not current_group_name:
                for text_val in texts_to_search:
                    if not isinstance(text_val, str):
                        continue
                    if not current_nickname:
                        nick_match = re.search(
                            r"Nickname:\s*([^\n\r,<>]+)", text_val, re.IGNORECASE
                        )
                        if nick_match:
                            current_nickname = nick_match.group(1).strip()
                            logger.debug(
                                f"[APLR] 兜底从全文正则提取 Nickname 成功: {current_nickname}"
                            )
                    if not current_group_name:
                        group_match = re.search(
                            r"Group name:\s*([^\n\r,<>]+)", text_val, re.IGNORECASE
                        )
                        if group_match:
                            current_group_name = group_match.group(1).strip()
                            logger.debug(
                                f"[APLR] 兜底从全文正则提取 Group Name 成功: {current_group_name}"
                            )

            if not current_nickname:
                logger.debug("[APLR] 无法从消息中提取 Nickname")
            else:
                logger.info(
                    f"[APLR] 融合模块提取的当前对话用户昵称: {current_nickname}"
                )
            if not current_group_name:
                logger.debug("[APLR] 无法从消息中提取 Group Name")
            else:
                logger.info(
                    f"[APLR] 融合模块提取的当前对话群聊名称: {current_group_name}"
                )

            # 清理消息内容（去除系统提示词部分，避免干扰检索）
            clean_message = re.sub(
                r"<system_reminder>.*?</system_reminder>",
                "",
                message_str,
                flags=re.DOTALL,
            ).strip()
            if not clean_message:
                clean_message = message_str

            logger.debug(f"[APLR] 清理后的消息内容: {clean_message}")

            # 1. 获取所有相关节点
            all_nodes = []
            seen_names = set()
            user_nodes = []  # 初始化为空，确保后续可安全引用

            # 首先尝试获取用户本人节点
            if current_nickname:
                logger.debug(f"[APLR] 正在搜索用户节点: {current_nickname}")
                user_nodes = self.db.search_nodes(
                    current_nickname, limit=1, include_description=False
                )

                # 双向/逆向模糊匹配备用方案：如果正面查找未中，尝试在数据库中寻找其名称被包含于 current_nickname 中的节点
                if not user_nodes:
                    try:
                        with self.db._get_conn() as conn:
                            cursor = conn.cursor()
                            cursor.execute(
                                """
                                SELECT * FROM nodes 
                                WHERE LENGTH(name) >= 2 AND ? LIKE '%' || LOWER(name) || '%'
                                ORDER BY LENGTH(name) DESC, last_updated DESC
                                LIMIT 1
                            """,
                                (current_nickname.lower(),),
                            )
                            row = cursor.fetchone()
                            if row:
                                user_nodes = [dict(row)]
                                logger.debug(
                                    f"[APLR] 触发逆向匹配，找到用户节点: {user_nodes[0]['name']}"
                                )
                    except Exception as e:
                        logger.warning(f"[APLR] 搜索用户节点逆向匹配时出错: {e}")

                if user_nodes:
                    node = user_nodes[0]
                    logger.debug(
                        f"[APLR] 找到用户节点: {node['name']} (类型: {node['type']})"
                    )
                    node["is_user"] = True  # 标记为当前聊天对象
                    all_nodes.append(node)
                    seen_names.add(node["name"])
                else:
                    logger.debug(f"[APLR] 未找到用户节点: {current_nickname}")

            # 其次尝试获取群聊空间节点
            first_level_sources = []
            if current_group_name:
                logger.debug(f"[APLR] 正在搜索群聊节点: {current_group_name}")
                group_nodes = self.db.search_nodes(
                    current_group_name, limit=1, include_description=False
                )

                # 双向/逆向模糊匹配备用方案：如果正面查找未中，尝试在数据库中寻找其名称被包含于 current_group_name 中的节点
                if not group_nodes:
                    try:
                        with self.db._get_conn() as conn:
                            cursor = conn.cursor()
                            cursor.execute(
                                """
                                SELECT * FROM nodes 
                                WHERE LENGTH(name) >= 2 AND ? LIKE '%' || LOWER(name) || '%'
                                ORDER BY LENGTH(name) DESC, last_updated DESC
                                LIMIT 1
                            """,
                                (current_group_name.lower(),),
                            )
                            row = cursor.fetchone()
                            if row:
                                group_nodes = [dict(row)]
                                logger.debug(
                                    f"[APLR] 触发逆向匹配，找到群聊节点: {group_nodes[0]['name']}"
                                )
                    except Exception as e:
                        logger.warning(f"[APLR] 搜索群聊节点逆向匹配时出错: {e}")

                if group_nodes:
                    node = group_nodes[0]
                    if node["name"] not in seen_names:
                        logger.debug(
                            f"[APLR] 找到群聊节点: {node['name']} (类型: {node['type']})"
                        )
                        node["is_group"] = True  # 标记为当前群聊空间
                        all_nodes.append(node)
                        seen_names.add(node["name"])
                        first_level_sources.append(node["name"])
                else:
                    logger.debug(f"[APLR] 未找到群聊节点: {current_group_name}")

            # 将用户节点也加入一级连接源（群聊双源 + 私聊单源）
            if user_nodes:
                src_name = user_nodes[0]["name"]
                if src_name not in first_level_sources:
                    first_level_sources.append(src_name)

            # 上下文感知消歧：从所有源节点的一级连接中匹配消息关键词
            first_level_used = False
            if first_level_sources:
                # 收集所有源的一级连接节点（去重）
                first_level_nodes = []
                seen_fl = set()
                for src_name in first_level_sources:
                    for fl_node in self.db.get_first_level_connected_nodes(src_name):
                        if fl_node["name"] not in seen_fl:
                            seen_fl.add(fl_node["name"])
                            first_level_nodes.append(fl_node)

                if first_level_nodes:
                    msg_keywords = jieba.analyse.extract_tags(message_str, topK=15)
                    first_level_matches = []
                    for fl_node in first_level_nodes:
                        if fl_node["name"] in seen_names:
                            continue
                        # 检查节点名称或别名是否匹配消息关键词
                        node_names = [fl_node["name"]] + json.loads(
                            fl_node.get("aliases") or "[]"
                        )
                        if any(
                            kw in nn.lower() for nn in node_names for kw in msg_keywords
                        ):
                            first_level_matches.append(fl_node)
                    if first_level_matches:
                        logger.debug(
                            f"[APLR] 一级连接消歧命中 {len(first_level_matches)} 个节点 "
                            f"(源: {', '.join(first_level_sources)}): "
                            f"{', '.join(n['name'] for n in first_level_matches)}"
                        )
                        for fl_node in first_level_matches:
                            all_nodes.append(fl_node)
                            seen_names.add(fl_node["name"])
                        first_level_used = True

            # 获取消息相关的节点（若一级连接消歧未命中，回退到全节点搜索）
            if not first_level_used:
                msg_nodes, _ = await self._get_nodes_context(
                    message_str, include_description=False, limit_per_kw=1
                )
                for node in msg_nodes:
                    if node["name"] not in seen_names:
                        all_nodes.append(node)
                        seen_names.add(node["name"])

            if all_nodes:
                context_parts = []
                for n in all_nodes:
                    last_updated_date = (
                        n["last_updated"].split(" ")[0] if n["last_updated"] else "未知"
                    )
                    # 仅标注当前消息中实际用到的别名，避免向 LLM 泄露全部别名
                    used_aliases = [
                        a
                        for a in (json.loads(n.get("aliases") or "[]"))
                        if a and a in clean_message
                    ]
                    alias_str = (
                        f"(别名: {', '.join(used_aliases)})" if used_aliases else ""
                    )
                    context_parts.append(
                        f"📌 {n['name']}{alias_str}，{n['description']}。(最后更新: {last_updated_date})"
                    )

                injection_text = (
                    "\n\n【记忆节点背景 - 对提及实体及当前聊天对象的已知认知】\n"
                    + "\n\n".join(context_parts)
                    + "\n"
                )
                # 注入记忆节点背景（缓存友好）
                self._inject_memory_to_req(req, injection_text)
                logger.info(
                    f"[APLR] 自动注入了 {len(all_nodes)} 个记忆节点: {', '.join([n['name'] for n in all_nodes])}"
                )

                # === 联想唤起：一级关联事件 + 二级节点 ===
                assoc_cfg = self.config.get("association", {})
                fl_prob = assoc_cfg.get("first_level_event_recall_prob", 0.0)
                fl_count = assoc_cfg.get("first_level_event_count", 2)
                sl_prob = assoc_cfg.get("second_level_recall_prob", 0.0)
                sl_max_nodes = assoc_cfg.get("second_level_max_nodes", 1)
                sl_max_events = assoc_cfg.get("second_level_max_events", 2)

                # Stage A: 一级关联事件唤起
                if fl_prob > 0 and random.random() <= fl_prob:
                    fl_events_parts = []
                    for n in all_nodes:
                        if not n.get("is_user") and not n.get("is_group"):
                            continue
                        related_ids = json.loads(n.get("related_event_ids") or "[]")
                        if not related_ids:
                            continue
                        events = self.db.get_events_by_ids(related_ids)
                        if not events:
                            continue
                        sampled = self._weighted_sample_events(events, fl_count)
                        if sampled:
                            sampled.sort(key=lambda x: x["date"], reverse=True)
                            ev_lines = "\n".join(
                                f"  - [{ev['date']}] {ev['narrative']}"
                                for ev in sampled
                            )
                            fl_events_parts.append(
                                f"🔗 [{n['name']}] 的关联事件：\n{ev_lines}"
                            )
                    if fl_events_parts:
                        fl_text = (
                            "\n\n【联想到这些记忆 - 以下信息来自与当前提及实体的关联】\n"
                            + "\n\n".join(fl_events_parts)
                            + "\n"
                        )
                        self._inject_memory_to_req(req, fl_text)
                        logger.info(
                            f"[APLR] 一级关联事件唤起: 注入了 {len(fl_events_parts)} 个节点的关联事件"
                        )

                # Stage B: 二级节点唤起
                if sl_prob > 0 and random.random() <= sl_prob:
                    sl_nodes_seen = {n["name"] for n in all_nodes}
                    sl_candidates = []
                    for n in all_nodes:
                        if not n.get("is_user") and not n.get("is_group"):
                            continue
                        for fl_node in self.db.get_first_level_connected_nodes(
                            n["name"]
                        ):
                            if fl_node["name"] not in sl_nodes_seen:
                                sl_candidates.append((n["name"], fl_node))
                                sl_nodes_seen.add(fl_node["name"])

                    if sl_candidates:
                        sampled_pairs = random.sample(
                            sl_candidates,
                            min(len(sl_candidates), sl_max_nodes),
                        )
                        sl_parts = []
                        for src_name, sl_node in sampled_pairs:
                            sl_node_name = sl_node["name"]
                            # 找两个节点的共享事件
                            src_nodes = self.db.get_nodes_by_names([src_name])
                            src_node = src_nodes[0] if src_nodes else None
                            if not src_node:
                                continue
                            src_ids = set(
                                json.loads(src_node.get("related_event_ids") or "[]")
                            )
                            sl_ids = set(
                                json.loads(sl_node.get("related_event_ids") or "[]")
                            )
                            shared_ids = src_ids & sl_ids
                            shared_events_text = ""
                            if shared_ids:
                                shared_events = self.db.get_events_by_ids(
                                    list(shared_ids)
                                )
                                if shared_events:
                                    sampled_shared = self._weighted_sample_events(
                                        shared_events, sl_max_events
                                    )
                                    sampled_shared.sort(
                                        key=lambda x: x["date"], reverse=True
                                    )
                                    ev_lines = "\n".join(
                                        f"  - [{ev['date']}] {ev['narrative']}"
                                        for ev in sampled_shared
                                    )
                                    shared_events_text = f"\n  关联事件：\n{ev_lines}"

                            last_updated_date = (
                                sl_node["last_updated"].split(" ")[0]
                                if sl_node["last_updated"]
                                else "未知"
                            )
                            sl_parts.append(
                                f"🔗 [{sl_node_name}] ({sl_node['type']}): "
                                f"{sl_node['description']} "
                                f"(最后更新: {last_updated_date})"
                                f"{shared_events_text}"
                            )
                        if sl_parts:
                            sl_text = (
                                "\n\n【联想到这些记忆 - 以下信息来自与当前提及实体的间接关联】\n"
                                + "\n\n".join(sl_parts)
                                + "\n"
                            )
                            self._inject_memory_to_req(req, sl_text)
                            logger.info(
                                f"[APLR] 二级节点唤起: 注入了 {len(sl_parts)} 个二级节点"
                            )

            # 0. 自动触发记忆检索 (语义匹配) - 放在新会话注入后面，且非新会话也会触发
            keywords = ["之前", "记得", "回忆", "想起", "以前", "过去", "曾经"]

            auto_recall_prob = self.config.get("auto_recall_probability", 0.3)
            auto_recall_threshold = self.config.get("auto_recall_threshold", 66.0)

            # 命中关键词或概率触发
            hit_keyword = any(kw in clean_message for kw in keywords)
            hit_prob = random.random() <= auto_recall_prob

            if hit_keyword or hit_prob:
                # 结构化说话人信号。只在用户自指（我/我们/咱们）时附上说话人标记，
                # 且用后缀「（说话人X）」而不是「X: 」前缀。实测无条件前缀会把
                # 非本人目标的 r@10 从 0.667 拉到 0.400，加自指门控后不降，
                # 本人目标从 0.680 提到 0.760。
                search_query = clean_message
                if (
                    current_nickname
                    and not str(current_nickname).isdigit()
                    and _SELF_REFERENCE.search(clean_message)
                ):
                    search_query = f"{clean_message}（说话人{current_nickname}）"

                logger.debug(f"[APLR] 触发记忆检索，检索词: {search_query}")

                top_n = self.config.get("top_n_events", 10)
                m1 = self.config.get("m1_top_events", 3)
                m2 = self.config.get("m2_random_events", 2)

                search_results, search_meta = self.vector_db.search_events_with_meta(
                    search_query, top_n=top_n, lexical_query=clean_message
                )

                # 查询级弃权门控：含中文查询用 dense + FTS 组合分；
                # 纯非中文查询或 FTS 不可用时退回 dense 阈值（比组合阈值低 10）。
                dense_top1 = search_meta.get("dense_top1", 0.0)
                fts_top1 = search_meta.get("fts_top1", 0.0)
                fts_available = search_meta.get("fts_available", False)
                if fts_available and _CJK_CHAR.search(clean_message):
                    gate_ok = dense_top1 + 0.75 * fts_top1 >= auto_recall_threshold
                else:
                    gate_ok = dense_top1 >= max(0.0, auto_recall_threshold - 10.0)

                if gate_ok and search_results:
                    # 门控通过后保留整个混合候选池，不再逐条过滤 dense 分数
                    event_map = {
                        ev["event_id"]: ev
                        for ev in self.db.get_events_by_ids(
                            [res["event_id"] for res in search_results]
                        )
                    }
                    full_events = []
                    for res in search_results:
                        ev = event_map.get(res["event_id"])
                        if ev:
                            ev["relevance"] = res["relevance"]
                            full_events.append(ev)

                    if full_events:
                        ranked_events = self._rank_events(full_events, clean_message)
                        selected_events = ranked_events[:m1]
                        remaining = ranked_events[m1:]
                        if remaining and m2 > 0:
                            extra_events = self._select_mmr_then_random(
                                selected_events,
                                remaining,
                                m2,
                                lambda ev: "event",
                                lambda ev: ev["event_id"],
                                lambda ev: ev.get("narrative", ""),
                            )
                            selected_events.extend(extra_events)

                        if selected_events:
                            # 强化记忆
                            re_intensity = self.config.get(
                                "reinforcement_intensity", 0.0
                            )
                            if re_intensity > 0:
                                event_ids = [ev["event_id"] for ev in selected_events]
                                self.db.reinforce_memory(event_ids)

                            # 使用聚类和叙述桥梁
                            clusters = self._cluster_events_by_context(selected_events)
                            recall_text = "\n\n【自动回想 - 你回想起了以下记忆片段】\n"
                            recall_text += self._generate_narrative_bridge(clusters)

                            if self.config.get("encourage_deep_recall", False):
                                recall_text += "（注：若想进一步回忆某个事件的细节或感想，可以使用 `deep_recall_tool` 并传入对应的 事件ID、主题ID或日期来深度回想；如果觉得回忆还不够充分，可以使用 `recall_memory_tool` 对刚想起的片段进行联想）"
                            # 注入自动回想记忆（缓存友好）
                            self._inject_memory_to_req(req, recall_text)
                            trigger_reason = "关键词" if hit_keyword else "概率"
                            logger.info(
                                f"[APLR] 自动触发记忆检索({trigger_reason})，注入了 {len(selected_events)} 条相关记忆"
                            )

        except Exception as e:
            logger.error(f"[APLR] 注入历史记忆失败: {e}", exc_info=True)

    async def _flush_pending_cron_records(self, except_key=None):
        """Fallback: write any stale cron records to conversation DB when on_agent_done is unavailable.

        Called at the start of each cron job invocation so that the previous
        cron job's records are written even when on_agent_done does not fire.
        """
        if not self.__class__._active_cron_records:
            return
        conv_mgr = self.context.conversation_manager
        for key, records in list(self.__class__._active_cron_records.items()):
            if key == except_key:
                continue
            if not records:
                self.__class__._active_cron_records.pop(key, None)
                self.__class__._active_cron_umos.pop(key, None)
                continue
            umo = self.__class__._active_cron_umos.pop(key, None)
            try:
                if not umo:
                    logger.warning(
                        "[APLR][fallback] No stored umo for stale cron records, skipping"
                    )
                    continue
                cid = await conv_mgr.get_curr_conversation_id(umo)
                if not cid:
                    cid = await conv_mgr.new_conversation(umo)
                conv = await conv_mgr.get_conversation(umo, cid)
                if not conv:
                    logger.warning(
                        f"[APLR][fallback] Cannot get conversation for stale cron records: {cid}"
                    )
                    continue
                history = []
                if conv.history:
                    try:
                        history = json.loads(conv.history)
                    except Exception:
                        history = []
                for r in records:
                    history.append({"role": r["role"], "content": r["content"]})
                token = _APLR_SELF_HISTORY_WRITE.set(True)
                try:
                    await conv_mgr.update_conversation(
                        unified_msg_origin=umo,
                        conversation_id=conv.cid,
                        history=history,
                    )
                finally:
                    _APLR_SELF_HISTORY_WRITE.reset(token)
                self._suppress_watcher_turns(conv.cid, records)
                await self._save_watcher_state_quietly()
                logger.info(
                    f"[APLR][fallback] Flushed {len(records)} stale cron records to {conv.cid}"
                )
            except Exception as e:
                logger.warning(
                    f"[APLR][fallback] Failed to flush stale cron records: {e}"
                )
            finally:
                self.__class__._active_cron_records.pop(key, None)

    @filter.on_llm_response()
    async def on_llm_response(self, event: any, *args, **kwargs):
        """记录 AI 的回复（实时模式）"""
        try:
            if not event:
                return
            actual_event = getattr(event, "event", event)
            is_cron = (
                (actual_event.__class__.__name__ == "CronMessageEvent")
                if event
                else False
            )

            is_realtime_enabled = self.config.get("realtime_recording", True)
            is_cron_history_enabled = self.config.get("day_boundary_config", {}).get(
                "insert_cron_to_chat_history", False
            )

            if not (is_realtime_enabled or (is_cron_history_enabled and is_cron)):
                return

            # Fallback: flush stale records from previous cron jobs when on_agent_done is unavailable
            if not _has_on_agent_done and is_cron and is_cron_history_enabled:
                cron_key = id(actual_event)
                if cron_key not in self.__class__._active_cron_records:
                    try:
                        await self._flush_pending_cron_records(except_key=cron_key)
                    except Exception as exc:
                        logger.warning(
                            f"[APLR][fallback] Error flushing pending cron records: {exc}"
                        )
                self.__class__._last_cron_key = cron_key

            unified_id = self._get_unified_id(event) or "system"
            if not self._is_session_matching(unified_id):
                return

            ai_name = self.ai_name

            # 优先使用传入的 resp，如果没有则尝试从事件对象中获取（部分版本兼容）
            resp = kwargs.get("resp") or (
                args[0] if args else getattr(event, "resp", None)
            )
            if not resp:
                return

            # 尝试提取思考过程 (支持 standard reasoning_content 属性，以及一些带有思考的 extra 思考)
            think_content = ""
            if hasattr(resp, "reasoning_content") and resp.reasoning_content:
                think_content = resp.reasoning_content
            elif hasattr(resp, "extra") and isinstance(resp.extra, dict):
                # 不同 provider 的字段名可能不同
                think_content = resp.extra.get("think", "") or resp.extra.get(
                    "reasoning", ""
                )

            conv_id = await self._get_conversation_id(event, unified_id)
            if not is_cron and self._event_uses_watcher_primary(event, conv_id):
                # 官方对话历史写入已由 HistoryWatcher 捕获，钩子不再重复记录
                return
            if is_cron:
                # 3. 对于cron job中的AI说话和reasoning_content其实都是思考，在这种情况下可以把reasoning_content记作深层思考，其他内容记做浅层思考
                if think_content:
                    await self._append_to_realtime_log(
                        unified_id,
                        ai_name,
                        f"(深层思考: {think_content.strip()})",
                        event=event,
                        conversation_id=conv_id,
                    )

                text = getattr(resp, "completion_text", "")
                if text:
                    text = text.strip()
                    if text and not text.startswith("I finished this job"):
                        await self._append_to_realtime_log(
                            unified_id,
                            ai_name,
                            f"(浅层思考: {text})",
                            event=event,
                            conversation_id=conv_id,
                        )
            else:
                if think_content:
                    await self._append_to_realtime_log(
                        unified_id,
                        ai_name,
                        f"(思考: {think_content.strip()})",
                        event=event,
                        conversation_id=conv_id,
                    )

                # 记录主干回复
                text = getattr(resp, "completion_text", "")
                if text:
                    text = text.strip()
                    # 过滤掉 APLR 内部可能产生的空回复或标记
                    if text and not text.startswith("I finished this job"):
                        await self._append_to_realtime_log(
                            unified_id,
                            ai_name,
                            text,
                            event=event,
                            conversation_id=conv_id,
                        )
        except Exception as e:
            logger.error(f"[APLR] 实时记录 AI 回复异常 (不影响聊天): {e}")

    def _suppress_watcher_turns(self, cid: str | None, turns: list[dict]) -> None:
        if not cid or not turns:
            return
        watcher = self._history_watcher
        if watcher is None or not self._realtime_watcher_ready:
            return
        try:
            watcher.suppress_turns(str(cid), turns)
        except Exception as e:
            logger.warning(f"[APLR] 标记自写聊天记录以供监听忽略失败: {e}")

    async def _save_watcher_state_quietly(self) -> None:
        watcher = self._history_watcher
        if watcher is None or not self._realtime_watcher_ready:
            return
        try:
            await watcher.save_state()
        except Exception as e:
            logger.warning(f"[APLR] 保存实时监听状态失败: {e}")

    async def _on_agent_done_handler(
        self, event: any, run_context: any, response: any, *args, **kwargs
    ):
        """当 Agent 运行完成后，如果开启了在 cron job 结束时将完整交互记录写入自带聊天记录，则进行处理"""
        try:
            if not self.config.get("day_boundary_config", {}).get(
                "insert_cron_to_chat_history", False
            ):
                return

            actual_event = getattr(event, "event", event)
            is_cron = actual_event.__class__.__name__ == "CronMessageEvent"
            if not is_cron:
                return

            cron_key = id(actual_event)
            # Fetch accumulated records for this cron job
            records = self.__class__._active_cron_records.pop(cron_key, [])
            self.__class__._active_cron_umos.pop(cron_key, None)
            if not records:
                return

            _e1 = getattr(event, "event", event)
            umo = getattr(_e1, "unified_msg_origin", None)
            if not umo:
                logger.warning(
                    "[APLR] 无法获取 cron job 事件的消息来源，跳过插入官方聊天记录"
                )
                return

            conv_mgr = self.context.conversation_manager
            session_curr_cid = await conv_mgr.get_curr_conversation_id(umo)
            if not session_curr_cid:
                session_curr_cid = await conv_mgr.new_conversation(umo)

            async def delayed_insert_cron():
                await asyncio.sleep(0.5)
                try:
                    conv = await conv_mgr.get_conversation(umo, session_curr_cid)
                    if not conv:
                        logger.warning(
                            f"[APLR] 无法获取或创建 cron job 对应的会话: {session_curr_cid}"
                        )
                        return

                    # Load the current history
                    history = []
                    if conv.history:
                        try:
                            history = json.loads(conv.history)
                        except Exception as exc:
                            logger.warning(
                                f"[APLR] 无法解析官方会话 {conv.cid} 历史: {exc}"
                            )
                            history = []

                    # Append each record to history
                    for record in records:
                        history.append(
                            {"role": record["role"], "content": record["content"]}
                        )

                    # Update the official conversation store
                    token = _APLR_SELF_HISTORY_WRITE.set(True)
                    try:
                        await conv_mgr.update_conversation(
                            unified_msg_origin=umo,
                            conversation_id=conv.cid,
                            history=history,
                        )
                    finally:
                        _APLR_SELF_HISTORY_WRITE.reset(token)
                    self._suppress_watcher_turns(conv.cid, records)
                    await self._save_watcher_state_quietly()
                    logger.info(
                        f"[APLR] 成功将 {len(records)} 条 Cron Job 完整交互记录延迟并写入 {conv.cid} 官方聊天记录数据库"
                    )
                except Exception as ex:
                    logger.error(
                        f"[APLR] 延迟将 Cron Job 完整交互日志写入自带聊天记录失败: {ex}",
                        exc_info=True,
                    )

            asyncio.create_task(delayed_insert_cron())
        except Exception as e:
            logger.error(
                f"[APLR] 将 Cron Job 完整交互日志写入自带聊天记录失败: {e}",
                exc_info=True,
            )

    if _has_on_agent_done:
        on_agent_done = _register_on_agent_done()(_on_agent_done_handler)

    @filter.on_llm_tool_respond()
    async def on_llm_tool_respond(self, event: any, *args, **kwargs):
        """记录工具调用活动，并独立记录 send_message_to_user 的主动消息。"""
        try:
            if not event:
                return
            actual_event = getattr(event, "event", event)
            is_cron = (
                (actual_event.__class__.__name__ == "CronMessageEvent")
                if event
                else False
            )

            is_realtime_enabled = self.config.get("realtime_recording", True)
            is_cron_history_enabled = self.config.get("day_boundary_config", {}).get(
                "insert_cron_to_chat_history", False
            )

            unified_id = self._get_unified_id(event) or "system"
            ai_name = self.ai_name
            conv_id = await self._get_conversation_id(event, unified_id)

            # 优先使用单独传参，否则尝试从事件对象或 kwargs 获取
            # args[0] 是 tool_name, args[1] 是 args, args[2] 是 result (如果是通过位置参数传递)
            tool_obj = kwargs.get("tool_name") or (
                args[0] if len(args) > 0 else getattr(event, "tool_name", "unknown")
            )
            if hasattr(tool_obj, "name"):
                tool_name = tool_obj.name
            else:
                tool_name = str(tool_obj)

            tool_args = kwargs.get("args") or (
                args[1] if len(args) > 1 else getattr(event, "args", {})
            )
            if isinstance(tool_args, str):
                try:
                    parsed_args = json.loads(tool_args)
                    if isinstance(parsed_args, dict):
                        tool_args = parsed_args
                except Exception:
                    pass
            if not isinstance(tool_args, dict):
                tool_args = {}

            result = kwargs.get("result") or (
                args[2] if len(args) > 2 else getattr(event, "result", "")
            )

            # 记录结果中的异常情况
            is_error = None

            # 1. 企图通过属性判断
            for attr in ["is_error", "isError"]:
                if hasattr(result, attr):
                    val = getattr(result, attr)
                    if isinstance(val, bool):
                        is_error = val
                        break

            # 2. 企图通过字典键判断
            if is_error is None and isinstance(result, dict):
                for k in ["is_error", "isError"]:
                    if k in result:
                        val = result[k]
                        if isinstance(val, bool):
                            is_error = val
                            break

            # 3. 企图通过序列化字符串特征判断 (特别针对 MCP CallToolResult)
            res_str = str(result)
            if is_error is None:
                if "isError=False" in res_str or "is_error=False" in res_str:
                    is_error = False
                elif "isError=True" in res_str or "is_error=True" in res_str:
                    is_error = True

            should_record_activity = is_realtime_enabled or (
                is_cron_history_enabled and is_cron
            )
            watcher_primary = bool(
                not is_cron
                and should_record_activity
                and self._event_uses_watcher_primary(event, conv_id)
            )
            if (
                should_record_activity
                and not watcher_primary
                and self._is_session_matching(unified_id)
            ):
                # 记录调用描述
                try:
                    args_str = json.dumps(tool_args, ensure_ascii=False)
                except Exception:
                    args_str = str(tool_args)

                if len(args_str) > 200:
                    args_str = args_str[:200] + "..."
                call_desc = f"(操作: 调用函数: {tool_name}({args_str}))"
                await self._append_to_realtime_log(
                    unified_id,
                    ai_name,
                    call_desc,
                    event=event,
                    conversation_id=conv_id,
                )

                if is_error is False:
                    # 明确为成功，不记录失败
                    pass
                elif is_error is True:
                    # 明确为失败
                    await self._append_to_realtime_log(
                        unified_id,
                        ai_name,
                        "(操作失败: Error)",
                        event=event,
                        conversation_id=conv_id,
                    )
                else:
                    # 兜底：无明确 is_error 标识时，通过正则做模糊判断，并清洗掉 status / flag 字样
                    clean_res_str = res_str
                    clean_res_str = re.sub(
                        r"is_?error\s*=\s*\w+", "", clean_res_str, flags=re.IGNORECASE
                    )

                    error_re = re.compile(
                        r"(error|failed|exception|超时|失败|not found|insufficient|denied)",
                        re.IGNORECASE,
                    )
                    match = error_re.search(clean_res_str)
                    if match:
                        keyword = match.group(0).strip()
                        await self._append_to_realtime_log(
                            unified_id,
                            ai_name,
                            f"(操作失败: {keyword})",
                            event=event,
                            conversation_id=conv_id,
                        )

            # 特殊处理 send_message_to_user：开启实时记录时写入目标会话的
            # dialog JSON，关闭时写入目标会话的主动消息 outbox 供每日总结合并读取。
            if tool_name == "send_message_to_user" and is_error is not True:
                try:
                    target_session = tool_args.get("session")
                    target_unified_id = (
                        str(target_session) if target_session else unified_id
                    )

                    if self._is_session_matching(target_unified_id):
                        msg_parts = []
                        messages_list = tool_args.get("messages", [])
                        if isinstance(messages_list, list):
                            for msg in messages_list:
                                if not isinstance(msg, dict):
                                    continue
                                type_ = str(msg.get("type", "")).lower()
                                if type_ == "plain":
                                    msg_parts.append(msg.get("text", ""))
                                elif type_ == "image":
                                    msg_parts.append("[图片]")
                                elif type_ == "record":
                                    msg_parts.append("[语音消息]")
                                elif type_ == "video":
                                    msg_parts.append("[视频]")
                                elif type_ == "file":
                                    name = (
                                        msg.get("text")
                                        or (
                                            os.path.basename(msg.get("path"))
                                            if msg.get("path")
                                            else ""
                                        )
                                        or "file"
                                    )
                                    msg_parts.append(f"[文件: {name}]")
                                elif type_ == "mention_user":
                                    msg_parts.append(
                                        f"@{msg.get('mention_user_id', '')}"
                                    )

                        sent_text = "".join(msg_parts).strip()
                        if sent_text and not res_str.strip().lower().startswith(
                            "error:"
                        ):
                            target_cid = (
                                conv_id
                                if target_unified_id == unified_id
                                else await self._get_session_conversation_id(
                                    target_unified_id
                                )
                            )
                            await self._append_proactive_message_log(
                                target_unified_id,
                                ai_name,
                                sent_text,
                                conversation_id=target_cid,
                            )
                except Exception as sexc:
                    logger.error(
                        f"[APLR] 记录 send_message_to_user 的内容时出错: {sexc}"
                    )
        except Exception as e:
            logger.error(f"[APLR] 实时记录工具活动异常 (不影响聊天): {e}")

    async def _get_nodes_context(
        self,
        text: str,
        include_description: bool = False,
        max_nodes: int = 8,
        limit_per_kw: int = 1,
    ) -> tuple[list[dict], list[str]]:
        """根据文本提取关键词并获取相关记忆节点对象"""
        try:
            # 提取关键词
            keywords = jieba.analyse.extract_tags(text, topK=15)
            if not keywords:
                return [], []

            # 搜索节点
            nodes = []
            seen_names = set()

            for kw in keywords:
                if len(nodes) >= max_nodes:
                    break

                is_common_name = kw.lower() in [
                    self.username.lower(),
                    self.ai_name.lower(),
                ]

                if is_common_name:
                    found_nodes = self.db.get_nodes_by_names([kw])
                else:
                    found_nodes = self.db.search_nodes(
                        kw, limit=limit_per_kw, include_description=include_description
                    )

                for node in found_nodes:
                    if node["name"] not in seen_names:
                        nodes.append(node)
                        seen_names.add(node["name"])
                        if len(nodes) >= max_nodes:
                            break

            node_names = [n["name"] for n in nodes]
            return nodes, node_names
        except Exception as e:
            logger.error(f"获取节点背景失败: {e}")
            return [], []

    async def _get_nodes_for_summary(
        self, text: str, include_username: bool = False
    ) -> list[dict]:
        """专门为总结/提取环节优化的节点获取逻辑"""

        # 获取配置
        dr_nodes_config = self.config.get("dailyreview_nodes", {})
        max_ref = dr_nodes_config.get("max_reference_nodes", 20)

        def add_special_nodes(current_nodes):
            res = list(current_nodes)
            important_names = []
            if self.ai_name:
                important_names.append(self.ai_name)
            if include_username and self.username:
                important_names.append(self.username)

            if important_names:
                special_nodes = self.db.get_nodes_by_names(important_names)
                seen_names = {n["name"] for n in res}
                for sn in special_nodes:
                    if sn["name"] not in seen_names:
                        res.append(sn)
                        seen_names.add(sn["name"])
            return res

        # 1. 默认检索 1 个 (limit_per_kw=1)
        nodes1_raw, _ = await self._get_nodes_context(
            text, include_description=True, max_nodes=100, limit_per_kw=1
        )
        nodes1_final = add_special_nodes(nodes1_raw)

        # 2. 假如去重后记忆节点数目 < 10 个，再试试检索 2 个
        if len(nodes1_raw) < 10:
            nodes2_raw, _ = await self._get_nodes_context(
                text, include_description=True, max_nodes=100, limit_per_kw=2
            )
            nodes2_final = add_special_nodes(nodes2_raw)

            # 3. 最终假如检索数大于 1 (即使用 limit=2)，一定要让最终给的记忆节点数目小于配置上限
            if len(nodes2_final) < max_ref:
                return nodes2_final
            # 否则回退到只检索 1 个的结果
            return nodes1_final

        return nodes1_final

    @filter.command("daily_summary_command")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def daily_summary_command(self, event: AstrMessageEvent):
        """进行每日总结用的工具，回顾并总结今日或指定日期的交流。用法：/daily_summary_command [日期]（可选，默认今天，格式YYYY-MM-DD）。人类专用版！（仅管理员）"""
        try:
            async for result in self._daily_summary_logic(event):
                yield result
        finally:
            event.stop_event()

    @filter.command_group("APLR_maintenance")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def aplr_maintenance_group(self):
        """APLR 维护指令组（仅管理员）"""
        pass

    @aplr_maintenance_group.command("extract_history")
    async def extract_chat_history_command(self, event: AstrMessageEvent):
        """手动提取指定日期的聊天记录。用法：/APLR_maintenance extract_history [日期]（格式YYYY-MM-DD）。"""
        args = event.message_str.strip().split()
        if len(args) < 3:  # /APLR_maintenance extract_history [date]
            yield event.plain_result(
                "用法：/APLR_maintenance extract_history [YYYY-MM-DD]"
            )
            return

        date_str = args[2]
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            yield event.plain_result("日期格式不正确，请使用 YYYY-MM-DD")
            return

        yield event.plain_result(f"正在提取 {date_str} 的聊天记录...")

        try:
            core_db_path = self.core_db_path
            if not core_db_path.exists():
                yield event.plain_result(
                    f"❌ 未找到 AstrBot 核心数据库: {core_db_path}\n无法提取聊天记录，请检查 AstrBot 数据目录结构。"
                )
                return

            effective_ids = await asyncio.to_thread(
                self._get_effective_user_ids, date_str
            )
            extracted_users, empty_users = [], []
            for target_user_id in effective_ids:
                safe_id = target_user_id.replace(":", "_") if target_user_id else ""
                dialog_file = self.dialog_folder / f"{date_str}_dialog_{safe_id}.json"
                lock = self._get_dialog_file_lock(dialog_file)
                async with lock:
                    msg_count = await asyncio.to_thread(
                        clean_dialogue_with_different_limits,
                        db_path=core_db_path,
                        output_dir=self.dialog_folder,
                        username=self.username,
                        ai_name=self.ai_name,
                        platform="AstrBot",
                        target_date=date_str,
                        target_user_id=target_user_id,
                        day_boundary_config=self.config.get(
                            "day_boundary_config", {}
                        ),
                        merge_existing=True,
                        timezone=self._get_bot_timezone(),
                        include_compression_summary=not bool(
                            self.config.get("realtime_recording", True)
                        ),
                    )
                if msg_count and dialog_file.exists():
                    extracted_users.append(f"{target_user_id} ({msg_count} 条)")
                else:
                    empty_users.append(target_user_id)

            if extracted_users:
                msg = f"✅ 已成功提取 {date_str} 的聊天记录：\n" + "\n".join(
                    f"- {u}" for u in extracted_users
                )
                if empty_users:
                    msg += "\n⚠️ 以下会话在该日没有聊天记录：\n" + "\n".join(
                        f"- {u}" for u in empty_users
                    )
                yield event.plain_result(msg)
            else:
                yield event.plain_result(
                    f"⚠️ 数据库中未找到 {date_str} 任何会话的聊天记录，未生成文件。\n可能该日各会话均无对话。"
                )
        except Exception as e:
            logger.error(f"提取聊天记录失败: {e}")
            yield event.plain_result(f"❌ 提取聊天记录失败: {e}")

    @aplr_maintenance_group.command("load_model")
    async def load_model_command(self, event: AstrMessageEvent):
        """手动或提前一键加载/下载向量模型。用法：/APLR_maintenance load_model。"""
        yield event.plain_result(
            "⏳ 正在启动/下载并加载向量模型，如果是首次加载可能需要下载模型（耗时几分钟），请稍候..."
        )
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self.vector_db._ensure_model)
            yield event.plain_result("✅ 向量模型加载并就绪成功！")
        except Exception as e:
            logger.error(f"[APLR] 手动加载向量模型失败: {e}", exc_info=True)
            yield event.plain_result(
                f"❌ 向量模型加载失败: {e}\n建议检查网络连接或尝试手动下载模型。\n手动下载模型方法\n1. 访问镜像站下载地址：hf-mirror.com/.../paraphrase-multilingual-MiniLM-L12-v2 \n2. （像使用github一样）下载该页面下的所有文件（尤其是 pytorch_model.bin 或 model.safetensors）。 \n3. 在本地创建一个文件夹（例如 D:\\AI_Models\\paraphrase-multilingual-MiniLM-L12-v2），把下载的文件全部放进去 \n4. 修改插件配置：在插件设置的 embedding_model 项中，直接填写这个本地文件夹的绝对路径（例如 D:\\AI_Models\\paraphrase-multilingual-MiniLM-L12-v2）。\n5. 重启 AstrBot。"
            )

    @aplr_maintenance_group.command("delete_daily_summary")
    async def delete_daily_summary_command(self, event: AstrMessageEvent):
        """删除指定日期的所有事件、日总结及其向量与连接，并清理对应的对话记录文件。用法：/APLR_maintenance delete_daily_summary [日期]（格式YYYY-MM-DD）。"""
        args = event.message_str.strip().split()
        if len(args) < 3:
            yield event.plain_result(
                "用法：/APLR_maintenance delete_daily_summary [YYYY-MM-DD]"
            )
            return

        date_str = args[2]
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            yield event.plain_result("日期格式不正确，请使用 YYYY-MM-DD")
            return

        yield event.plain_result(f"⏳ 正在删除 {date_str} 的所有本地记忆记录与向量...")

        try:
            deleted_evs, themes_to_up, themes_to_del = self.db.delete_summary_by_date(
                date_str
            )
            if deleted_evs:
                self.vector_db.delete_events(deleted_evs)
            if themes_to_del:
                self.vector_db.delete_themes(themes_to_del)

            if themes_to_up:
                updated_themes = self._recompute_theme_centroids(themes_to_up)
                logger.info(
                    f"[APLR] 已重新计算 {updated_themes}/{len(themes_to_up)} 个受影响主题的重心向量"
                )

            deleted_files_count = 0
            if self.dialog_folder.exists() and self.dialog_folder.is_dir():
                for f in self.dialog_folder.iterdir():
                    if f.is_file() and f.name.startswith(date_str):
                        try:
                            f.unlink()
                            deleted_files_count += 1
                        except Exception as file_err:
                            logger.error(
                                f"[APLR] 删除当日对话文件失败 {f.name}: {file_err}"
                            )

            msg = f"✅ 已成功清除 {date_str} 的数据：\n- 删除了 {len(deleted_evs)} 个事件及其向量\n- 删除了 {len(themes_to_del)} 个空主题"
            if themes_to_up:
                msg += f"\n- 更新了 {len(themes_to_up)} 个关联主题的重心"
            if deleted_files_count > 0:
                msg += f"\n- 删除了 {deleted_files_count} 个当日的聊天日志文件"
            else:
                msg += "\n- 未在该日发现对应的聊天日志文件"

            yield event.plain_result(msg)
        except Exception as e:
            logger.error(f"[APLR] 手动删除当日数据失败 {date_str}: {e}", exc_info=True)
            yield event.plain_result(f"❌ 删除数据失败: {e}")

    @aplr_maintenance_group.command("vectorize")
    async def vectorize_events_command(self, event: AstrMessageEvent):
        """将指定日期的事件向量化并存入向量数据库。用法：/APLR_maintenance vectorize [日期|all]（格式YYYY-MM-DD）。"""
        args = event.message_str.strip().split()
        if len(args) < 3:
            yield event.plain_result(
                "用法：/APLR_maintenance vectorize [YYYY-MM-DD] 或 /APLR_maintenance vectorize all"
            )
            return

        param = args[2].lower()

        if param == "all":
            yield event.plain_result(
                "⚠️ 正在清空向量库并重新录入所有事件，这可能需要较长时间，请稍候..."
            )
            try:
                # 1. 清空向量库
                self.vector_db.clear_all()

                # 2. 获取所有事件
                all_events = self.db.get_all_events()
                if not all_events:
                    yield event.plain_result("数据库中没有找到任何事件。")
                    return

                # 3. 分批向量化事件
                batch_size = 50
                total = len(all_events)
                for i in range(0, total, batch_size):
                    batch = all_events[i : i + batch_size]
                    self.vector_db.add_events(batch)
                    if i % 100 == 0 or i + batch_size >= total:
                        logger.info(
                            f"[APLR] 事件向量化进度: {min(i + batch_size, total)}/{total}"
                        )

                # 4. 向量化主题 (现场计算重心)
                theme_count = 0
                theme_error = None
                try:
                    theme_count = self._recompute_theme_centroids()
                except Exception as theme_e:
                    theme_error = str(theme_e)
                    logger.error(f"[APLR] 主题向量化失败: {theme_e}")

                msg = f"✅ 已成功重新向量化全部 {total} 个事件"
                if theme_count:
                    msg += f" 和 {theme_count} 个主题"
                if theme_error:
                    msg += f"。\n⚠️ 主题向量化过程出现异常（已跳过，不影响事件检索）：{theme_error}"
                yield event.plain_result(msg)
            except Exception as e:
                logger.error(f"重新向量化全部失败: {e}")
                yield event.plain_result(f"❌ 重新向量化全部失败: {e}")
            return

        # 原有的按日期向量化逻辑
        date_str = param
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            yield event.plain_result("日期格式不正确，请使用 YYYY-MM-DD 或输入 'all'")
            return

        events = self.db.get_events_by_date(date_str)
        if not events:
            yield event.plain_result(f"没找到 {date_str} 的事件记录。")
            return

        try:
            self.vector_db.add_events(events)
            yield event.plain_result(
                f"✅ 已成功将 {date_str} 的 {len(events)} 个事件向量化。"
            )
        except Exception as e:
            logger.error(f"向量化失败: {e}")
            yield event.plain_result(f"❌ 向量化失败: {e}")

    def _recompute_theme_centroids(self, theme_ids: List[str] = None) -> int:
        """按当前分块事件向量重算主题质心并写入向量库，返回处理的主题数。

        指定 theme_ids 时只重算这些主题；否则重算全部主题。
        """
        all_themes = self.db.get_all_thematic_memories()
        if not all_themes:
            return 0
        if theme_ids is not None:
            wanted = set(theme_ids)
            all_themes = [t for t in all_themes if t["theme_id"] in wanted]
        themes_to_add = []
        for t in all_themes:
            theme_id = t["theme_id"]
            theme_events = self.db.get_events_by_theme(theme_id)
            if not theme_events:
                continue
            t_event_ids = [te["event_id"] for te in theme_events]
            fallback_texts = {
                te["event_id"]: te.get("narrative", "") for te in theme_events
            }
            # 分块后一个事件对应多个向量，统一走 VectorDB 的分块聚合入口；
            # 返回的是每个事件归一化后的表示向量。
            event_vectors = self.vector_db.get_event_vectors(
                t_event_ids, fallback_texts=fallback_texts
            )
            if not event_vectors:
                continue
            centroid = np.mean(
                np.stack(list(event_vectors.values())).astype(np.float32), axis=0
            )
            centroid_norm = float(np.linalg.norm(centroid))
            if centroid_norm == 0:
                continue
            centroid = centroid / centroid_norm
            themes_to_add.append(
                {
                    "theme_id": theme_id,
                    "centroid": centroid.tolist(),
                    "summary": t["summary"],
                }
            )
        if themes_to_add:
            self.vector_db.add_themes(themes_to_add)
            logger.info(f"[APLR] 已重新计算并向量化 {len(themes_to_add)} 个主题。")
        return len(themes_to_add)

    def _prune_orphan_event_vectors(self, valid_event_ids: set) -> int:
        """删除数据库里已经没有对应事件的残留向量（含旧格式孤儿向量）。"""
        res = self.vector_db.collection.get(include=["metadatas"])
        ids = res.get("ids") or []
        metadatas = res.get("metadatas") or [None] * len(ids)
        to_delete = []
        for vid, meta in zip(ids, metadatas):
            eid = (meta or {}).get("event_id") or vid.split("::")[0]
            if eid not in valid_event_ids:
                to_delete.append(vid)
        if to_delete:
            self.vector_db.collection.delete(ids=to_delete)
        return len(to_delete)

    def _count_missing_event_vectors(self) -> int:
        """统计数据库里存在但向量库没有任何向量的事件数。"""
        try:
            event_ids = {ev["event_id"] for ev in self.db.get_all_events()}
            if not event_ids:
                return 0
            metas = (
                self.vector_db.collection.get(include=["metadatas"]).get("metadatas")
                or []
            )
        except Exception:
            return 0
        present = {
            (m or {}).get("event_id") for m in metas if (m or {}).get("event_id")
        }
        return len(event_ids - present)

    async def _auto_repair_event_vectors(self):
        """启动时把旧格式或缺失的事件向量原地重建为分块向量。

        不先清空向量库：每个事件批次调用 add_events，它会先删掉该事件的旧向量
        再写入分块向量。迁移期间旧事件依然可检索；如果中途失败，剩余的旧向量
        或缺失向量会在下次启动时再次触发重建。
        """
        try:
            all_events = self.db.get_all_events()
            if not all_events:
                return
            total = len(all_events)
            batch_size = 50
            for i in range(0, total, batch_size):
                batch = all_events[i : i + batch_size]
                await asyncio.to_thread(self.vector_db.add_events, batch)
                if i % 100 == 0 or i + batch_size >= total:
                    logger.info(
                        f"[APLR] 事件向量自动重建进度: {min(i + batch_size, total)}/{total}"
                    )

            # 清理数据库里已不存在的事件对应的残留向量
            valid_ids = {ev["event_id"] for ev in all_events}
            pruned = await asyncio.to_thread(
                self._prune_orphan_event_vectors, valid_ids
            )

            # 主题质心改为基于分块向量重算
            theme_count = await asyncio.to_thread(self._recompute_theme_centroids)
            logger.info(
                f"[APLR] 事件向量自动重建完成: {total} 个事件, "
                f"{theme_count} 个主题, 清理 {pruned} 条残留向量。"
            )
        except Exception as e:
            logger.error(
                f"[APLR] 事件向量自动重建失败，下次启动将重试: {e}",
                exc_info=True,
            )

    @aplr_maintenance_group.command("backfill_node_relations")
    async def backfill_node_relations_command(self, event: AstrMessageEvent):
        """全量回填：遍历所有事件和节点，通过名称/别名匹配建立节点与事件的关联。用法：/APLR_maintenance backfill_node_relations"""
        try:
            updated = self.db.backfill_node_relations(ai_name=self.ai_name)
            yield event.plain_result(
                f"✅ 已全量回填节点关联事件，更新了 {updated} 个节点。"
            )
        except Exception as e:
            logger.error(f"全量回填失败: {e}", exc_info=True)
            yield event.plain_result(f"❌ 全量回填失败: {e}")

    @aplr_maintenance_group.command("update_nodes")
    async def update_nodes_command(self, event: AstrMessageEvent):
        """根据指定日期的已有事件提取并更新记忆节点。用法：/APLR_maintenance update_nodes [日期]（格式YYYY-MM-DD）。"""
        args = event.message_str.strip().split()
        if len(args) < 3:
            yield event.plain_result(
                "用法：/APLR_maintenance update_nodes [YYYY-MM-DD]"
            )
            return

        date_str = args[2]
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            yield event.plain_result("日期格式不正确，请使用 YYYY-MM-DD")
            return

        events = self.db.get_events_by_date(date_str)
        if not events:
            yield event.plain_result(f"没找到 {date_str} 的事件记录，无法提取节点。")
            return

        yield event.plain_result(
            f"正在从 {date_str} 的 {len(events)} 个事件中提取记忆节点..."
        )

        try:
            # 初始化总结器 (需要 LLM Provider)
            actual_e2 = getattr(event, "event", event)
            umo = getattr(actual_e2, "unified_msg_origin", None)
            provider_id = await self.context.get_current_chat_provider_id(umo=umo)
            if not provider_id:
                yield event.plain_result(
                    "❌ 暂时连接不到大脑（LLM Provider），请检查配置。"
                )
                return

            llm_generate_func = self._make_llm_generate_func(provider_id)

            # 3. 获取基础提示词
            base_system_prompt = (
                self.config.get("default_prompt", "") if self.config else ""
            )
            base_user_prompt = (
                self.config.get("user_prompts", "") if self.config else ""
            )

            # 注入 Astrbot 自带的人格提示词
            try:
                persona = await self.context.persona_manager.get_default_persona_v3(
                    umo=umo
                )
                if persona and persona.get("prompt"):
                    base_system_prompt = (
                        (persona["prompt"] + "\n" + base_system_prompt)
                        if base_system_prompt
                        else (persona["prompt"] + "\n")
                    )
                    logger.debug("已注入Astrbot人格设定")
                    logger.debug(f"base sys prompt: {base_system_prompt}")
            except Exception as pe:
                logger.warning(f"[APLR] 尝试获取 Astrbot 人格设定失败: {pe}")

            summarizer = DailySummarizer(
                llm_generate_func=llm_generate_func,
                ai_name=self.ai_name,
                base_system_prompt=base_system_prompt,
                base_user_prompt=base_user_prompt,
                search_events_func=self._search_events_for_summary,
            )

            # 获取现有节点背景 (提取节点时使用优化的检索逻辑)
            dr_nodes_config = self.config.get("dailyreview_nodes", {})
            include_reflection = dr_nodes_config.get("include_reflection", False)

            # 注意：即便开启了 include_reflection，也不在检索背景时使用反思内容，以防干扰关键词匹配
            search_text = "\n".join([e.get("narrative", "") for e in events])
            nodes_objs = await self._get_nodes_for_summary(
                search_text, include_username=False
            )
            if nodes_objs:
                logger.debug(
                    f"[APLR] 提取节点环节提供的参考节点: {[n['name'] for n in nodes_objs]}"
                )

            existing_nodes_context = ""
            if nodes_objs:

                def _fmt_node(n):
                    parts = [n["name"]]
                    aliases = json.loads(n.get("aliases") or "[]")
                    if aliases:
                        parts.append(f"(别名: {', '.join(aliases)})")
                    parts.append(n["description"])
                    return "- " + " ".join(parts)

                existing_nodes_context = "\n".join([_fmt_node(n) for n in nodes_objs])

            nodes_result = await summarizer.extract_nodes_from_events(
                events,
                date_str,
                existing_nodes_context=existing_nodes_context,
                include_reflection=include_reflection,
            )
            if nodes_result:
                nodes, deleted_nodes = nodes_result
                if nodes:
                    self.db.update_nodes(nodes)
                if deleted_nodes:
                    self.db.delete_nodes(deleted_nodes)

                node_names = [n.name for n in nodes]
                del_msg = (
                    f"，并删除了 {len(deleted_nodes)} 个冗余节点"
                    if deleted_nodes
                    else ""
                )
                yield event.plain_result(
                    f"✅ 已成功更新 {len(nodes)} 个记忆节点：{', '.join(node_names)}{del_msg}"
                )
            else:
                yield event.plain_result(
                    f"⚠️ 未能从 {date_str} 的事件中提取到新的记忆节点。"
                )
        except Exception as e:
            logger.error(f"提取节点失败: {e}", exc_info=True)
            yield event.plain_result(f"❌ 提取节点失败: {e}")

    @filter.command_group("APLR_recall")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def aplr_recall_group(self):
        """APLR 记忆检索指令组（仅管理员）"""
        pass

    @aplr_recall_group.command("memory")
    async def recall_memory_command(self, event: AstrMessageEvent):
        """根据输入文本检索最相关的记忆。用法：/APLR_recall memory [文本内容] [条数(可选)]。人类专用版！（仅管理员）"""
        msg = event.message_str.strip()
        # 移除可能的斜杠和命令名部分
        content = re.sub(r"^/?APLR_recall\s+memory\s*", "", msg).strip()

        if not content:
            yield event.plain_result("请输入要检索的内容。")
            return

        # 尝试解析末尾的数字作为条数
        parts = content.split()
        count = None
        query = content
        if len(parts) > 1 and parts[-1].isdigit():
            count = int(parts[-1])
            query = " ".join(parts[:-1])

        resp = await self._get_memory_retrieval_text(query, count=count)
        yield event.plain_result(resp)

    @llm_tool(name="recall_memory_tool")
    async def recall_memory_tool(
        self, event: AstrMessageEvent, query: str = "", count: int = 0
    ) -> str:
        """根据输入文本从你的长期记忆中检索最相关的事件。当你需要回忆过去发生的事情时使用。每次只能查询一件事。

        Args:
            query(string): 文本描述。
            count(int): 返回条数（可选，默认为系统默认值）。
        """
        if not query:
            return "错误：需要提供检索关键词query"

        # 检索并展示相关记忆（强化步骤统一在 _get_memory_retrieval_text 内部按强度处理，避免重复强化）
        return await self._get_memory_retrieval_text(
            query, count=count if count > 0 else None
        )

    @llm_tool(name="deep_recall_tool")
    async def deep_recall_tool(
        self, event: AstrMessageEvent, target: str, mode: str = ""
    ) -> str:
        """深度回想工具。当你已经获得一个特定的线索（ID、日期或主题）并希望挖掘更多细节时使用。

        支持以下输入格式：
        1. 事件ID (以 evt_ 开头)：回想特定往事的深度感想和细节。
        2. 主题ID (以 theme_ 开头)：从宏观主题中联想出 3 个具体的代表性记忆片段。
        3. 日期 (YYYY-MM-DD 格式)：回想那一天的整体心境和感悟。

        Args:
            target(string): 要深度回想的目标（ID 或日期）。
            mode(string): 联想模式（仅对主题有效）。可选：'类人'(均衡)、'时间'(侧重近期)、'情绪'(侧重强烈情感)、'随机'(完全随机)。留空则使用系统默认权重。
        """
        if not target:
            return "错误：需要提供回想目标 target。"

        target = target.strip()

        # 1. 处理事件 ID
        if target.startswith("evt_"):
            return await self._get_event_reflection_logic(target)

        # 2. 处理主题 ID
        elif target.startswith("theme_"):
            return await self._get_theme_recall_logic(target, mode)

        # 3. 处理日期格式 (YYYY-MM-DD)
        elif re.match(r"^\d{4}-\d{2}-\d{2}$", target):
            return await self._get_daily_reflection_logic(target)

        else:
            return "无法识别目标格式。请提供事件ID(evt_开头)、主题ID(theme_开头)或日期(YYYY-MM-DD)。"

    async def _get_theme_recall_logic(self, theme_id: str, mode: str = "") -> str:
        """从主题中进行概率不均等的随机抽取事件"""
        theme = self.db.get_thematic_memory(theme_id)
        if not theme:
            return f"未找到 ID 为 {theme_id} 的主题记忆。"

        events = self.db.get_events_by_theme(theme_id)
        if not events:
            return f"主题 {theme_id} 下暂时没有关联的具体事件。"

        # 确定权重模式
        mode = mode.strip()
        if mode == "类人":
            w_time, w_importance, w_intensity = 1.0, 1.0, 1.0
        elif mode == "时间":
            w_time, w_importance, w_intensity = 1.0, 0.0, 0.0
        elif mode == "情绪":
            w_time, w_importance, w_intensity = 0.0, 0.0, 1.0
        elif mode == "随机":
            w_time, w_importance, w_intensity = 0.0, 0.0, 0.0
        else:
            # 默认使用配置
            w_time = self.config.get("weight_time", 1.0)
            w_importance = self.config.get("weight_importance", 1.0)
            w_intensity = self.config.get("weight_emotional_intensity", 1.0)
            if mode:
                logger.debug(f"[APLR] 无效的回想模式 '{mode}'，已回退到系统默认权重。")

        # 计算每个事件的权重
        now = self._now_local().date()
        weights = []
        for ev in events:
            try:
                ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
                days_diff = (now - ev_date).days
                date_weight = 1.0 / (1 + math.log1p(days_diff / 30.0))
            except:
                date_weight = 0.1

            importance = ev.get("importance", 5)
            intensity = ev.get("emotional_intensity", 5)

            # 综合权重公式
            score = (
                (importance**w_importance)
                * (intensity**w_intensity)
                * (date_weight**w_time)
            )
            weights.append(max(0.001, score))  # 确保权重不为0

        # 概率不均等随机抽取 (固定为 3 条)
        import random

        num_to_sample = min(len(events), 3)

        sampled_events = []
        available_indices = list(range(len(events)))
        available_weights = list(weights)

        for _ in range(num_to_sample):
            if not available_indices:
                break
            idx_in_available = random.choices(
                range(len(available_indices)), weights=available_weights, k=1
            )[0]
            real_idx = available_indices.pop(idx_in_available)
            available_weights.pop(idx_in_available)
            sampled_events.append(events[real_idx])

        # 格式化输出
        resp = f"📂 **【主题深度回想：{theme_id}】** (模式: {mode if mode in ['类人', '时间', '情绪', '随机'] else '默认'})\n"
        resp += f"💭 核心感悟: {theme['summary']}\n\n"
        resp += f"💡 联想到了以下 {len(sampled_events)} 个代表性片段：\n"

        # 按日期排序展示
        sampled_events.sort(key=lambda x: x["date"])
        for ev in sampled_events:
            resp += f"  - [{ev['date']}] {ev['narrative']} [ID: {ev['event_id']}]\n"

        if self.config.get("encourage_deep_recall", False):
            resp += "\n（注：若想进一步了解某个片段的细节，可继续对该 事件ID 使用 `deep_recall_tool`）"

        return resp

    async def _get_event_reflection_logic(self, event_id: str) -> str:
        ev = self.db.get_event_by_id(event_id)
        if ev:
            reflection = ev.get("reflection", "")
            if reflection:
                res = f"关于事件 {event_id} 的深度观察和感想：\n{reflection}"
            else:
                res = f"该事件 ({event_id}) 暂时没有记录深度感想呢。"

            if self.config.get("encourage_deep_recall", False):
                res += f"\n（注：若希望回忆该事件发生当天 ({ev['date']}) 的整体心境，可选择对日期使用 `deep_recall_tool`。）"
            return res
        return f"未找到 ID 为 {event_id} 的事件。"

    @llm_tool(name="recall_recent_events_tool")
    async def recall_recent_events_tool(
        self, event: AstrMessageEvent, days: int = 7, min_score: int = 20
    ) -> str:
        """获取最近一段时间内比较重要的、或情感强烈的事件。用于快速回顾近期的重点记忆。

        Args:
            days(int): 回溯的天数，默认为 7 天。
            min_score(int): 筛选阈值（重要性 * 情感强度），默认为 20。分数越高，筛选出的事件越少且越重要。
        """
        try:
            events = self.db.get_recent_important_events(days, min_score)
            if not events:
                return f"在最近 {days} 天内，没有找到重要性评分（重要性 * 情感强度）大于等于 {min_score} 的事件。"

            # 聚类并格式化
            clusters = self._cluster_events_by_context(events)
            resp = f"📅 检索到了最近 {days} 天内的重点记忆（评分 >= {min_score}）：\n\n"
            resp += self._generate_narrative_bridge(clusters)
            return resp
        except Exception as e:
            logger.error(f"执行 recall_recent_events_tool 失败: {e}", exc_info=True)
            return f"执行失败: {e}"

    async def _get_daily_reflection_logic(self, date: str) -> str:
        ref = self.db.get_reflection_by_date(date)
        if ref:
            reflection = ref.get("reflection", "")
            if reflection:
                return f"关于 {date} 的整体感悟是：\n{reflection}"
            else:
                return f"那天 ({date}) 好像没写下什么特别的感悟呢。"
        return f"数据库里没找到关于 {date} 的感悟记录。"

    async def _get_node_events_logic(self, node_name: str) -> str:
        """查看某个记忆节点的关联事件列表"""
        # 精确匹配节点名称
        nodes = self.db.search_nodes(node_name, limit=5)
        matched = [n for n in nodes if n["name"] == node_name]
        if not matched:
            # 尝试别名精确匹配
            all_nodes = self.db.search_nodes(node_name, limit=10)
            for n in all_nodes:
                aliases = json.loads(n.get("aliases") or "[]")
                if node_name in aliases:
                    matched.append(n)
                    break
            if not matched:
                return f"未找到名为 '{node_name}' 的记忆节点。"

        node = matched[0]
        related_ids = json.loads(node.get("related_event_ids") or "[]")
        if not related_ids:
            return f"节点 '{node_name}' 暂无关联事件。"

        # 批量获取关联事件
        events = self.db.get_events_by_ids(related_ids)
        if not events:
            return f"节点 '{node_name}' 的关联事件记录已丢失。"

        # 概率加权随机抽取
        num_events = self.config.get("association.recall_node_tool_events", 3)
        selected = self._weighted_sample_events(events, num_events)

        # 按日期排序，只显示日期和叙述
        selected.sort(key=lambda x: x["date"], reverse=True)
        res = f"节点 '{node_name}' 的关联事件（共 {len(events)} 条，展示 {len(selected)} 条）：\n"
        for ev in selected:
            res += f"- [{ev['date']}] {ev['narrative']}\n"
        return res

    @aplr_recall_group.command("deep")
    async def deep_recall_command(self, event: AstrMessageEvent):
        """深度回想。用法：/APLR_recall deep [事件ID|主题ID|日期|节点名称] [模式(可选)]。"""
        msg = event.message_str.strip()
        # 移除命令名部分
        content = re.sub(r"^/?APLR_recall\s+deep\s*", "", msg).strip()

        if not content:
            yield event.plain_result(
                "用法：/APLR_recall deep [事件ID|主题ID|日期] [模式(可选)]\n模式支持：类人、时间、情绪、随机"
            )
            return

        parts = content.split()
        target = parts[0]
        mode = ""
        if len(parts) > 1:
            mode = parts[1]

        res = await self.deep_recall_tool(event, target, mode)
        yield event.plain_result(res)

    @aplr_recall_group.command("recent")
    async def recall_recent_events_command(
        self, event: AstrMessageEvent, days: str = "7", min_score: str = "20"
    ):
        """获取最近一段时间内比较重要的、或情感强烈的事件。用法：/APLR_recall recent [天数] [筛选分数]"""
        try:
            d = int(days)
            s = int(min_score)
        except ValueError:
            yield event.plain_result(
                "请输入有效的数字（如：/APLR_recall recent 7 20）。"
            )
            return

        res = await self.recall_recent_events_tool(event, d, s)
        yield event.plain_result(res)

    @aplr_recall_group.command("node")
    async def recall_node_command(self, event: AstrMessageEvent):
        """搜索某个记忆节点（实体或概念）。用法：/APLR_recall node [名称]"""
        msg = event.message_str.strip()
        # 移除可能的斜杠和命令名部分
        query = re.sub(r"^/?APLR_recall\s+node\s*", "", msg).strip()

        if not query:
            yield event.plain_result("请输入要搜索的节点名称。")
            return

        nodes = self.db.search_nodes(query, limit=2)
        if nodes:
            resp = f"💡 找到了 {len(nodes)} 个相关的记忆节点：\n\n"
            for node in nodes:
                resp += f"📌 **{node['name']}** ({node['type']})\n"
                resp += f"📝 描述: {node['description']}\n"
                last_updated_date = (
                    node["last_updated"].split(" ")[0]
                    if node["last_updated"]
                    else "未知"
                )
                resp += f"🕒 最后更新: {last_updated_date}\n"
                resp += "\n"
            yield event.plain_result(resp)
        else:
            yield event.plain_result(f"暂时没有关于“{query}”的节点记忆呢。")

    @aplr_maintenance_group.command("write_node")
    async def write_node_command(self, event: AstrMessageEvent):
        """手动写入或更新记忆节点。用法：/APLR_maintenance write_node [节点名] [类型] [描述]"""
        msg = event.message_str.strip()
        # 移除命令名部分
        content = re.sub(r"^/?APLR_maintenance\s+write_node\s*", "", msg).strip()

        if not content:
            yield event.plain_result(
                "用法：/APLR_maintenance write_node [节点名] [类型] [描述]"
            )
            return

        parts = content.split(maxsplit=2)
        if len(parts) < 3:
            yield event.plain_result(
                "参数不足。用法：/APLR_maintenance write_node [节点名] [类型] [描述]\n示例：/APLR_maintenance write_node olozhika 人物 Lanya的好朋友"
            )
            return

        name, node_type, description = parts

        from .models import MemoryNode

        node = MemoryNode(name=name, type=node_type, description=description)

        try:
            self.db.update_nodes([node])
            yield event.plain_result(f"✅ 已成功写入/更新节点：{name} ({node_type})")
        except Exception as e:
            logger.error(f"写入节点失败: {e}")
            yield event.plain_result(f"❌ 写入节点失败: {e}")

    @llm_tool(name="write_node_tool")
    async def write_node_tool(
        self, event: AstrMessageEvent, name: str, node_type: str, description: str
    ) -> str:
        """手动写入或更新记忆节点（如人物、地点、核心概念）。当你有重要信息需要迫切记录、更新时使用。不急的内容可以等到每日总结环节自动更新。

        注意：
        0. 记忆节点的用途是存长期身份/状态/规则，避免一次性琐碎细节。
        1. 请务必先使用 `recall_node_tool` 查询相应节点是否存在。
        2. 如果节点已存在，请务必在保留完整核心事实（如身份、关键背景）的基础上，根据今日信息更新其状态或追加新进展。记忆节点中已有的信息是你宝贵的记忆财富，不要轻易丢弃其中的内容，除非里面的内容已经不合时宜。

        Args:
            name(string): 节点名称。
            node_type(string): 节点类型（如：人物、地点、物品、概念、组织）。
            description(string): 节点的详细描述或背景信息。
        """
        if not name or not node_type or not description:
            return "错误：name, node_type 和 description 均为必填项。"

        from .models import MemoryNode

        node = MemoryNode(name=name, type=node_type, description=description)

        try:
            self.db.update_nodes([node])
            return f"✅ 已成功写入/更新节点：{name} ({node_type})"
        except Exception as e:
            logger.error(f"写入节点失败: {e}")
            return f"❌ 写入节点失败: {e}"

    @llm_tool(name="recall_node_tool")
    async def recall_node_tool(self, event: AstrMessageEvent, name: str) -> str:
        """搜索某个特定的记忆节点（如人物、地点、核心概念）。当你需要了解某个特定对象或概念的背景信息时使用。每次只能查询一个关键词（即1个节点）。

        若名称精确匹配到唯一节点，将同时返回该节点的关联事件（数量由插件配置"联想能力 - 节点回想工具-抽取事件数"控制，按重要性加权抽取）。
        若名称匹配到多个节点或无精确匹配，则仅返回节点描述供你进一步选择。

        Args:
            name(string): 要搜索的节点名称。
        """
        name = name.strip()
        if not name:
            return "错误：需要提供节点名称。"

        # 查找精确匹配（名称或别名完全一致）
        candidates = self.db.search_nodes(name, limit=10)
        exact_matches = []
        matched_alias = {}  # node_name -> which alias matched
        name_lower = name.lower()

        for c in candidates:
            if c["name"].lower() == name_lower:
                exact_matches.append(c)
                matched_alias[c["name"]] = c["name"]
            else:
                aliases = json.loads(c.get("aliases") or "[]")
                for a in aliases:
                    if a.lower() == name_lower:
                        exact_matches.append(c)
                        matched_alias[c["name"]] = a
                        break

        # 情况1：唯一精确匹配 → 返回描述 + 关联事件
        if len(exact_matches) == 1:
            node = exact_matches[0]
            alias_display = matched_alias.get(node["name"], "")
            alias_note = (
                f"（通过别名「{alias_display}」匹配）"
                if alias_display != node["name"]
                else ""
            )
            last_updated = (
                node["last_updated"].split(" ")[0] if node["last_updated"] else "未知"
            )
            res = f"📌 {node['name']}{alias_note} ({node['type']}): {node['description']} (最后更新: {last_updated})\n"

            # 查关联事件
            related_ids = json.loads(node.get("related_event_ids") or "[]")
            if not related_ids:
                res += "（暂无关联事件）"
                return res

            events = self.db.get_events_by_ids(related_ids)
            if not events:
                res += "（关联事件记录已丢失）"
                return res

            num_to_sample = min(len(events), 5)
            if num_to_sample < len(events):
                now = self._now_local().date()
                weights = []
                for ev in events:
                    try:
                        ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
                        days_diff = (now - ev_date).days
                        date_weight = 1.0 / (1 + math.log1p(days_diff / 30.0))
                    except Exception:
                        date_weight = 0.1
                    importance = ev.get("importance", 5)
                    intensity = ev.get("emotional_intensity", 5)
                    w_time = self.config.get("weight_time", 1.0)
                    w_importance = self.config.get("weight_importance", 1.0)
                    w_intensity = self.config.get("weight_emotional_intensity", 1.0)
                    score = (
                        (importance**w_importance)
                        * (intensity**w_intensity)
                        * (date_weight**w_time)
                    )
                    weights.append(max(0.001, score))

                selected = []
                available = list(range(len(events)))
                available_weights = list(weights)
                for _ in range(num_to_sample):
                    if not available:
                        break
                    idx = random.choices(
                        range(len(available)), weights=available_weights, k=1
                    )[0]
                    selected.append(events[available.pop(idx)])
                    available_weights.pop(idx)
            else:
                selected = events

            selected.sort(key=lambda x: x["date"], reverse=True)
            res += f"\n关联事件（共 {len(events)} 条，展示 {len(selected)} 条）：\n"
            for ev in selected:
                res += f"- [{ev['date']}] {ev['narrative']}\n"
            return res

        # 情况2：无精确匹配或多于一个精确匹配 → 仅返回节点描述
        if candidates:
            res = f"找到以下关于 {name} 的相关节点信息：\n"
            for node in candidates:
                last_updated_date = (
                    node["last_updated"].split(" ")[0]
                    if node["last_updated"]
                    else "未知"
                )
                # 标注匹配方式
                alias_display = matched_alias.get(node["name"])
                if alias_display and alias_display != node["name"]:
                    alias_note = f"（通过别名「{alias_display}」匹配）"
                else:
                    alias_note = ""
                res += f"- {node['name']}{alias_note} ({node['type']}): {node['description']} (最后更新于 {last_updated_date})\n"
            return res
        return f"未找到关于 {name} 的节点信息。"

    async def _get_memory_retrieval_text(self, query: str, count: int = None) -> str:
        # 1. 获取基础配置
        if count:
            m1 = count
            m2 = 0  # 既然指定了数量，通常是为了精确检索，减少随机干扰
            top_n = max(10, count * 2)
        else:
            top_n = self.config.get("top_n_events", 10)
            m1 = self.config.get("m1_top_events", 3)
            m2 = self.config.get("m2_random_events", 2)

        # 2. 向量检索 (同时检索事件和主题)
        search_query = query
        if self.ai_name:
            pattern = r"(?<!自)我(?![们])"
            search_query = re.sub(pattern, self.ai_name, query)

        search_results = self.vector_db.search_all(
            search_query,
            top_n_events=top_n,
            top_n_themes=5,
            lexical_query=query,
        )
        if not search_results:
            return "暂时没有找到相关的记忆呢。"

        # 3. 统一评分竞技场
        candidates = []
        now = self._now_local().date()

        # 批量取事件，避免检索循环里逐条 SQLite 往返
        event_ids = [res["id"] for res in search_results if res["type"] == "event"]
        event_map = {ev["event_id"]: ev for ev in self.db.get_events_by_ids(event_ids)}
        # 关键词权重按候选事件集计算，与 _rank_events 保持一致
        word_weights = self._compute_word_weights(
            list(event_map.values()), search_query
        )

        for res in search_results:
            rid = res["id"]
            relevance = res["relevance"]
            rtype = res["type"]

            if rtype == "event":
                ev = event_map.get(rid)
                if ev:
                    score = self._calculate_single_event_score(
                        ev, relevance, word_weights, now
                    )
                    candidates.append({"type": "event", "score": score, "data": ev})
            elif rtype == "theme":
                theme = self.db.get_thematic_memory(rid)
                if theme:
                    # 获取该主题下所有事件，用于计算时间权重和平均重要性
                    theme_events = self.db.get_events_by_theme(rid)
                    theme_score = self._calculate_theme_score(
                        theme, theme_events, relevance, now
                    )
                    # 空主题没有内容，不参与竞争
                    if theme_score <= 0:
                        continue
                    candidates.append(
                        {"type": "theme", "score": theme_score, "data": theme}
                    )

        if not candidates:
            return "检索到了 ID 但没能从数据库找到详细信息。"

        # 4. 统一排序
        candidates.sort(key=lambda x: x["score"], reverse=True)

        # 5. 筛选 M1 + M2 (平等竞争)
        selected_items = candidates[:m1]
        remaining = candidates[m1:]
        if remaining and m2 > 0:
            extra_items = self._select_mmr_then_random(
                selected_items,
                remaining,
                m2,
                lambda item: item["type"],
                lambda item: (
                    item["data"]["event_id"]
                    if item["type"] == "event"
                    else item["data"]["theme_id"]
                ),
                lambda item: (
                    item["data"].get("narrative", "")
                    if item["type"] == "event"
                    else item["data"].get("summary", "")
                ),
            )
            selected_items.extend(extra_items)

        # 6. 格式化输出 (基于主题的分组展示)
        resp = "🔍 回想起了相关记忆：\n\n"

        # 组织数据结构：{ theme_id: { "theme": theme_data, "events": [event_data] } }
        # 使用 "none" 作为无主题事件的 key
        groups = {}
        group_order = []  # 保持首次出现的顺序

        for item in selected_items:
            if item["type"] == "theme":
                t = item["data"]
                tid = t["theme_id"]
                if tid not in groups:
                    groups[tid] = {"theme": t, "events": []}
                    group_order.append(tid)
                else:
                    groups[tid]["theme"] = t
            else:
                ev = item["data"]
                theme_info = self.db.get_theme_by_event_id(ev["event_id"])
                if theme_info:
                    tid = theme_info["theme_id"]
                    if tid not in groups:
                        groups[tid] = {"theme": theme_info, "events": [ev]}
                        group_order.append(tid)
                    else:
                        groups[tid]["events"].append(ev)
                else:
                    if "none" not in groups:
                        groups["none"] = {"theme": None, "events": [ev]}
                        group_order.append("none")
                    else:
                        groups["none"]["events"].append(ev)

        # 按顺序渲染分组
        displayed_event_ids = []
        for i, tid in enumerate(group_order):
            group = groups[tid]

            # 1. 先渲染事件部分 (具体往事)
            for ev in group["events"]:
                displayed_event_ids.append(ev["event_id"])
                resp += f"📜 **【具体往事】** ({ev['date']})\n"
                resp += f"   - {ev['narrative']} [ID: {ev['event_id']}]\n"

            # 2. 再渲染主题部分 (宏观感悟)
            if group["theme"]:
                t = group["theme"]
                # 如果有事件，加一个小标题提示这是这些事件的总结
                prefix = "💡 以上事件所属的主题感悟：" if group["events"] else ""
                resp += f"📂 **【主题记忆】{t['theme_id']}** {prefix}\n"
                resp += f"   💭 核心感悟: {t['summary']}\n"

            # 分隔符 (如果不是最后一组)
            if i < len(group_order) - 1:
                resp += "\n" + "—" * 20 + "\n\n"

        # 按配置强度统一强化本次展示的事件（强度为 0 时表示关闭强化）
        re_intensity = self.config.get("reinforcement_intensity", 0.0)
        if re_intensity > 0 and displayed_event_ids:
            self.db.reinforce_memory(displayed_event_ids)
            logger.info(f"[APLR] 强化了 {len(displayed_event_ids)} 条记忆的权重")

        if self.config.get("encourage_deep_recall", False):
            resp += "\n（注：若想进一步回忆某个事件的细节，可以使用 `deep_recall_tool` 传入事件ID）"

        return resp

    def _calculate_theme_score(
        self, theme, theme_events, vector_relevance, now_date
    ) -> float:
        """计算主题记忆的综合得分"""
        if not theme_events:
            # 空主题没有可展示的内容，不能靠兜底分和真实事件竞争。
            return 0.0

        # 1. 计算平均重要性和情感强度
        avg_importance = sum(e.get("importance", 5) for e in theme_events) / len(
            theme_events
        )
        avg_intensity = sum(
            e.get("emotional_intensity", 5) for e in theme_events
        ) / len(theme_events)

        # 2. 计算代表性日期权重 (取第 0.75 新的事件时间)
        try:
            sorted_dates = sorted([e["date"] for e in theme_events])
            n = len(sorted_dates)
            # 取第 0.75 位置的日期作为代表（介于中位数和最新值之间）
            target_idx = int(0.75 * (n - 1))
            representative_date_str = sorted_dates[target_idx]
            representative_date = datetime.strptime(
                representative_date_str, "%Y-%m-%d"
            ).date()
            days_diff = (now_date - representative_date).days
            date_weight = 1.0 / (1 + math.log1p(days_diff / 30.0))
        except:
            date_weight = 0.5

        # 3. 获取配置权重
        w_time = self.config.get("weight_time", 1.0)
        w_importance = self.config.get("weight_importance", 1.0)
        w_intensity = self.config.get("weight_emotional_intensity", 1.0)

        relevance_score = (vector_relevance / 100.0) ** 4

        # 4. 综合公式
        # 这里的 0.8 是调节因子，确保主题不会因为聚合效应而过度压制单个极其重要的孤立事件
        score = (
            (avg_importance**w_importance)
            * (avg_intensity**w_intensity)
            * (date_weight**w_time)
            * relevance_score
            * 0.8
        )

        return score

    def _calculate_single_event_score(
        self, ev, vector_relevance, query_terms, now_date
    ) -> float:
        """计算单个事件的综合记忆得分"""
        try:
            ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
            days_diff = (now_date - ev_date).days
            date_weight = 1.0 / (1 + math.log1p(days_diff / 30.0))
        except:
            date_weight = 0.1

        importance = ev.get("importance", 1)
        intensity = ev.get("emotional_intensity", 1)
        relevance_score = (vector_relevance / 100.0) ** 4

        # 关键词加成。query_terms 可以是词集合，也可以是「词 -> 权重」字典，
        # 后者与 _rank_events 的局部 IDF 权重保持一致。
        keyword_score = 0.0
        narrative = ev.get("narrative", "")
        if isinstance(query_terms, dict):
            for term, weight in query_terms.items():
                if term in narrative:
                    keyword_score += weight
        else:
            for term in query_terms:
                if term in narrative:
                    keyword_score += 1.0
        keyword_bonus = 1.0 + (keyword_score * 0.5)

        # 强化计数加成
        re_intensity = self.config.get("reinforcement_intensity", 0.0)
        reinforcement_boost = ev.get("reinforcement_count", 0) * 0.1 * re_intensity

        # 综合公式与 _rank_events 对齐：四个权重都生效，强化项为乘法。
        # 与自动回想的唯一差别是不计算连贯性（那需要整个候选集，工具路径在
        # 这里逐条打分时拿不到）。
        w_time = self.config.get("weight_time", 1.0)
        w_importance = self.config.get("weight_importance", 1.0)
        w_intensity = self.config.get("weight_emotional_intensity", 1.0)
        w_rare = self.config.get("weight_rare_word", 1.0)

        score = (
            (importance**w_importance)
            * (intensity**w_intensity)
            * (date_weight**w_time)
            * relevance_score
            * (keyword_bonus**w_rare)
        )
        return score * (1 + reinforcement_boost)

    def _generate_narrative_bridge(self, clusters: List[List[dict]]) -> str:
        """为聚类后的记忆片段生成叙述性桥梁"""
        if not clusters:
            return ""

        narrative = ""
        for i, cluster in enumerate(clusters):
            if len(clusters) > 1:
                narrative += f"【记忆片段 {i + 1}】\n"

            dates = sorted(list(set(ev["date"] for ev in cluster)))
            if len(dates) > 1:
                narrative += f"（这段记忆跨越了 {dates[0]} 到 {dates[-1]}）\n"
            else:
                narrative += f"（发生在 {dates[0]}）\n"

            for ev in cluster:
                theme_str = ""
                if ev.get("theme_info"):
                    t = ev["theme_info"]
                    theme_str = f" [所属主题: {t['theme_id']} - {t['summary'][:50]}...]"
                narrative += (
                    f"  - {ev['narrative']} [ID: {ev['event_id']}]{theme_str}\n"
                )
            narrative += "---\n"
        return narrative

    def _compute_word_weights(self, events: List[dict], query: str) -> dict:
        """计算候选集内的局部 IDF 关键词权重。

        工具路径和自动回想共用这一份权重，避免同一配置在两条路径上含义不同。
        """
        if not query or not events:
            return {}
        query_terms = {word for word in jieba.lcut(query) if len(word) > 1}
        if not query_terms:
            return {}
        doc_counts = {}
        for ev in events:
            narrative = ev.get("narrative", "")
            for term in query_terms:
                if term in narrative:
                    doc_counts[term] = doc_counts.get(term, 0) + 1
        num_docs = len(events)
        return {
            term: math.log(num_docs / (doc_counts.get(term, 0) + 1.0)) + 1.0
            for term in query_terms
        }

    MMR_LAMBDA = 0.5
    MMR_POOL_SIZE = 6

    @staticmethod
    def _mmr_tokens(text: str) -> set:
        """轻量分词，仅在候选缺少向量时作为 MMR 相似度兜底。"""
        return {
            tok.lower()
            for tok in jieba.lcut(text or "")
            if tok.strip()
            and re.search(r"[0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", tok)
        }

    def _select_mmr_then_random(
        self,
        selected: List[dict],
        remaining: List[dict],
        m2: int,
        kind_of,
        id_of,
        text_of,
    ) -> List[dict]:
        """在剩余候选中用 MMR 选出一个多样性候选池，再随机抽取 m2 条。

        保留随机呼吸感，但随机范围只覆盖与已选记忆互补的候选池。
        """
        if not remaining or m2 <= 0:
            return []
        pool_size = min(len(remaining), max(m2, self.MMR_POOL_SIZE))
        if pool_size >= len(remaining):
            pool = remaining
        else:
            pool = self._mmr_shortlist(
                selected,
                remaining,
                pool_size,
                kind_of,
                id_of,
                text_of,
            )
        return random.sample(pool, min(len(pool), m2))

    def _mmr_shortlist(
        self,
        selected: List[dict],
        remaining: List[dict],
        limit: int,
        kind_of,
        id_of,
        text_of,
    ) -> List[dict]:
        """按 MMR 从已排序候选中选 limit 条，兼顾相关度与相对已选集合的差异。"""
        all_items = list(selected) + list(remaining)
        vectors = {}
        if self.vector_db is not None and hasattr(
            self.vector_db, "get_representation_vectors"
        ):
            try:
                keys = [(kind_of(item), id_of(item)) for item in all_items]
                vectors = self.vector_db.get_representation_vectors(keys) or {}
            except Exception:
                vectors = {}

        token_cache = {}

        def tokens(item):
            key = id(item)
            if key not in token_cache:
                token_cache[key] = self._mmr_tokens(text_of(item))
            return token_cache[key]

        def pair_sim(vec_a, item_a, vec_b, item_b):
            if vec_a is not None and vec_b is not None:
                sim = float(np.dot(vec_a, vec_b))
                return max(0.0, min(1.0, sim))
            ta = tokens(item_a)
            tb = tokens(item_b)
            union = ta | tb
            return len(ta & tb) / len(union) if union else 0.0

        selected_vecs = [
            vectors.get((kind_of(item), id_of(item))) for item in selected
        ]
        remaining_vecs = [
            vectors.get((kind_of(item), id_of(item))) for item in remaining
        ]
        n = len(remaining)
        # 剩余候选已按相关度排序，用名次线性归一化到 [0, 1]，避免两条路径
        # 分数尺度不同，同时保留尾部候选靠多样性进入候选池的空间。
        denominator = max(1, n - 1)
        relevance = [1.0 - idx / float(denominator) for idx in range(n)]

        available = list(range(n))
        chosen = []
        while available and len(chosen) < limit:
            best_idx = None
            best_val = float("-inf")
            for idx in available:
                max_sim = 0.0
                for sel_idx, sel_item in enumerate(selected):
                    sim = pair_sim(
                        remaining_vecs[idx],
                        remaining[idx],
                        selected_vecs[sel_idx],
                        sel_item,
                    )
                    if sim > max_sim:
                        max_sim = sim
                for chosen_idx in chosen:
                    sim = pair_sim(
                        remaining_vecs[idx],
                        remaining[idx],
                        remaining_vecs[chosen_idx],
                        remaining[chosen_idx],
                    )
                    if sim > max_sim:
                        max_sim = sim
                value = (
                    self.MMR_LAMBDA * relevance[idx]
                    - (1.0 - self.MMR_LAMBDA) * max_sim
                )
                if value > best_val + 1e-12:
                    best_val = value
                    best_idx = idx
            if best_idx is None:
                break
            chosen.append(best_idx)
            available.remove(best_idx)

        return [remaining[idx] for idx in chosen]

    def _rank_events(self, events: List[dict], query: str = "") -> List[dict]:
        """按照距今日期差、事件重要性、情感强度、关键词匹配度、连贯性以及强化计数进行综合排序"""
        now = self._now_local().date()

        # 预处理：计算局部关键词权重 (Simple Local IDF)
        word_weights = self._compute_word_weights(events, query)

        w_time = self.config.get("weight_time", 1.0)
        w_importance = self.config.get("weight_importance", 1.0)
        w_intensity = self.config.get("weight_emotional_intensity", 1.0)
        w_rare = self.config.get("weight_rare_word", 1.0)

        def score_func(ev):
            try:
                ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
                days_diff = (now - ev_date).days
                date_weight = 1.0 / (1 + math.log1p(days_diff / 30.0))
            except:
                date_weight = 0.1

            importance = ev.get("importance", 1)
            intensity = ev.get("emotional_intensity", 1)
            relevance = (ev.get("relevance", 100) / 100.0) ** 4

            # 关键词加成
            keyword_score = 0.0
            narrative = ev.get("narrative", "")
            for term, weight in word_weights.items():
                if term in narrative:
                    keyword_score += weight
            keyword_bonus = 1.0 + (keyword_score * 0.5)

            # 连贯性权重
            coherence_score = self._calculate_coherence(ev, events)

            # 强化计数加成
            re_intensity = self.config.get("reinforcement_intensity", 0.0)
            reinforcement_boost = ev.get("reinforcement_count", 0) * 0.1 * re_intensity

            # 综合评分
            # 使用指数加权，系数为 1.0 时保持原样
            base_score = (
                (importance**w_importance)
                * (intensity**w_intensity)
                * (date_weight**w_time)
                * relevance
                * (keyword_bonus**w_rare)
            )
            return base_score * (1 + coherence_score * 0.3) * (1 + reinforcement_boost)

        return sorted(events, key=score_func, reverse=True)

    def _calculate_coherence(self, target_event: dict, all_events: List[dict]) -> float:
        """计算事件与检索结果集中其他事件的连贯性"""
        if not all_events:
            return 0.0

        coherence = 0.0

        # 与同日期事件的连贯性
        same_day_count = sum(1 for e in all_events if e["date"] == target_event["date"])
        if same_day_count > 1:
            coherence += 0.2

        # 与相邻日期事件的连贯性
        try:
            target_date = datetime.strptime(target_event["date"], "%Y-%m-%d").date()
            adjacent_count = 0
            for e in all_events:
                if e["event_id"] == target_event["event_id"]:
                    continue
                e_date = datetime.strptime(e["date"], "%Y-%m-%d").date()
                if abs((e_date - target_date).days) <= 1:
                    adjacent_count += 1
            if adjacent_count > 0:
                coherence += 0.15
        except:
            pass

        # 与相同关系的连贯性
        for other_ev in all_events:
            if other_ev["event_id"] != target_event["event_id"]:
                if self.db._has_relation(
                    target_event["event_id"], other_ev["event_id"]
                ):
                    coherence += 0.3
                    break

        return min(coherence, 1.0)

    def _weighted_sample_events(self, events: list, n: int) -> list:
        """概率加权随机抽取 n 条事件。

        复用 weight_time / weight_importance / weight_emotional_intensity 权重配置，
        被 recall_node 工具和联想唤起共用。
        """
        n = min(len(events), n)
        if n <= 0:
            return []
        if n >= len(events):
            return events

        now = self._now_local().date()
        w_time = self.config.get("weight_time", 1.0)
        w_importance = self.config.get("weight_importance", 1.0)
        w_intensity = self.config.get("weight_emotional_intensity", 1.0)

        weights = []
        for ev in events:
            try:
                ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
                days_diff = (now - ev_date).days
                date_weight = 1.0 / (1 + math.log1p(days_diff / 30.0))
            except Exception:
                date_weight = 0.1

            importance = ev.get("importance", 5)
            intensity = ev.get("emotional_intensity", 5)
            score = (
                (importance**w_importance)
                * (intensity**w_intensity)
                * (date_weight**w_time)
            )
            weights.append(max(0.001, score))

        selected = []
        available = list(range(len(events)))
        available_weights = list(weights)
        for _ in range(n):
            if not available:
                break
            idx = random.choices(range(len(available)), weights=available_weights, k=1)[
                0
            ]
            selected.append(events[available.pop(idx)])
            available_weights.pop(idx)

        return selected

    def _cluster_events_by_context(self, events: List[dict]) -> List[List[dict]]:
        """将相关事件聚类成"记忆片段"，而非离散事件"""
        clusters = []
        used = set()

        for ev in events:
            if ev["event_id"] in used:
                continue

            cluster = [ev]
            used.add(ev["event_id"])

            # 找相关的同日期或相邻日期的事件
            for other_ev in events:
                if other_ev["event_id"] in used:
                    continue

                is_same_day = ev["date"] == other_ev["date"]
                has_rel = self.db._has_relation(ev["event_id"], other_ev["event_id"])

                if is_same_day or has_rel:
                    cluster.append(other_ev)
                    used.add(other_ev["event_id"])

            clusters.append(cluster)

        for cluster in clusters:
            # 内部按 ID 排序（包含日期和序号），保证叙述逻辑
            cluster.sort(key=lambda x: x["event_id"])

        # 片段之间不再按时间排序，保持输入时的相关度顺序
        return clusters

    @llm_tool(name="daily_summary_tool")
    async def daily_summary_tool(self, event: AstrMessageEvent, date: str = "") -> str:
        """进行每日总结用的工具，回顾并总结今日或指定日期的交流。只在执行关于每日总结的Cron job，或监护人要求你使用时触发，此外的任何情况请不要主动触发！

        Args:
            date(string): 要总结的日期，格式为 YYYY-MM-DD。如果不提供则默认为今天。
        """
        result_msg = ""
        async for result in self._daily_summary_logic(event, date_str=date):
            if hasattr(result, "result") and isinstance(result.result, list):
                for part in result.result:
                    if hasattr(part, "text"):
                        result_msg += part.text
        return f"总结任务已完成。执行结果摘要：{result_msg[:100]}..."

    def _make_llm_generate_func(self, provider_id: str):
        """创建带内容完整性校验、重试和 fallback provider 支持的 LLM 生成函数（供 DailySummarizer / ThematicConsolidator 使用）

        Args:
            provider_id: 主 provider ID
            llm_generate_func(prompt, system_prompt, expect_json=False):
                expect_json=True 时校验响应 JSON 可解析性，空响应/JSON 无效视为失败，
                进入同 provider 指数退避重试，耗尽后切换 fallback provider。
        """

        def _get_finish_reason(resp) -> str | None:
            """从 raw_completion 中防御性地提取 finish_reason（仅 OpenAI 系可用）"""
            raw = getattr(resp, "raw_completion", None)
            choices = getattr(raw, "choices", None)
            if choices:
                return getattr(choices[0], "finish_reason", None)
            return None

        async def llm_generate_func(prompt, system_prompt, expect_json: bool = False):
            max_retries = 3

            # 获取 fallback providers
            fallback_ids = self.context._config.get("provider_settings", {}).get(
                "fallback_chat_models", []
            )
            fallback_providers = []
            for fallback_id in fallback_ids:
                if fallback_id and fallback_id != provider_id:
                    try:
                        fallback_prov = (
                            await self.context.provider_manager.get_provider_by_id(
                                fallback_id
                            )
                        )
                        if fallback_prov:
                            fallback_providers.append(fallback_prov)
                    except Exception:
                        pass

            # 尝试主 provider 和 fallback providers
            providers_to_try = [provider_id] + [
                p.provider_config.get("id", "") for p in fallback_providers
            ]

            for current_provider_id in providers_to_try:
                for attempt in range(max_retries):
                    try:
                        resp = await self.context.llm_generate(
                            chat_provider_id=current_provider_id,
                            prompt=prompt,
                            system_prompt=system_prompt,
                            history=[],
                        )
                        text = (resp.completion_text or "").strip()
                        if not text:
                            raise ValueError(
                                "LLM 返回空响应（推理 token 可能占满输出上限）"
                            )
                        if expect_json:
                            try:
                                json.loads(extract_json(text))
                            except json.JSONDecodeError as e:
                                raise ValueError(
                                    f"LLM 返回内容不是有效 JSON（可能被截断）: {e}"
                                ) from e
                        if _get_finish_reason(resp) == "length":
                            logger.warning(
                                f"[APLR] LLM 输出达到 token 上限 (finish_reason=length, provider: {current_provider_id})，内容经完整性校验按可用处理"
                            )
                        return resp
                    except Exception as e:
                        if attempt < max_retries - 1:
                            delay = 2**attempt  # 指数退避：1, 2, 4 秒
                            logger.warning(
                                f"[APLR] LLM 调用失败 (provider: {current_provider_id}, 尝试 {attempt + 1}/{max_retries}): {e}, {delay}秒后重试..."
                            )
                            await asyncio.sleep(delay)
                        else:
                            logger.warning(
                                f"[APLR] LLM 调用最终失败 (provider: {current_provider_id}, 已重试 {max_retries} 次): {e}"
                            )
                            break  # 尝试下一个 provider
                else:
                    # 主 provider 成功，直接返回
                    continue
                # 主 provider 失败，尝试 fallback
                if current_provider_id != provider_id:
                    logger.info(
                        f"[APLR] 切换到 fallback provider: {current_provider_id}"
                    )

            # 所有 providers 都失败
            raise Exception(f"所有 LLM providers 调用失败 (主 provider: {provider_id})")

        return llm_generate_func

    async def _search_events_for_summary(
        self, query: str, top_n: int = 5, exclude_date: str = None
    ) -> List[dict]:
        """为总结过程提供的事件搜索接口"""
        return await self._get_relevant_events(
            query, top_n=top_n, exclude_date=exclude_date
        )

    async def _daily_summary_logic(
        self, event: AstrMessageEvent = None, date_str: str = None
    ):
        # 如果没有直接传入 date_str，则尝试从消息中解析
        if not date_str:
            args = event.message_str.strip().split() if event else []
            # 兼容处理：跳过命令名或斜杠命令名
            if args and (
                args[0]
                in [
                    "daily_summary",
                    "/daily_summary",
                    "daily_summary_command",
                    "/daily_summary_command",
                ]
            ):
                args = args[1:]

            if args:
                date_str = args[0]
            else:
                date_str = self._get_logical_date(self._now_local())

        # 再次确保 date_str 是有效的字符串（处理 AI 可能传回的空字符串）
        if not date_str or not date_str.strip():
            date_str = self._get_logical_date(self._now_local())

        # 并发保护：同一日期同时只允许一个总结任务运行
        lock_key = date_str
        if lock_key in self.__class__._daily_summary_locks:
            msg = f"⚠️ 日期 {date_str} 的总结任务正在运行中，请勿重复触发。"
            logger.info(f"[APLR] {msg}")
            if event:
                yield event.plain_result(msg)
            return
        lock = asyncio.Lock()
        self.__class__._daily_summary_locks[lock_key] = lock
        try:
            async with lock:
                async for result in self._daily_summary_logic_inner(event, date_str):
                    yield result
        finally:
            self.__class__._daily_summary_locks.pop(lock_key, None)

    async def _daily_summary_logic_inner(self, event: AstrMessageEvent, date_str: str):

        effective_user_ids = await asyncio.to_thread(
            self._get_effective_user_ids, date_str
        )

        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            if event:
                yield event.plain_result(
                    "日期格式好像不对哦，记得用 YYYY-MM-DD 这种格式~"
                )
            else:
                logger.error(f"[APLR] 自动重整回忆任务日期格式不合法: {date_str}")
            return

        # 寻找聊天记录文件并合并
        conversation_chunks = []
        found_any = False

        # 配置项沿用旧名以兼容已有配置，按 UTF-8 字节折算为目标字符预算；
        # 分块允许最多 20% 软超限，时间间隔仅在需要切分时作为优先断点。
        max_kb = self.config.get("max_dialogue_kb_per_summary", 40)
        try:
            max_kb = float(max_kb)
        except (TypeError, ValueError):
            max_kb = 40.0
        max_chars = max(200, int(max_kb * 1024 / 3))
        chunk_time_gap_hours = self.config.get("chunk_time_gap_hours", 1.0)
        try:
            chunk_time_gap_hours = float(chunk_time_gap_hours)
        except (TypeError, ValueError):
            chunk_time_gap_hours = 1.0
        realtime_enabled = bool(self.config.get("realtime_recording", True))
        include_compression_summary = not realtime_enabled

        for target_user_id in effective_user_ids:
            safe_id = target_user_id.replace(":", "_") if target_user_id else ""
            dialog_file = self.dialog_folder / f"{date_str}_dialog_{safe_id}.json"
            proactive_messages = await asyncio.to_thread(
                self._load_proactive_messages, date_str, target_user_id
            )

            # 始终以实时日志为主、核心数据库为补缺来源按指纹合并，
            # 既保留压缩前的实时消息，也补齐实时监听漏掉或离线的记录。
            core_db_path = self.core_db_path
            lock = self._get_dialog_file_lock(dialog_file)
            async with lock:
                if core_db_path.exists():
                    try:
                        await asyncio.to_thread(
                            clean_dialogue_with_different_limits,
                            db_path=core_db_path,
                            output_dir=self.dialog_folder,
                            username=self.username,
                            ai_name=self.ai_name,
                            platform="AstrBot",
                            target_date=date_str,
                            target_user_id=target_user_id,
                            day_boundary_config=self.config.get(
                                "day_boundary_config", {}
                            ),
                            merge_existing=True,
                            timezone=self._get_bot_timezone(),
                            include_compression_summary=include_compression_summary,
                        )
                    except Exception as e:
                        logger.error(f"提取聊天记录失败: {e}")
                try:
                    data, dialog_exists = await asyncio.to_thread(
                        self._read_dialog_for_summary_sync, dialog_file
                    )
                except Exception as e:
                    logger.info(
                        f"[APLR] 读取记录 ({target_user_id}) 的时候出了点小状况：{e}"
                    )
                    continue

            metadata = data.get("metadata") if isinstance(data, dict) else {}
            if isinstance(metadata, dict) and metadata.get(
                "compression_summary_detected"
            ):
                if include_compression_summary:
                    logger.info(
                        f"[APLR] {date_str} 会话 {target_user_id} 的核心历史包含上下文压缩摘要，"
                        "当前未开启实时记录，已将压缩摘要作为历史上下文纳入每日总结。"
                    )
                else:
                    logger.warning(
                        f"[APLR] {date_str} 会话 {target_user_id} 的核心历史包含上下文压缩摘要，"
                        "压缩前的原始消息若未由实时记录保存则无法恢复。"
                    )

            # 读取聊天记录；主动消息 outbox 与本地/核心库记录合并
            try:
                conversations = self._merge_dialog_messages(
                    data.get("conversations", []), proactive_messages
                )
                conversations = normalize_message_timestamps(
                    conversations, self._get_bot_timezone()
                )
                if not include_compression_summary:
                    conversations = [
                        msg
                        for msg in conversations
                        if not is_synthetic_compression_summary_entry(msg)
                    ]
                if conversations:
                    found_any = True

                    # 添加包含详细场景元数据的对话提示头，精准指导AI
                    info_str = await asyncio.to_thread(
                        self._resolve_scene_info,
                        target_user_id,
                        metadata if isinstance(metadata, dict) else {},
                        date_str,
                        exclude_path=dialog_file if dialog_exists else None,
                    )

                    session_groups = self._group_conversations_by_session(conversations)
                    multi_session = len(session_groups) > 1
                    for sub_cid, session_msgs in session_groups:
                        conversation_chunks.extend(
                            chunk_session_messages(
                                session_msgs,
                                scene_info=info_str,
                                session_id=target_user_id,
                                date_str=date_str,
                                sub_cid=sub_cid,
                                multi_session=multi_session,
                                max_chars=max_chars,
                                time_gap_hours=chunk_time_gap_hours,
                            )
                        )
            except Exception as e:
                logger.info(
                    f"[APLR] 读取记录 ({target_user_id}) 的时候出了点小状况：{e}"
                )

        # 自动发现并注入额外的上下文文件 (*_context_*.txt)
        extra_contexts = []
        for context_file in self.dialog_folder.glob(f"{date_str}_context_*.txt"):
            try:
                with open(context_file, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        # 提取 source_name，例如 2024-01-01_context_Health.txt -> Health
                        source_name = context_file.stem.split("_context_")[-1]
                        extra_contexts.append(
                            f"\n=== 外部上下文 ({source_name}) ===\n{content}\n"
                        )
            except Exception as e:
                logger.error(f"[APLR] 读取外部上下文文件 {context_file} 失败: {e}")

        if extra_contexts:
            found_any = True
            context_str = "".join(extra_contexts)
            if conversation_chunks:
                # 注入到第一段总结背景中
                conversation_chunks[0] = context_str + conversation_chunks[0]
            else:
                conversation_chunks.append(context_str)

        # 在发送给总结器之前，尝试注入 thoughts 插件的中期记忆
        # 仅当天（当前逻辑日或刚结束的逻辑日）注入；总结历史日期时跳过，避免当下思考污染历史总结
        is_current_day = date_str in (
            self._get_logical_date(self._now_local()),
            self._get_completed_logical_date(),
        )
        if conversation_chunks and is_current_day:
            thoughts_data_path = (
                self.data_root
                / "plugin_data"
                / "astrbot_plugin_thoughts"
                / "interim_memory.json"
            )
            if thoughts_data_path.exists():
                try:
                    with open(thoughts_data_path, "r", encoding="utf-8") as f:
                        interim_memories = json.load(f)
                        if isinstance(interim_memories, list) and interim_memories:
                            content = "\n".join(interim_memories)
                            interim_header = f"\n=== 中期记忆 ===\n{content}\n"
                            conversation_chunks[0] = (
                                interim_header + conversation_chunks[0]
                            )
                            logger.info(
                                "[APLR] 已成功注入 thoughts 插件的中期记忆到第一段总结背景中。"
                            )
                except Exception as e:
                    logger.error(f"[APLR] 读取 thoughts 中期记忆失败: {e}")
        elif conversation_chunks:
            logger.info(
                f"[APLR] {date_str} 为历史日期，跳过 thoughts 插件中期记忆注入。"
            )

        if not found_any:
            logger.info(
                f"[APLR] 没找到 {date_str} 的任何聊天记录，是不是那天没说话呀？"
            )
            if event:
                yield event.plain_result(
                    f"⚠️ 没找到 {date_str} 的任何聊天记录，无法总结。\n可能该日各会话均无对话，或本地记录文件缺失且从核心数据库提取失败（可在 AstrBot 日志中搜索 APLR 排查）。"
                )
            return

        logger.info(
            f"[APLR] 正在总结 {date_str} 的点点滴滴，分成了 {len(conversation_chunks)} 段处理，稍等一下哦..."
        )

        # --- 获取 LLM 提供者并初始化总结器 (新版推荐方式) ---
        try:
            # 1. 获取当前会话的 provider ID
            actual_e3 = getattr(event, "event", event) if event else None
            umo = getattr(actual_e3, "unified_msg_origin", None) if actual_e3 else None
            provider_id = None
            if umo:
                provider_id = await self.context.get_current_chat_provider_id(umo=umo)

            # 如果没有 UMO 或 get_current_chat_provider_id 返回 None，尝试获取默认正在使用的提供者 ID
            if not provider_id:
                try:
                    default_provider = (
                        self.context.get_using_provider(umo=umo)
                        or self.context.get_using_provider()
                    )
                    if default_provider:
                        provider_id = default_provider.meta().id
                except Exception as e:
                    logger.warning(
                        f"[APLR] 无法通过 get_using_provider 获取默认 LLM ID: {e}"
                    )

            if not provider_id:
                logger.info("[APLR] 暂时连接不到大脑（LLM Provider），请检查配置。")
                if event:
                    yield event.plain_result(
                        "⚠️ 暂时连接不到 LLM，请检查 Provider 配置。"
                    )
                return

            # 2. 适配 DailySummarizer 的生成函数（带重试和 fallback 机制）
            llm_generate_func = self._make_llm_generate_func(provider_id)

            # 3. 获取基础提示词
            base_system_prompt = (
                self.config.get("default_prompt", "") if self.config else ""
            )
            base_user_prompt = (
                self.config.get("user_prompts", "") if self.config else ""
            )

            # 注入 Astrbot 自带的人格提示词
            try:
                persona = (
                    await self.context.persona_manager.get_default_persona_v3(umo=umo)
                    if umo
                    else None
                )
                if persona and persona.get("prompt"):
                    base_system_prompt = (
                        (persona["prompt"] + "\n" + base_system_prompt)
                        if base_system_prompt
                        else (persona["prompt"] + "\n")
                    )
                    logger.debug(
                        f"[APLR] 已成功注入 Astrbot 自带的人格设定 (Persona: {persona.get('name', 'Unknown')})"
                    )
                    # logger.debug(f"base sys prompt: {base_system_prompt}")
            except Exception as pe:
                logger.warning(f"[APLR] 尝试获取 Astrbot 人格设定失败: {pe}")

            # 4. 初始化总结器
            prompts_config = self.config.get("prompts", {})
            event_summary_prompt = prompts_config.get("event_summary", "")

            # 考虑凌晨熬夜分割特判，追加跨日提示词
            boundary_conf = self.config.get("day_boundary_config", {})
            boundary_cron = boundary_conf.get("boundary_cron", "0 4 * * *")
            h, m = self._parse_cron_time(boundary_cron)
            if 0 <= h < 12:
                time_str = f"{h:02d}:{m:02d}"
                owl_hint = (
                    f"\n\n- **【跨越午夜与凌晨的事件处理重要提醒】**：\n"
                    f"  本系统设定的一天“跨日分界线”是在每天凌晨的 **{time_str}**。类似于人类深夜不眠、熬夜至次日清晨才算“今天结束”的生活习惯，"
                    f"  在今日对话记录中凡是发生在半夜 00:00 至凌晨 {time_str} 期间的所有事件和对话（这在日历天上属于“第二天”的凌晨），在主观感官上**完全属于逻辑日期 {date_str} 的延续和深夜活动**。\n"
                    f"  请你在进行事件提取（events）与总结心得（daily_reflection）时，务必将这些凌晨发生的对话内容也一同视作 {date_str} 这天的一部分进行合并抽象与心理解读。"
                )
                event_summary_prompt += owl_hint
                logger.debug(
                    f"[APLR] 检测到跨日时间在中午12点之前的凌晨 ({time_str})，已成功注入熬夜分界线提示词。"
                )

            summarizer = DailySummarizer(
                llm_generate_func=llm_generate_func,
                ai_name=self.ai_name,
                base_system_prompt=base_system_prompt,
                base_user_prompt=base_user_prompt,
                search_events_func=self._search_events_for_summary,
                prompt_event_summary=event_summary_prompt,
                prompt_memory_node=prompts_config.get("memory_node", ""),
            )

            # 获取现有节点背景 (总结时使用优化的检索逻辑)
            full_text = "\n".join(conversation_chunks)
            nodes = await self._get_nodes_for_summary(full_text, include_username=False)
            known_node_names = {n["name"] for n in nodes} if nodes else set()
            if nodes:
                logger.debug(
                    f"[APLR] 每日总结环节提供的参考节点: {[n['name'] for n in nodes]}"
                )

            existing_nodes_context = ""
            if nodes:

                def _fmt_node(n):
                    parts = [n["name"]]
                    aliases = json.loads(n.get("aliases") or "[]")
                    if aliases:
                        parts.append(f"(别名: {', '.join(aliases)})")
                    parts.append(n["description"])
                    return "- " + " ".join(parts)

                existing_nodes_context = "\n".join([_fmt_node(n) for n in nodes])

            # 5. 异步调用总结生成
            dr_nodes_config = self.config.get("dailyreview_nodes", {})
            summary, failed_chunks = await summarizer.generate_summary(
                conversation_chunks,
                date_str,
                existing_nodes_context=existing_nodes_context,
                include_reflection=dr_nodes_config.get("include_reflection", False),
            )

            # --- 记忆固化：增量更新 ---
            try:
                if summary and summary.events:
                    logger.info("[APLR] 正在执行增量记忆固化...")
                    if not self.consolidator:
                        prompts_config = self.config.get("prompts", {})
                        self.consolidator = ThematicConsolidator(
                            db=self.db,
                            vector_db=self.vector_db,
                            llm_generate_func=llm_generate_func,
                            ai_name=self.ai_name,
                            persona=base_system_prompt,
                            prompt_theme_summary=prompts_config.get(
                                "theme_summary", ""
                            ),
                        )
                    else:
                        # 更新可能变化的 persona 和 llm 函数
                        prompts_config = self.config.get("prompts", {})
                        self.consolidator.llm_generate = llm_generate_func
                        self.consolidator.persona = base_system_prompt
                        self.consolidator.prompt_theme_summary = prompts_config.get(
                            "theme_summary", ""
                        )

                    await self.consolidator.incremental_consolidation()
            except Exception as ce:
                logger.error(f"[APLR] 增量固化失败: {ce}")

        except Exception as e:
            logger.error(f"[APLR] 生成总结过程中发生错误: {e}", exc_info=True)
            logger.info(f"[APLR] 生成总结过程中发生错误：{e}")
            if event:
                yield event.plain_result(f"⚠️ 生成总结时出错：{e}")
            else:
                # 插件自动定时总结 → 意外崩溃也推送到 admin_session
                admin_session = (
                    self.config.get("day_boundary_config", {})
                    .get("admin_session", "")
                    .strip()
                )
                if admin_session:
                    try:
                        from astrbot.core.message.message_event_result import (
                            MessageChain,
                        )

                        chain = MessageChain().message(
                            f"⚠️ {date_str} 自动总结执行出错：{e}"
                        )
                        await self.context.send_message(admin_session, chain)
                    except Exception as ne:
                        logger.warning(
                            f"[APLR] 向 admin_session 投递总结错误警告失败: {ne}"
                        )
            return

        if summary is None:
            logger.info("[APLR] 诶，没能整理出有意义的总结呢")
            if event:
                # 用户触发 → 回复到该对话
                if failed_chunks:
                    yield event.plain_result(
                        f"⚠️ 未能整理出有意义的总结，且第 {', '.join(map(str, failed_chunks))} 批次总结失败。请确认当天有足够对话内容。"
                    )
                else:
                    yield event.plain_result(
                        "⚠️ 未能整理出有意义的总结，请确认当天有足够对话内容。"
                    )
            else:
                # 插件自动定时总结 → 推送到 admin_session
                admin_session = (
                    self.config.get("day_boundary_config", {})
                    .get("admin_session", "")
                    .strip()
                )
                if admin_session:
                    try:
                        from astrbot.core.message.message_event_result import (
                            MessageChain,
                        )

                        warn_msg = (
                            f"⚠️ {date_str} 自动总结完全失败：未能整理出有意义的总结"
                        )
                        if failed_chunks:
                            warn_msg += f"，且第 {', '.join(map(str, failed_chunks))} 批次总结失败"
                        warn_msg += "。请确认当天有足够对话内容。"
                        chain = MessageChain().message(warn_msg)
                        await self.context.send_message(admin_session, chain)
                    except Exception as ne:
                        logger.warning(
                            f"[APLR] 向 admin_session 投递总结失败警告失败: {ne}"
                        )
            return

        try:
            # 自动清除旧的当日事件、日总结及其向量与连接，避免出现重复
            try:
                logger.info(
                    f"[APLR] 开始检查并自动清除 {date_str} 的旧事件与日总结记录..."
                )
                deleted_evs, themes_to_up, themes_to_del = (
                    self.db.delete_summary_by_date(date_str)
                )
                if deleted_evs:
                    self.vector_db.delete_events(deleted_evs)
                    logger.info(
                        f"[APLR] 已自动清除 {len(deleted_evs)} 条已存在的当日事件向量"
                    )
                if themes_to_del:
                    self.vector_db.delete_themes(themes_to_del)
                    logger.info(f"[APLR] 已自动清除 {len(themes_to_del)} 个空主题向量")
                if themes_to_up:
                    updated_themes = self._recompute_theme_centroids(themes_to_up)
                    logger.info(
                        f"[APLR] 已重新计算 {updated_themes}/{len(themes_to_up)} 个受影响主题的重心向量"
                    )
            except Exception as clear_err:
                logger.error(
                    f"[APLR] 自动清理 {date_str} 历史事件和总结失败: {clear_err}",
                    exc_info=True,
                )

            # 存储到数据库
            self.db.insert_summary(
                summary, known_node_names=known_node_names, ai_name=self.ai_name
            )

            # 增量回填节点关联：新总结可能为节点追加了别名，使得之前无法匹配的旧事件现在能匹配上
            try:
                updated_relations = self.db.backfill_node_relations(
                    ai_name=self.ai_name
                )
                if updated_relations:
                    logger.info(
                        f"[APLR] 每日总结后增量回填完成，更新了 {updated_relations} 个节点的关联。"
                    )
            except Exception as rel_err:
                logger.warning(f"[APLR] 每日总结后增量回填失败: {rel_err}")

            # 自动向量化当天的事件
            try:
                events_to_vec = []
                for e in summary.events:
                    events_to_vec.append(
                        {"event_id": e.event_id, "narrative": e.narrative}
                    )
                self.vector_db.add_events(events_to_vec)
                logger.info(
                    f"[APLR] 已自动将 {date_str} 的 {len(events_to_vec)} 个事件同步到向量数据库。"
                )
            except Exception as ve:
                logger.error(f"[APLR] 自动向量化失败: {ve}")

            # 构建回复 & 解析投递目标
            reminder_target = ""
            if event:
                # 用户触发或 cron 挂对话 → 回复到该对话
                yield event.plain_result(f"✨ {date_str} 的回忆整理好啦！\n\n")
                resp = f"💭 我的感悟：{summary.daily_reflection}\n"
                resp += f"📍 我记下了 {len(summary.events)} 个印象深刻的瞬间。"
                if failed_chunks:
                    resp += f"\n\n⚠️ 注意：第 {', '.join(map(str, failed_chunks))} 批次总结失败，总结内容可能不完整。"
                yield event.plain_result(resp)
            else:
                # 插件自动定时总结 → 推送到 admin_session
                logger.info(f"[APLR] ✨ {date_str} 的回忆自动整理好了！")
                logger.info(f"[APLR] 我的感悟：{summary.daily_reflection}")
                logger.info(f"[APLR] 我记下了 {len(summary.events)} 个印象深刻的瞬间。")

                reminder_target = (
                    self.config.get("day_boundary_config", {})
                    .get("admin_session", "")
                    .strip()
                )
                if reminder_target:
                    try:
                        from astrbot.core.message.message_event_result import (
                            MessageChain,
                        )

                        msg = f"✨ {date_str} 的回忆自动整理好啦！\n💭 感悟：{summary.daily_reflection}\n📍 记下了 {len(summary.events)} 个印象深刻的瞬间。"
                        if failed_chunks:
                            msg += f"\n\n⚠️ 注意：第 {', '.join(map(str, failed_chunks))} 批次总结失败，总结内容可能不完整。"
                        chain = MessageChain().message(msg)
                        await self.context.send_message(reminder_target, chain)
                    except Exception as ne:
                        logger.warning(
                            f"[APLR] 向 admin_session 投递自动总结结果失败: {ne}"
                        )

            # 检查是否需要提醒用户执行记忆聚类（大固化）
            try:
                all_events_count = len(self.db.get_all_events())
                last_threshold = self.db.get_consolidation_config("last_threshold")
                should_remind = False

                if last_threshold is None:
                    # 从未执行过大固化
                    if all_events_count >= 300:
                        should_remind = True
                else:
                    # 已执行过大固化，检查是否翻倍
                    last_count_str = self.db.get_consolidation_config(
                        "last_consolidation_event_count"
                    )
                    if last_count_str:
                        last_count = int(last_count_str)
                        if all_events_count >= last_count * 2:
                            should_remind = True

                if should_remind:
                    reminder_msg = (
                        f"💡 你的记忆事件已积累到 {all_events_count} 条，"
                        "建议使用 /memory_consolidation 指令对记忆进行主题聚类，以提高回忆效率。"
                    )
                    if event is not None:
                        yield event.plain_result(reminder_msg)
                    elif reminder_target:
                        from astrbot.core.message.message_event_result import (
                            MessageChain,
                        )

                        chain = MessageChain().message(reminder_msg)
                        await self.context.send_message(reminder_target, chain)
                    else:
                        logger.info(f"[APLR] {reminder_msg}")
            except Exception as ce:
                logger.error(f"[APLR] 检查记忆聚类条件时出错: {ce}")
        except Exception as e:
            logger.exception("存入数据库失败")
            if event:
                yield event.plain_result(f"[APLR] 虽然想起来了，但没能存进记忆库：{e}")
            else:
                logger.error(f"[APLR] 自动重整回忆任务存入数据库失败: {e}")

    @filter.command("memory_consolidation")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def memory_consolidation_command(self, event: AstrMessageEvent):
        """执行全局记忆主题归类（仅管理员），重新对所有记忆进行聚类和总结。建议记忆数据库有200条以上事件时使用，每数月到数年重新执行一次本函数。用法：/memory_consolidation"""
        yield event.plain_result(
            "🚀 正在启动全局记忆主题归类（大固化），这可能需要较长时间，请耐心等待..."
        )

        try:
            actual_e4 = getattr(event, "event", event)
            umo = getattr(actual_e4, "unified_msg_origin", None)
            provider_id = await self.context.get_current_chat_provider_id(umo=umo)
            if not provider_id:
                yield event.plain_result(
                    "❌ 暂时连接不到大脑（LLM Provider），请检查配置。"
                )
                return

            llm_generate_func = self._make_llm_generate_func(provider_id)

            base_system_prompt = self.config.get("default_prompt", "")
            try:
                persona = await self.context.persona_manager.get_default_persona_v3(
                    umo=umo
                )
                if persona and persona.get("prompt"):
                    base_system_prompt = (
                        (persona["prompt"] + "\n" + base_system_prompt)
                        if base_system_prompt
                        else (persona["prompt"] + "\n")
                    )
            except:
                pass

            if not self.consolidator:
                prompts_config = self.config.get("prompts", {})
                self.consolidator = ThematicConsolidator(
                    db=self.db,
                    vector_db=self.vector_db,
                    llm_generate_func=llm_generate_func,
                    ai_name=self.ai_name,
                    persona=base_system_prompt,
                    prompt_theme_summary=prompts_config.get("theme_summary", ""),
                )
            else:
                prompts_config = self.config.get("prompts", {})
                self.consolidator.llm_generate = llm_generate_func
                self.consolidator.persona = base_system_prompt
                self.consolidator.prompt_theme_summary = prompts_config.get(
                    "theme_summary", ""
                )

            await self.consolidator.big_consolidation()
            yield event.plain_result(
                "✅ 全局记忆固化完成！所有记忆已重新聚类并生成总结。"
            )
        except Exception as e:
            logger.error(f"大固化失败: {e}", exc_info=True)
            yield event.plain_result(f"❌ 大固化失败: {e}")

    @aplr_recall_group.command("theme")
    async def recall_theme_command(self, event: AstrMessageEvent):
        """查看已固化的主题记忆。用法：/APLR_recall theme [主题ID(可选)]"""
        args = event.message_str.strip().split()
        if len(args) > 2:  # /APLR_recall theme [id]
            theme_id = args[2]
            events = self.db.get_events_by_theme(theme_id)
            if not events:
                yield event.plain_result(f"未找到主题 {theme_id}")
                return

            # 获取主题总结
            themes = self.db.get_all_thematic_memories()
            summary = next(
                (t["summary"] for t in themes if t["theme_id"] == theme_id), "暂无总结"
            )

            resp = f"📂 **主题: {theme_id}**\n"
            resp += f"💭 **我的感悟:**\n{summary}\n\n"
            resp += f"📍 **包含事件 ({len(events)} 条):**\n"
            for e in events[:20]:  # 最多显示20条
                resp += f"  - [{e['date']}] {e['narrative']}\n"
            if len(events) > 20:
                resp += f"  ... 以及其他 {len(events) - 20} 条记录。"
            yield event.plain_result(resp)
        else:
            themes = self.db.get_all_thematic_memories()
            if not themes:
                yield event.plain_result(
                    "目前还没有固化的主题记忆，请先执行 /memory_consolidation"
                )
                return

            resp = f"📂 **已固化的主题记忆 ({len(themes)} 个):**\n\n"
            for t in themes:
                resp += f"🔹 **{t['theme_id']}** ({t['event_count']} 条事件)\n"
                resp += f"   摘要: {t['summary'][:50]}...\n"
            resp += "\n使用 `/APLR_recall theme [主题ID]` 查看详情。"
            yield event.plain_result(resp)

    # ------------------------------------------------------------ realtime watcher
    @staticmethod
    def _core_raw_hash(umo: str, raw: any) -> str:
        if isinstance(raw, str):
            raw_text = raw
        elif isinstance(raw, bytes):
            raw_text = raw.decode("utf-8", errors="replace")
        else:
            try:
                raw_text = json.dumps(
                    raw, ensure_ascii=False, sort_keys=True, default=str
                )
            except Exception:
                raw_text = str(raw)
        return hashlib.sha1(
            f"{umo or ''}\x1f{raw_text}".encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _decode_core_history_content(raw: any) -> list:
        if raw is None:
            return []
        if isinstance(raw, list):
            return raw
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", errors="replace")
        else:
            text = str(raw)
        value = decode_json_unicode(text)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                return []
        return value if isinstance(value, list) else []

    def _core_db_stat_signature(self):
        path = self.core_db_path
        sig = []
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(path) + suffix)
            try:
                st = p.stat()
                sig.append((suffix, st.st_mtime_ns, st.st_size))
            except Exception:
                sig.append((suffix, None, None))
        return tuple(sig)

    def _scan_core_conversations_sync(self):
        path = self.core_db_path
        if not path.exists():
            self._history_poll_hashes = {}
            self._history_poll_stat = self._core_db_stat_signature()
            return []
        rows = []
        conn = None
        tmp_db = None
        try:
            # Capture the stat signature before querying. If a write lands
            # between the query and stat capture, the next poll must still see
            # a signature change instead of skipping the write forever.
            poll_stat = self._core_db_stat_signature()
            conn, tmp_db = self._open_core_db_readonly(path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT conversation_id, user_id, content FROM conversations"
            )
            hashes = {}
            for cid, umo, raw in cursor.fetchall():
                if not cid:
                    continue
                cid_s = str(cid)
                umo_s = str(umo or "")
                rows.append(
                    (cid_s, umo_s, self._decode_core_history_content(raw))
                )
                hashes[cid_s] = self._core_raw_hash(umo_s, raw)
        except Exception as e:
            logger.warning(f"[APLR] 扫描核心对话数据库失败: {e}")
            return None
        finally:
            self._close_core_db_conn(conn, tmp_db)
        self._history_poll_hashes = hashes
        self._history_poll_stat = poll_stat
        return rows

    def _load_core_conversation_sync(self, cid: str):
        path = self.core_db_path
        if not path.exists():
            return None
        conn = None
        tmp_db = None
        try:
            conn, tmp_db = self._open_core_db_readonly(path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT user_id, content FROM conversations "
                "WHERE conversation_id = ? LIMIT 1",
                (str(cid),),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return (
                str(row[0] or ""),
                self._decode_core_history_content(row[1]),
            )
        except Exception as e:
            logger.warning(f"[APLR] 读取核心会话 {cid} 失败: {e}")
            raise
        finally:
            self._close_core_db_conn(conn, tmp_db)

    async def _load_core_conversation_for_watcher(self, cid: str):
        return await asyncio.to_thread(self._load_core_conversation_sync, cid)

    def _poll_core_conversations_sync(self) -> list[str]:
        path = self.core_db_path
        if not path.exists():
            return []
        sig = self._core_db_stat_signature()
        if sig == self._history_poll_stat:
            return []
        conn = None
        tmp_db = None
        try:
            conn, tmp_db = self._open_core_db_readonly(path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT conversation_id, user_id, content FROM conversations"
            )
            new_hashes = {}
            changed = []
            for cid, umo, raw in cursor.fetchall():
                if not cid:
                    continue
                cid_s = str(cid)
                umo_s = str(umo or "")
                row_hash = self._core_raw_hash(umo_s, raw)
                new_hashes[cid_s] = row_hash
                if self._history_poll_hashes.get(cid_s) != row_hash:
                    changed.append(cid_s)
            self._history_poll_hashes = new_hashes
            self._history_poll_stat = sig
            return changed
        except Exception as e:
            logger.debug(f"[APLR] 轮询核心对话数据库失败: {e}")
            return []
        finally:
            self._close_core_db_conn(conn, tmp_db)

    async def _history_poll_loop(self):
        while True:
            try:
                await asyncio.sleep(5)
                if not self._realtime_watcher_ready:
                    continue
                changed = await asyncio.to_thread(
                    self._poll_core_conversations_sync
                )
                watcher = self._history_watcher
                if changed and watcher is not None:
                    watcher.enqueue_many(changed)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[APLR] 核心对话数据库轮询任务异常: {e}")

    def _enqueue_history_cid(self, cid: str | None) -> None:
        if not cid:
            return
        watcher = self._history_watcher
        if watcher is not None:
            watcher.enqueue(str(cid))

    def _install_history_tap_method(self, obj, name: str, kind: str) -> None:
        try:
            current = getattr(obj, name)
        except Exception:
            return
        restore_delete = name not in getattr(obj, "__dict__", {})
        raw_previous = getattr(obj, "__dict__", {}).get(name)
        original = current
        if getattr(original, "_aplr_history_tap", False):
            restore_delete = True
            raw_previous = None
            while getattr(original, "_aplr_history_tap", False):
                nested = getattr(original, "_aplr_original", None)
                if nested is None:
                    break
                original = nested
        instance = self

        @functools.wraps(getattr(original, "__func__", original))
        async def wrapper(*args, **kwargs):
            result = await original(*args, **kwargs)
            if _APLR_SELF_HISTORY_WRITE.get():
                return result
            try:
                cid = None
                history_supplied = False
                values = {}
                try:
                    bound = inspect.signature(original).bind_partial(*args, **kwargs)
                    values = bound.arguments
                except Exception:
                    values = {}
                if kind == "update_conversation":
                    history_supplied = (
                        "history" in values and values.get("history") is not None
                    )
                    cid = values.get("conversation_id")
                    if not cid:
                        umo = values.get("unified_msg_origin")
                        if umo and hasattr(obj, "get_curr_conversation_id"):
                            try:
                                cid = await obj.get_curr_conversation_id(umo)
                            except Exception:
                                cid = None
                elif kind == "add_message_pair":
                    cid = values.get("cid")
                    history_supplied = bool(cid)
                elif kind == "db_update_conversation":
                    cid = values.get("cid")
                    history_supplied = (
                        "content" in values and values.get("content") is not None
                    )
                if history_supplied and cid:
                    instance._enqueue_history_cid(cid)
            except Exception as exc:
                logger.warning(f"[APLR] 实时历史写入监听回调异常: {exc}")
            return result

        wrapper._aplr_history_tap = True
        wrapper._aplr_original = original
        wrapper._aplr_owner_id = id(self)
        try:
            setattr(obj, name, wrapper)
        except Exception as e:
            logger.warning(f"[APLR] 安装历史写入监听失败 {name}: {e}")
            return
        self._history_tap_records.append(
            {
                "obj": obj,
                "name": name,
                "original": original,
                "raw_previous": raw_previous,
                "restore_delete": restore_delete,
                "wrapped": wrapper,
                "kind": kind,
            }
        )

    def _install_history_tap(self) -> None:
        conv_mgr = getattr(self.context, "conversation_manager", None)
        if conv_mgr is None:
            return
        if hasattr(conv_mgr, "update_conversation"):
            self._install_history_tap_method(
                conv_mgr, "update_conversation", "update_conversation"
            )
        if hasattr(conv_mgr, "add_message_pair"):
            self._install_history_tap_method(
                conv_mgr, "add_message_pair", "add_message_pair"
            )
        db = getattr(conv_mgr, "db", None)
        if db is not None and hasattr(db, "update_conversation"):
            self._install_history_tap_method(
                db, "update_conversation", "db_update_conversation"
            )

    def _restore_history_taps(self) -> None:
        for record in reversed(self._history_tap_records):
            obj = record["obj"]
            name = record["name"]
            try:
                current = getattr(obj, name)
                if current is not record["wrapped"]:
                    continue
                if record["restore_delete"]:
                    try:
                        delattr(obj, name)
                    except Exception:
                        setattr(obj, name, record["original"])
                else:
                    setattr(obj, name, record["raw_previous"])
            except Exception:
                pass
        self._history_tap_records = []

    async def _on_history_delta(self, update: PreparedUpdate) -> None:
        try:
            if not update or not update.runs:
                return
            if not self._is_session_matching(update.umo):
                return
            for run in update.runs:
                kept, consumed = self._prepare_startup_suppression(run.entries)
                if not kept:
                    continue
                await self._apply_dialog_delta(
                    update.umo,
                    update.cid,
                    kept,
                    meta=update.meta,
                    prev_anchor=run.prev_anchor,
                    next_anchor=run.next_anchor,
                )
                self._consume_startup_suppression(consumed)
        except Exception as e:
            logger.error(f"[APLR] 处理实时历史增量失败: {e}", exc_info=True)
            raise

    async def initialize(self):
        """插件加载完成后启动官方对话历史实时监听。"""
        if not self.config.get("realtime_recording", True):
            return
        self._history_watcher_initializing = True
        try:
            state_dir = self._data_dir if self._data_dir else self.dialog_folder
            state_path = Path(state_dir) / "APLR_realtime_history_state.json"
            watcher = HistoryWatcher(
                username=self.username,
                ai_name=self.ai_name,
                state_path=state_path,
                emit_callback=self._on_history_delta,
                load_conversation=self._load_core_conversation_for_watcher,
                logger=logger,
                timezone=self._get_bot_timezone(),
            )
            await watcher.load_state()
            persisted_cids = set(
                (watcher._state.get("conversations") or {}).keys()
            )
            rows = await asyncio.to_thread(self._scan_core_conversations_sync)
            if rows is None:
                logger.error(
                    "[APLR] 启动时无法完整扫描核心对话数据库，实时监听暂不启动，"
                    "由 LLM 钩子兜底记录；请检查数据库后重启。"
                )
                return
            now_ts = self._now_local().strftime("%Y-%m-%d %H:%M:%S")
            await asyncio.to_thread(
                watcher.prime_baseline_sync,
                rows,
                default_timestamp=now_ts,
            )
            await watcher.save_state()
            self._history_watcher = watcher
            if persisted_cids:
                watcher.enqueue_many(persisted_cids)
            self._install_history_tap()
            self._history_watcher_task = asyncio.create_task(
                watcher.run(), name="APLR_history_watcher"
            )
            self._history_poller_task = asyncio.create_task(
                self._history_poll_loop(), name="APLR_history_poller"
            )
            self.__class__._bg_tasks.extend(
                [self._history_watcher_task, self._history_poller_task]
            )
            self._realtime_watcher_ready = True
            logger.info(
                "[APLR] 官方对话历史实时监听已启动（写入拦截 + 只读轮询兜底）。"
            )
        except Exception as e:
            logger.error(f"[APLR] 启动官方对话历史实时监听失败: {e}", exc_info=True)
            self._realtime_watcher_ready = False
        finally:
            self._history_watcher_initializing = False
            if not self._realtime_watcher_ready:
                self._startup_hook_fingerprints.clear()

    async def _shutdown_history_watcher(self) -> None:
        self._realtime_watcher_ready = False
        self._restore_history_taps()
        watcher = self._history_watcher
        if watcher is not None:
            try:
                watcher.request_stop()
            except Exception:
                pass
        tasks = [self._history_watcher_task, self._history_poller_task]
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._history_watcher = None
        self._history_watcher_task = None
        self._history_poller_task = None

    async def terminate(self):
        """默认不开启: 当插件被卸载/停用时调用，清理模型缓存和向量数据库。不会删除记忆db文件。"""
        try:
            await self._shutdown_history_watcher()
        except Exception as e:
            logger.warning(f"[APLR] 停止实时历史监听失败: {e}")
        if 0:
            # 1. 清理向量数据库目录
            if hasattr(self, "vector_db_path") and self.vector_db_path.exists():
                try:
                    shutil.rmtree(self.vector_db_path)
                    logger.info(f"[APLR] 已清理向量数据库目录: {self.vector_db_path}")
                except Exception as e:
                    logger.error(f"[APLR] 清理向量数据库目录失败: {e}")

            # 2. 尝试清理模型缓存 (针对 sentence-transformers)
            try:
                embedding_model = self.config.get(
                    "embedding_model", "paraphrase-multilingual-MiniLM-L12-v2"
                )
                # 默认路径通常格在 ~/.cache/torch/sentence_transformers/
                model_cache_base = (
                    Path.home() / ".cache" / "torch" / "sentence_transformers"
                )
                # sentence-transformers 存储路径通常是模型名的下划线替换版本
                model_name_path = model_cache_base / embedding_model.replace("/", "_")

                if model_name_path.exists():
                    shutil.rmtree(model_name_path)
                    logger.info(f"[APLR] 已清理向量化模型缓存: {model_name_path}")
            except Exception as e:
                logger.error(f"[APLR] 清理向量化模型缓存失败: {e}")

    # --- 外部 API 接口 ---

    def is_model_ready(self) -> bool:
        """检查向量化模型是否已加载完成"""
        return (
            hasattr(self, "vector_db")
            and self.vector_db is not None
            and hasattr(self.vector_db, "model")
        )

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        供其他插件调用的 API：获取文本的向量表示。

        用法示例：
        reminiscence = context.get_star("local_reminiscence")
        if reminiscence and reminiscence.is_model_ready():
            vectors = reminiscence.get_embeddings(["你好", "再见"])
        """
        if not self.is_model_ready():
            logger.warning("[APLR] 有其他插件尝试调用 get_embeddings 但模型尚未就绪。")
            return []
        return self.vector_db.get_embeddings(texts)
