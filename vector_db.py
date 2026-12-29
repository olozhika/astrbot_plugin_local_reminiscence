import gc
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class VectorDB:
    # 混合检索参数：dense top30 + FTS top50，RRF k=60 等权融合。
    # FTS 候选 BM25 分数低于 4 时不进入 RRF，避免低分词面候选挤占.
    DENSE_POOL = 30
    FTS_POOL = 50
    FTS_MIN_SCORE = 4.0
    RRF_K = 60

    def __init__(
        self,
        db_path: str,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        model_cache_dir: Optional[str] = None,
        hf_endpoint: str = "",
        trust_remote_code: bool = False,
        offline_mode: bool = False,
        ai_name: str = "",
        idle_timeout: int = -1,
        db: Optional[object] = None,
    ):
        self.db_path = db_path
        self.offline_mode = offline_mode
        self.ai_name = ai_name
        self.idle_timeout = idle_timeout
        self.db = db
        self.last_access_time = time.time()

        if self.offline_mode:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
        else:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            os.environ.pop("HF_HUB_OFFLINE", None)
            # 如果没有提供镜像地址，确保清除环境变量以便回退到官方地址
            if not hf_endpoint:
                os.environ.pop("HF_ENDPOINT", None)

        # 延迟导入 chromadb 以确保环境变量已设置
        import chromadb

        # 显式配置 Settings，增加一些稳定性
        self.client = chromadb.PersistentClient(
            path=str(db_path),
            settings=chromadb.Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection = self.client.get_or_create_collection(name="events")
        self.theme_collection = self.client.get_or_create_collection(name="themes")

        self.model = None
        # 后台自动迁移会在工作线程里调用 encode，和正常检索并发时串行化模型访问
        self._encode_lock = threading.RLock()
        self.model_name = model_name
        self.model_cache_dir = model_cache_dir
        self.hf_endpoint = hf_endpoint
        self.trust_remote_code = trust_remote_code

    def _load_embedding_model(
        self,
        model_name: str,
        model_cache_dir: Optional[str],
        hf_endpoint: str,
        trust_remote_code: bool,
        offline_mode: bool,
    ):
        # 延迟导入以确保环境变量已设置
        import torch
        from sentence_transformers import SentenceTransformer

        # 1. 确定搜索目录
        search_roots = []

        # A. 环境变量指定的路径
        for env_var in ["SENTENCE_TRANSFORMERS_HOME", "HF_HOME", "XDG_CACHE_HOME"]:
            val = os.environ.get(env_var)
            if val:
                p = Path(val)
                if env_var == "HF_HOME":
                    p = p / "sentence_transformers"
                if env_var == "XDG_CACHE_HOME":
                    p = p / "torch" / "sentence_transformers"
                search_roots.append(p)

        # B. 系统默认路径
        try:
            default_torch_home = torch.hub._get_torch_home()
            search_roots.append(Path(default_torch_home) / "sentence_transformers")
        except Exception:
            pass
        search_roots.append(Path.home() / ".cache" / "torch" / "sentence_transformers")
        search_roots.append(
            Path.home() / ".cache" / "huggingface" / "sentence_transformers"
        )
        search_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

        # C. 插件自定义路径
        plugin_cache_dir = (
            Path(model_cache_dir).expanduser().resolve()
            if model_cache_dir
            else Path(self.db_path).parent / "APLR_ModelCache"
        )
        search_roots.append(plugin_cache_dir)

        # D. 当前目录及模型目录
        search_roots.append(Path.cwd() / "models")
        search_roots.append(Path.cwd())

        # 去重并保留顺序
        unique_roots = []
        for r in search_roots:
            if r not in unique_roots:
                unique_roots.append(r)

        # 2. 定义探测函数：寻找包含 config.json 的有效模型文件夹
        def find_local_path(roots: List[Path], name: str) -> Optional[str]:
            short_name = name.split("/")[-1]
            search_names = [name, name.replace("/", "_"), short_name]

            for root in roots:
                if not root.exists():
                    continue
                # 优先尝试精确匹配
                for sn in search_names:
                    p = root / sn
                    if p.exists() and (p / "config.json").exists():
                        return str(p.resolve())
                    # 尝试前缀匹配 (针对 sentence-transformers_ 这种)
                    p2 = root / f"sentence-transformers_{sn}"
                    if p2.exists() and (p2 / "config.json").exists():
                        return str(p2.resolve())

                # 模糊匹配：遍历一级子目录
                try:
                    for p in root.iterdir():
                        if not p.is_dir():
                            continue
                        if short_name in p.name and (p / "config.json").exists():
                            return str(p.resolve())
                        # 针对 HF Hub 结构 (models--.../snapshots/.../config.json)
                        if "models--" in p.name and short_name in p.name:
                            snapshots = p / "snapshots"
                            if snapshots.exists():
                                for snap in snapshots.iterdir():
                                    if (
                                        snap.is_dir()
                                        and (snap / "config.json").exists()
                                    ):
                                        return str(snap.resolve())
                except Exception:
                    continue
            return None

        # 3. 优先级探测
        candidate_paths = []

        # A. 检查是否直接是路径 (绝对或相对)
        p_direct = Path(model_name)
        if p_direct.exists() and (p_direct / "config.json").exists():
            candidate_paths.append(str(p_direct.resolve()))

        # B. 探测所有根目录
        found_path = find_local_path(unique_roots, model_name)
        if found_path:
            candidate_paths.append(found_path)

        # 4. 尝试加载本地候选
        for path in candidate_paths:
            try:
                # 显式指定 local_files_only=True 确保不联网
                return SentenceTransformer(
                    path, trust_remote_code=trust_remote_code, local_files_only=True
                )
            except Exception:
                continue

        # 5. 如果本地没找到，且是离线模式，直接报错
        if offline_mode:
            searched_str = "\n".join([f"- {r}" for r in unique_roots if r.exists()])
            raise RuntimeError(
                f"离线模式下未找到模型 {model_name}。\n"
                f"已搜索根目录:\n{searched_str}\n"
                "请确保模型文件夹（包含 config.json）存在于上述路径中。"
            )

        # 6. 准备在线下载
        # 设置环境变量
        os.environ["HF_HOME"] = str(plugin_cache_dir)
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(
            plugin_cache_dir / "sentence_transformers"
        )

        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint
            try:
                import huggingface_hub

                huggingface_hub.constants.HF_ENDPOINT = hf_endpoint
            except Exception:
                pass

        def _reset_hf_http_session():
            try:
                from huggingface_hub.utils import _http as hf_http  # type: ignore

                reset_fn = getattr(hf_http, "reset_sessions", None)
                if callable(reset_fn):
                    reset_fn()
            except Exception:
                pass

        try:
            # 尝试下载并加载，指定 cache_folder 确保下载到插件目录
            return SentenceTransformer(
                model_name,
                trust_remote_code=trust_remote_code,
                cache_folder=str(plugin_cache_dir),
            )
        except Exception as exc:
            if "client has been closed" in str(exc).lower():
                _reset_hf_http_session()
                try:
                    return SentenceTransformer(
                        model_name,
                        trust_remote_code=trust_remote_code,
                        cache_folder=str(plugin_cache_dir),
                    )
                except Exception as exc2:
                    exc = exc2

            # 收集诊断信息：列出搜索目录下的内容
            diagnostic_info = []
            for r in unique_roots:
                if r.exists():
                    try:
                        dirs = [d.name for d in r.iterdir() if d.is_dir()]
                        diagnostic_info.append(
                            f"目录 {r} 下的文件夹: {dirs[:10]}{'...' if len(dirs) > 10 else ''}"
                        )
                    except Exception:
                        diagnostic_info.append(f"无法读取目录 {r}")

            tips = [
                f"模型加载失败: {model_name}",
                f"已尝试本地路径: {candidate_paths}",
                f"搜索根目录: {[str(r) for r in unique_roots]}",
                "诊断信息:",
                *diagnostic_info,
                f"原始错误: {exc}",
                "建议：",
                "1 检查本地模型文件夹是否完整（必须包含 config.json）；",
                "2 检查网络或镜像地址是否正确；",
                "3 假如报错信息全文中出现 .lock 字样，说明网络不稳定丢包或下载中断，建议删除本插件本地向量模型文件夹，并重启本插件；"
                "3 假如网络实在不稳定，可以手动下载向量模型（详细流程见本插件Github Issue 13）。",
            ]
            raise RuntimeError("\n".join(tips)) from exc

    def _ensure_model(self):
        self.last_access_time = time.time()
        if self.model is None:
            with self._encode_lock:
                if self.model is None:
                    logger.info("[APLR] 正在加载向量模型...")
                    self.model = self._load_embedding_model(
                        model_name=self.model_name,
                        model_cache_dir=self.model_cache_dir,
                        hf_endpoint=self.hf_endpoint,
                        trust_remote_code=self.trust_remote_code,
                        offline_mode=self.offline_mode,
                    )

    def _encode(self, texts: List[str]) -> List[List[float]]:
        """线程安全地编码文本并返回普通列表。"""
        with self._encode_lock:
            return self.model.encode(texts, normalize_embeddings=True).tolist()

    def check_and_unload_model(self):
        """检查并根据闲置时间卸载模型"""
        if self.idle_timeout > 0 and self.model is not None:
            if time.time() - self.last_access_time > self.idle_timeout * 60:
                with self._encode_lock:
                    logger.info(
                        f"[APLR] 向量模型已闲置超过 {self.idle_timeout} 分钟，正在从内存释放..."
                    )
                    self.model = None
                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except:
                        pass
                    return True
        return False

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """获取文本的向量表示（供外部插件调用）"""
        if not texts:
            return []
        self._ensure_model()
        return self._encode(texts)

    def count_legacy_event_vectors(self) -> int:
        """统计旧格式事件向量数量。

        旧格式（v1.4.3 之前）：向量 id 直接就是 event_id，没有 metadata。
        新格式（v1.4.3 起）：id 为 ``event_id::块序号``，metadata 含 ``event_id``。
        id 不含 ``::`` 或 metadata 缺 ``event_id`` 的任意一条都算旧格式。
        """
        try:
            got = self.collection.get(include=["metadatas"])
        except Exception as e:
            logger.warning(f"[APLR] 检查向量格式失败: {e}")
            return 0
        ids = got.get("ids") or []
        metadatas = got.get("metadatas") or [None] * len(ids)
        return sum(
            1
            for vid, meta in zip(ids, metadatas)
            if "::" not in vid or not (meta or {}).get("event_id")
        )

    def clear_all(self):
        """清空向量库中的所有数据"""
        try:
            for name in ["events", "themes"]:
                try:
                    self.client.delete_collection(name=name)
                except:
                    pass
            self.collection = self.client.get_or_create_collection(name="events")
            self.theme_collection = self.client.get_or_create_collection(name="themes")
            logger.info("[APLR] 向量库已成功清空。")
        except Exception as e:
            logger.error(f"[APLR] 清空向量库失败: {e}")
            raise e

    @staticmethod
    def _split_into_chunks(text: str, max_chars: int = 120) -> List[str]:
        """按句切块，每块约 ``max_chars`` 字。

        模型 ``max_seq_length`` 为 128，超长叙述的后半段不会进向量。这里按句号
        和换行切句，再贪心合并到接近 120 字，约等于两句。只认句号是为了不把
        《我是谁？》这类带问号的标题切断。单句本身超长时硬切，保证每块都能
        被模型完整编码。
        """
        text = (text or "").strip()
        if not text:
            return [""]

        parts = [p for p in re.split(r"(?<=[。\n])", text) if p.strip()]
        chunks: List[str] = []
        current = ""
        for part in parts:
            if len(current) + len(part) <= max_chars:
                current += part
                continue
            if current:
                chunks.append(current)
            while len(part) > max_chars:
                chunks.append(part[:max_chars])
                part = part[max_chars:]
            current = part
        if current:
            chunks.append(current)
        return chunks or [text]

    def add_events(self, events: List[Dict]):
        """将事件向量化并存入 ChromaDB。

        长事件按句切块，同一事件可以对应多个向量，向量 id 形如
        ``event_id::0``，metadata 里保留原始 ``event_id``。检索时按 event_id
        去重，取相关度最高的分块。
        """
        if not events:
            return
        self._ensure_model()

        event_ids = [ev["event_id"] for ev in events]

        # 重新向量化前先删掉这些事件的旧向量，既覆盖旧格式（id 就是 event_id），
        # 也覆盖上一次写入的分块向量，避免同一事件留下过期分块。
        try:
            self.collection.delete(ids=event_ids)
        except Exception:
            pass
        try:
            self.collection.delete(where={"event_id": {"$in": event_ids}})
        except Exception:
            pass

        ids: List[str] = []
        documents: List[str] = []
        embedding_texts: List[str] = []
        metadatas: List[Dict] = []

        # 替换 "我" 为 ai_name 用于向量化，但不影响存储的原始文本
        pattern = r"(?<!自)我(?![们])"
        for ev in events:
            eid = ev["event_id"]
            narrative = ev.get("narrative") or ""
            for index, chunk in enumerate(self._split_into_chunks(narrative)):
                ids.append(f"{eid}::{index}")
                documents.append(chunk)
                if self.ai_name:
                    chunk = re.sub(pattern, self.ai_name, chunk)
                embedding_texts.append(chunk)
                metadatas.append({"event_id": eid, "chunk": index})

        # 开启归一化
        embeddings = self._encode(embedding_texts)

        # ChromaDB upsert
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def add_themes(self, themes: List[Dict]):
        """将主题重心归一化后存入 ChromaDB。"""
        if not themes or not self.theme_collection:
            return

        import numpy as np

        embeddings = []
        documents = []
        meta_ids = []
        for t in themes:
            centroid = t.get("centroid")
            if centroid is None:
                continue
            if isinstance(centroid, bytes):
                vec = np.frombuffer(centroid, dtype=np.float32)
            else:
                vec = np.asarray(centroid, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm == 0:
                continue
            embeddings.append((vec / norm).tolist())
            documents.append(t.get("summary", ""))
            meta_ids.append(t["theme_id"])

        if not embeddings:
            return

        self.theme_collection.upsert(
            ids=meta_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=[{"type": "theme"}] * len(meta_ids),
        )

    def delete_events(self, event_ids: List[str]):
        """从 ChromaDB 中删除指定的事件"""
        if not event_ids:
            return
        try:
            # 旧格式向量：id 就是 event_id
            self.collection.delete(ids=event_ids)
        except Exception as e:
            logger.error(f"[APLR] 从向量库删除事件失败: {e}")
        try:
            # 分块向量：按 metadata 里的 event_id 删除
            self.collection.delete(where={"event_id": {"$in": event_ids}})
        except Exception:
            pass
        logger.info(f"[APLR] 已从向量库删除 {len(event_ids)} 条事件向量")

    def delete_themes(self, theme_ids: List[str]):
        """从 ChromaDB 中删除指定的主题"""
        if not theme_ids:
            return
        try:
            self.theme_collection.delete(ids=theme_ids)
            logger.info(f"[APLR] 已从向量库删除 {len(theme_ids)} 个主题向量")
        except Exception as e:
            logger.error(f"[APLR] 从向量库删除主题失败: {e}")

    def search_all(
        self,
        query: str,
        top_n_events: int = 10,
        top_n_themes: int = 5,
        lexical_query: Optional[str] = None,
    ) -> List[Dict]:
        """同时搜索事件和主题，返回统一排序后的结果"""
        self._ensure_model()
        query_embedding = self._encode([query])
        if lexical_query is None:
            lexical_query = query

        # 1. 搜索事件：dense + FTS 混合检索。返回的 relevance 仍是真实 dense
        #    余弦，供下游重排使用；候选顺序由 RRF 决定。
        event_results, _ = self._hybrid_event_search(
            query_embedding, top_n_events, lexical_query
        )
        combined = []
        for item in event_results:
            combined.append(
                {
                    "id": item["event_id"],
                    "relevance": item["relevance"],
                    "type": "event",
                }
            )

        # 2. 搜索主题。主题数量很少（通常几十个），直接取回全部质心按
        #    真实余弦排序，避免 Chroma 默认 L2 距离受质心范数大小影响。
        if top_n_themes > 0 and self.theme_collection is not None:
            import numpy as np

            query_vec = np.asarray(query_embedding[0], dtype=np.float32)
            query_norm = float(np.linalg.norm(query_vec)) or 1.0
            try:
                themes_data = self.theme_collection.get(include=["embeddings"])
            except Exception as e:
                logger.warning(f"[APLR] 读取主题向量失败，跳过主题检索: {e}")
                themes_data = None
            if themes_data and themes_data.get("ids") and themes_data.get(
                "embeddings"
            ) is not None:
                scored_themes = []
                for tid, centroid in zip(
                    themes_data["ids"], themes_data["embeddings"]
                ):
                    if centroid is None:
                        continue
                    centroid_vec = np.asarray(centroid, dtype=np.float32)
                    centroid_norm = float(np.linalg.norm(centroid_vec))
                    if centroid_norm == 0:
                        continue
                    cosine_sim = float(
                        np.dot(query_vec, centroid_vec)
                        / (query_norm * centroid_norm)
                    )
                    relevance = round(max(0.0, cosine_sim) * 100, 1)
                    scored_themes.append((relevance, tid))
                scored_themes.sort(key=lambda x: (-x[0], x[1]))
                for relevance, tid in scored_themes[:top_n_themes]:
                    combined.append(
                        {"id": tid, "relevance": relevance, "type": "theme"}
                    )

        # 按相关度从高到低排序
        combined.sort(key=lambda x: x["relevance"], reverse=True)
        return combined

    def search_events_with_meta(
        self,
        query: str,
        top_n: int = 10,
        lexical_query: Optional[str] = None,
    ) -> tuple[List[Dict], Dict]:
        """搜索事件并返回混合检索元信息（dense_top1 / fts_top1 等）。"""
        self._ensure_model()

        logger.debug(f"[APLR] VectorDB 正在搜索: {query}")

        # 开启归一化
        query_embedding = self._encode([query])
        if lexical_query is None:
            lexical_query = query

        return self._hybrid_event_search(query_embedding, top_n, lexical_query)

    def search_events(
        self,
        query: str,
        top_n: int = 10,
        lexical_query: Optional[str] = None,
    ) -> List[Dict]:
        """搜索最接近的事件 ID 和相关度分数"""
        results, _ = self.search_events_with_meta(
            query, top_n=top_n, lexical_query=lexical_query
        )
        return results

    def _hybrid_event_search(
        self,
        query_embedding,
        top_n: int,
        lexical_query: Optional[str] = None,
    ) -> tuple[List[Dict], Dict]:
        """dense top30 + FTS top50 做 RRF 融合；FTS 不可用时退回纯 dense。"""
        dense_pool = max(self.DENSE_POOL, top_n)
        dense_results = self._query_events_dedup(query_embedding, dense_pool)
        dense_rel = {r["event_id"]: r["relevance"] for r in dense_results}
        dense_top1 = dense_results[0]["relevance"] if dense_results else 0.0
        meta = {
            "dense_top1": dense_top1,
            "fts_top1": 0.0,
            "fts_available": False,
        }

        fts_rows = None
        if (
            self.db is not None
            and hasattr(self.db, "search_event_fts")
            and lexical_query
        ):
            try:
                fts_rows = self.db.search_event_fts(
                    lexical_query, limit=max(self.FTS_POOL, top_n)
                )
            except Exception as e:
                logger.warning(f"[APLR] FTS 检索异常，退回 dense: {e}")
                fts_rows = None

        if not fts_rows:
            # FTS 不可用、查询无有效词项或没有任何命中时，都按“本次查询无 FTS
            # 信号”处理，让自动回想门控回退到 dense 阈值。
            return dense_results[:top_n], meta

        filtered = []
        seen = set()
        for eid, score in fts_rows:
            if score < self.FTS_MIN_SCORE or eid in seen:
                continue
            seen.add(eid)
            filtered.append((eid, score))

        if not filtered:
            return dense_results[:top_n], meta

        meta["fts_available"] = True
        meta["fts_top1"] = max(score for _, score in filtered)

        # 给只在 FTS 出现的候选补算真实 dense 余弦，供下游 _rank_events 使用
        fts_only_ids = [eid for eid, _ in filtered if eid not in dense_rel]
        if fts_only_ids:
            extra_rel = self._compute_event_cosines(query_embedding, fts_only_ids)
            for eid in fts_only_ids:
                dense_rel.setdefault(eid, extra_rel.get(eid, 0.0))

        rrf: Dict[str, float] = {}
        dense_rank: Dict[str, int] = {}
        for rank, item in enumerate(dense_results, 1):
            eid = item["event_id"]
            dense_rank[eid] = rank
            rrf[eid] = rrf.get(eid, 0.0) + 1.0 / (self.RRF_K + rank)

        fts_rank: Dict[str, int] = {}
        for rank, (eid, _score) in enumerate(filtered, 1):
            fts_rank[eid] = rank
            rrf[eid] = rrf.get(eid, 0.0) + 1.0 / (self.RRF_K + rank)

        ordered = sorted(
            rrf,
            key=lambda eid: (
                -rrf[eid],
                dense_rank.get(eid, 10**9),
                fts_rank.get(eid, 10**9),
                eid,
            ),
        )
        results = [
            {"event_id": eid, "relevance": round(dense_rel.get(eid, 0.0), 1)}
            for eid in ordered[:top_n]
        ]
        return results, meta

    def get_event_vectors(
        self,
        event_ids: List[str],
        fallback_texts: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        """按 ``event_id`` 聚合分块向量，返回归一化后的 ``{event_id: ndarray}``。

        新格式向量 id 为 ``event_id::块序号``，metadata 含 ``event_id``；
        同时兼容尚未迁移的旧格式（id 直接是 ``event_id``）。同一事件先把各分块
        归一化再求和，最后重新归一化，使长事件与短事件处于同一表示尺度。若某个
        事件在向量库中确实没有向量且提供了 ``fallback_texts``，则现场编码文本兜底。
        """
        import numpy as np

        unique_ids = list(dict.fromkeys(event_ids))
        if not unique_ids or self.collection is None:
            return {}

        sums: Dict[str, object] = {}
        found_ids = set()

        def consume(got):
            if not got:
                return
            ids = got.get("ids") or []
            embeddings = got.get("embeddings")
            if embeddings is None:
                return
            metadatas = got.get("metadatas") or [None] * len(ids)
            for vid, emb, meta in zip(ids, embeddings, metadatas):
                if emb is None:
                    continue
                eid = (meta or {}).get("event_id") or str(vid).split("::")[0]
                if eid not in unique_ids:
                    continue
                vec = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm == 0:
                    continue
                vec = vec / norm
                if eid not in sums:
                    sums[eid] = vec
                else:
                    sums[eid] = sums[eid] + vec
                found_ids.add(eid)

        try:
            got = self.collection.get(
                where={"event_id": {"$in": unique_ids}},
                include=["embeddings", "metadatas"],
            )
            consume(got)
        except Exception:
            pass

        missing = [eid for eid in unique_ids if eid not in found_ids]
        if missing:
            try:
                got = self.collection.get(
                    ids=missing, include=["embeddings", "metadatas"]
                )
                consume(got)
            except Exception:
                pass

        vectors: Dict[str, object] = {}
        for eid, total in sums.items():
            norm = float(np.linalg.norm(total))
            if norm > 0:
                vectors[eid] = total / norm

        missing = [eid for eid in unique_ids if eid not in vectors]
        if missing and fallback_texts:
            try:
                encoded = self.get_embeddings(
                    [fallback_texts.get(eid, "") or "" for eid in missing]
                )
                for eid, emb in zip(missing, encoded):
                    vec = np.asarray(emb, dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vectors[eid] = vec / norm
            except Exception as e:
                logger.warning(f"[APLR] 兜底编码缺失事件向量失败: {e}")

        return vectors

    def get_representation_vectors(self, items: List[tuple]) -> Dict[tuple, object]:
        """读取候选事件/主题的归一化表示向量，供 MMR 计算候选间相似度。

        items 为 ``[(kind, id), ...]``，kind 取 ``"event"`` 或 ``"theme"``。
        事件按分块向量求和后重新归一化，主题直接归一化质心。缺失候选不返回，
        由调用方退回词面相似度。
        """
        import numpy as np

        event_ids = [item_id for kind, item_id in items if kind == "event"]
        theme_ids = [item_id for kind, item_id in items if kind == "theme"]
        vectors: Dict[tuple, object] = {}

        if event_ids:
            for eid, vec in self.get_event_vectors(event_ids).items():
                vectors[("event", eid)] = vec

        if theme_ids and self.theme_collection is not None:
            try:
                got = self.theme_collection.get(
                    ids=theme_ids, include=["embeddings"]
                )
                ids = got.get("ids") or []
                embeddings = got.get("embeddings")
                if embeddings is None:
                    embeddings = []
                for tid, emb in zip(ids, embeddings):
                    if emb is None:
                        continue
                    vec = np.asarray(emb, dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vectors[("theme", tid)] = vec / norm
            except Exception:
                pass

        return vectors

    def _compute_event_cosines(
        self, query_embedding, event_ids: List[str]
    ) -> Dict[str, float]:
        """读取事件分块向量，计算查询与每个事件的真实余弦相关度（0-100）。"""
        if not event_ids:
            return {}
        import numpy as np

        query_vec = np.asarray(query_embedding[0], dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vec)) or 1.0
        best: Dict[str, float] = {}
        found_ids = set()

        def consume(got):
            if not got:
                return
            ids = got.get("ids") or []
            embeddings = got.get("embeddings")
            if embeddings is None:
                return
            metadatas = got.get("metadatas") or [None] * len(ids)
            for vid, emb, meta in zip(ids, embeddings, metadatas):
                if emb is None:
                    continue
                eid = (meta or {}).get("event_id") or str(vid).split("::")[0]
                vec = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm == 0:
                    continue
                cos = float(np.dot(query_vec, vec) / (query_norm * norm))
                rel = max(0.0, cos) * 100
                if eid not in best or rel > best[eid]:
                    best[eid] = rel
                found_ids.add(eid)

        try:
            got = self.collection.get(
                where={"event_id": {"$in": event_ids}},
                include=["embeddings", "metadatas"],
            )
            consume(got)
        except Exception as e:
            logger.warning(f"[APLR] 读取 FTS 候选向量失败: {e}")

        # 兼容尚未迁移的旧格式向量（id 直接是 event_id）
        missing = [eid for eid in event_ids if eid not in found_ids]
        if missing:
            try:
                got = self.collection.get(
                    ids=missing, include=["embeddings", "metadatas"]
                )
                consume(got)
            except Exception:
                pass

        return {eid: round(best.get(eid, 0.0), 1) for eid in event_ids}

    def _query_events_dedup(self, query_embedding, top_n: int) -> List[Dict]:
        """查询事件向量并按 event_id 去重，返回 ``top_n`` 个事件。

        分块后一个事件对应多个向量，直接取 ``top_n`` 个向量可能全落在少数事件
        上，去重后不足 ``top_n`` 个。这里先取一个较大的候选池，去重后仍不足时
        再把池子翻倍，直到够数或取满整个库。
        """
        total = self.collection.count()
        if total == 0:
            return []

        fetch_n = min(total, max(top_n * 8, 40))
        while True:
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=fetch_n,
                include=["distances", "metadatas"],
            )

            best: Dict[str, float] = {}
            if results["ids"] and results["distances"]:
                metadatas = results.get("metadatas") or [
                    [None] * len(results["ids"][0])
                ]
                for vid, dist, meta in zip(
                    results["ids"][0], results["distances"][0], metadatas[0]
                ):
                    # 兼容旧格式：旧向量的 id 就是 event_id，没有 metadata。
                    eid = (meta or {}).get("event_id") or vid.split("::")[0]
                    # 当向量已归一化时，ChromaDB 的 L2 距离 d 与余弦相似度 sim 的关系为：d^2 = 2(1 - sim)
                    # 因此 sim = 1 - (d^2 / 2)
                    # 注意：ChromaDB 返回的可能是 d^2
                    cosine_sim = 1 - (dist / 2)
                    relevance = max(0, cosine_sim) * 100
                    if eid not in best or relevance > best[eid]:
                        best[eid] = relevance

            if len(best) >= top_n or fetch_n >= total:
                break
            fetch_n = min(total, fetch_n * 2)

        return [
            {"event_id": eid, "relevance": round(relevance, 1)}
            for eid, relevance in sorted(best.items(), key=lambda x: -x[1])[:top_n]
        ]
