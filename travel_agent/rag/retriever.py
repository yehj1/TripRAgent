"""基于 PostgreSQL + pgvector 的检索器实现。

[TEACH] RAG 在该系统里扮演“事实记忆库”：
- 索引阶段由 `rag/index_builder.py` 将攻略/百科写入 `travel_embeddings`；
- 检索阶段调用本类，根据 city/month/interests 生成查询 embedding；
- 输出 rank/score/text/source，直接拼进 Planner prompt。
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np
import psycopg2
from sentence_transformers import SentenceTransformer

from travel_agent.config import get_settings

logger = logging.getLogger(__name__)


class RagRetriever:
    """封装检索逻辑，负责编码查询并执行 pgvector 相似度查询。

    [TEACH] 设计重点：
    - SentenceTransformer 只加载一次，避免重复 IO；
    - psycopg2 长连接配合 request-scope 生命周期；
    - `_ensure_ready` 在课堂中可演示“启动即健康检查”，指导学生写自诊断。
    """

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        # 1) 加载与索引阶段一致的 sentence-transformers 模型，保持嵌入维度对齐。
        self.model = SentenceTransformer(model_name or settings.embedding_model)
        # 2) 建立到 PostgreSQL 的长连接，后续所有检索共享该连接，减少握手开销。
        self.conn = psycopg2.connect(settings.pg_dsn)
        self._ensure_ready()

    def _ensure_ready(self) -> None:
        """启动时检查 pgvector、表结构是否可用。

        [TEACH] 这里既验证扩展，也验证目标表，等同于“自旋锁式”可用性探测。
        """

        with self.conn.cursor() as cur:
            cur.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector');")
            if not cur.fetchone()[0]:
                raise RuntimeError("pgvector 扩展未启用，请执行 CREATE EXTENSION vector;")
            cur.execute("SELECT to_regclass('public.travel_embeddings');")
            if cur.fetchone()[0] is None:
                raise RuntimeError("travel_embeddings 表不存在，请先运行 travel_agent/db/init.sql 并构建索引。")

    def _encode(self, text: str) -> str:
        """编码并归一化查询文本。

        [TEACH] 通过 L2 归一化构造 unit vector，使 pgvector `<#>`（cosine distance）结果稳定，
        也是教学中常提的“embedding 需标准化”。
        """

        vec = self.model.encode([text], convert_to_numpy=True)[0]
        norm = np.linalg.norm(vec)
        if norm == 0:
            norm = 1.0
        vec = vec / norm
        literal = "[" + ",".join(f"{v:.6f}" for v in vec.tolist()) + "]"
        return literal

    def search(self, query: str, top_k: int = 6) -> List[dict]:
        """执行 cosine 检索并返回得分结果。

        [TEACH] SQL 中 `embedding <#> %s::vector` 是 pgvector cosine 距离表达式；
        通过 `1 - distance` 得到相似度分，方便 LLM prompt 解释“rank+score”。
        """

        query_vec = self._encode(query)
        sql = (
            "SELECT id, city, content, 1 - (embedding <#> %s::vector) AS score "
            "FROM travel_embeddings ORDER BY embedding <#> %s::vector LIMIT %s"
        )
        with self.conn.cursor() as cur:
            cur.execute(sql, (query_vec, query_vec, top_k))
            rows = cur.fetchall()
        if not rows:
            raise RuntimeError("travel_embeddings 表为空，请先运行索引构建脚本。")
        results: List[dict] = []
        for rank, (row_id, city, content, score) in enumerate(rows, start=1):
            results.append(
                {
                    "rank": rank,
                    "score": float(score),
                    "text": content,
                    "source": city or "unknown",
                }
            )
        # [TEACH] 结果包含 rank/score/source，可在教学中引导 LLM 输出 citations 列表。
        logger.debug("RAG 检索 query=%s 返回 %d 条", query, len(results))
        return results

    def close(self) -> None:
        """释放数据库连接。"""

        try:
            self.conn.close()
        except Exception as exc:  # pragma: no cover
            logger.warning("关闭数据库连接失败: %s", exc)


__all__ = ["RagRetriever"]
