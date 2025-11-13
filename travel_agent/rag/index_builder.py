"""索引构建脚本：读取 markdown/txt 攻略并写入 PostgreSQL + pgvector。

[TEACH] 这是 RAG 流水线的离线阶段：
- 输入：`travel_agent/data` 下的示例攻略（可替换为企业知识库）；
- 处理：切片 → 编码 → 归一化 → 入库；
- 输出：pgvector 表 `travel_embeddings`，供在线检索 (`RagRetriever`) 使用。
"""
from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import psycopg2
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

from travel_agent.config import DATA_DIR, get_settings

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def chunk_text(text: str, min_len: int = 300, max_len: int = 600, overlap: int = 50) -> List[str]:
    """按字符数切片文本，保持一定重叠，便于检索时获取上下文。

    [TEACH] `overlap`=50 可以让 LLM 看到跨段衔接，课堂上可鼓励调整窗口尺寸，观察召回效果。
    """

    compact = text.replace("\r", "").strip()
    chunks: List[str] = []
    start = 0
    length = len(compact)
    if length <= max_len:
        return [compact]
    while start < length:
        end = min(length, start + max_len)
        segment = compact[start:end]
        if len(segment) < min_len and chunks:
            chunks[-1] += segment
            break
        chunks.append(segment)
        start += max_len - overlap
    return chunks


def load_documents(data_dir: Path) -> List[Tuple[str, str]]:
    """遍历目录读取 md/txt 文件，返回 (城市名, 文本内容) 列表。

    [TEACH] 文件名 = 城市名 的约定把“知识域”编码到字段 `city`，在线检索时可用于多城市过滤。
    """

    files = sorted(list(data_dir.glob("*.md")) + list(data_dir.glob("*.txt")))
    if not files:
        raise FileNotFoundError(f"未在 {data_dir} 找到 md/txt 文件，可先放入示例攻略后重试。")
    docs: List[Tuple[str, str]] = []
    for file in files:
        city = file.stem
        docs.append((city, file.read_text(encoding="utf-8")))
    return docs


def ensure_pgvector(conn: psycopg2.extensions.connection) -> None:
    """确认数据库已安装 pgvector 扩展和目标表。

    [TEACH] 在课程中可强调：生产环境应固化该检查到 migration，避免运行期才发现缺表。
    """

    with conn.cursor() as cur:
        cur.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector');")
        if not cur.fetchone()[0]:
            raise RuntimeError("未检测到 pgvector 扩展，请在数据库执行 CREATE EXTENSION vector; 后重试。")
        cur.execute("SELECT to_regclass('public.travel_embeddings');")
        if cur.fetchone()[0] is None:
            raise RuntimeError("travel_embeddings 表不存在，请先执行 travel_agent/db/init.sql。")


def fetch_table_dimension(conn: psycopg2.extensions.connection) -> int:
    """读取 travel_embeddings.embedding 字段的维度配置。

    [TEACH] 通过系统 catalog 校验 `VECTOR(n)`，确保线下/线上模型一致，避免“维度错位”。
    """

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT pg_catalog.format_type(atttypid, atttypmod)
            FROM pg_attribute
            WHERE attrelid = 'public.travel_embeddings'::regclass
              AND attname = 'embedding';
            """
        )
        row = cur.fetchone()
    if not row or row[0] is None:
        raise RuntimeError("无法读取 embedding 字段维度，请检查表结构。")
    match = re.search(r"vector\((\d+)\)", row[0])
    if not match:
        raise RuntimeError(f"无法解析向量维度: {row[0]}")
    return int(match.group(1))


def normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    """对嵌入向量做 L2 归一化以匹配 cosine 相似度。

    [TEACH] 与在线检索 `_encode` 保持一致；可提示学生注意“索引阶段与查询阶段要同构”。
    """

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def batch(iterable: Sequence, size: int) -> Iterable[Sequence]:
    """简单批处理生成器。

    [TEACH] 这里只是教学示例，生产环境可换成流式或多进程写入。
    """

    for idx in range(0, len(iterable), size):
        yield iterable[idx : idx + size]


def to_vector_literal(values: Sequence[float]) -> str:
    """将浮点列表序列化为 pgvector 所需的字面量。"""

    return "[" + ",".join(f"{v:.6f}" for v in values) + "]"


def build_index(data_dir: Path) -> None:
    """执行数据读取、编码、入库的完整流程。

    [TEACH] 讲解建议：对照在线检索流程，帮助读者理解“离线管道 + 在线推理”如何解耦。
    """

    settings = get_settings()
    # 步骤 1：加载本地攻略，后续按文件名作为 city 字段写入数据库。
    docs = load_documents(data_dir)
    logging.info("共读取 %d 个城市文档", len(docs))

    # 步骤 2：初始化 sentence-transformers 模型，用于生成与 pgvector 表维度一致的嵌入。
    model = SentenceTransformer(settings.embedding_model)
    embed_dim = model.get_sentence_embedding_dimension()
    records: List[Tuple[str, str, List[float]]] = []

    # 步骤 3：调用 chunk_text 控制每个文本块在 300-600 字，并保留 50 字重叠，
    #         这样检索时既能覆盖上下文，又不会让单块过长影响召回。
    for city, text in docs:
        for chunk in chunk_text(text):
            records.append((city, chunk, []))
    logging.info("切分后共得到 %d 个文本块", len(records))

    # 步骤 4：批量编码并做 L2 归一化，确保后续使用 cosine 相似度时数值稳定。
    texts = [content for _, content, _ in records]
    start_time = time.time()
    embeddings = model.encode(texts, batch_size=16, show_progress_bar=True, convert_to_numpy=True)
    embeddings = normalize_embeddings(embeddings)

    for idx, vector in enumerate(embeddings):
        records[idx] = (records[idx][0], records[idx][1], vector.tolist())

    # 步骤 5：连接 PostgreSQL，确保 pgvector 扩展、表结构和嵌入维度全部匹配。
    conn = psycopg2.connect(settings.pg_dsn)
    try:
        ensure_pgvector(conn)
        table_dim = fetch_table_dimension(conn)
        if table_dim != embed_dim:
            raise RuntimeError(
                f"数据库向量维度为 {table_dim}，但当前模型输出 {embed_dim}，请修改 travel_agent/db/init.sql 的 VECTOR({embed_dim})"  # noqa: E501
            )

        # 步骤 6：使用 execute_values 分批插入，模板末尾追加 ::vector 保证字符串字面量被正确解析。
        with conn.cursor() as cur:
            for chunk_records in batch(records, 200):
                execute_values(
                    cur,
                    "INSERT INTO travel_embeddings (city, content, embedding) VALUES %s",
                    [
                        (city, content, to_vector_literal(vec))
                        for city, content, vec in chunk_records
                    ],
                    template="(%s, %s, %s::vector)",
                )
        conn.commit()
    finally:
        conn.close()

    elapsed = time.time() - start_time
    logging.info("索引构建完成：%d 条文本块，维度 %d，用时 %.2f 秒", len(records), embed_dim, elapsed)


def parse_args() -> argparse.Namespace:
    """解析 CLI 参数。

    [TEACH] 通过 CLI 演示“同一套 Agent 在命令行/CI 中构建索引”，方便课程交付实验步骤。
    """

    parser = argparse.ArgumentParser(description="构建旅游攻略向量索引")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="数据目录，默认使用 travel_agent/data")
    return parser.parse_args()


def main() -> None:
    """CLI 入口。

    [TEACH] 入口极简，便于在 `python -m travel_agent.rag.index_builder --data ...` 中运行并记录日志。
    """

    args = parse_args()
    build_index(args.data)


if __name__ == "__main__":  # pragma: no cover
    main()
