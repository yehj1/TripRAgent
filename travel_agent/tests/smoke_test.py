"""简单冒烟测试，确保核心链路可运行。"""
from __future__ import annotations

import logging

import psycopg2
import pytest

from travel_agent.config import get_settings
from travel_agent.llm.critic import critique_and_fix
from travel_agent.llm.planner import plan_itinerary
from travel_agent.tools import fx, route, weather  # noqa: F401
from travel_agent.tools.registry import tool_registry
from travel_agent.rag.retriever import RagRetriever

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _ensure_db_ready() -> None:
    settings = get_settings()
    try:
        conn = psycopg2.connect(settings.pg_dsn)
    except Exception as exc:  # pragma: no cover - 环境相关
        pytest.fail(f"无法连接 PostgreSQL，请确认服务已启动并执行 db/init.sql。详细: {exc}")
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.travel_embeddings');")
            if cur.fetchone()[0] is None:
                pytest.fail("travel_embeddings 表不存在，请先执行 db/init.sql。")
            cur.execute("SELECT COUNT(*) FROM travel_embeddings;")
            count = cur.fetchone()[0]
            if count == 0:
                pytest.fail("travel_embeddings 表为空，请先运行 index_builder 构建向量索引。")
    finally:
        conn.close()


def test_smoke_plan() -> None:
    """最小流程：检索 → Planner → Critic。"""

    _ensure_db_ready()
    prefs = {
        "city": "上海",
        "days": 3,
        "month": "04",
        "budget": 4000,
        "pace": "relaxed",
        "interests": ["美食", "城市景观"],
    }
    retriever = RagRetriever()
    try:
        plan_result = plan_itinerary(prefs, retriever, tool_registry)
        reviewed = critique_and_fix(plan_result["plan"], prefs)
    finally:
        retriever.close()
    days = reviewed.get("days", [])
    assert days, "行程天数为空，请检查 LLM 或 mock 是否可用"
    logger.info("烟测成功：共 %d 天，Day1 第一项=%s", len(days), days[0]["slots"][0]["activity"] if days[0]["slots"] else "无")
