"""FastAPI 入口，提供 /plan 接口。"""
from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from travel_agent.config import PROJECT_ROOT
from travel_agent.llm.critic import critique_and_fix
from travel_agent.llm.planner import plan_itinerary
from travel_agent.rag.retriever import RagRetriever
from travel_agent.tools import fx, route, weather, poi  # noqa: F401  # 导入以触发注册
from travel_agent.tools.registry import tool_registry

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Travel Agent", version="0.1.0")

WEB_DIR = PROJECT_ROOT / "web"
if WEB_DIR.exists():
    app.mount("/web", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


@app.get("/", response_class=HTMLResponse)
async def root() -> str:
    """返回内置调试页面或提示说明。"""

    if WEB_DIR.exists():
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return "<h1>Travel Agent API</h1><p>POST /plan 以生成行程。</p>"


class PlanRequest(BaseModel):
    """/plan 请求体。"""

    city: str = Field(..., description="出行城市")
    days: int = Field(..., ge=1, le=14, description="行程天数")
    month: str = Field(..., description="出行月份，两位字符串")
    budget: int = Field(4000, description="预算（CNY）")
    pace: str = Field("relaxed", description="节奏：relaxed/compact")
    interests: list[str] = Field(default_factory=list, description="兴趣列表")


@app.post("/plan")
async def create_plan(payload: PlanRequest) -> Dict[str, Any]:
    """基于 RAG + LLM + 工具生成行程，并经 Critic 审核。"""

    # 1) 将入参转换为 dict，便于在 LLM/工具层透传，字段由 Pydantic 自动校验。
    preferences = payload.model_dump()
    # 2) 每次请求创建一个 RagRetriever：内部会加载 sentence-transformers 模型、
    #    建立 PostgreSQL 连接并校验 pgvector/表结构，确保可以立刻执行检索。
    retriever = RagRetriever()
    try:
        # 3) 调用 Planner：先用 RAG 片段拼上下文，再让 Doubao LLM 生成 JSON；
        #    若模型请求外部天气/路线，会通过 tool_registry 调用相应工具。
        plan_result = plan_itinerary(preferences, retriever, tool_registry)
        # 4) 调用 Critic：对 Planner 产物做时间/预算/天气等复核，可在 tips 中写出改动原因。
        reviewed = critique_and_fix(plan_result["plan"], preferences)
        # 5) 将最终行程、触发过的工具记录和 RAG 片段一起回传给前端，方便可视化引用。
        return {
            "plan": reviewed,
            "tools": plan_result.get("tool_calls", []),
            "contexts": plan_result.get("contexts", []),
        }
    except Exception as exc:
        logger.exception("生成行程失败: %s", exc)
        raise HTTPException(status_code=500, detail=f"行程规划失败：{exc}")
    finally:
        retriever.close()


__all__ = ["app"]
