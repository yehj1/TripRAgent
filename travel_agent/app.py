"""FastAPI 入口，提供 /plan 接口。

[TEACH] 这里是“调度中枢”：
1. Web/CLI 都通过同一个 HTTP API 触发 Planner → Critic 的链路；
2. 导入 `travel_agent.tools.*` 只为注册 MCP 风格工具到 registry，可拿来教学“模块导入即插件激活”；
3. 可在课堂演示如何将 Agent 能力包裹成 SaaS/Serverless API。
"""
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
    """返回内置调试页面或提示说明。

    [TEACH] 入口在教学时可作为“零依赖前端”，演示如何用同一套 Agent 服务驱动
    浏览器端与 API 调试，强调 SPA 只是帮忙展示 plan JSON，本体仍是 /plan。
    """

    if WEB_DIR.exists():
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")
    return "<h1>Travel Agent API</h1><p>POST /plan 以生成行程。</p>"


class PlanRequest(BaseModel):
    """/plan 请求体。

    [TEACH] 该模型与前端参数一一对应，可提示学生遵循“单一 DTO”理念，避免 Planner
    和 Critic 读取未经 Schema 验证的 payload，也便于在测试里复用。
    """

    city: str = Field(..., description="出行城市")
    days: int = Field(..., ge=1, le=14, description="行程天数")
    month: str = Field(..., description="出行月份，两位字符串")
    budget: int = Field(4000, description="预算（CNY）")
    pace: str = Field("relaxed", description="节奏：relaxed/compact")
    interests: list[str] = Field(default_factory=list, description="兴趣列表")


@app.post("/plan")
async def create_plan(payload: PlanRequest) -> Dict[str, Any]:
    """基于 RAG + LLM + 工具生成行程，并经 Critic 审核。

    [TEACH] teach-Flow：
    - 步骤1：RAG `retriever` 用 city/month 召回语料，为 LLM 构建“知识地基”；
    - 步骤2：Planner LLM 可能请求工具（天气/高德路线等），通过 registry 间接解耦；
    - 步骤3：Critic 作为二次审稿人，确保预算/天气一致性，示范多 Agent 协同模式；
    - 步骤4：统一返回 plan+工具日志+检索片段，方便前端定位信息源。
    """

    # [TEACH] 步骤1：将 Pydantic 模型化为 dict，确保键名与 Prompt/工具入参完全一致。
    preferences = payload.model_dump()
    # [TEACH] 步骤2：request-scope 的 RagRetriever，避免跨请求共享连接引出线程安全问题。
    retriever = RagRetriever()
    try:
        # [TEACH] 步骤3：Planner 可能触发工具调用，tool_registry 负责分发/记录。
        plan_result = plan_itinerary(preferences, retriever, tool_registry)
        # [TEACH] 步骤4：Critic 检查时间轴/预算风险，形成“第二层安全网”。
        reviewed = critique_and_fix(plan_result["plan"], preferences)
        # [TEACH] 步骤5：打包 plan+工具轨迹+引用，利于可观测性与教学演示。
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
