"""CLI 入口，提供行程规划命令。

[TEACH] 该脚本展示“Agent 服务既可 Web 化也可 CLI 化”：同一 `plan_itinerary`
流水线在这里以命令行形式复用，方便教学/调试/离线演示。
"""
from __future__ import annotations

import json
import logging
from typing import List

import typer
from rich.console import Console

from travel_agent.llm.critic import critique_and_fix
from travel_agent.llm.planner import plan_itinerary
from travel_agent.rag.retriever import RagRetriever
from travel_agent.tools import fx, route, weather  # noqa: F401
from travel_agent.tools.registry import tool_registry

app = typer.Typer(help="Travel Agent CLI")
console = Console()
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def render_markdown(plan_json: dict) -> str:
    """将 JSON 行程转为 Markdown 方便阅读。

    [TEACH] Markdown 渲染非系统核心逻辑，但可用于讲解“结构化 plan 如何转成多种视图”。
    """

    lines: List[str] = ["# 行程规划\n"]
    for day in plan_json.get("days", []):
        lines.append(f"## {day.get('date')} · {day.get('city')}")
        for slot in day.get("slots", []):
            lines.append(
                f"- **{slot.get('time_range')}** {slot.get('activity')} (@{slot.get('poi')})\n  理由: {slot.get('reason')} | 风险: {slot.get('risk')} | 备选: {slot.get('alt')}"
            )
    budget = plan_json.get("budget_summary", {})
    lines.append(
        f"\n**预算**: {budget.get('currency', 'CNY')} {budget.get('approx_total', 0)} - {budget.get('notes', '')}"
    )
    if plan_json.get("tips"):
        lines.append("\n**Tips**:")
        for tip in plan_json["tips"]:
            lines.append(f"- {tip}")
    return "\n".join(lines)


@app.command()
def plan(
    city: str = typer.Option(..., help="城市"),
    days: int = typer.Option(3, help="天数"),
    month: str = typer.Option("04", help="月份，两位字符串"),
    budget: int = typer.Option(4000, help="预算 CNY"),
    pace: str = typer.Option("relaxed", help="节奏"),
    interests: List[str] = typer.Argument([], help="兴趣列表"),
) -> None:
    """命令行行程规划。

    [TEACH] CLI 执行的步骤与 FastAPI 一致：构造 preferences → RagRetriever → Planner → Critic。
    在教学中可演示如何将 `preferences` 参数换成 YAML/JSON，以展示可编排性。
    """

    preferences = {
        "city": city,
        "days": days,
        "month": month,
        "budget": budget,
        "pace": pace,
        "interests": interests,
    }
    retriever = RagRetriever()
    try:
        plan_result = plan_itinerary(preferences, retriever, tool_registry)
        reviewed = critique_and_fix(plan_result["plan"], preferences)
        console.print(render_markdown(reviewed))
        console.print("\n[bold]工具调用[/bold]", json.dumps(plan_result.get("tool_calls", []), ensure_ascii=False, indent=2))
    finally:
        retriever.close()


if __name__ == "__main__":  # pragma: no cover
    app()
