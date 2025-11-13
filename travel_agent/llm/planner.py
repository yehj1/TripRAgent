"""Planner：协调整个 RAG + 工具循环。

[TEACH] 该模块可作为课堂“行程智能体”范例：
- 输入：用户偏好 dict、RAG 检索器、工具注册表；
- 流程：RAG→LLM→工具→LLM→批注→JSON 输出；
- 输出：结构化 `plan`，内含天级 slots、预算、tips、citations，方便前端/执行器消费。

[TEACH] 建议的 Plan JSON 结构（供教学参考，不改代码）：
{
  "plan":[
    {"step":1,"action":"rag_search","params":{"query":"<city month interests>"}},
    {"step":2,"action":"planner_chat","params":{"model":"doubao"}},
    {"step":3,"action":"tool_call","params":{"name":"weather.get_forecast"}},
    {"step":4,"action":"enrich_and_format"}
  ],
  "retry":{"max_attempts":3,"backoff":"exponential"},
  "timeout_sec":20
}
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List

from travel_agent.config import PROMPTS_DIR, get_settings
from travel_agent.llm.client import chat
from travel_agent.rag.retriever import RagRetriever
from travel_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
TOOL_PATTERN = re.compile(r"__TOOL_CALL__\s*(.*?)\s*__END_TOOL_CALL__", re.S)


def _load_prompt(name: str) -> str:
    """[TEACH] 从 prompts 目录加载系统提示词，保持 Planner/前端对齐。"""

    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


PLANNER_SYSTEM = _load_prompt("planner_system.txt")


def _build_context_snippets(snippets: List[dict]) -> str:
    """[TEACH] 将 RAG 片段压缩成多行文本，控制 token，方便 LLM 消化。"""

    lines = []
    for item in snippets:
        text = item["text"]
        if len(text) > 220:
            text = text[:220] + "..."
        lines.append(f"[{item['rank']}] ({item['source']}) {text}")
    return "\n".join(lines)


def _extract_tool_call(content: str) -> dict | None:
    """[TEACH] 从 LLM 回复中提取 `__TOOL_CALL__` 包裹的 JSON 指令。"""

    match = TOOL_PATTERN.search(content or "")
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        logger.warning("工具调用 JSON 解析失败：%s", exc)
        return None


def _enrich_with_weather_and_routes(
    plan: Dict[str, Any],
    preferences: Dict[str, Any],
    tools: ToolRegistry,
    tool_logs: List[dict],
) -> Dict[str, Any]:
    """根据工具结果补充天气与交通信息。

    [TEACH] Planner 主循环结束后仍需“二次补全”：若 LLM 遗漏天气/酒店/餐饮，这里通过
    registry 直接调用工具，形成 deterministic enrichment pipeline，可作为“LLM+规则”协同案例。
    """

    available = set(tools.list_tools())
    weather_enabled = "weather.get_forecast" in available
    route_enabled = "route.plan" in available
    hotel_enabled = "poi.search_hotels" in available
    food_enabled = "poi.search_restaurants" in available
    # [TEACH] 可在教学中强调“工具可拔插”：tool_registry 控制哪些增强逻辑启用。
    if not (weather_enabled or route_enabled or hotel_enabled or food_enabled):
        return plan

    default_city = preferences.get("city")
    for day in plan.get("days", []):
        city = day.get("city") or default_city
        date = day.get("date")
        if weather_enabled and city and date and "weather" not in day:
            args = {"city": city, "date": date}
            try:
                weather = tools.invoke("weather.get_forecast", args)
                day["weather"] = weather
                tool_logs.append({"tool": "weather.get_forecast", "args": args, "result": weather, "source": "auto_enrich"})
            except Exception as exc:  # pragma: no cover - 网络
                logger.warning("自动天气补充失败：%s", exc)
                tool_logs.append(
                    {"tool": "weather.get_forecast", "args": args, "error": str(exc), "source": "auto_enrich"}
                )

        slots = day.get("slots") or []
        if route_enabled:
            prev_point = city or preferences.get("city")
            for slot in slots:
                if "route_plan" in slot:
                    prev_point = slot.get("poi") or slot.get("activity") or prev_point
                    continue
                dest = slot.get("poi") or slot.get("activity")
                if not dest:
                    continue
                args = {"origin": prev_point or "市中心", "dest": dest, "mode": "transit"}
                if city:
                    args["city"] = city
                try:
                    route = tools.invoke("route.plan", args)
                    slot["route_plan"] = route
                    tool_logs.append({"tool": "route.plan", "args": args, "result": route, "source": "auto_enrich"})
                except Exception as exc:  # pragma: no cover - 网络
                    logger.warning("自动路线规划失败：%s", exc)
                    slot["route_plan"] = {"note": f"路线规划失败：{exc}"}
                    tool_logs.append(
                        {"tool": "route.plan", "args": args, "error": str(exc), "source": "auto_enrich"}
                    )
                prev_point = dest

        if hotel_enabled and city and not day.get("lodging_options"):
            hotel_args = {"city": city, "limit": 3}
            first_slot = slots[0] if slots else None
            if first_slot:
                hotel_args["keyword"] = first_slot.get("poi") or first_slot.get("activity") or city
            try:
                hotels = tools.invoke("poi.search_hotels", hotel_args)
                day["lodging_options"] = hotels
                tool_logs.append(
                    {"tool": "poi.search_hotels", "args": hotel_args, "result": hotels, "source": "auto_enrich"}
                )
            except Exception as exc:  # pragma: no cover - 网络
                logger.warning("自动酒店推荐失败：%s", exc)
                tool_logs.append(
                    {"tool": "poi.search_hotels", "args": hotel_args, "error": str(exc), "source": "auto_enrich"}
                )

        if food_enabled and city:
            for slot in slots:
                if slot.get("dining_options"):
                    continue
                keyword = slot.get("poi") or slot.get("activity")
                food_args = {"city": city, "limit": 2}
                if keyword:
                    food_args["keyword"] = keyword
                try:
                    foods = tools.invoke("poi.search_restaurants", food_args)
                    slot["dining_options"] = foods
                    tool_logs.append(
                        {
                            "tool": "poi.search_restaurants",
                            "args": food_args,
                            "result": foods,
                            "source": "auto_enrich",
                        }
                    )
                except Exception as exc:  # pragma: no cover - 网络
                    logger.warning("自动餐饮推荐失败：%s", exc)
                    tool_logs.append(
                        {
                            "tool": "poi.search_restaurants",
                            "args": food_args,
                            "error": str(exc),
                            "source": "auto_enrich",
                        }
                    )
    return plan


def plan_itinerary(
    preferences: Dict[str, Any],
    retriever: RagRetriever,
    tools: ToolRegistry,
    model: str | None = None,
) -> Dict[str, Any]:
    """调用 Planner LLM，必要时循环工具请求，最终返回 JSON 方案。

    [TEACH] 核心教学流程：
    1. `retriever.search` 基于 city/month/interests 建 query；
    2. LLM 多轮对话，每当输出 `__TOOL_CALL__` 就转而执行真实工具；
    3. 末尾再发 system 指令“只输出 JSON”，防止自然语言污染；
    4. `_enrich_with_weather_and_routes` 补齐 deterministic 信息，然后返回给 API。
    """

    settings = get_settings()
    query_parts = [preferences.get("city", ""), preferences.get("month", ""), " ".join(preferences.get("interests", []))]
    query = " ".join(filter(None, query_parts)) or "旅行攻略"
    contexts = retriever.search(query, top_k=6)
    # [TEACH] top_k 取 6：平衡 token 与多样性，可在实验课让学生调参观察 LLM 质量变化。
    context_text = _build_context_snippets(contexts)

    user_payload = {
        "role": "user",
        "content": (
            "请依据以下偏好制定行程：\n"
            f"偏好: {json.dumps(preferences, ensure_ascii=False)}\n"
            "检索片段：\n"
            f"{context_text}"
        ),
    }

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        user_payload,
    ]
    tool_logs: List[dict] = []

    for _ in range(3):
        assistant_reply = chat(messages, model=model or settings.llm_model, response_format="text")
        if isinstance(assistant_reply, dict):
            # mock 情况下已返回 JSON
            plan = assistant_reply
            break
        messages.append({"role": "assistant", "content": assistant_reply})
        tool_call = _extract_tool_call(assistant_reply)
        if not tool_call:
            break
        tool_name = tool_call.get("tool")
        args = tool_call.get("args", {})
        try:
            result = tools.invoke(tool_name, args)
        except Exception as exc:
            result = {"error": str(exc)}
        # [TEACH] 记录 tool_logs 以便前端展示“Agent 决策轨迹”，强化可观测性。
        tool_logs.append({"tool": tool_name, "args": args, "result": result})
        tool_message = {
            "role": "user",
            "content": f"工具 {tool_name} 返回：{json.dumps(result, ensure_ascii=False)}",
        }
        messages.append(tool_message)
    else:
        logger.warning("工具调用循环达到上限，强制结束")

    final_messages = messages + [
        {
            "role": "system",
            "content": "请基于以上交流，仅输出符合 schema 的 JSON。",
        }
    ]
    final_plan = chat(final_messages, model=model or settings.llm_model, response_format="json")
    if isinstance(final_plan, str):
        logger.warning("Planner 原始返回（字符串）: %s", final_plan)
        try:
            final_plan = json.loads(final_plan)
        except json.JSONDecodeError:
            logger.error("Planner 仍未返回合法 JSON，使用空模板")
            final_plan = {"days": [], "budget_summary": {}, "tips": [], "citations": []}

    enriched_plan = _enrich_with_weather_and_routes(final_plan, preferences, tools, tool_logs)
    return {"plan": enriched_plan, "tool_calls": tool_logs, "contexts": contexts}


__all__ = ["plan_itinerary"]
