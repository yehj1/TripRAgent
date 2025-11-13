"""Critic：复核并修正 Planner 结果。

[TEACH] Critic 是“第二位 Agent”，负责检查 Planner 是否违反预算/天气/安全约束。
设计要点：
1. 读取与 Planner 同源的 prompt（`critic_system.txt`），确保评审标准一致；
2. 输入同时包含 `preferences` 与 `plan`，方便 LLM 对照约束找出问题；
3. 产物重新写回 plan JSON，使终端只消费一份结构化结果。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

from travel_agent.config import PROMPTS_DIR, get_settings
from travel_agent.llm.client import chat

logger = logging.getLogger(__name__)

CRITIC_SYSTEM = (PROMPTS_DIR / "critic_system.txt").read_text(encoding="utf-8")


def critique_and_fix(plan_json: Dict[str, Any], preferences: Dict[str, Any]) -> Dict[str, Any]:
    """调用 Critic LLM，对行程进行审查并返回修正版。

    [TEACH] 流程说明：
    - step1: system prompt 设定“金牌导游”口吻，强调需要指出风险并修正；
    - step2: user turn 携带 plan+preferences JSON，鼓励 LLM 精准对比；
    - step3: 若输出非法 JSON，会 fallback 原 plan，示范“守住下限比完美更重要”。
    """

    settings = get_settings()
    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {
            "role": "user",
            "content": json.dumps({"preferences": preferences, "plan": plan_json}, ensure_ascii=False),
        },
    ]
    # [TEACH] 不追加 tool-calls：Critic 专注于文本审核，教学中可讨论何时需要“工具化审查”。
    response = chat(messages, model=settings.llm_model, response_format="json")
    if isinstance(response, str):
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # [TEACH] 解析失败直接回退，保证 API 一定有可用 plan；可提示学员考虑记录指标。
            logger.error("Critic 返回非法 JSON，直接回退原计划")
            return plan_json
    return response


__all__ = ["critique_and_fix"]
