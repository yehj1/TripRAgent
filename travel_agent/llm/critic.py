"""Critic：复核并修正 Planner 结果。"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

from travel_agent.config import PROMPTS_DIR, get_settings
from travel_agent.llm.client import chat

logger = logging.getLogger(__name__)

CRITIC_SYSTEM = (PROMPTS_DIR / "critic_system.txt").read_text(encoding="utf-8")


def critique_and_fix(plan_json: Dict[str, Any], preferences: Dict[str, Any]) -> Dict[str, Any]:
    """调用 Critic LLM，对行程进行审查并返回修正版。"""

    settings = get_settings()
    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {
            "role": "user",
            "content": json.dumps({"preferences": preferences, "plan": plan_json}, ensure_ascii=False),
        },
    ]
    response = chat(messages, model=settings.llm_model, response_format="json")
    if isinstance(response, str):
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            logger.error("Critic 返回非法 JSON，直接回退原计划")
            return plan_json
    return response


__all__ = ["critique_and_fix"]
