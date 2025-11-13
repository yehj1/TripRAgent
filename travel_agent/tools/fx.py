"""示例汇率工具：通过本地表模拟查询，方便演示。

[TEACH] FX 工具用于展示“Agent 也能处理非 GPT 任务”——Planner 可在预算说明中引用
`fx.convert` 结果；虽然这里是静态表，但非常适合教学扩展为实时汇率 API。
"""
from __future__ import annotations

import logging
from typing import Dict

from travel_agent.tools.registry import Tool, tool_registry

logger = logging.getLogger(__name__)

FAKE_RATES = {
    ("CNY", "USD"): 0.14,
    ("USD", "CNY"): 7.1,
    ("CNY", "JPY"): 20.0,
    ("JPY", "CNY"): 0.05,
}


def fx_convert(args: Dict[str, float | str]) -> Dict[str, float | str]:
    """根据固定表进行币种换算，便于离线演示。

    [TEACH] 设计思路：
    - 强制 upper()，提醒学生规范化输入；
    - 默认 rate=1 代表“未知汇率”，提示可在工具层做容错；
    - 返回结构含原币/目标币/汇率/换算额，方便 LLM 在预算里引用。
    """

    amount = float(args.get("amount", 0))
    src = args.get("from_currency", "CNY").upper()
    dst = args.get("to_currency", "CNY").upper()
    rate = FAKE_RATES.get((src, dst), 1.0)
    converted = round(amount * rate, 2)
    logger.info("汇率工具: %s->%s 使用汇率 %.4f", src, dst, rate)
    return {"amount": amount, "from": src, "to": dst, "rate": rate, "converted": converted}


tool_registry.register(
    Tool(
        name="fx.convert",
        description="示例汇率换算",
        schema={
            "type": "object",
            "properties": {
                "amount": {"type": "number"},
                "from_currency": {"type": "string"},
                "to_currency": {"type": "string"},
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
        handler=fx_convert,
    )
)


__all__ = ["fx_convert"]
