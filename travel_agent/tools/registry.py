"""简易 MCP 风格工具注册与调度。

[TEACH] 此模块模拟 OpenAI MCP（Model Context Protocol）理念：
- Tool 定义 = name + schema + handler；
- ToolRegistry = in-process dispatcher；
- Planner/后处理通过 registry.invoke() 脱离具体实现，形成“工具即插件”架构。
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)


class ToolError(RuntimeError):
    """工具调用过程中抛出的自定义异常。

    [TEACH] 统一异常类型便于 Planner 捕获后返回 `{"error": ...}`，也是 MCP 常见约定。
    """


@dataclass
class Tool:
    """描述单个工具的元数据与处理函数。

    [TEACH] schema 字段采用 JSON Schema 子集，可在课堂中延展校验/自描述 UI。
    """

    name: str
    schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any]], Any]
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    """集中管理工具注册、列举与调用。

    [TEACH] 可将本类视为“内存版 Service Locator”，配合日志帮助追踪 Agent 工具调用全链路。
    """

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """注册工具，名称重复时覆盖并给出警告。

        [TEACH] 注册通常在模块 import 时自动发生——演示“模块即插件”的惯用技巧。
        """

        if tool.name in self._tools:
            logger.warning("工具 %s 已存在，将覆盖旧定义", tool.name)
        self._tools[tool.name] = tool
        logger.info("已注册工具：%s", tool.name)

    def list_tools(self) -> List[str]:
        """返回当前可用工具名称列表。

        [TEACH] Planner 用它判断是否启用天气/路线增强，可提醒学生保持工具发现的幂等性。
        """

        return sorted(self._tools.keys())

    def invoke(self, name: str, args: Dict[str, Any]) -> Any:
        """执行工具调用并记录耗时。

        [TEACH] 这里加入基本 Schema 校验 + 耗时日志，是教学中强调“可观测性”的好例子。
        """

        if name not in self._tools:
            raise ToolError(f"工具 {name} 未注册，请检查名称是否正确。")
        tool = self._tools[name]
        self._validate_args(tool.schema, args)
        start = time.time()
        logger.info("调用工具 %s，入参=%s", name, json.dumps(args, ensure_ascii=False))
        try:
            return tool.handler(args)
        finally:
            duration = (time.time() - start) * 1000
            logger.info("工具 %s 执行耗时 %.1f ms", name, duration)

    def _validate_args(self, schema: Dict[str, Any], args: Dict[str, Any]) -> None:
        """基于 JSON Schema 中的 required 项做最小校验。

        [TEACH] 只校验 required，留白扩展空间（如类型校验、默认值），鼓励学员接力完善。
        """

        required = schema.get("required", [])
        missing = [key for key in required if key not in args]
        if missing:
            raise ToolError(f"缺少必要参数: {', '.join(missing)}")


tool_registry = ToolRegistry()


__all__ = ["ToolError", "Tool", "ToolRegistry", "tool_registry"]
