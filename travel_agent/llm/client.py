"""火山引擎 Ark SDK 客户端封装，带 mock 降级。"""
from __future__ import annotations

import json
import logging
import time
from functools import lru_cache
from typing import Any, Dict, Literal, Sequence, TYPE_CHECKING

try:  # pragma: no cover - 导入失败意味着依赖缺失
    from volcenginesdkarkruntime import Ark
except Exception:  # noqa: BLE001 - 捕获 ImportError 及潜在运行时错误
    Ark = None  # type: ignore[assignment]

from travel_agent.config import get_settings

logger = logging.getLogger(__name__)


if TYPE_CHECKING:  # pragma: no cover - 仅供类型提示
    from volcenginesdkarkruntime import Ark as ArkType
else:  # pragma: no cover - 运行时无需
    ArkType = Any


@lru_cache
def _get_client() -> ArkType:
    settings = get_settings()
    if not settings.volcengine_api_key:
        raise RuntimeError("缺少 VOLCENGINE_API_KEY")
    if Ark is None:
        raise RuntimeError("未安装 volcengine-python-sdk[ark]，请按文档安装依赖")
    return Ark(base_url=str(settings.volcengine_base_url), api_key=settings.volcengine_api_key)


def _mock_plan(response_format: Literal["text", "json"]) -> str | Dict:
    plan = {
        "days": [
            {
                "date": "2025-04-12",
                "city": "上海",
                "slots": [
                    {
                        "time_range": "AM",
                        "activity": "漫步外滩并拍摄天际线",
                        "poi": "外滩",
                        "reason": "首次到访必看地标",
                        "risk": "清晨可能有轻雾",
                        "alt": "若下雨改去上海博物馆",
                    }
                ],
            }
        ],
        "budget_summary": {"currency": "CNY", "approx_total": 2000, "notes": "mock 数据仅供演示"},
        "tips": ["请根据实时天气携带雨具"],
        "citations": [1],
    }
    logger.warning("LLM 客户端使用 mock 数据")
    return json.dumps(plan, ensure_ascii=False) if response_format == "text" else plan


def chat(
    messages: Sequence[Dict[str, str]],
    model: str,
    temperature: float = 0.2,
    response_format: Literal["text", "json"] = "text",
    _json_retry: bool = False,
) -> str | Dict:
    """统一的对话接口，自动重试并支持 JSON 输出。"""

    settings = get_settings()
    if not settings.volcengine_api_key:
        return _mock_plan(response_format)

    payload = {
        "model": model or settings.llm_model,
        "messages": list(messages),
        "temperature": temperature,
    }
    if response_format == "json":
        payload["response_format"] = {"type": "json_object"}

    for attempt in range(3):
        try:
            client = _get_client()
            completion = client.chat.completions.create(**payload)
            content = completion.choices[0].message.content or ""
            if response_format == "json":
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    if _json_retry:
                        raise
                    logger.warning("LLM 未返回合法 JSON，追加提示后重试一次")
                    extra_messages = list(messages) + [
                        {
                            "role": "system",
                            "content": "上一次回答未能输出合法 JSON，请仅返回 JSON，勿包含其他文字。",
                        }
                    ]
                    return chat(
                        extra_messages,
                        model=model,
                        temperature=temperature,
                        response_format=response_format,
                        _json_retry=True,
                    )
            return content
        except Exception as exc:  # pragma: no cover - 网络
            logger.warning("LLM 请求失败，尝试重试(%d/2)：%s", attempt + 1, exc)
            time.sleep(1 + attempt)
    logger.error("LLM 请求多次失败，使用 mock")
    return _mock_plan(response_format)


__all__ = ["chat"]
