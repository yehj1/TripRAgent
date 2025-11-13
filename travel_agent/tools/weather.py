"""和风天气 + 高德定位的工具实现，带降级逻辑。

[TEACH] 天气工具示范“多数据源协同”：先用高德定位求坐标，再请求和风 7 日预报。
Planner/后处理依赖它补齐每日 `day.weather`，也可在课堂演示如何封装更多 MCP 工具。
"""
from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict

import requests

from travel_agent.config import get_settings
from travel_agent.tools.registry import Tool, ToolError, tool_registry

logger = logging.getLogger(__name__)


def _request_json(url: str, params: Dict[str, Any], timeout: int, retries: int = 1) -> Dict[str, Any]:
    """带简单指数回退的 GET 请求封装。

    [TEACH] 与其他工具统一重试策略，强调“工具层需自带稳健性”。
    """

    backoff = 1
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code >= 400:
                raise ToolError(f"请求 {url} 失败，状态码 {resp.status_code}，请检查 Key 或额度。")
            return resp.json()
        except Exception as exc:  # pragma: no cover - 网络相关
            if attempt == retries:
                raise ToolError(f"请求 {url} 多次失败: {exc}")
            logger.warning("请求 %s 失败，将在 %.1f s 后重试: %s", url, backoff, exc)
            time.sleep(backoff)
            backoff *= 2
    raise ToolError("网络请求失败")


def _resolve_location(city: str, settings) -> tuple[float, float] | None:
    """优先通过高德获取经纬度，失败再走和风城市查询。

    [TEACH] 这是“多供应商兜底”范例，可提示学员在工具层实现优先级链路。
    """

    if settings.amap_key:
        try:
            data = _request_json(
                "https://restapi.amap.com/v3/geocode/geo",
                {"address": city, "key": settings.amap_key},
                timeout=settings.request_timeout,
            )
            if data.get("geocodes"):
                loc = data["geocodes"][0]["location"]
                lng, lat = map(float, loc.split(","))
                return lng, lat
        except ToolError as exc:
            logger.warning("高德地理编码失败，转用和风查询: %s", exc)

    if not settings.qweather_key:
        return None
    data = _request_json(
        "https://geoapi.qweather.com/v2/city/lookup",
        {"location": city, "key": settings.qweather_key},
        timeout=settings.request_timeout,
    )
    if data.get("location"):
        loc = data["location"][0]
        return float(loc["lon"]), float(loc["lat"])
    return None


def _fetch_forecast(lng: float, lat: float, settings) -> Dict[str, Any]:
    """调用和风 7 日预报接口。

    [TEACH] 接口位于和风私有域名，课堂提醒配额/密钥管理的重要性。
    """

    if not settings.qweather_key:
        raise ToolError("未配置 QWEATHER_KEY")
    return _request_json(
        "https://p95u9vvq2y.re.qweatherapi.com/v7/weather/7d",
        {"location": f"{lng},{lat}", "key": settings.qweather_key},
        timeout=settings.request_timeout,
    )


def _mock_response(city: str, date: str) -> Dict[str, Any]:
    """当无外网或无 Key 时返回的示例天气。

    [TEACH] mock 采用随机温度 + 固定建议，确保整套 Agent 在离线教学环境也可运行。
    """

    temps = sorted(random.sample(range(12, 33), 2))
    response = {
        "date": date,
        "city": city,
        "temp_min": float(temps[0]),
        "temp_max": float(temps[1]),
        "rain_prob": 0.2,
        "text_day": "多云转晴",
        "text_night": "微风，夜间略凉",
        "wind": "东南风 3-4 级",
        "advice": "建议携带薄外套与便携雨具，注意早晚温差。",
    }
    logger.warning("weather.get_forecast 使用了 mock 数据：%s", response)
    return response


def weather_get_forecast(args: Dict[str, Any]) -> Dict[str, Any]:
    """根据城市与日期返回天气预报，失败时自动 mock。

    [TEACH] 关键节点：
    1. `_resolve_location` 处理地理名称差异；
    2. `_fetch_forecast` 提供多日数据，再挑选 target date；
    3. 解析 precipitation → rain_prob，给 Planner 提醒；
    4. 任意异常都回退 mock，让 API 保持成功响应。
    """

    settings = get_settings()
    city = args.get("city")
    date = args.get("date")
    try:
        coords = _resolve_location(city, settings)
        if coords is None:
            raise ToolError("无法解析城市经纬度，需提供 AMAP_KEY 或 QWEATHER_KEY。")
        forecast_raw = _fetch_forecast(coords[0], coords[1], settings)
        daily = forecast_raw.get("daily", [])
        target = next((item for item in daily if item.get("fxDate") == date), None)
        if not target and daily:
            target = daily[0]
        if not target:
            raise ToolError("未从和风响应中找到 daily 数据。")
        rain_prob = 1.0 if float(target.get("precip", 0)) > 0 else 0.2
        result = {
            "date": target.get("fxDate", date),
            "city": city,
            "temp_min": float(target.get("tempMin", 0)),
            "temp_max": float(target.get("tempMax", 0)),
            "rain_prob": rain_prob,
            "text_day": target.get("textDay", ""),
            "text_night": target.get("textNight", ""),
            "wind": f"{target.get('windDirDay', '')} {target.get('windScaleDay', '')}级",
            "advice": "出行前注意天气变化，适当增减衣物。",
        }
        return result
    except ToolError as exc:
        logger.warning("天气工具降级为 mock：%s", exc)
    except Exception as exc:  # pragma: no cover - 网络相关
        logger.exception("天气工具异常，启用 mock：%s", exc)
    return _mock_response(city, date)


tool_registry.register(
    Tool(
        name="weather.get_forecast",
        description="获取指定城市某日天气预报",
        schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "date": {"type": "string", "format": "date"},
            },
            "required": ["city", "date"],
        },
        handler=weather_get_forecast,
    )
)


__all__ = ["weather_get_forecast"]
