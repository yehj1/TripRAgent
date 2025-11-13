"""高德地理编码与路线工具，含降级策略。

[TEACH] Route 工具为 Planner/自动补全提供“真实路线时间/距离”：
- `geo.geocode`：将自然语言地点变成经纬度；
- `route.plan`：根据模式（drive/walk/transit）返回 duration/steps；
- 无 Key 时 fallback 到 mock，保证课堂演示不断链。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Tuple

import requests

from travel_agent.config import get_settings
from travel_agent.tools.registry import Tool, ToolError, tool_registry

logger = logging.getLogger(__name__)


def _request_json(url: str, params: Dict[str, Any], timeout: int, retries: int = 1) -> Dict[str, Any]:
    """通用 GET 请求封装，含指数退避重试。

    [TEACH] 与 POI/天气工具保持一致的重试模式，可提示学生抽象为共用基类。
    """

    delay = 1
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                raise ToolError("高德接口触发限流，请稍后重试或减少请求频次。")
            if resp.status_code >= 400:
                raise ToolError(f"请求 {url} 失败，状态码 {resp.status_code}")
            return resp.json()
        except Exception as exc:  # pragma: no cover - 网络
            if attempt == retries:
                raise ToolError(f"请求 {url} 多次失败: {exc}")
            logger.warning("请求 %s 失败，将于 %.1f s 后重试", url, delay)
            time.sleep(delay)
            delay *= 2
    raise ToolError("未知网络错误")


def _parse_lonlat(value: str) -> Tuple[float, float] | None:
    """解析 'lon,lat' 字符串。

    [TEACH] 允许上游直接传坐标，减少重复 geocode 请求，属于“工具层的小优化”。
    """

    if not value:
        return None
    parts = value.split(",")
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def _mock_geocode(query: str) -> Dict[str, Any]:
    """返回固定坐标的 mock 结果。

    [TEACH] mock 统一落在上海市中心，便于课堂解释“为什么结果看起来像上海”。
    """

    data = {
        "lng": 121.4737,
        "lat": 31.2304,
        "formatted_address": f"{query or '上海市中心'}",
        "citycode": "021",
        "source": "mock",
    }
    logger.warning("geo.geocode 使用 mock：%s", data)
    return data


def geo_geocode(args: Dict[str, Any]) -> Dict[str, Any]:
    """调用高德地理编码，将地址转换为坐标。

    [TEACH] 该工具既可被 Planner 直接调用，也被 `_ensure_coords` 间接使用，提醒学员注意
    工具之间的复用（geocode 为 route.plan 服务）。
    """

    settings = get_settings()
    if not settings.amap_key:
        return _mock_geocode(args.get("query", ""))
    params = {
        "address": args.get("query"),
        "key": settings.amap_key,
    }
    if args.get("city"):
        params["city"] = args["city"]
    try:
        data = _request_json(
            "https://restapi.amap.com/v3/geocode/geo",
            params,
            timeout=settings.request_timeout,
        )
        geocodes = data.get("geocodes") or []
        if not geocodes:
            raise ToolError("高德未返回 geocode 结果")
        loc = geocodes[0]
        lng, lat = map(float, loc["location"].split(","))
        return {
            "lng": lng,
            "lat": lat,
            "formatted_address": loc.get("formatted_address"),
            "citycode": loc.get("citycode"),
            "source": "amap",
        }
    except ToolError as exc:
        logger.warning("geo.geocode 调用失败，回退 mock：%s", exc)
        return _mock_geocode(args.get("query", ""))


def _ensure_coords(value: str, settings) -> Tuple[float, float]:
    """若入参不是 lon,lat 则调用地理编码。

    [TEACH] 兼容“自然语言地点”和“经纬度”两种输入，强调工具需要容错能力。
    """

    coords = _parse_lonlat(value)
    if coords:
        return coords
    result = geo_geocode({"query": value})
    return result["lng"], result["lat"]


def _mock_route(mode: str) -> Dict[str, Any]:
    """路线降级数据。

    [TEACH] 预置 drive/walk/transit 的典型时长，课堂可讨论如何根据城市动态调整。
    """

    defaults = {
        "drive": (18.0, 12.0),
        "walk": (35.0, 2.1),
        "transit": (28.0, 8.0),
    }
    duration, distance = defaults.get(mode, (20.0, 5.0))
    data = {
        "duration_min": duration,
        "distance_km": distance,
        "steps": ["从起点出发", "沿主要道路行驶", "抵达目的地"],
        "note": "数据来源: Mock · 坐标系 GCJ-02",
    }
    logger.warning("route.%s 使用 mock：%s", mode, data)
    return data


def _extract_steps(path: Dict[str, Any]) -> list[str]:
    """[TEACH] 抽取高德 steps instruction，若缺失则提示在客户端查看。"""

    steps = []
    for step in path.get("steps", []):
        instruction = step.get("instruction")
        if instruction:
            steps.append(instruction)
    return steps or ["请参考高德地图客户端查看详细路径"]


def route_plan(args: Dict[str, Any]) -> Dict[str, Any]:
    """驾车/步行/公交路线规划。

    [TEACH] `mode` 控制不同 API 地址；公交模式需 city/adcode，可借此讲“运营商限制”。
    """

    settings = get_settings()
    if not settings.amap_key:
        return _mock_route(args.get("mode", "drive"))

    origin = args.get("origin")
    dest = args.get("dest")
    mode = args.get("mode")
    city = args.get("city")

    if mode == "transit" and not city:
        raise ToolError("公交模式需提供 city 或 citycode")

    timeout = settings.request_timeout
    o_lng, o_lat = _ensure_coords(origin, settings)
    d_lng, d_lat = _ensure_coords(dest, settings)

    base_params = {"origin": f"{o_lng},{o_lat}", "destination": f"{d_lng},{d_lat}", "key": settings.amap_key}

    url_map = {
        "drive": "https://restapi.amap.com/v3/direction/driving",
        "walk": "https://restapi.amap.com/v3/direction/walking",
        "transit": "https://restapi.amap.com/v3/direction/transit/integrated",
    }
    url = url_map.get(mode)
    if not url:
        raise ToolError("mode 仅支持 drive/walk/transit")

    params = dict(base_params)
    if mode == "transit":
        params["city"] = city
    try:
        data = _request_json(url, params, timeout=timeout)
        route = data.get("route") or {}
        paths = route.get("paths") or route.get("transits")
        if not paths:
            raise ToolError("高德返回为空，请检查坐标或模式是否支持")
        path0 = paths[0]
        distance = float(path0.get("distance", 0)) / 1000
        duration = float(path0.get("duration", 0)) / 60
        steps = _extract_steps(path0)
        return {
            "duration_min": round(duration, 1),
            "distance_km": round(distance, 2),
            "steps": steps,
            "note": "数据来源: 高德 · 坐标系 GCJ-02",
        }
    except ToolError as exc:
        logger.warning("route.plan 调用失败，回退 mock：%s", exc)
        return _mock_route(mode)


tool_registry.register(
    Tool(
        name="geo.geocode",
        description="高德地理编码",
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "city": {"type": "string"},
                "exact": {"type": "boolean", "default": True},
            },
            "required": ["query"],
        },
        handler=geo_geocode,
    )
)

tool_registry.register(
    Tool(
        name="route.plan",
        description="高德路线规划",
        schema={
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "dest": {"type": "string"},
                "mode": {"type": "string", "enum": ["drive", "walk", "transit"]},
                "city": {"type": "string"},
            },
            "required": ["origin", "dest", "mode"],
        },
        handler=route_plan,
    )
)


__all__ = ["geo_geocode", "route_plan"]
