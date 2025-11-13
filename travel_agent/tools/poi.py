"""基于高德地点搜索的酒店/餐饮工具，带 mock 降级。

[TEACH] 该模块是 MCP 工具示例：Planner/后处理会通过 tool_registry 调用
`poi.search_hotels`/`poi.search_restaurants`，补全住宿和餐饮候选，教学时可强调：
- 外部 API = 高德，`_request_json` 内置指数退避；
- `_format_poi` 统一输出 schema，方便前端展示人均价格；
- `_mock_poi` 使无 Key 也能跑通流程。
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, Dict, List

import requests

from travel_agent.config import get_settings
from travel_agent.tools.registry import Tool, ToolError, tool_registry

logger = logging.getLogger(__name__)

_POI_ENDPOINT = "https://restapi.amap.com/v3/place/text"
_PRICE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")


def _request_json(url: str, params: Dict[str, Any], timeout: int, retries: int = 1) -> Dict[str, Any]:
    """通用 GET 请求，含简单重试。

    [TEACH] requests.get + 指数退避，演示“工具层自己做熔断/限流处理，避免污染 LLM 逻辑”。
    """

    delay = 1
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429:
                raise ToolError("高德接口限流，请稍后重试。")
            if resp.status_code >= 400:
                raise ToolError(f"请求 {url} 失败，状态码 {resp.status_code}")
            return resp.json()
        except Exception as exc:  # pragma: no cover - 网络
            if attempt == retries:
                raise ToolError(f"请求 {url} 多次失败: {exc}")
            logger.warning("POI 请求失败，将在 %.1f s 后重试：%s", delay, exc)
            time.sleep(delay)
            delay *= 2
    raise ToolError("未知网络错误")


def _normalize_price(value: Any) -> float | str | None:
    """将高德返回的人均消费字段转换为 float，若无法解析则返回原字符串。

    [TEACH] 高德 `biz_ext.cost` 可能返回字符串（含符号/单位），因此这里兼容 float/str，
    教学点：工具应输出“约束 schema”，前端才能稳定展示。
    """

    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        cleaned = cleaned.replace(",", "")
        # 处理前缀货币符号，若余下文本无数字则直接返回。
        stripped = cleaned.lstrip("¥￥")
        match = _PRICE_PATTERN.search(stripped)
        if match:
            try:
                return float(match.group(1))
            except ValueError:  # pragma: no cover - 理论上不会命中
                return cleaned
        return cleaned
    return None


def _extract_avg_price(poi: Dict[str, Any]) -> float | str | None:
    """尝试从 biz_ext 或顶层 price 字段解析人均消费。

    [TEACH] biz_ext 可能是字符串 JSON，需手动 `json.loads`；示范如何和第三方 API 打交道。
    """

    raw_biz_ext = poi.get("biz_ext")
    biz_ext = raw_biz_ext
    if isinstance(raw_biz_ext, str):
        try:
            biz_ext = json.loads(raw_biz_ext)
        except json.JSONDecodeError:
            biz_ext = None
    if not isinstance(biz_ext, dict):
        biz_ext = None
    cost = None
    if biz_ext:
        cost = biz_ext.get("cost") or biz_ext.get("avg_price")
    if cost is None:
        cost = poi.get("avg_price") or poi.get("price")
    return _normalize_price(cost)


def _format_poi(poi: Dict[str, Any]) -> Dict[str, Any]:
    location = poi.get("location", "")
    lng, lat = None, None
    if "," in location:
        try:
            lng_str, lat_str = location.split(",", 1)
            lng = float(lng_str)
            lat = float(lat_str)
        except (ValueError, TypeError):
            pass
    return {
        "name": poi.get("name"),
        "address": poi.get("address"),
        "tel": poi.get("tel"),
        "type": poi.get("type"),
        "lng": lng,
        "lat": lat,
        "source": "amap",
        "avg_price": _extract_avg_price(poi),
    }
    # [TEACH] 输出 schema 在工具/前端之间形成契约，教学中可让学员扩展更多字段（如评分）。


def _search_poi(city: str, keyword: str | None, types: str, limit: int) -> List[Dict[str, Any]]:
    settings = get_settings()
    if not settings.amap_key:
        raise ToolError("未配置 AMAP_KEY")
    params = {
        "key": settings.amap_key,
        "city": city,
        "citylimit": "true",
        "types": types,
        "offset": min(max(limit, 1), 10),
        "page": 1,
        "extensions": "base",
    }
    if keyword:
        params["keywords"] = keyword
    data = _request_json(_POI_ENDPOINT, params, timeout=settings.request_timeout, retries=2)
    pois = data.get("pois") or []
    if not pois:
        raise ToolError("高德未返回 POI 结果")
    return [_format_poi(item) for item in pois[:limit]]


def _mock_poi(city: str, category: str, limit: int) -> List[Dict[str, Any]]:
    samples = {
        "hotel": [
            {
                "name": f"{city}璞丽精选酒店",
                "address": f"{city}中心商圈",
                "tel": "021-000000",
                "source": "mock",
                "avg_price": 980,
            },
            {
                "name": f"{city}外滩河景酒店",
                "address": f"{city}黄浦江滨江大道",
                "tel": "021-000001",
                "source": "mock",
                "avg_price": 780,
            },
            {
                "name": f"{city}精品民宿",
                "address": f"{city}历史风貌区",
                "tel": "021-000002",
                "source": "mock",
                "avg_price": 520,
            },
        ],
        "food": [
            {
                "name": f"{city}老字号本帮菜",
                "address": f"{city}城隍庙附近",
                "tel": "021-100000",
                "source": "mock",
                "avg_price": 120,
            },
            {
                "name": f"{city}创意餐酒吧",
                "address": f"{city}艺术园区",
                "tel": "021-100001",
                "source": "mock",
                "avg_price": 180,
            },
            {
                "name": f"{city}咖啡烘焙店",
                "address": f"{city}安福路",
                "tel": "021-100002",
                "source": "mock",
                "avg_price": 68,
            },
        ],
    }
    pool = samples[category]
    random.shuffle(pool)
    return pool[:limit]


def poi_search_hotels(args: Dict[str, Any]) -> List[Dict[str, Any]]:
    """查询城市酒店列表。

    [TEACH] MCP 工具的典型签名：
    - 入参 `args` 来自 LLM/auto-enrich；
    - 抛出 ToolError 由调用方捕获；
    - 结果列表用于渲染/进一步推理。
    """

    city = args.get("city")
    if not city:
        raise ToolError("city 为必填参数")
    keyword = args.get("keyword")
    limit = int(args.get("limit", 3))
    try:
        return _search_poi(city, keyword, "住宿服务;宾馆酒店;度假村", limit)
    except ToolError as exc:
        logger.warning("poi.search_hotels 降级为 mock：%s", exc)
        return _mock_poi(city, "hotel", limit)


def poi_search_food(args: Dict[str, Any]) -> List[Dict[str, Any]]:
    """查询城市餐饮推荐。

    [TEACH] `keyword`/`cuisine` 优先级演示“LLM 可提出意图，人类策略可再兜底”。
    """

    city = args.get("city")
    if not city:
        raise ToolError("city 为必填参数")
    keyword = args.get("keyword")
    limit = int(args.get("limit", 3))
    types = "餐饮服务;中餐厅;地方菜" if not args.get("cuisine") else "餐饮服务"
    try:
        pois = _search_poi(city, keyword or args.get("cuisine"), types, limit)
        return pois
    except ToolError as exc:
        logger.warning("poi.search_restaurants 降级为 mock：%s", exc)
        return _mock_poi(city, "food", limit)


tool_registry.register(
    Tool(
        name="poi.search_hotels",
        description="基于高德的酒店搜索",
        schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "keyword": {"type": "string"},
                "limit": {"type": "integer", "default": 3},
            },
            "required": ["city"],
        },
        handler=poi_search_hotels,
    )
)


tool_registry.register(
    Tool(
        name="poi.search_restaurants",
        description="基于高德的餐饮搜索",
        schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "keyword": {"type": "string"},
                "cuisine": {"type": "string"},
                "limit": {"type": "integer", "default": 3},
            },
            "required": ["city"],
        },
        handler=poi_search_food,
    )
)


__all__ = ["poi_search_hotels", "poi_search_food"]
