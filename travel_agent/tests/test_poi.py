"""针对 POI 工具的轻量级单元测试。"""
from __future__ import annotations

from travel_agent.tools.poi import _format_poi


def _build_poi(**overrides):
    base = {
        "name": "示例地点",
        "address": "示例地址",
        "tel": "000-0000",
        "type": "测试",
        "location": "121.5,31.2",
    }
    base.update(overrides)
    return base


def test_format_poi_extracts_avg_price_from_biz_ext_dict():
    poi = _build_poi(biz_ext={"cost": "128"})
    formatted = _format_poi(poi)
    assert formatted["avg_price"] == 128.0


def test_format_poi_handles_biz_ext_string_with_currency_symbol():
    poi = _build_poi(biz_ext='{"cost":"￥88.5"}')
    formatted = _format_poi(poi)
    assert formatted["avg_price"] == 88.5


def test_format_poi_falls_back_to_price_field():
    poi = _build_poi(price="人均150元")
    formatted = _format_poi(poi)
    assert formatted["avg_price"] == 150.0
