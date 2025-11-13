"""全局配置模块，负责加载 .env 并暴露常用路径/连接串。

[TEACH] 本模块是所有 Agent 组件的“单一事实来源”，Planner/RAG/工具统一从此处获取
API Key、LLM 模型名与数据库连接串，避免在业务代码散落硬编码，便于在教学中强调
“配置解耦”。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AnyUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = BASE_DIR.parent
DATA_DIR: Path = BASE_DIR / "data"
EMBEDDING_DIR: Path = BASE_DIR / "embeddings"
PROMPTS_DIR: Path = BASE_DIR / "prompts"


class Settings(BaseSettings):
    """加载项目级配置，所有字段均带中文注释，方便查阅。

    [TEACH] Settings 通过 Pydantic 校验环境变量，可示范“配置即数据模型”的思路：
    - LLM/RAG/工具的 Key 在此集中声明，Agent 逻辑中仅调用 get_settings()
    - `pg_dsn` 属性演示如何派生连接串并注入 SSL 策略
    - model_config 指向项目根下的 `.env`，教学中可提醒学员分辨默认值 vs 生产配置
    """

    volcengine_api_key: str | None = Field(default=None, alias="VOLCENGINE_API_KEY", description="火山引擎 API Key")
    volcengine_base_url: AnyUrl = Field(
        default="https://ark.cn-beijing.volces.com/api/v3",
        alias="VOLCENGINE_BASE_URL",
        description="火山引擎 OpenAI 兼容网关地址",
    )
    llm_model: str = Field(default="doubao-pro-4k", alias="LLM_MODEL", description="默认 LLM 模型名称")

    qweather_key: str | None = Field(default=None, alias="QWEATHER_KEY", description="和风天气 Key")
    amap_key: str | None = Field(default=None, alias="AMAP_KEY", description="高德地图 Key")
    request_timeout: int = Field(default=8, alias="REQUEST_TIMEOUT", description="HTTP 请求超时时间（秒）")

    embedding_model: str = Field(default="BAAI/bge-small-zh", alias="EMBEDDING_MODEL", description="句向量模型")

    pg_host: str = Field(default="127.0.0.1", alias="PG_HOST", description="PostgreSQL 主机")
    pg_port: int = Field(default=5432, alias="PG_PORT", description="PostgreSQL 端口")
    pg_db: str = Field(default="travel_agent", alias="PG_DB", description="数据库名")
    pg_user: str = Field(default="postgres", alias="PG_USER", description="数据库用户")
    pg_password: str = Field(default="postgres", alias="PG_PASSWORD", description="数据库密码")
    pg_use_ssl: bool = Field(default=False, alias="PG_USE_SSL", description="是否启用 SSL 连接")

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def pg_dsn(self) -> str:
        """构造 PostgreSQL 连接串，支持可选 SSL。

        [TEACH] RAG 检索依赖 pgvector 表，因此这里强调 SSL 开关是为了兼容云数据库
        与本地 docker，在讲解部署架构时可引导学生思考“配置即控制平面”。
        """

        ssl_mode = "require" if self.pg_use_ssl else "disable"
        return (
            f"postgresql://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_db}?sslmode={ssl_mode}"
        )


@lru_cache
def get_settings() -> Settings:
    """避免重复读取 .env，提供单例配置。

    [TEACH] 通过 lru_cache 伪装成简易依赖注入容器，提醒读者：
    - Settings 是进程级单例，可在工具、LLM 客户端、RAG 等模块复用
    - 单测可通过 monkeypatch 环境变量后重新导入来注入配置
    """

    return Settings()


__all__ = [
    "Settings",
    "get_settings",
    "BASE_DIR",
    "PROJECT_ROOT",
    "DATA_DIR",
    "EMBEDDING_DIR",
    "PROMPTS_DIR",
]
