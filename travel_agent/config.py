"""全局配置模块，负责加载 .env 并暴露常用路径/连接串。"""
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
    """加载项目级配置，所有字段均带中文注释，方便查阅。"""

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
        """构造 PostgreSQL 连接串，支持可选 SSL。"""

        ssl_mode = "require" if self.pg_use_ssl else "disable"
        return (
            f"postgresql://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_db}?sslmode={ssl_mode}"
        )


@lru_cache
def get_settings() -> Settings:
    """避免重复读取 .env，提供单例配置。"""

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
