# Travel Agent 智能体

基于 PostgreSQL + pgvector 的 RAG，以及面向火山引擎（Volcengine / Doubao / Ark OpenAI 兼容网关）的 LLM 能力，结合和风天气、高德地图等 MCP 风格工具，提供一套具备 mock 降级能力的旅行攻略生成智能体。即使在没有外网或没有 API Key 的环境中，也能通过本地示例数据和降级策略完成端到端行程规划。

## 架构概览
```
用户请求 → Planner LLM → RAG（PostgreSQL + pgvector）
                           ↓
                        工具层（天气 / 路线 / 汇率）
                           ↓
                       Critic LLM → 最终行程 JSON
```

## 目录结构
```
travel_agent/
  app.py                # FastAPI 入口
  main.py               # Typer CLI
  config.py             # Pydantic Settings
  prompts/              # 系统提示词（Planner/Critic）
  rag/
    index_builder.py    # 构建向量索引
    retriever.py        # Postgres + pgvector 检索
  tools/
    registry.py         # MCP 风格注册表
    weather.py          # 和风天气 + 高德定位
    route.py            # 高德地理编码与路线
    fx.py               # 汇率示例工具
  llm/
    client.py           # 火山引擎 OpenAI 兼容客户端
    planner.py          # Planner 逻辑
    critic.py           # Critic 逻辑
  data/                 # 示例攻略数据
  db/
    init.sql            # pgvector 初始化脚本
  embeddings/           # 占位目录（不直接写入）
  tests/
    smoke_test.py       # 冒烟测试
requirements.txt
README.md
.env.example
```

## 环境准备
- Python 3.10+
- 建议：`python -m venv .venv && source .venv/bin/activate`
- 操作系统需可访问 PostgreSQL 与火山引擎网关

## 数据库准备（PostgreSQL 14+）
1. 创建数据库 `travel_agent`
2. 进入数据库执行 `CREATE EXTENSION IF NOT EXISTS vector;`
3. 运行 `db/init.sql` 创建表结构与索引：
   ```bash
   psql -h <host> -U <user> -d travel_agent -f travel_agent/db/init.sql
   ```
4. `.env` 中填写 `PG_HOST/PG_PORT/PG_DB/PG_USER/PG_PASSWORD` 等信息；如需 SSL，可将 `PG_USE_SSL` 设为 `true`

## 安装依赖
```bash
pip install -r requirements.txt
```

## 环境变量
- 将 `.env.example` 复制为 `.env`，根据需要填写：火山引擎 API Key、模型名称、和风、高德 Key、PostgreSQL 连接等。
- 项目使用 `pydantic-settings` 加载配置，缺失关键字段会抛出中文提示。

## 构建向量索引
```bash
python -m travel_agent.rag.index_builder --data ./travel_agent/data
```
- 读取 data 目录中的 md/txt，切片并写入 PostgreSQL（pgvector）。
- 检查 pgvector 是否安装、表结构是否匹配；若维度不一致会提示调整 `db/init.sql`。

## 运行 FastAPI 服务
```bash
uvicorn travel_agent.app:app --reload
```

### curl 示例
```bash
curl -X POST http://127.0.0.1:8000/plan \
  -H "Content-Type: application/json" \
  -d '{
    "city": "上海",
    "days": 3,
    "month": "04",
    "budget": 4000,
    "pace": "relaxed",
    "interests": ["美食", "博物馆"]
  }'
```

## 命令行运行
```bash
python -m travel_agent.main plan --city 上海 --days 3 --month 04 --budget 4000 --pace relaxed --interests 美食 城市景观
```

## Web 调试页面
- 项目根目录新增 `web/index.html`，可直接用浏览器打开（或 `python -m http.server` 托管）
- 确保后端 `uvicorn travel_agent.app:app --reload` 正在本地运行，表单默认指向 `http://127.0.0.1:8000`
- 在页面中填写城市、天数、预算等参数，点击“生成行程”即可将响应 JSON 展示在界面上，旁侧日志区域会输出请求状态

## 常见问题
1. **模型下载缓慢**：sentence-transformers 首次加载可能较慢，可提前离线下载模型或设置 HF 镜像。
2. **无 Key 运行**：LLM、天气、路线工具都带 mock 降级，确保无外网时流程仍可演示。
3. **PostgreSQL 连接失败**：检查 `.env` 配置、网络连通性、pg_hba.conf；必要时开启 `PG_USE_SSL`。
4. **pgvector 未安装**：`ERROR: type "vector" does not exist`，在数据库执行 `CREATE EXTENSION vector;`。
5. **索引构建报错维度不匹配**：根据 log 提示，调整 `travel_agent/db/init.sql` 中 `VECTOR(<dim>)` 数值后重新执行。
6. **API/工具限流**：出现 4xx/429 时会自动重试一次，并给出中文错误说明；也会回退到本地 mock。

## 运行步骤速查
1. `python -m venv .venv && source .venv/bin/activate` —— 创建并激活虚拟环境，隔离依赖，避免污染系统 Python。
2. `pip install -r requirements.txt` —— 安装项目运行所需的 FastAPI、pgvector、sentence-transformers 等依赖。
3. `cp .env.example .env` —— 生成本地配置文件并填写数据库/火山引擎/和风/高德 Key（若暂时无 Key，可留空触发 mock）。
4. 创建数据库并执行 `travel_agent/db/init.sql` —— 在 PostgreSQL 中启用 pgvector 扩展并创建 `travel_embeddings` 表+HNSW 索引。
5. `python -m travel_agent.rag.index_builder --data ./travel_agent/data` —— 读取示例攻略、编码成向量并写入数据库，为 RAG 检索准备语料。
6. `uvicorn travel_agent.app:app --reload` —— 启动 FastAPI 服务，暴露 POST `/plan` 行程接口，供 curl 前端调用。
7. 使用 curl 或 Web 调试页面 POST `/plan` —— 验证接口是否能返回 JSON 行程（无 Key 时走 mock 流程）。
8. 或运行 `python -m travel_agent.main plan ...` —— 通过 Typer CLI 体验相同行程规划逻辑，并查看 Markdown 渲染结果。
