# Travel Agent 架构速览（面向 Java 工程师）

> 站在 Java/Spring 背景的角度，快速理解本项目的角色拆分、调用链与可扩展点。

## 1. 总体蓝图：将 Python 模块映射为熟悉的三层架构

| Java 语境 | 本项目对应模块 | 说明 |
| --- | --- | --- |
| Controller 层 | `travel_agent/app.py`、`travel_agent/main.py` | 类似 Spring MVC 的 `@RestController` + CLI 入口，负责接收 HTTP/命令行请求并发起计划流程 |
| Service 层 | `travel_agent/llm/planner.py`、`travel_agent/llm/critic.py` | Planner/Critic 相当于业务服务：聚合 RAG、工具、LLM 形成行程 JSON；Critic 充当“审核服务” |
| Repository 层 | `travel_agent/rag/retriever.py` + PostgreSQL/pgvector | 类似 MyBatis/JPA：通过向量索引提供知识检索，供 Planner 读取上下文 |
| 外部资源适配器 | `travel_agent/tools/` | 等价于 Java 中的 FeignClient/RestTemplate；工具注册表 `tools/registry.py` 类似 Spring 的 BeanFactory |
| 配置中心 | `travel_agent/config.py` | 相当于 `@ConfigurationProperties`，集中管理 LLM/数据库/工具 Key |

## 2. 核心链路时序

```
客户端 → FastAPI (Controller) → Planner Service
  ├─> RagRetriever (向量检索) 提供语义上下文
  ├─> MCP 工具 (天气/路线/POI/汇率) 作为“外部微服务”
  └─> Critic Service 二次审核
→ JSON 行程 (带工具调用记录与 RAG 引用)
```

与 Java 项目类比：一次 `/plan` 请求 ≈ `@Transactional` 的服务方法——中途可能多次访问“DAO”(RAG)、调远程服务(工具)并做业务补全。

## 3. 文件结构速记（Java 类比）

- `travel_agent/app.py`：FastAPI `app` 即 Spring Boot `Application`，`create_plan` ≈ `@PostMapping`。
- `travel_agent/llm/planner.py`：
  - `_build_context_snippets` = 组装 prompt 的 helper。
  - `plan_itinerary` = 主业务方法，内部循环最多 3 轮工具调用，类似状态机。
- `travel_agent/llm/critic.py`：`critique_and_fix` 类似“规则引擎复核服务”。
- `travel_agent/rag/retriever.py`：构造 SentenceTransformer（相当于 Java 的 embedding service）并连接 PostgreSQL，`search` 方法执行 SQL + `<#>` 相似度。
- `travel_agent/tools/*.py`：每个文件即一个“微服务 client”，`tool_registry` 则是一个原生的 IOC 容器。
- `web/index.html`：纯静态页面，相当于一个最简 Vue/Thymeleaf Demo，用来展示 JSON 结果。

## 4. 数据 & 配置通道

1. **Settings** (`config.py`)
   - 与 `application.yml` 类似，通过 `.env` 提供 Key/DSN，并以 `get_settings()` 单例形式缓存。
   - 如果需要不同环境（dev/prod），可以复制 `.env` 并在部署脚本里切换。

2. **RAG 索引**
   - 离线脚本 `python -m travel_agent.rag.index_builder` ≈ Java 项目中的 Batch/Quartz 任务。
   - 读取 `travel_agent/data/*.md`，切成 300~600 字片段，保存到 PostgreSQL `travel_embeddings` 表（向量列）。

3. **工具 Key**
   - 与 Spring 中的 `@Value`/`Environment` 思路相同，全部放在 `.env` 并由 Settings 注入。
   - 没有 Key 时触发 mock（等价于默认实现 `FallbackClient`）。

## 5. 流程细解（对照 Java 习惯）

### 5.1 Planner 工作方式

1. 构建查询条件：`"city month interests"` 拼成 `query`，送入 `RagRetriever.search(top_k=6)`。
2. 将检索文本拼接进 Prompt（`prompts/planner_system.txt`），然后调用 `llm.client.chat()`。
3. 如果模型在回答中嵌入 `__TOOL_CALL__{...}`，Planner 会解析 JSON 后调用 `tool_registry.invoke(...)`。
4. 工具结果会再次作为新消息喂给 LLM，类似“链式 AOP”。
5. 最后追加 `"请仅输出 JSON"` 的 system 提示，确保得到结构化结果；若解析失败，会 warning 并提供空模板。

### 5.2 Critic 工作方式

- 输入：`{"preferences": ..., "plan": ...}`
- Prompt：`prompts/critic_system.txt`
- 输出：修订后的 plan JSON，如果解析失败就回退。
- 可类比 Java 项目中的“审批流”或“后置校验器”。

### 5.3 MCP 工具

- 注册：`tool_registry.register(Tool(...))`，通常放在模块底部，文件被导入时即完成注册，类似 Spring `@Configuration`。
- 调用：`tool_registry.invoke(name, args)` 会执行 schema 校验 + 日志记录，等价于 `RestTemplate` + `HandlerInterceptor`。
- 失败策略：`ToolError` 表示业务错误；其余异常会被捕获并落盘，随后可能返回 mock。

## 6. Java 工程师常问问题 & 对应答案

| 问题 | 解答 |
| --- | --- |
| **如何定位入口？** | `travel_agent/app.py:create_plan` = HTTP 入口；`travel_agent/main.py:plan` = CLI 入口，逻辑完全复用 |
| **依赖注入靠什么？** | 通过模块导入 + 单例模式（`get_settings()`、`tool_registry`）；若想接近 Spring，可在未来抽象 `Service` 类或使用 `dependency-injector` |
| **多环境怎么切换？** | `.env` 可视作 `application-dev.properties`；可在部署脚本中导出不同变量 |
| **怎么调试工具调用？** | 前端“工具调用记录”展示 `tool_logs`；后端 `logger.info("调用工具 %s..." )` 也记录参数和耗时 |
| **能否横向扩展？** | FastAPI 是无状态的；RAG 使用 PostgreSQL，可用连接池；工具调用皆为外部 HTTP，可通过 Envoy/网关限流 |

## 7. 建议的学习路径（Java -> 本项目）

1. **先看 README & 本文档**，了解 RAG/LLM/工具的层次。
2. **阅读 `travel_agent/app.py`**：对比你熟悉的 Spring Controller，理解请求参数、异常处理、返回结构。
3. **跳到 `travel_agent/llm/planner.py`**：重点关注 `plan_itinerary`（相当于 Service 层）如何 orchestrate RAG+工具。
4. **浏览 `travel_agent/tools/registry.py`**：把它视作简版 BeanFactory/Provider；打印日志、参数校验都在这里。
5. **回到 `travel_agent/tools/*.py`**：逐个理解与第三方 API 的交互模式，将其类比为 Java Feign client。
6. **最后看 `travel_agent/rag/retriever.py`**：了解向量检索如何融入整体流程，可与 Java 的 DAO/Repository 作对照。

## 8. 注释策略（为何看到 `[TEACH]` 前缀）

- 代码中新增的注释使用 `[TEACH]` 作为统一前缀，方便 Java 工程师全局搜索。
- 注释重点回答“为什么这样设计”而非“代码做了什么”，风格接近 Java 项目中的架构笔记。
- 推荐检索方式：`rg "\[TEACH\]" -n travel_agent`，即可获取所有教学注释位置。

## 9. 开发/测试速查表（对照 Java 工作流）

| 操作 | Python 命令 | Java 等价物 |
| --- | --- | --- |
| 安装依赖 | `pip install -r requirements.txt` | `mvn install` / `gradlew build` |
| 运行单测 | `python -m pytest` | `mvn test` |
| 启动后端 | `uvicorn travel_agent.app:app --reload` | `mvn spring-boot:run` |
| 构建索引 | `python -m travel_agent.rag.index_builder` | Batch/ETL 作业 |
| 调用接口 | `curl -X POST /plan` 或前端页面 | Postman/REST Client |

## 10. 下一步：如何贡献或扩展

- **新增工具**：仿照 `tools/poi.py`，实现 handler + 注册即可；记得在注释中写明外部依赖与回退策略。
- **换 LLM 提供商**：扩展 `llm/client.py`，替换 SDK 或 HTTP client，保持 `chat()` 接口签名不变。
- **升级 RAG 存储**：可将 `RagRetriever` 替换为向量数据库（Milvus/Elastic）；接口保持 `search(query, top_k)` 即可。
- **增加 Java 风格分层**：若想更贴近 Spring，可引入 `services/` 目录，将 Planner/Critic 封装成类，再通过依赖注入管理。

---

如需进一步对照 Java 实践，可在代码中搜索 `[TEACH]` 注释，这些内容专为具备 Java 背景的同学编写，解释了每个模块在“旅游攻略智能体”中的职责。EOF
