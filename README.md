# Agent Harness

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> 轻量级 Agent 编排框架，支持 ReAct / Plan-and-Solve / Reflexion 多种推理范式，兼容 MCP 协议，支持多 Agent 协作与 Self-Improving 探索。

## 特性

- 🚀 **多模式 Agent Runtime**：ReAct / Plan-and-Solve / Reflexion 可插拔切换
- 🔌 **插件化工具体系**：装饰器注册工具，自动生成 JSON Schema，Hook 机制扩展横切关注点
- 🔗 **MCP 协议兼容**：原生支持 Model Context Protocol，接入 MCP 生态工具
- 🧠 **分层记忆系统**：短期记忆 / 工作记忆 / 长期记忆，支持 RAG 知识库
- 👥 **多 Agent 协作**：Planner-Executor-Critic 三层架构，DAG 工作流编排
- 🔄 **Self-Improving**：执行轨迹记录、失败案例反思、Prompt 自动优化
- 📊 **可观测性**：完整执行轨迹、Token 统计、成功率监控
- ⚡ **生产就绪**：错误重试、超时熔断、循环检测、状态持久化

## 安装

```bash
pip install agent-harness
```

或从源码安装：

```bash
git clone https://github.com/hw-xiao/agent-harness.git
cd agent-harness
pip install -e .
```

## 快速开始

### 1. 简单的 ReAct Agent

```python
from agent_harness import Agent, tool

# 注册工具
@tool
def search_web(query: str) -> str:
    """搜索网页获取信息
    
    Args:
        query: 搜索关键词
    """
    # 实际项目中接入搜索 API
    return f"搜索结果：关于 {query} 的信息..."

@tool
def calculator(expression: str) -> str:
    """数学计算器
    
    Args:
        expression: 数学表达式，如 "2 + 3 * 4"
    """
    return str(eval(expression))

# 创建 Agent
agent = Agent(
    model="qwen-plus",
    tools=[search_web, calculator],
    mode="react",  # react / plan_and_solve / reflexion
    max_iterations=10,
)

# 运行
result = agent.run("2023年中国GDP是多少？计算它的10%是多少")
print(result)
```

### 2. 带 Hook 的工具

```python
from agent_harness import tool, before_tool, after_tool, on_error

@tool
@before_tool(lambda ctx: print(f"调用工具: {ctx.tool_name}"))
@after_tool(lambda ctx, result: print(f"工具返回: {result[:50]}..."))
@on_error(lambda ctx, e: f"工具调用失败: {str(e)}，请重试")
def search_web(query: str) -> str:
    """搜索网页"""
    ...
```

### 3. 多 Agent 协作

```python
from agent_harness import MultiAgent, AgentRole, DAGWorkflow

# 定义角色
planner = AgentRole(
    name="planner",
    description="任务规划专家，负责分解复杂任务",
    system_prompt="你是一个任务规划专家...",
)

executor = AgentRole(
    name="executor", 
    description="任务执行者，擅长调用工具完成具体任务",
    tools=[search_web, calculator],
)

critic = AgentRole(
    name="critic",
    description="质量评审员，负责检查结果质量",
)

# 创建工作流
workflow = DAGWorkflow()
workflow.add_step("plan", planner, depends_on=[])
workflow.add_step("execute", executor, depends_on=["plan"])
workflow.add_step("review", critic, depends_on=["execute"])

# 运行
multi_agent = MultiAgent(workflow)
result = multi_agent.run("分析2023年经济形势并给出投资建议")
```

### 4. MCP 工具接入

```python
from agent_harness import Agent, MCPClient

# 连接 MCP Server
mcp = MCPClient("stdio", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])
await mcp.connect()

# 获取 MCP 工具
mcp_tools = await mcp.list_tools()

# 创建 Agent，同时使用本地工具和 MCP 工具
agent = Agent(
    model="qwen-plus",
    tools=[local_tool] + mcp_tools,
    mode="react",
)
```

## 架构设计

```
┌─────────────────────────────────────────────────┐
│              Multi-Agent Layer                   │
│  Planner / Executor / Critic 角色分工            │
│  DAG 工作流编排 ・ 消息总线 ・ 任务分发          │
├─────────────────────────────────────────────────┤
│              Agent Runtime Layer                 │
│  ReAct ・ Plan-and-Solve ・ Reflexion            │
│  状态机 ・ 记忆管理 ・ 循环检测 ・ 超时控制      │
├─────────────────────────────────────────────────┤
│              Tool / Plugin Layer                 │
│  工具注册 ・ 参数校验 ・ Hook 机制               │
│  MCP Client / Server ・ 工具发现                 │
├─────────────────────────────────────────────────┤
│              Memory Layer                        │
│  短期记忆 ・ 工作记忆 ・ 长期记忆 (RAG)          │
│  上下文压缩 ・ 摘要策略 ・ 向量检索              │
├─────────────────────────────────────────────────┤
│              Model Layer                         │
│  模型抽象 ・ 多供应商适配 ・ Token 管理          │
│  流式输出 ・ 失败重试 ・ 成本统计                │
└─────────────────────────────────────────────────┘
```

## 核心概念

### Agent 模式

| 模式 | 说明 | 适用场景 |
|------|------|---------|
| `react` | 边想边做，Reasoning + Acting 交替 | 需要与环境交互、探索性任务 |
| `plan_and_solve` | 先制定计划，再按步执行 | 任务明确、步骤可预测 |
| `reflexion` | 执行后反思，自我优化 | 需要高质量输出、复杂推理 |

### 记忆系统

- **短期记忆**：对话历史，滑动窗口管理
- **工作记忆**：当前任务状态、中间结果、待办事项
- **长期记忆**：知识库（RAG）、执行轨迹、工具使用经验

### Hook 机制

| Hook | 触发时机 | 用途 |
|------|---------|------|
| `before_tool` | 工具调用前 | 日志、限流、参数校验 |
| `after_tool` | 工具调用后 | 结果处理、缓存、统计 |
| `on_error` | 工具调用失败时 | 错误处理、降级、重试 |

## 项目结构

```
agent-harness/
├── agent_harness/          # 核心代码
│   ├── __init__.py
│   ├── agent.py            # Agent Runtime
│   ├── tools.py            # 工具注册与 Hook
│   ├── memory.py           # 记忆系统
│   ├── planner.py          # 规划策略
│   ├── multi_agent.py      # 多 Agent 协作
│   ├── mcp.py              # MCP 协议
│   ├── models.py           # 模型适配
│   ├── schemas.py          # 数据结构定义
│   └── utils.py            # 工具函数
├── examples/               # 示例
│   ├── simple_react.py
│   ├── multi_agent.py
│   └── mcp_integration.py
├── tests/                  # 测试
├── pyproject.toml
├── setup.py
└── README.md
```

## 路线图

- [x] ReAct Agent Runtime
- [x] 工具注册与 Hook 机制
- [x] 分层记忆系统
- [x] Plan-and-Solve 模式
- [x] Reflexion 模式
- [x] MCP 协议兼容
- [ ] 多 Agent 协作（进行中）
- [ ] Self-Improving Agent（探索中）
- [ ] 可视化 Debugger
- [ ] Web UI

## License

MIT License
