"""
Agent Harness - 轻量级 Agent 编排框架

支持 ReAct / Plan-and-Solve / Reflexion 多种推理范式，
兼容 MCP 协议，支持多 Agent 协作与 Self-Improving 探索。
"""

from .agent import Agent, AgentState
from .tools import tool, Tool, before_tool, after_tool, on_error
from .memory import Memory, ShortTermMemory, LongTermMemory, WorkingMemory
from .planner import ReActPlanner, PlanAndSolvePlanner, ReflexionPlanner
from .multi_agent import MultiAgent, AgentRole, DAGWorkflow
from .mcp import MCPClient, MCPServer

__version__ = "0.2.0"
__all__ = [
    "Agent",
    "AgentState",
    "tool",
    "Tool",
    "before_tool",
    "after_tool",
    "on_error",
    "Memory",
    "ShortTermMemory",
    "LongTermMemory",
    "WorkingMemory",
    "ReActPlanner",
    "PlanAndSolvePlanner",
    "ReflexionPlanner",
    "MultiAgent",
    "AgentRole",
    "DAGWorkflow",
    "MCPClient",
    "MCPServer",
]
