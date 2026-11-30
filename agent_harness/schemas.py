"""
数据结构定义
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import json
import time


class AgentState(str, Enum):
    """Agent 状态枚举"""
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    PLANNING = "planning"
    REFLECTING = "reflecting"
    DONE = "done"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class ToolCall:
    """工具调用"""
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ThoughtStep:
    """推理步骤（一个完整的 Thought-Action-Observation 循环）"""
    step: int
    thought: str
    action: Optional[ToolCall] = None
    observation: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    duration: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)


@dataclass
class AgentResult:
    """Agent 执行结果"""
    success: bool
    answer: str = ""
    steps: List[ThoughtStep] = field(default_factory=list)
    total_tokens: int = 0
    total_time: float = 0.0
    state: AgentState = AgentState.DONE
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "answer": self.answer,
            "steps": len(self.steps),
            "total_tokens": self.total_tokens,
            "total_time": round(self.total_time, 2),
            "state": self.state.value,
            "error": self.error,
        }

    def summary(self) -> str:
        return (
            f"{'成功' if self.success else '失败'} | "
            f"步骤: {len(self.steps)} | "
            f"Token: {self.total_tokens} | "
            f"耗时: {self.total_time:.2f}s"
        )


@dataclass
class ToolDefinition:
    """工具定义"""
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    func: Optional[Any] = None
    tags: List[str] = field(default_factory=list)

    def to_openai_format(self) -> Dict[str, Any]:
        """转换为 OpenAI Function Calling 格式"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }
