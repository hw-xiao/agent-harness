"""
规划器 - Agent 的推理策略

支持多种规划模式：
- ReAct: 边想边做
- Plan-and-Solve: 先计划再执行
- Reflexion: 执行后反思
"""

import json
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from .schemas import ToolCall
from .tools import Tool


class BasePlanner(ABC):
    """规划器基类"""
    
    def __init__(
        self,
        model: str,
        tools: List[Tool],
        temperature: float = 0.7,
        model_client: Optional[Any] = None,
    ):
        self.model = model
        self.tools = tools
        self.temperature = temperature
        self.model_client = model_client
    
    @abstractmethod
    def plan(self, messages: List[Dict[str, Any]]) -> Tuple[str, Optional[ToolCall], Dict[str, int]]:
        """
        根据对话历史规划下一步动作
        
        Returns:
            (thought, tool_call, token_usage)
            - thought: 思考内容
            - tool_call: 工具调用（None 表示不需要工具，直接回答）
            - token_usage: Token 使用统计
        """
        pass


class ReActPlanner(BasePlanner):
    """ReAct 规划器 - Reasoning + Acting
    
    每一步先思考（Thought），然后决定行动（Action），观察结果（Observation）。
    """
    
    REACT_PROMPT = """你需要通过思考-行动-观察的循环来解决问题。

## 格式要求

每一步按照以下格式输出：

Thought: 你的思考，分析当前情况，决定下一步做什么
Action: 工具名(JSON格式的参数)
Observation: （工具执行结果，不需要你输出）

或者，如果你已经有了最终答案，输出：
Thought: 你对问题的总结和推理
Final Answer: 你的最终答案

## 注意事项
1. 每一步只调用一个工具
2. 仔细观察工具返回的结果，根据结果决定下一步
3. 如果遇到困难，可以尝试不同的方法
4. 答案要基于观察到的事实，不要编造"""
    
    def plan(self, messages: List[Dict[str, Any]]) -> Tuple[str, Optional[ToolCall], Dict[str, int]]:
        # 构造 ReAct 格式的提示
        react_messages = self._build_react_messages(messages)
        
        # 调用模型
        response_text, token_usage = self._call_model(react_messages)
        
        # 解析输出
        thought, tool_call = self._parse_react_output(response_text)
        
        return thought, tool_call, token_usage
    
    def _build_react_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """构建 ReAct 格式的消息"""
        # 添加系统提示
        system_msg = self.REACT_PROMPT
        
        # 添加工具描述
        tool_descs = []
        for tool in self.tools:
            params = json.dumps(tool.parameters.get("properties", {}), ensure_ascii=False)
            tool_descs.append(f"- {tool.name}: {tool.description}\n  参数: {params}")
        
        tool_section = "\n\n## 可用工具\n" + "\n".join(tool_descs)
        
        new_messages = [
            {"role": "system", "content": system_msg + tool_section}
        ]
        
        # 转换对话历史为 ReAct 格式
        # 简化处理：把用户消息作为任务，assistant 消息作为思考过程
        for msg in messages[1:]:  # 跳过原 system
            if msg["role"] == "user":
                new_messages.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                new_messages.append({"role": "assistant", "content": msg.get("content", "")})
            elif msg["role"] == "tool":
                new_messages.append({"role": "user", "content": f"Observation: {msg['content']}"})
        
        return new_messages
    
    def _parse_react_output(self, text: str) -> Tuple[str, Optional[ToolCall]]:
        """解析 ReAct 输出"""
        thought = text.strip()
        tool_call = None
        
        # 尝试提取 Thought
        if "Thought:" in text:
            parts = text.split("Thought:", 1)
            thought = parts[1].strip() if len(parts) > 1 else text.strip()
        
        # 尝试提取 Action
        if "Action:" in thought:
            action_parts = thought.split("Action:", 1)
            thought = action_parts[0].strip()
            action_text = action_parts[1].strip()
            
            # 去掉 Observation 之后的内容
            if "Observation:" in action_text:
                action_text = action_text.split("Observation:")[0].strip()
            if "Final Answer:" in action_text:
                action_text = action_text.split("Final Answer:")[0].strip()
            
            # 解析工具调用
            tool_call = self._parse_action(action_text)
        
        # 检查是否是最终答案
        if "Final Answer:" in text:
            answer = text.split("Final Answer:", 1)[1].strip()
            return f"FINAL ANSWER: {answer}", None
        
        return thought, tool_call
    
    def _parse_action(self, action_text: str) -> Optional[ToolCall]:
        """解析动作文本为工具调用"""
        # 格式: tool_name({"param": "value"})
        import re
        
        # 匹配 函数名(参数) 格式
        pattern = r'(\w+)\s*\((.*)\)'
        match = re.match(pattern, action_text.strip(), re.DOTALL)
        
        if match:
            tool_name = match.group(1)
            args_str = match.group(2).strip()
            
            # 尝试解析 JSON
            try:
                arguments = json.loads(args_str)
            except json.JSONDecodeError:
                # 非 JSON 格式，作为单个字符串参数
                arguments = {"input": args_str.strip('"\'')}
            
            return ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                name=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
            )
        
        return None
    
    def _call_model(self, messages: List[Dict[str, Any]]) -> Tuple[str, Dict[str, int]]:
        """调用模型
        
        如果注入了 model_client 就用它，否则返回模拟响应（用于测试）。
        """
        if self.model_client:
            return self.model_client(messages)
        
        # 默认模拟响应（实际使用需要注入真实的模型客户端）
        return ("这是模拟响应，请注入 model_client。", {"total": 0, "prompt": 0, "completion": 0})


class PlanAndSolvePlanner(BasePlanner):
    """Plan-and-Solve 规划器
    
    先制定完整计划，再按步骤执行。
    """
    
    def plan(self, messages: List[Dict[str, Any]]) -> Tuple[str, Optional[ToolCall], Dict[str, int]]:
        # TODO: 实现 Plan-and-Solve 规划
        # 第一阶段：生成计划
        # 后续阶段：按计划执行
        raise NotImplementedError("Plan-and-Solve planner 实现中")


class ReflexionPlanner(BasePlanner):
    """Reflexion 规划器
    
    执行后反思，根据结果优化策略。
    """
    
    def plan(self, messages: List[Dict[str, Any]]) -> Tuple[str, Optional[ToolCall], Dict[str, int]]:
        # TODO: 实现 Reflexion 规划
        raise NotImplementedError("Reflexion planner 实现中")
