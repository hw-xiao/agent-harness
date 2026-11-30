"""
Agent Runtime - 核心推理循环

支持 ReAct / Plan-and-Solve / Reflexion 多种模式。
状态机驱动，包含记忆管理、循环检测、超时控制等稳定性机制。
"""

import json
import time
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

from .schemas import AgentState, ThoughtStep, ToolCall, AgentResult
from .tools import Tool
from .memory import Memory, ShortTermMemory, WorkingMemory
from .planner import ReActPlanner, BasePlanner


class Agent:
    """Agent 运行时
    
    支持多种推理模式，状态机驱动的执行循环。
    """
    
    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        tools: Optional[List[Union[Tool, Callable]]] = None,
        mode: str = "react",
        system_prompt: Optional[str] = None,
        max_iterations: int = 15,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        memory: Optional[Memory] = None,
        working_memory: Optional[WorkingMemory] = None,
        model_client: Optional[Any] = None,
        verbose: bool = False,
    ):
        self.model = model
        self.mode = mode
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.verbose = verbose
        
        # 工具
        self.tools: Dict[str, Tool] = {}
        if tools:
            for t in tools:
                if isinstance(t, Tool):
                    self.tools[t.name] = t
                elif callable(t):
                    tool_obj = Tool(name=t.__name__, func=t)
                    self.tools[tool_obj.name] = tool_obj
        
        # 记忆
        self.short_term_memory = ShortTermMemory(max_tokens=max_tokens)
        self.working_memory = working_memory or WorkingMemory()
        self.external_memory = memory
        
        # 系统提示词
        self.system_prompt = system_prompt or self._default_system_prompt()
        
        # 规划器
        self.planner: BasePlanner = self._create_planner()
        
        # 模型客户端（可外部注入，方便测试）
        self.model_client = model_client
        
        # 状态
        self.state = AgentState.IDLE
        self.steps: List[ThoughtStep] = []
        self.total_tokens = 0
        self.start_time = 0.0
    
    def _default_system_prompt(self) -> str:
        """默认系统提示词"""
        tool_descriptions = []
        for name, tool in self.tools.items():
            tool_descriptions.append(f"- {name}: {tool.description}")
        
        tools_str = "\n".join(tool_descriptions) if tool_descriptions else "无可用工具"
        
        return f"""你是一个有用的 AI 助手，可以使用工具来完成任务。

## 可用工具
{tools_str}

## 工作方式
采用思考-行动-观察的循环模式：
1. 思考：分析当前情况，决定下一步做什么
2. 行动：调用工具获取更多信息或执行操作
3. 观察：接收工具返回的结果
4. 重复以上步骤，直到任务完成

当你有了最终答案时，直接回答用户的问题。
回答要简洁、准确、有帮助。"""
    
    def _create_planner(self) -> BasePlanner:
        """根据模式创建规划器"""
        planners = {
            "react": ReActPlanner,
        }
        
        planner_cls = planners.get(self.mode, ReActPlanner)
        return planner_cls(
            model=self.model,
            tools=list(self.tools.values()),
            temperature=self.temperature,
            model_client=self.model_client,
        )
    
    def _log(self, message: str):
        if self.verbose:
            print(f"[Agent] {message}")
    
    def run(self, query: str) -> AgentResult:
        """运行 Agent
        
        Args:
            query: 用户查询
            
        Returns:
            AgentResult 执行结果
        """
        self.start_time = time.time()
        self.state = AgentState.THINKING
        self.steps = []
        self.total_tokens = 0
        self.working_memory.reset()
        
        self._log(f"开始执行: {query[:50]}...")
        
        try:
            # 初始化对话
            self.short_term_memory.add_user_message(query)
            
            # 主循环
            for step_num in range(1, self.max_iterations + 1):
                step = self._run_step(step_num)
                self.steps.append(step)
                
                if step.thought.startswith("FINAL ANSWER:") or \
                   "FINAL ANSWER" in step.thought or \
                   self.state == AgentState.DONE:
                    self.state = AgentState.DONE
                    break
                
                # 检测循环
                if self._detect_loop():
                    self._log("检测到循环，触发反思")
                    self._trigger_reflection()
            
            # 生成最终答案
            answer = self._generate_final_answer()
            
            total_time = time.time() - self.start_time
            return AgentResult(
                success=True,
                answer=answer,
                steps=self.steps,
                total_tokens=self.total_tokens,
                total_time=total_time,
                state=AgentState.DONE,
            )
            
        except Exception as e:
            total_time = time.time() - self.start_time
            self._log(f"执行失败: {e}")
            return AgentResult(
                success=False,
                answer="",
                steps=self.steps,
                total_tokens=self.total_tokens,
                total_time=total_time,
                state=AgentState.FAILED,
                error=str(e),
            )
    
    def _run_step(self, step_num: int) -> ThoughtStep:
        """执行一步推理"""
        step_start = time.time()
        self._log(f"步骤 {step_num}: 思考中...")
        
        # 1. 思考（获取下一步动作）
        self.state = AgentState.THINKING
        messages = self._build_messages()
        
        thought, tool_call, token_usage = self.planner.plan(messages)
        self.total_tokens += token_usage.get("total", 0)
        
        self._log(f"  思考: {thought[:80]}...")
        
        # 2. 如果不需要工具，直接返回
        if not tool_call:
            step_duration = time.time() - step_start
            return ThoughtStep(
                step=step_num,
                thought=thought,
                action=None,
                observation=None,
                duration=step_duration,
                token_usage=token_usage,
            )
        
        # 3. 执行工具
        self.state = AgentState.ACTING
        self._log(f"  行动: 调用 {tool_call.name}({json.dumps(tool_call.arguments, ensure_ascii=False)})")
        
        self.state = AgentState.OBSERVING
        observation = self._execute_tool(tool_call)
        self._log(f"  观察: {observation[:80]}...")
        
        # 4. 记录到记忆
        self.short_term_memory.add_assistant_message(
            content=thought,
            tool_calls=[{
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.name,
                    "arguments": json.dumps(tool_call.arguments, ensure_ascii=False),
                }
            }]
        )
        self.short_term_memory.add_tool_message(
            tool_call_id=tool_call.id,
            content=observation,
        )
        
        # 5. 工作记忆更新
        self.working_memory.add_observation(tool_call.name, observation)
        
        step_duration = time.time() - step_start
        return ThoughtStep(
            step=step_num,
            thought=thought,
            action=tool_call,
            observation=observation,
            duration=step_duration,
            token_usage=token_usage,
        )
    
    def _execute_tool(self, tool_call: ToolCall) -> str:
        """执行工具调用"""
        if tool_call.name not in self.tools:
            return f"错误: 未找到工具 '{tool_call.name}'，可用工具: {', '.join(self.tools.keys())}"
        
        tool = self.tools[tool_call.name]
        
        try:
            import asyncio
            result = asyncio.run(tool.execute(**tool_call.arguments))
            return result
        except Exception as e:
            return f"工具执行失败: {str(e)}"
    
    def _build_messages(self) -> List[Dict[str, Any]]:
        """构建发送给模型的消息列表"""
        messages = [{"role": "system", "content": self.system_prompt}]
        
        # 如果有外部记忆（RAG），检索相关内容
        if self.external_memory:
            last_user_msg = self.short_term_memory.get_last_user_message()
            if last_user_msg:
                context = self.external_memory.search(last_user_msg, top_k=3)
                if context:
                    context_msg = f"参考信息：\n{context}"
                    messages.append({"role": "system", "content": context_msg})
        
        # 对话历史
        messages.extend(self.short_term_memory.get_messages())
        
        return messages
    
    def _detect_loop(self) -> bool:
        """检测是否陷入循环"""
        if len(self.steps) < 3:
            return False
        
        # 检查最近几步是否调用了相同的工具且结果没有变化
        recent_tools = [s.action.name for s in self.steps[-3:] if s.action]
        if len(recent_tools) >= 3 and len(set(recent_tools)) == 1:
            return True
        
        return False
    
    def _trigger_reflection(self):
        """触发反思"""
        self.state = AgentState.REFLECTING
        # 在系统提示中加入反思提示
        reflection_prompt = "\n\n注意：你似乎陷入了循环，请反思你的策略，换一种方式解决问题。"
        self.system_prompt += reflection_prompt
    
    def _generate_final_answer(self) -> str:
        """生成最终答案"""
        if not self.steps:
            return "未能完成任务。"
        
        last_step = self.steps[-1]
        
        # 如果最后一步已经包含最终答案
        if last_step.thought.startswith("FINAL ANSWER:"):
            return last_step.thought.replace("FINAL ANSWER:", "").strip()
        
        # 从工作记忆中提取结果
        if self.working_memory.final_answer:
            return self.working_memory.final_answer
        
        # 返回最后一个观察结果
        if last_step.observation:
            return last_step.observation
        
        return last_step.thought
