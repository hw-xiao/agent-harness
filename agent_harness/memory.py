"""
记忆系统

三层记忆架构：
- 短期记忆（Short-term Memory）：对话历史，滑动窗口
- 工作记忆（Working Memory）：当前任务状态、中间结果
- 长期记忆（Long-term Memory）：知识库、执行轨迹，通过 RAG 检索
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ShortTermMemory:
    """短期记忆 - 对话历史
    
    滑动窗口管理，控制 Token 用量。
    """
    
    def __init__(self, max_tokens: int = 4096):
        self.max_tokens = max_tokens
        self._messages: List[Dict[str, Any]] = []
        self._token_estimate = 0
    
    def add_user_message(self, content: str):
        self._messages.append({"role": "user", "content": content})
        self._token_estimate += len(content) // 4  # 粗略估算
    
    def add_assistant_message(self, content: str, tool_calls: Optional[List] = None):
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self._messages.append(msg)
        self._token_estimate += len(content) // 4
    
    def add_tool_message(self, tool_call_id: str, content: str):
        self._messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        })
        self._token_estimate += len(content) // 4
    
    def add_system_message(self, content: str):
        self._messages.append({"role": "system", "content": content})
    
    def get_messages(self) -> List[Dict[str, Any]]:
        """获取消息列表，自动截断超出窗口的部分"""
        self._truncate()
        return self._messages
    
    def get_last_user_message(self) -> Optional[str]:
        for msg in reversed(self._messages):
            if msg["role"] == "user":
                return msg["content"]
        return None
    
    def _truncate(self):
        """截断超出 Token 限制的消息"""
        # 粗略的 Token 估算和截断
        # 实际生产环境应该用 tiktoken 等精确计算
        while self._token_estimate > self.max_tokens and len(self._messages) > 3:
            # 移除最早的非 system 消息
            for i, msg in enumerate(self._messages):
                if msg["role"] != "system":
                    content_len = len(msg.get("content", "")) // 4
                    self._token_estimate -= content_len
                    self._messages.pop(i)
                    break
    
    def clear(self):
        self._messages = []
        self._token_estimate = 0


class WorkingMemory:
    """工作记忆 - 当前任务状态
    
    记录任务执行过程中的中间结果、计划、待办事项等。
    """
    
    def __init__(self):
        self.plan: List[str] = []
        self.observations: Dict[str, List[str]] = {}
        self.notes: List[str] = []
        self.final_answer: Optional[str] = None
        self.task_goal: str = ""
    
    def reset(self):
        self.plan = []
        self.observations = {}
        self.notes = []
        self.final_answer = None
        self.task_goal = ""
    
    def set_goal(self, goal: str):
        self.task_goal = goal
    
    def set_plan(self, plan: List[str]):
        self.plan = plan
    
    def add_observation(self, tool_name: str, result: str):
        if tool_name not in self.observations:
            self.observations[tool_name] = []
        self.observations[tool_name].append(result)
    
    def add_note(self, note: str):
        self.notes.append(note)
    
    def set_final_answer(self, answer: str):
        self.final_answer = answer
    
    def get_summary(self) -> str:
        """获取工作记忆的摘要（用于反思和规划）"""
        parts = []
        
        if self.task_goal:
            parts.append(f"任务目标: {self.task_goal}")
        
        if self.plan:
            parts.append(f"计划: {json.dumps(self.plan, ensure_ascii=False)}")
        
        if self.observations:
            obs_summary = {}
            for tool, results in self.observations.items():
                obs_summary[tool] = len(results)
            parts.append(f"已调用工具: {json.dumps(obs_summary, ensure_ascii=False)}")
        
        if self.notes:
            parts.append(f"笔记: {json.dumps(self.notes[-3:], ensure_ascii=False)}")
        
        return "\n".join(parts)


class Memory:
    """长期记忆基类
    
    子类可以实现基于向量数据库的 RAG 记忆。
    """
    
    def __init__(self):
        self._items: List[Dict[str, Any]] = []
    
    def add(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """添加记忆"""
        self._items.append({
            "content": content,
            "metadata": metadata or {},
            "timestamp": time.time(),
        })
    
    def search(self, query: str, top_k: int = 5) -> str:
        """搜索相关记忆
        
        基类实现简单的关键词匹配，子类可以替换为向量检索。
        """
        # 简单的关键词匹配
        query_words = set(query.lower().split())
        scored = []
        
        for item in self._items:
            content_lower = item["content"].lower()
            score = sum(1 for w in query_words if w in content_lower)
            if score > 0:
                scored.append((score, item["content"]))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        results = [content for _, content in scored[:top_k]]
        
        if results:
            return "\n---\n".join(results)
        return ""
    
    def clear(self):
        self._items = []


class LongTermMemory(Memory):
    """长期记忆 - 知识库 / 执行轨迹
    
    生产环境应接入向量数据库（FAISS / Milvus 等）。
    """
    
    def __init__(self, vector_store: Optional[Any] = None):
        super().__init__()
        self.vector_store = vector_store  # 向量存储接口
        self.trajectories: List[Dict[str, Any]] = []  # 执行轨迹
    
    def add_trajectory(self, trajectory: Dict[str, Any]):
        """记录 Agent 执行轨迹（用于 Self-Improving）"""
        self.trajectories.append(trajectory)
    
    def search_trajectories(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """搜索历史执行轨迹（相似任务复用经验）"""
        # 简单实现：按关键词匹配 task
        results = []
        query_lower = query.lower()
        
        for traj in self.trajectories:
            task = traj.get("task", "").lower()
            if any(w in task for w in query_lower.split()):
                results.append(traj)
                if len(results) >= top_k:
                    break
        
        return results
