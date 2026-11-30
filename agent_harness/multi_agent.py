"""
多 Agent 协作系统

支持角色分工、DAG 工作流编排、消息总线通信。
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set
import uuid


@dataclass
class AgentRole:
    """Agent 角色定义"""
    name: str
    description: str
    system_prompt: str = ""
    tools: List[Any] = field(default_factory=list)
    model: str = "gpt-3.5-turbo"
    
    def __post_init__(self):
        if not self.system_prompt:
            self.system_prompt = f"你是一名{self.name}，{self.description}。"


@dataclass
class WorkflowStep:
    """工作流步骤"""
    id: str
    role: AgentRole
    depends_on: List[str] = field(default_factory=list)
    input_mapping: Optional[Dict[str, str]] = None
    output_key: Optional[str] = None


class DAGWorkflow:
    """DAG 工作流
    
    定义多 Agent 的执行顺序和依赖关系。
    """
    
    def __init__(self):
        self.steps: Dict[str, WorkflowStep] = {}
        self.results: Dict[str, Any] = {}
    
    def add_step(
        self,
        step_id: str,
        role: AgentRole,
        depends_on: Optional[List[str]] = None,
        input_mapping: Optional[Dict[str, str]] = None,
        output_key: Optional[str] = None,
    ):
        """添加工作流步骤"""
        step = WorkflowStep(
            id=step_id,
            role=role,
            depends_on=depends_on or [],
            input_mapping=input_mapping,
            output_key=output_key or step_id,
        )
        self.steps[step_id] = step
        return self
    
    def get_ready_steps(self, completed: Set[str]) -> List[WorkflowStep]:
        """获取所有依赖已满足的步骤"""
        ready = []
        for step in self.steps.values():
            if step.id in completed:
                continue
            if all(dep in completed for dep in step.depends_on):
                ready.append(step)
        return ready
    
    def validate(self) -> bool:
        """验证 DAG 合法性（无环）"""
        visited = set()
        visiting = set()
        
        def dfs(step_id: str) -> bool:
            if step_id in visiting:
                return False  # 发现环
            if step_id in visited:
                return True
            
            visiting.add(step_id)
            step = self.steps.get(step_id)
            if step:
                for dep in step.depends_on:
                    if not dfs(dep):
                        return False
            visiting.remove(step_id)
            visited.add(step_id)
            return True
        
        for step_id in self.steps:
            if not dfs(step_id):
                return False
        return True
    
    def topological_order(self) -> List[str]:
        """拓扑排序"""
        in_degree = {sid: 0 for sid in self.steps}
        for step in self.steps.values():
            for dep in step.depends_on:
                if dep in in_degree:
                    pass  # dep 是前置依赖
                in_degree[step.id] = len(step.depends_on)
        
        # 重新计算入度
        in_degree = {sid: 0 for sid in self.steps}
        for step in self.steps.values():
            for dep in step.depends_on:
                if dep in in_degree:
                    # dep 被 step 依赖
                    pass
            for sid in self.steps:
                if step.id in [s for s in self.steps if any(d in step.depends_on for d in [])]:
                    pass
        
        # 简化版拓扑排序
        completed: Set[str] = set()
        order = []
        
        while len(completed) < len(self.steps):
            ready = self.get_ready_steps(completed)
            if not ready:
                break  # 有环
            for step in ready:
                order.append(step.id)
                completed.add(step.id)
        
        return order


class MessageBus:
    """消息总线
    
    Agent 之间通过消息总线通信，解耦发送者和接收者。
    """
    
    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = {}
        self._message_log: List[Dict[str, Any]] = []
    
    def subscribe(self, topic: str, callback: Callable):
        """订阅主题"""
        if topic not in self._subscribers:
            self._subscribers[topic] = []
        self._subscribers[topic].append(callback)
    
    def publish(self, topic: str, sender: str, content: Any):
        """发布消息"""
        msg = {
            "id": str(uuid.uuid4()),
            "topic": topic,
            "sender": sender,
            "content": content,
        }
        self._message_log.append(msg)
        
        if topic in self._subscribers:
            for callback in self._subscribers[topic]:
                try:
                    callback(msg)
                except Exception as e:
                    print(f"[MessageBus] 回调错误: {e}")
    
    def get_messages(self, topic: Optional[str] = None) -> List[Dict[str, Any]]:
        """获取消息历史"""
        if topic:
            return [m for m in self._message_log if m["topic"] == topic]
        return self._message_log.copy()


class MultiAgent:
    """多 Agent 协调器
    
    管理多个 Agent 的协作执行。
    """
    
    def __init__(
        self,
        workflow: DAGWorkflow,
        shared_memory: Optional[Any] = None,
        verbose: bool = False,
    ):
        self.workflow = workflow
        self.shared_memory = shared_memory
        self.message_bus = MessageBus()
        self.verbose = verbose
        self.results: Dict[str, Any] = {}
    
    def _log(self, message: str):
        if self.verbose:
            print(f"[MultiAgent] {message}")
    
    def run(self, task: str) -> Dict[str, Any]:
        """执行多 Agent 工作流
        
        Args:
            task: 任务描述
            
        Returns:
            各步骤的执行结果
        """
        if not self.workflow.validate():
            raise ValueError("工作流存在循环依赖")
        
        self.results = {}
        completed: Set[str] = set()
        
        self._log(f"开始执行任务: {task[:50]}...")
        self._log(f"工作流步骤: {len(self.workflow.steps)} 个")
        
        # 按拓扑顺序执行（简化实现，实际可以并行执行无依赖的步骤）
        order = self.workflow.topological_order()
        
        for step_id in order:
            step = self.workflow.steps[step_id]
            self._log(f"执行步骤: {step_id} ({step.role.name})")
            
            # 收集前置步骤的输出作为输入
            context = self._build_context(step, task)
            
            # 执行步骤
            result = self._execute_step(step, context)
            self.results[step.output_key or step_id] = result
            completed.add(step_id)
            
            self._log(f"  完成: {step_id}")
        
        return self.results
    
    def _build_context(self, step: WorkflowStep, task: str) -> Dict[str, Any]:
        """构建步骤的输入上下文"""
        context = {"task": task}
        
        # 收集前置步骤的输出
        for dep_id in step.depends_on:
            if dep_id in self.results:
                dep_step = self.workflow.steps.get(dep_id)
                key = dep_step.output_key if dep_step else dep_id
                context[key] = self.results.get(dep_id, "")
        
        return context
    
    def _execute_step(self, step: WorkflowStep, context: Dict[str, Any]) -> str:
        """执行单个步骤
        
        这里是简化实现，实际应该创建 Agent 实例并运行。
        """
        # TODO: 实际执行 Agent
        role = step.role
        return f"[{role.name}] 完成了步骤 {step.id}"
