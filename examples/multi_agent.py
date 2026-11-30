"""
多 Agent 协作示例

展示 Planner-Executor-Critic 三层架构。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agent_harness import MultiAgent, AgentRole, DAGWorkflow, tool


# ========== 定义工具 ==========

@tool
def search_web(query: str) -> str:
    """搜索网页获取信息
    
    Args:
        query: 搜索关键词
    """
    return f"关于 {query} 的搜索结果：..."


@tool
def write_code(language: str, task: str) -> str:
    """编写代码
    
    Args:
        language: 编程语言
        task: 任务描述
    """
    return f"# {language} 代码\n# 实现 {task}\n# ...代码内容..."


# ========== 定义角色 ==========

planner = AgentRole(
    name="Planner",
    description="任务规划专家，擅长将复杂任务分解为清晰的步骤",
    system_prompt="你是一名任务规划专家，负责将复杂任务分解为具体的执行步骤。",
)

executor = AgentRole(
    name="Executor",
    description="任务执行者，擅长调用工具完成具体任务",
    tools=[search_web, write_code],
)

critic = AgentRole(
    name="Critic",
    description="质量评审员，负责检查结果质量并提出改进建议",
    system_prompt="你是一名质量评审员，负责审查工作成果的质量。",
)


# ========== 创建工作流 ==========

def main():
    print("=" * 60)
    print("Agent Harness - 多 Agent 协作示例")
    print("=" * 60)
    
    # 定义 DAG 工作流
    workflow = DAGWorkflow()
    workflow.add_step("plan", planner, depends_on=[])
    workflow.add_step("execute", executor, depends_on=["plan"])
    workflow.add_step("review", critic, depends_on=["execute"])
    
    # 验证工作流
    print(f"工作流验证: {'通过' if workflow.validate() else '失败'}")
    print(f"拓扑顺序: {workflow.topological_order()}")
    
    # 运行
    multi_agent = MultiAgent(workflow, verbose=True)
    results = multi_agent.run("写一个Python实现的快速排序算法")
    
    print(f"\n{'='*60}")
    print("执行结果:")
    for key, value in results.items():
        print(f"  {key}: {str(value)[:80]}...")


if __name__ == "__main__":
    main()
