"""
简单 ReAct Agent 示例

展示如何使用 agent-harness 创建一个基本的 ReAct Agent。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agent_harness import Agent, tool


# ========== 定义工具 ==========

@tool
def search_web(query: str) -> str:
    """搜索网页获取最新信息
    
    Args:
        query: 搜索关键词
    """
    # 模拟搜索结果
    mock_results = {
        "2023年中国GDP": "2023年中国GDP为126.06万亿元，同比增长5.2%",
        "2024年中国GDP": "2024年中国GDP为134.91万亿元，同比增长5.3%",
    }
    return mock_results.get(query, f"搜索 '{query}' 的结果：...（此处为模拟数据）")


@tool
def calculator(expression: str) -> str:
    """数学计算器，支持加减乘除
    
    Args:
        expression: 数学表达式，如 "126.06 * 0.1"
    """
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


@tool
def get_weather(city: str) -> str:
    """获取城市天气
    
    Args:
        city: 城市名称
    """
    weather_data = {
        "上海": "晴，温度 22°C，湿度 65%",
        "北京": "多云，温度 18°C，湿度 50%",
    }
    return weather_data.get(city, f"{city}的天气：晴，温度 20°C")


# ========== 创建并运行 Agent ==========

def main():
    print("=" * 60)
    print("Agent Harness - ReAct Agent 示例")
    print("=" * 60)
    
    # 创建 Agent
    agent = Agent(
        model="demo",
        tools=[search_web, calculator, get_weather],
        mode="react",
        max_iterations=5,
        verbose=True,
    )
    
    # 测试问题
    questions = [
        "2023年中国GDP是多少？计算它的10%是多少",
        "上海今天天气怎么样？",
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"问题 {i}: {question}")
        print(f"{'='*60}")
        
        result = agent.run(question)
        
        print(f"\n结果: {result.summary()}")
        print(f"答案: {result.answer[:200]}")


if __name__ == "__main__":
    main()
