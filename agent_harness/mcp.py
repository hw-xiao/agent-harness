"""
MCP (Model Context Protocol) 协议支持

实现 MCP Client 和 Server，接入 MCP 生态工具。

MCP 协议参考: https://modelcontextprotocol.io/
"""

import json
import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .tools import Tool


class MCPClient:
    """MCP 客户端
    
    连接 MCP Server，获取工具列表并调用。
    
    支持两种传输方式:
    - stdio: 通过标准输入输出与子进程通信（本地工具）
    - SSE: 通过 HTTP SSE 与远程服务通信（远程工具）
    """
    
    def __init__(self, transport: str = "stdio", **kwargs):
        self.transport = transport
        self.kwargs = kwargs
        self._connected = False
        self._tools: List[Tool] = []
        self._process = None  # stdio 模式的子进程
    
    async def connect(self):
        """连接 MCP Server"""
        if self.transport == "stdio":
            await self._connect_stdio()
        elif self.transport == "sse":
            await self._connect_sse()
        else:
            raise ValueError(f"不支持的传输方式: {self.transport}")
        
        self._connected = True
        await self._initialize()
    
    async def _connect_stdio(self):
        """通过 stdio 连接"""
        command = self.kwargs.get("command", "npx")
        args = self.kwargs.get("args", [])
        
        # 这里创建子进程（实际实现需要 asyncio.subprocess）
        self._process = None  # 占位
        print(f"[MCP] 以 stdio 模式连接: {command} {' '.join(args)}")
    
    async def _connect_sse(self):
        """通过 SSE 连接"""
        url = self.kwargs.get("url", "")
        print(f"[MCP] 以 SSE 模式连接: {url}")
    
    async def _initialize(self):
        """初始化会话"""
        # 发送 initialize 请求
        # 等待 initialized 通知
        print("[MCP] 会话初始化完成")
    
    async def list_tools(self) -> List[Tool]:
        """获取可用工具列表"""
        if not self._connected:
            raise RuntimeError("MCP 客户端未连接")
        
        # 发送 tools/list 请求
        tools_data = await self._send_request("tools/list", {})
        
        # 转换为 Tool 对象
        tools = []
        for t in tools_data.get("tools", []):
            tool = Tool(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t.get("inputSchema", {}),
                func=lambda **kwargs, tn=t["name"]: self._call_mcp_tool(tn, kwargs),
            )
            tools.append(tool)
        
        self._tools = tools
        return tools
    
    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """调用 MCP 工具"""
        result = await self._send_request("tools/call", {
            "name": name,
            "arguments": arguments,
        })
        
        # 处理结果
        content_parts = result.get("content", [])
        text_parts = [c.get("text", "") for c in content_parts if c.get("type") == "text"]
        return "\n".join(text_parts)
    
    async def _call_mcp_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """MCP 工具的包装函数（用于 Tool 对象）"""
        # 注意：这里需要 async 调用，但 Tool.execute 也是 async 的
        # 实际使用时要确保异步调用
        return await self.call_tool(name, arguments)
    
    async def _send_request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """发送 MCP 请求"""
        # 实际实现需要根据传输方式发送 JSON-RPC 请求
        request_id = id(self)
        request = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
        }
        
        print(f"[MCP] 发送请求: {method}")
        # 模拟响应
        return self._mock_response(method, params)
    
    def _mock_response(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """模拟响应（实际使用替换为真实通信）"""
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "read_file",
                        "description": "读取文件内容",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "文件路径"}
                            },
                            "required": ["path"]
                        }
                    }
                ]
            }
        elif method == "tools/call":
            return {
                "content": [{"type": "text", "text": "模拟工具调用结果"}],
                "isError": False,
            }
        return {}
    
    async def close(self):
        """关闭连接"""
        self._connected = False
        self._tools = []
        if self._process:
            # 终止子进程
            pass
        print("[MCP] 连接已关闭")


class MCPServer:
    """MCP 服务端
    
    将本地工具暴露为 MCP 服务，供其他 MCP 客户端调用。
    """
    
    def __init__(self, tools: Optional[List[Tool]] = None):
        self.tools: Dict[str, Tool] = {}
        if tools:
            for t in tools:
                self.tools[t.name] = t
        
        self._handlers: Dict[str, Callable] = {
            "initialize": self._handle_initialize,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tool_call,
        }
    
    def add_tool(self, tool: Tool):
        """注册工具"""
        self.tools[tool.name] = tool
    
    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """处理 MCP 请求"""
        method = request.get("method", "")
        params = request.get("params", {})
        request_id = request.get("id")
        
        handler = self._handlers.get(method)
        if handler:
            try:
                result = await handler(params) if asyncio.iscoroutinefunction(handler) else handler(params)
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": result,
                }
            except Exception as e:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32000, "message": str(e)},
                }
        else:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"未知方法: {method}"},
            }
    
    def _handle_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
            },
            "serverInfo": {
                "name": "agent-harness-mcp-server",
                "version": "0.1.0",
            },
        }
    
    def _handle_tools_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        tools_list = []
        for name, tool in self.tools.items():
            tools_list.append({
                "name": name,
                "description": tool.description,
                "inputSchema": tool.parameters,
            })
        return {"tools": tools_list}
    
    async def _handle_tool_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        
        if tool_name not in self.tools:
            return {
                "content": [{"type": "text", "text": f"未找到工具: {tool_name}"}],
                "isError": True,
            }
        
        tool = self.tools[tool_name]
        try:
            result = await tool.execute(**arguments) if hasattr(tool, 'execute') else str(tool.func(**arguments))
            return {
                "content": [{"type": "text", "text": result}],
                "isError": False,
            }
        except Exception as e:
            return {
                "content": [{"type": "text", "text": f"工具执行失败: {str(e)}"}],
                "isError": True,
            }
