"""
工具注册与 Hook 机制

提供装饰器方式的工具注册，支持 before/after/on_error 钩子。
自动从函数签名和 docstring 生成 JSON Schema。
"""

import json
import re
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type, get_type_hints

from .schemas import ToolDefinition


def _type_to_json_schema(python_type: Type) -> Dict[str, Any]:
    """将 Python 类型转换为 JSON Schema"""
    type_map = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        list: {"type": "array"},
        dict: {"type": "object"},
    }
    
    if python_type in type_map:
        return type_map[python_type]
    
    # 处理 Optional
    origin = getattr(python_type, "__origin__", None)
    if origin is Optional:
        args = getattr(python_type, "__args__", ())
        if args:
            return _type_to_json_schema(args[0])
    
    # 处理 List/Dict 等泛型
    if origin is list:
        return {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    
    return {"type": "string"}  # 默认 string


def _parse_docstring(docstring: str) -> Dict[str, str]:
    """从 docstring 中解析参数描述
    
    支持 Google 风格:
        Args:
            param_name: 描述
    """
    if not docstring:
        return {}
    
    descriptions = {}
    lines = docstring.split("\n")
    in_args = False
    
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("args:"):
            in_args = True
            continue
        if in_args:
            if stripped and not stripped.startswith(" ") and ":" not in stripped[:30]:
                # 离开了 Args 部分
                break
            match = re.match(r"(\w+)\s*:\s*(.+)", stripped)
            if match:
                descriptions[match.group(1)] = match.group(2)
    
    return descriptions


def _generate_json_schema(func: Callable) -> Dict[str, Any]:
    """从函数签名生成 JSON Schema"""
    sig = inspect.signature(func)
    type_hints = get_type_hints(func)
    param_descs = _parse_docstring(func.__doc__ or "")
    
    properties = {}
    required = []
    
    for name, param in sig.parameters.items():
        if name == "self" or name == "cls":
            continue
            
        param_type = type_hints.get(name, str)
        schema = _type_to_json_schema(param_type)
        
        if name in param_descs:
            schema["description"] = param_descs[name]
        
        properties[name] = schema
        
        if param.default is inspect.Parameter.empty:
            required.append(name)
    
    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


@dataclass
class Tool:
    """工具类"""
    name: str
    func: Callable
    description: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    before_hooks: List[Callable] = field(default_factory=list)
    after_hooks: List[Callable] = field(default_factory=list)
    error_hooks: List[Callable] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.description and self.func.__doc__:
            # 取 docstring 的第一行作为描述
            self.description = self.func.__doc__.strip().split("\n")[0]
        
        if not self.parameters:
            self.parameters = _generate_json_schema(self.func)
    
    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            func=self.func,
            tags=self.tags,
        )
    
    async def execute(self, **kwargs) -> str:
        """执行工具，包含 Hook 处理"""
        ctx = {"tool_name": self.name, "arguments": kwargs}
        
        # Before hooks
        for hook in self.before_hooks:
            try:
                result = hook(ctx)
                if result is not None:
                    ctx = result if isinstance(result, dict) else ctx
            except Exception as e:
                print(f"[Hook Error] before_tool: {e}")
        
        # 执行
        try:
            if inspect.iscoroutinefunction(self.func):
                result = await self.func(**kwargs)
            else:
                result = self.func(**kwargs)
            
            result_str = str(result) if result is not None else ""
            
            # After hooks
            for hook in self.after_hooks:
                try:
                    hook_result = hook(ctx, result_str)
                    if hook_result is not None:
                        result_str = str(hook_result)
                except Exception as e:
                    print(f"[Hook Error] after_tool: {e}")
            
            return result_str
            
        except Exception as e:
            # Error hooks
            for hook in self.error_hooks:
                try:
                    fallback = hook(ctx, e)
                    if fallback is not None:
                        return str(fallback)
                except Exception as hook_err:
                    print(f"[Hook Error] on_error: {hook_err}")
            
            raise
    
    def to_openai_format(self) -> Dict[str, Any]:
        return self.to_definition().to_openai_format()


def tool(func: Optional[Callable] = None, *, name: Optional[str] = None, 
         description: Optional[str] = None, tags: Optional[List[str]] = None) -> Any:
    """工具装饰器
    
    用法:
        @tool
        def my_tool(param: str) -> str:
            '''工具描述
            
            Args:
                param: 参数描述
            '''
            ...
        
        @tool(name="custom_name", tags=["search"])
        def my_tool():
            ...
    """
    def decorator(f: Callable) -> Tool:
        tool_name = name or f.__name__
        tool_obj = Tool(
            name=tool_name,
            func=f,
            description=description or "",
            tags=tags or [],
        )
        return tool_obj
    
    if func is not None:
        return decorator(func)
    return decorator


def before_tool(hook_func: Callable) -> Callable:
    """工具调用前 Hook 装饰器"""
    def decorator(tool_obj: Tool) -> Tool:
        tool_obj.before_hooks.append(hook_func)
        return tool_obj
    return decorator


def after_tool(hook_func: Callable) -> Callable:
    """工具调用后 Hook 装饰器"""
    def decorator(tool_obj: Tool) -> Tool:
        tool_obj.after_hooks.append(hook_func)
        return tool_obj
    return decorator


def on_error(hook_func: Callable) -> Callable:
    """工具调用错误 Hook 装饰器
    
    Hook 函数返回值会作为降级结果返回
    """
    def decorator(tool_obj: Tool) -> Tool:
        tool_obj.error_hooks.append(hook_func)
        return tool_obj
    return decorator
