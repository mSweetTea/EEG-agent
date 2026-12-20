"""
parseCalling.py - 解析 LLM 工具调用
处理 Coze Studio Agent 返回的工具调用参数
"""
import json
from typing import Any, Optional


def parse_tool_args(args_str: str) -> dict:
    """
    解析工具调用参数字符串为字典

    Args:
        args_str: JSON 字符串或 Python dict 的字符串表示

    Returns:
        解析后的字典
    """
    if not args_str or not args_str.strip():
        return {}

    args_str = args_str.strip()

    # 尝试 JSON 解析
    try:
        return json.loads(args_str)
    except json.JSONDecodeError:
        pass

    # 尝试 Python 字面量解析（不安全，仅用于开发调试）
    try:
        import ast
        return ast.literal_eval(args_str)
    except (ValueError, SyntaxError):
        pass

    return {}


def extract_session_id(args: dict) -> Optional[str]:
    """从工具调用参数中提取 session_id"""
    return args.get("session_id") or args.get("sessionId") or args.get("session")


def validate_required_params(args: dict, required: list) -> tuple[bool, str]:
    """
    验证必填参数

    Returns:
        (is_valid, error_message)
    """
    missing = [p for p in required if not args.get(p)]
    if missing:
        return False, f"缺少必填参数: {', '.join(missing)}"
    return True, ""


def safe_float(value: Any, default: float = 0.0) -> float:
    """安全转换为 float"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """安全转换为 int"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
