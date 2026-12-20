#!/usr/bin/env python3
"""
run.py - 启动 EEG Flask 服务
使用方式：uv run python run.py
"""
import sys
import tomllib
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def load_config() -> dict:
    config_path = project_root / "config.toml"
    if config_path.exists():
        with open(config_path, "rb") as f:
            return tomllib.load(f)
    return {}

if __name__ == "__main__":
    config = load_config()
    port = config.get("service", {}).get("port", 9999)
    debug = config.get("service", {}).get("debug", False)

    # 将 LLM 配置注入环境变量，供后续模块使用
    import os
    llm = config.get("llm", {})
    if llm.get("api_key"):
        os.environ.setdefault("DASHSCOPE_API_KEY", llm["api_key"])
        os.environ.setdefault("LLM_BASE_URL", llm.get("base_url", ""))
        os.environ.setdefault("LLM_MODEL", llm.get("model", "qwen-plus-2025-09-11"))

    print("=" * 60)
    print("EEG Agent - 脑电图智能分析系统")
    print("=" * 60)
    print(f"启动地址: http://localhost:{port}")
    print(f"聊天界面: http://localhost:{port}/  ← 在浏览器打开")
    print(f"健康检查: http://localhost:{port}/health")
    print(f"LLM 模型: {llm.get('model', '未配置')}")
    print(f"API Key:  {'已配置 ✓' if llm.get('api_key', '').startswith('sk-') else '未配置 ✗'}")
    print("=" * 60)
    print()

    from eeg_service.app import app
    app.run(host="0.0.0.0", port=port, debug=debug)
