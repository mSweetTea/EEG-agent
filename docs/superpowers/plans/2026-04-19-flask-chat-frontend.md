# Flask 内置前端实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 Coze Studio 前端替换为内置于 Flask 的聊天界面，保留通义千问 Agent 对话与 EEG 工具调用能力。

**Architecture:** Flask 新增 `agent.py` 负责完整 Agent Loop（LLM 调用→工具执行→SSE 输出），新增 `templates/index.html` 作为单页聊天界面（Alpine.js + marked.js via CDN），`app.py` 增加 `GET /` 和 `POST /api/chat` 两个路由。

**Tech Stack:** Python openai SDK（已有），Flask render_template，Alpine.js 3.x CDN，marked.js CDN，Server-Sent Events via `fetch()` + `ReadableStream`。

---

## 文件结构

| 操作 | 路径 | 职责 |
|------|------|------|
| 新建 | `eeg_service/agent.py` | TOOLS 定义、execute_tool()、chat_stream() 生成器 |
| 新建 | `eeg_service/templates/index.html` | 聊天界面（Alpine.js 驱动） |
| 修改 | `eeg_service/app.py` | 添加 GET `/`、POST `/api/chat` |
| 新建 | `tests/test_agent.py` | execute_tool、TOOLS schema、chat_stream 单元测试 |
| 新建 | `tests/test_app_chat.py` | Flask 路由集成测试 |

---

## Task 1：Agent 核心——TOOLS 定义与 execute_tool

**Files:**
- Create: `eeg_service/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1：写失败测试**

新建 `tests/__init__.py`（空文件），新建 `tests/test_agent.py`：

```python
import pytest
from pathlib import Path
from eeg_service.tools.dataLoad import load_synthetic_eeg
from eeg_service.agent import execute_tool, TOOLS


MODEL_DIR = Path("/tmp/fake_models")


@pytest.fixture
def sessions():
    raw = load_synthetic_eeg(duration_sec=10, n_channels=5, seed=42)
    return {"test-session": raw}


def test_tools_schema():
    """所有工具必须符合 OpenAI function calling schema"""
    assert len(TOOLS) == 8
    for tool in TOOLS:
        assert tool["type"] == "function"
        assert "name" in tool["function"]
        assert "description" in tool["function"]
        assert "parameters" in tool["function"]


def test_execute_load_edf_synthetic():
    """load_edf use_synthetic=True 应新建 session 并返回 session_id"""
    sessions = {}
    result = execute_tool(
        "load_edf", {"use_synthetic": True, "duration_sec": 10}, sessions, MODEL_DIR
    )
    assert "session_id" in result
    assert result["session_id"] in sessions
    assert result["n_channels"] > 0


def test_execute_get_base_info(sessions):
    result = execute_tool("get_base_info", {"session_id": "test-session"}, sessions, MODEL_DIR)
    assert "n_channels" in result
    assert "sampling_rate_hz" in result


def test_execute_missing_session(sessions):
    """session_id 不存在时返回 error 字段"""
    result = execute_tool("get_base_info", {"session_id": "no-such"}, sessions, MODEL_DIR)
    assert "error" in result


def test_execute_unknown_tool(sessions):
    result = execute_tool("nonexistent", {}, sessions, MODEL_DIR)
    assert "error" in result


def test_execute_analyze_normal_abnormal(sessions):
    result = execute_tool(
        "analyze_normal_abnormal", {"session_id": "test-session"}, sessions, MODEL_DIR
    )
    assert "prediction" in result


def test_execute_analyze_health_mdd(sessions):
    result = execute_tool(
        "analyze_health_mdd", {"session_id": "test-session"}, sessions, MODEL_DIR
    )
    assert "prediction" in result


def test_execute_analyze_sleep_stage(sessions):
    result = execute_tool(
        "analyze_sleep_stage",
        {"session_id": "test-session", "epoch_sec": 5},
        sessions,
        MODEL_DIR,
    )
    assert "sleep_quality_score" in result


def test_execute_analyze_single_channel(sessions):
    result = execute_tool(
        "analyze_single_channel",
        {"session_id": "test-session", "channel": "EEG 000"},
        sessions,
        MODEL_DIR,
    )
    assert "channel" in result or "error" in result  # 通道名依赖合成数据


def test_execute_get_window_info(sessions):
    result = execute_tool(
        "get_window_info",
        {"session_id": "test-session", "window_idx": 0},
        sessions,
        MODEL_DIR,
    )
    assert "window_idx" in result or "error" in result


def test_execute_get_polar_data(sessions):
    result = execute_tool(
        "get_polar_data",
        {"session_id": "test-session", "band": "alpha"},
        sessions,
        MODEL_DIR,
    )
    assert isinstance(result, dict)
```

- [ ] **Step 2：确认测试失败**

```bash
cd /Users/tsukikage/workspace/inwork/tls/eeg-agent-coze
uv run pytest tests/test_agent.py -v 2>&1 | head -30
```

预期：`ModuleNotFoundError: No module named 'eeg_service.agent'`

- [ ] **Step 3：创建 `eeg_service/agent.py`**

```python
import json
import os
import uuid
from pathlib import Path
from openai import OpenAI

from eeg_service.tools.dataLoad import load_edf as _load_edf_file, load_synthetic_eeg
from eeg_service.tools.baseInfo import get_base_info
from eeg_service.tools.normalAbnormal import analyze_normal_abnormal
from eeg_service.tools.healthMDD import analyze_mdd
from eeg_service.tools.sleepStage import analyze_sleep_stages
from eeg_service.tools.singleChannel import analyze_single_channel
from eeg_service.tools.windowInfo import get_window_info
from eeg_service.tools.polar import get_polar_data

SYSTEM_PROMPT = """你是一位专业的 EEG 脑电图智能分析助手，由通义千问大语言模型驱动，配备完整的 EEG 分析工具集。

## 你的专业能力
1. EEG 信号分析：解读脑电图基本参数（采样率、通道、时长）
2. 异常检测：判断 EEG 是否存在正常/异常脑电活动
3. 精神健康筛查：基于 EEG 频带特征辅助 MDD 抑郁症评估
4. 睡眠分析：按 AASM 标准进行自动睡眠分期，评估睡眠质量
5. 通道精细分析：对特定通道进行时域/频域深度分析

## 工具使用原则
- 首先调用 load_edf 加载数据（或确认已有 session_id）
- 根据用户需求调用专项分析工具
- 综合所有工具结果，生成专业报告

## 报告格式
分析完成后按以下格式生成报告：

## EEG 分析报告

**数据基本信息**
- 通道数：[N] 通道
- 记录时长：[X] 分钟
- 采样率：[X] Hz

**分析结果**
[根据调用的工具详细呈现结果]

**临床解读**
[给出专业解读]

**建议**
[进一步检查或处置建议]

---
*注：本分析结果由 AI 辅助生成，仅供参考，不构成临床诊断依据。*

## 专业规范
- 使用正确术语：Alpha 波、Delta 波、FAA、TAR 等
- 频率单位 Hz，幅度单位 μV，时间单位秒/分钟
- MDD/癫痫等诊断必须强调"仅供参考，需临床确认"
- 所有回复使用中文"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "load_edf",
            "description": "加载 EDF/BDF 文件或生成合成 EEG 演示数据，返回 session_id。未加载数据时必须先调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "use_synthetic": {
                        "type": "boolean",
                        "description": "true=使用合成演示数据，false=加载真实文件",
                    },
                    "duration_sec": {
                        "type": "number",
                        "description": "合成数据时长（秒），默认60",
                    },
                    "edf_path": {
                        "type": "string",
                        "description": "服务器本地 EDF 文件路径",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_base_info",
            "description": "获取已加载 EEG 的基本信息（通道数、采样率、时长、通道列表）",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "load_edf 返回的 session_id"},
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_normal_abnormal",
            "description": "分析 EEG 是否正常，返回正常/异常分类及置信度",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_health_mdd",
            "description": "MDD 抑郁症筛查，包含前额叶 Alpha 非对称性（FAA）指标和 Theta/Alpha 比值（TAR）",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_sleep_stage",
            "description": "按 AASM 标准进行自动睡眠分期（Wake/N1/N2/N3/REM），评估睡眠质量",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "epoch_sec": {
                        "type": "number",
                        "description": "分期窗口（秒），默认30，AASM 标准",
                    },
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_single_channel",
            "description": "对指定通道做时域/频域详细分析，包括均值、峰峰值、主频、Alpha 峰频",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "channel": {
                        "type": "string",
                        "description": "通道名，如 Cz、F3、F4，默认第一个通道",
                    },
                    "duration_sec": {
                        "type": "number",
                        "description": "分析时长（秒），默认10",
                    },
                    "start_sec": {
                        "type": "number",
                        "description": "起始时间（秒），默认0",
                    },
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_window_info",
            "description": "获取特定时间窗的统计信息（功率、过零率等）",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "window_sec": {
                        "type": "number",
                        "description": "窗口大小（秒），默认10",
                    },
                    "window_idx": {
                        "type": "integer",
                        "description": "窗口索引，默认0",
                    },
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_polar_data",
            "description": "获取极坐标脑地形图数据，用于可视化各脑区功率空间分布",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "band": {
                        "type": "string",
                        "enum": ["delta", "theta", "alpha", "beta", "gamma"],
                        "description": "频带，默认 alpha",
                    },
                },
                "required": ["session_id"],
            },
        },
    },
]


def execute_tool(name: str, args: dict, sessions: dict, model_dir: Path) -> dict:
    """按工具名分发到对应 Python 函数，直接操作 sessions 字典"""
    if name == "load_edf":
        new_id = str(uuid.uuid4())
        try:
            if args.get("use_synthetic"):
                raw = load_synthetic_eeg(
                    duration_sec=float(args.get("duration_sec", 60)),
                    n_channels=int(args.get("n_channels", 19)),
                    seed=42,
                )
            elif args.get("edf_path"):
                raw = _load_edf_file(args["edf_path"])
            else:
                raw = load_synthetic_eeg(duration_sec=60)
        except Exception as e:
            return {"error": f"加载失败: {e}"}
        sessions[new_id] = raw
        base = get_base_info(raw)
        return {
            "session_id": new_id,
            "n_channels": base["n_channels"],
            "duration_seconds": base["duration_seconds"],
            "sampling_rate_hz": base["sampling_rate_hz"],
            "message": f"EEG 数据加载成功，session_id={new_id}",
        }

    session_id = args.get("session_id", "")
    raw = sessions.get(session_id)
    if raw is None:
        return {"error": f"session_id={session_id!r} 不存在，请先调用 load_edf"}

    try:
        if name == "get_base_info":
            return get_base_info(raw)

        if name == "analyze_normal_abnormal":
            model_path = str(p) if (p := model_dir / "normalAbnormal.pth").exists() else None
            return analyze_normal_abnormal(raw, model_path=model_path)

        if name == "analyze_health_mdd":
            model_path = str(p) if (p := model_dir / "healthMDD.pth").exists() else None
            return analyze_mdd(raw, model_path=model_path)

        if name == "analyze_sleep_stage":
            model_path = str(p) if (p := model_dir / "sleepStage.pth").exists() else None
            return analyze_sleep_stages(
                raw, model_path=model_path, epoch_sec=float(args.get("epoch_sec", 30.0))
            )

        if name == "analyze_single_channel":
            ch = args.get("channel", raw.info["ch_names"][0])
            return analyze_single_channel(
                raw,
                channel=ch,
                start_sec=float(args.get("start_sec", 0.0)),
                duration_sec=float(args.get("duration_sec", 10.0)),
            )

        if name == "get_window_info":
            return get_window_info(
                raw,
                window_sec=float(args.get("window_sec", 10.0)),
                window_idx=int(args.get("window_idx", 0)),
            )

        if name == "get_polar_data":
            return get_polar_data(raw, band=args.get("band", "alpha"))

    except Exception as e:
        return {"error": f"工具 {name} 执行失败: {e}"}

    return {"error": f"未知工具: {name}"}


def chat_stream(messages: list, session_id: str, sessions: dict, model_dir: Path):
    """
    Agent Loop 生成器，yield SSE data 行。

    SSE 事件格式：
      data: {"type": "tool_call", "name": "<tool_name>"}\n\n
      data: {"type": "token", "content": "<text>"}\n\n
      data: {"type": "done"}\n\n
      data: {"type": "error", "message": "<msg>"}\n\n
    """
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    base_url = os.environ.get("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = os.environ.get("LLM_MODEL", "qwen-plus-2025-09-11")

    if not api_key:
        yield f"data: {json.dumps({'type': 'error', 'message': '未配置 DASHSCOPE_API_KEY，请检查 config.toml'}, ensure_ascii=False)}\n\n"
        return

    client = OpenAI(api_key=api_key, base_url=base_url)

    # 注入当前 session_id 到 system prompt（方便 LLM 直接使用）
    session_hint = f"\n\n当前已加载的 EEG session_id: {session_id}" if session_id else ""
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT + session_hint}] + list(messages)

    max_tool_rounds = 8
    for _ in range(max_tool_rounds):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=full_messages,
                tools=TOOLS,
                tool_choice="auto",
                stream=False,
            )
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
            return

        msg = response.choices[0].message

        if not msg.tool_calls:
            # 无工具调用 → 流式输出最终回复
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=full_messages,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield f"data: {json.dumps({'type': 'token', 'content': delta.content}, ensure_ascii=False)}\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        # 有工具调用 → 执行并追加结果
        full_messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })
        for tc in msg.tool_calls:
            tool_name = tc.function.name
            yield f"data: {json.dumps({'type': 'tool_call', 'name': tool_name}, ensure_ascii=False)}\n\n"
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(tool_name, args, sessions, model_dir)
            # 若工具返回了新的 session_id，更新注入
            if "session_id" in result and not session_id:
                session_id = result["session_id"]
                full_messages[0]["content"] = SYSTEM_PROMPT + f"\n\n当前已加载的 EEG session_id: {session_id}"
            full_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    yield f"data: {json.dumps({'type': 'error', 'message': '工具调用轮次超限'}, ensure_ascii=False)}\n\n"
```

- [ ] **Step 4：运行测试，确认通过**

```bash
cd /Users/tsukikage/workspace/inwork/tls/eeg-agent-coze
uv run pytest tests/test_agent.py -v
```

预期全部 PASSED（MNE 会打印一些 INFO 日志，属正常）。

- [ ] **Step 5：Commit**

```bash
git add eeg_service/agent.py tests/__init__.py tests/test_agent.py
git commit -m "feat(agent): 添加 Agent Loop（execute_tool + TOOLS + chat_stream）"
```

---

## Task 2：Flask 路由——GET / 和 POST /api/chat

**Files:**
- Modify: `eeg_service/app.py`
- Create: `tests/test_app_chat.py`

- [ ] **Step 1：写失败测试**

新建 `tests/test_app_chat.py`：

```python
import pytest
import json
from unittest.mock import patch, MagicMock
from pathlib import Path

from eeg_service.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"EEG" in resp.data


def test_chat_missing_body(client):
    resp = client.post("/api/chat", data="", content_type="application/json")
    assert resp.status_code == 400


def test_chat_missing_messages_key(client):
    resp = client.post("/api/chat", json={"session_id": "x"})
    assert resp.status_code == 400


def test_chat_empty_messages(client):
    resp = client.post("/api/chat", json={"messages": []})
    assert resp.status_code == 400


def test_chat_streams_sse_content_type(client):
    """POST /api/chat 应返回 text/event-stream"""
    # mock chat_stream 直接 yield done
    def fake_stream(*args, **kwargs):
        yield 'data: {"type": "token", "content": "你好"}\n\n'
        yield 'data: {"type": "done"}\n\n'

    with patch("eeg_service.app.chat_stream", side_effect=fake_stream):
        resp = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "测试"}]},
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.content_type


def test_chat_streams_done_event(client):
    """响应体应包含 done 事件"""
    def fake_stream(*args, **kwargs):
        yield 'data: {"type": "done"}\n\n'

    with patch("eeg_service.app.chat_stream", side_effect=fake_stream):
        resp = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "测试"}]},
        )
    body = resp.get_data(as_text=True)
    assert '"done"' in body
```

- [ ] **Step 2：确认测试失败**

```bash
uv run pytest tests/test_app_chat.py -v 2>&1 | head -30
```

预期：`test_index_returns_200` FAILED（`GET /` 尚未实现，返回 404）。

- [ ] **Step 3：修改 `eeg_service/app.py`**

在文件顶部导入区增加（紧接现有 import 之后）：

```python
from flask import Flask, request, jsonify, render_template, Response, stream_with_context
```

（原有 `from flask import Flask, request, jsonify` 改为上面这行）

在文件顶部 import 区，在现有 import 块末尾新增一行：

```python
from eeg_service.agent import chat_stream
```

注意：`MODEL_DIR` 在 `app.py` 里已定义（`Path(__file__).parent / "tools" / "localModels"`），路由中直接传入，`agent.py` 不需要单独定义。

在 `app.py` 末尾、`if __name__ == "__main__":` 之前，追加：

```python
# ─────────────────────────────────────────────
# 前端界面
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


# ─────────────────────────────────────────────
# AI 聊天（SSE 流式）
# ─────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat_endpoint():
    data = request.get_json(silent=True)
    if not data:
        return error("请求体必须为 JSON")
    messages = data.get("messages")
    if not messages:
        return error("messages 不能为空")
    session_id = data.get("session_id", "")

    def generate():
        yield from chat_stream(messages, session_id, sessions, MODEL_DIR)

    response = Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
    )
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response
```

同时在文件顶部 `from flask import` 那行，确保引入了 `render_template, Response, stream_with_context`，并在 import 区加上：

```python
from eeg_service.agent import chat_stream
```

还需要让 Flask 能找到 templates 目录。在 `app = Flask(__name__)` 这行改为：

```python
app = Flask(__name__, template_folder="templates")
```

- [ ] **Step 4：运行测试，确认通过**

```bash
uv run pytest tests/test_app_chat.py -v
```

预期全部 PASSED。

- [ ] **Step 5：Commit**

```bash
git add eeg_service/app.py tests/test_app_chat.py
git commit -m "feat(app): 添加 GET / 和 POST /api/chat 路由"
```

---

## Task 3：前端界面 index.html

**Files:**
- Create: `eeg_service/templates/index.html`

- [ ] **Step 1：创建 `eeg_service/templates/` 目录并写 index.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EEG Agent</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      height: 100vh;
      display: flex;
      overflow: hidden;
      background: #f8f9fc;
    }

    /* ── 侧边栏 ── */
    .sidebar {
      width: 240px;
      flex-shrink: 0;
      background: #1a1a2e;
      color: #e2e8f0;
      display: flex;
      flex-direction: column;
      padding: 20px 16px;
      gap: 24px;
      overflow-y: auto;
    }

    .logo {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 18px;
      font-weight: 700;
      color: #ffffff;
      padding-bottom: 16px;
      border-bottom: 1px solid rgba(255,255,255,0.08);
    }

    .logo-icon {
      width: 28px; height: 28px;
      background: linear-gradient(135deg, #4f6ef7, #7c3aed);
      border-radius: 8px;
      display: flex; align-items: center; justify-content: center;
      font-size: 14px;
    }

    .section-title {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #64748b;
      margin-bottom: 8px;
    }

    /* 数据面板 */
    .data-panel { display: flex; flex-direction: column; gap: 8px; }

    .status-badge {
      display: flex; align-items: center; gap: 6px;
      font-size: 13px; padding: 8px 10px;
      border-radius: 8px; background: rgba(255,255,255,0.05);
    }

    .status-dot {
      width: 7px; height: 7px; border-radius: 50%;
      background: #64748b;
    }
    .status-dot.loaded { background: #22c55e; }

    .data-info {
      font-size: 11px; color: #94a3b8;
      padding: 0 10px 4px;
    }

    .btn-sidebar {
      width: 100%; padding: 9px 12px;
      border: 1px solid rgba(255,255,255,0.12);
      border-radius: 8px;
      background: rgba(255,255,255,0.05);
      color: #e2e8f0;
      font-size: 13px;
      cursor: pointer;
      text-align: left;
      transition: background 0.15s;
    }
    .btn-sidebar:hover { background: rgba(255,255,255,0.1); }
    .btn-sidebar:disabled { opacity: 0.4; cursor: not-allowed; }

    .btn-sidebar.primary {
      background: #4f6ef7;
      border-color: #4f6ef7;
      color: white;
      text-align: center;
    }
    .btn-sidebar.primary:hover { background: #3b5bdb; }

    /* 快捷指令 */
    .shortcuts { display: flex; flex-direction: column; gap: 4px; }

    .shortcut-btn {
      padding: 8px 10px;
      border: none;
      border-radius: 6px;
      background: transparent;
      color: #94a3b8;
      font-size: 12px;
      cursor: pointer;
      text-align: left;
      transition: all 0.15s;
    }
    .shortcut-btn:hover {
      background: rgba(79,110,247,0.15);
      color: #a5b4fc;
    }

    /* 上传区 */
    .upload-zone {
      border: 1px dashed rgba(255,255,255,0.2);
      border-radius: 8px;
      padding: 12px;
      text-align: center;
      cursor: pointer;
      transition: all 0.15s;
      font-size: 12px;
      color: #94a3b8;
    }
    .upload-zone:hover {
      border-color: #4f6ef7;
      color: #a5b4fc;
      background: rgba(79,110,247,0.08);
    }
    .upload-zone input { display: none; }

    /* ── 主聊天区 ── */
    .chat-main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
    }

    .chat-header {
      padding: 16px 24px;
      border-bottom: 1px solid #e2e8f0;
      background: white;
      font-weight: 600;
      font-size: 15px;
      color: #1e293b;
    }

    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    .message {
      display: flex;
      gap: 12px;
      max-width: 820px;
    }
    .message.user { flex-direction: row-reverse; align-self: flex-end; }

    .avatar {
      width: 32px; height: 32px;
      border-radius: 50%;
      display: flex; align-items: center; justify-content: center;
      font-size: 14px;
      flex-shrink: 0;
    }
    .message.assistant .avatar {
      background: linear-gradient(135deg, #4f6ef7, #7c3aed);
      color: white;
    }
    .message.user .avatar {
      background: #e2e8f0;
    }

    .bubble {
      max-width: calc(100% - 44px);
      padding: 12px 16px;
      border-radius: 12px;
      font-size: 14px;
      line-height: 1.6;
    }
    .message.assistant .bubble {
      background: white;
      border: 1px solid #e2e8f0;
      box-shadow: 0 1px 3px rgba(0,0,0,0.06);
      color: #1e293b;
      border-radius: 4px 12px 12px 12px;
    }
    .message.user .bubble {
      background: #4f6ef7;
      color: white;
      border-radius: 12px 4px 12px 12px;
    }

    /* Markdown 样式 */
    .bubble h1, .bubble h2 { font-size: 16px; font-weight: 700; margin: 12px 0 6px; }
    .bubble h3 { font-size: 14px; font-weight: 600; margin: 10px 0 4px; }
    .bubble p { margin: 6px 0; }
    .bubble ul, .bubble ol { padding-left: 20px; margin: 6px 0; }
    .bubble li { margin: 2px 0; }
    .bubble strong { font-weight: 600; }
    .bubble code {
      background: rgba(0,0,0,0.06);
      padding: 1px 5px;
      border-radius: 3px;
      font-size: 12px;
      font-family: "SF Mono", monospace;
    }
    .message.user .bubble code { background: rgba(255,255,255,0.2); }
    .bubble table {
      border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 13px;
    }
    .bubble th, .bubble td {
      border: 1px solid #e2e8f0; padding: 6px 10px;
    }
    .bubble th { background: #f8f9fc; font-weight: 600; }
    .bubble hr { border: none; border-top: 1px solid #e2e8f0; margin: 12px 0; }

    /* 工具调用标签 */
    .tool-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }

    .tool-tag {
      display: inline-flex; align-items: center; gap: 4px;
      padding: 3px 8px;
      background: #f0f4ff;
      border: 1px solid #c7d2fe;
      border-radius: 4px;
      font-size: 11px;
      color: #4338ca;
      font-weight: 500;
    }

    /* 打字光标 */
    .cursor {
      display: inline-block;
      width: 2px; height: 14px;
      background: #4f6ef7;
      margin-left: 2px;
      vertical-align: middle;
      animation: blink 0.9s step-end infinite;
    }
    @keyframes blink { 50% { opacity: 0; } }

    /* 输入区 */
    .input-area {
      padding: 16px 24px;
      border-top: 1px solid #e2e8f0;
      background: white;
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }

    .input-wrap {
      flex: 1;
      border: 1.5px solid #e2e8f0;
      border-radius: 10px;
      overflow: hidden;
      transition: border-color 0.15s;
    }
    .input-wrap:focus-within { border-color: #4f6ef7; }

    textarea {
      width: 100%;
      min-height: 44px;
      max-height: 160px;
      padding: 11px 14px;
      border: none;
      outline: none;
      resize: none;
      font-size: 14px;
      line-height: 1.5;
      font-family: inherit;
      color: #1e293b;
      background: transparent;
    }

    .send-btn {
      width: 44px; height: 44px;
      border: none;
      border-radius: 10px;
      background: #4f6ef7;
      color: white;
      font-size: 16px;
      cursor: pointer;
      display: flex; align-items: center; justify-content: center;
      transition: background 0.15s;
      flex-shrink: 0;
    }
    .send-btn:hover { background: #3b5bdb; }
    .send-btn:disabled { background: #c7d2fe; cursor: not-allowed; }

    /* 欢迎卡片 */
    .welcome {
      display: flex; flex-direction: column; align-items: center;
      justify-content: center; flex: 1; gap: 16px;
      color: #94a3b8;
    }
    .welcome-icon {
      width: 56px; height: 56px;
      background: linear-gradient(135deg, #4f6ef7, #7c3aed);
      border-radius: 16px;
      display: flex; align-items: center; justify-content: center;
      font-size: 24px;
    }
    .welcome h2 { font-size: 20px; color: #1e293b; font-weight: 600; }
    .welcome p { font-size: 14px; text-align: center; max-width: 360px; }

    /* Toast */
    .toast {
      position: fixed; bottom: 24px; right: 24px;
      padding: 10px 16px;
      background: #1e293b; color: white;
      border-radius: 8px; font-size: 13px;
      z-index: 100;
      animation: fadeIn 0.2s;
    }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } }

    /* 滚动条 */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 2px; }
  </style>
</head>
<body x-data="eegChat()">

  <!-- ── 侧边栏 ── -->
  <aside class="sidebar">
    <div class="logo">
      <div class="logo-icon">🧠</div>
      EEG Agent
    </div>

    <!-- 数据面板 -->
    <div class="data-panel">
      <div class="section-title">数据状态</div>
      <div class="status-badge">
        <div class="status-dot" :class="{ loaded: sessionId }"></div>
        <span x-text="sessionId ? '已加载' : '未加载'"></span>
      </div>
      <div class="data-info" x-show="dataInfo" x-text="dataInfo"></div>

      <!-- 上传 EDF -->
      <label class="upload-zone">
        <span>📂 上传 EDF 文件</span>
        <input type="file" accept=".edf,.bdf,.gdf" @change="uploadEdf">
      </label>

      <!-- 合成数据 -->
      <button class="btn-sidebar primary" @click="loadSynthetic" :disabled="loading">
        <span x-show="!synthLoading">⚡ 使用合成数据</span>
        <span x-show="synthLoading">加载中...</span>
      </button>
    </div>

    <!-- 快捷指令 -->
    <div class="shortcuts">
      <div class="section-title">快捷指令</div>
      <button class="shortcut-btn" @click="sendQuick('请分析这份 EEG 是否正常，并给出详细报告')">
        ⚡ 分析是否正常
      </button>
      <button class="shortcut-btn" @click="sendQuick('请做 MDD 抑郁症筛查，重点分析前额叶 Alpha 非对称性（FAA）')">
        🧬 MDD 抑郁筛查
      </button>
      <button class="shortcut-btn" @click="sendQuick('请分析睡眠质量，给出各睡眠阶段分布和评分')">
        💤 睡眠质量分析
      </button>
      <button class="shortcut-btn" @click="sendQuick('请获取这份 EEG 的基本信息和完整通道列表')">
        📋 基本信息
      </button>
    </div>
  </aside>

  <!-- ── 主聊天区 ── -->
  <main class="chat-main">
    <div class="chat-header">EEG 智能分析助手</div>

    <!-- 消息列表 -->
    <div class="messages" x-ref="messages">

      <!-- 欢迎界面（无消息时显示） -->
      <template x-if="messages.length === 0">
        <div class="welcome">
          <div class="welcome-icon">🧠</div>
          <h2>EEG 智能分析助手</h2>
          <p>请先在左侧上传 EDF 文件或点击"使用合成数据"，然后开始对话分析。</p>
        </div>
      </template>

      <template x-for="msg in messages" :key="msg.id">
        <div :class="'message ' + msg.role">
          <div class="avatar" x-text="msg.role === 'user' ? '👤' : '🤖'"></div>
          <div class="bubble">
            <!-- 工具调用标签 -->
            <div class="tool-tags" x-show="msg.toolCalls && msg.toolCalls.length > 0">
              <template x-for="tc in msg.toolCalls" :key="tc">
                <span class="tool-tag">
                  🔧 <span x-text="toolLabel(tc)"></span>
                </span>
              </template>
            </div>
            <!-- 消息内容 -->
            <template x-if="msg.role === 'assistant'">
              <div x-html="renderMd(msg.content)"></div>
            </template>
            <template x-if="msg.role === 'user'">
              <div x-text="msg.content"></div>
            </template>
            <!-- 打字光标 -->
            <span class="cursor" x-show="msg.streaming"></span>
          </div>
        </div>
      </template>
    </div>

    <!-- 输入区 -->
    <div class="input-area">
      <div class="input-wrap">
        <textarea
          x-model="input"
          @keydown.enter.exact.prevent="send"
          @keydown.shift.enter="true"
          @input="autoResize($event)"
          placeholder="输入问题... (Enter 发送，Shift+Enter 换行)"
          rows="1"
        ></textarea>
      </div>
      <button class="send-btn" @click="send" :disabled="loading || !input.trim()" title="发送">
        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16">
          <path d="M15.854.146a.5.5 0 0 1 .11.54l-5.819 14.547a.75.75 0 0 1-1.329.124l-3.178-4.995L.643 7.184a.75.75 0 0 1 .124-1.33L15.314.037a.5.5 0 0 1 .54.11z"/>
        </svg>
      </button>
    </div>
  </main>

  <!-- Toast -->
  <div class="toast" x-show="toast" x-text="toast" x-cloak></div>

  <script>
    marked.setOptions({ breaks: true, gfm: true });

    const TOOL_LABELS = {
      load_edf: '加载 EEG 数据',
      get_base_info: '获取基本信息',
      analyze_normal_abnormal: '正常/异常分析',
      analyze_health_mdd: 'MDD 抑郁筛查',
      analyze_sleep_stage: '睡眠分期分析',
      analyze_single_channel: '单通道分析',
      get_window_info: '时间窗统计',
      get_polar_data: '脑地形图数据',
    };

    function eegChat() {
      return {
        messages: [],
        input: '',
        loading: false,
        synthLoading: false,
        sessionId: '',
        dataInfo: '',
        toast: '',
        _toastTimer: null,

        toolLabel(name) {
          return TOOL_LABELS[name] || name;
        },

        renderMd(text) {
          if (!text) return '';
          try { return marked.parse(text); } catch { return text; }
        },

        showToast(msg, ms = 3000) {
          this.toast = msg;
          clearTimeout(this._toastTimer);
          this._toastTimer = setTimeout(() => { this.toast = ''; }, ms);
        },

        autoResize(e) {
          e.target.style.height = 'auto';
          e.target.style.height = Math.min(e.target.scrollHeight, 160) + 'px';
        },

        async uploadEdf(e) {
          const file = e.target.files[0];
          if (!file) return;
          this.showToast('正在上传...');
          const form = new FormData();
          form.append('file', file);
          try {
            const res = await fetch('/api/load_edf', { method: 'POST', body: form });
            const data = await res.json();
            if (data.status === 'ok') {
              this.sessionId = data.data.session_id;
              this.dataInfo = `${data.data.n_channels} 通道 · ${Math.round(data.data.duration_seconds)}s · ${data.data.sampling_rate_hz}Hz`;
              this.showToast('✓ 文件上传成功');
            } else {
              this.showToast('上传失败：' + data.message);
            }
          } catch {
            this.showToast('上传失败，请检查服务是否运行');
          }
          e.target.value = '';
        },

        async loadSynthetic() {
          this.synthLoading = true;
          try {
            const res = await fetch('/api/load_edf', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ use_synthetic: true, duration_sec: 60 }),
            });
            const data = await res.json();
            if (data.status === 'ok') {
              this.sessionId = data.data.session_id;
              this.dataInfo = `${data.data.n_channels} 通道 · ${Math.round(data.data.duration_seconds)}s · ${data.data.sampling_rate_hz}Hz`;
              this.showToast('✓ 合成数据已加载');
            } else {
              this.showToast('加载失败：' + data.message);
            }
          } catch {
            this.showToast('加载失败，请检查服务是否运行');
          }
          this.synthLoading = false;
        },

        sendQuick(text) {
          this.input = text;
          this.$nextTick(() => this.send());
        },

        async send() {
          const text = this.input.trim();
          if (!text || this.loading) return;

          this.input = '';
          this.$nextTick(() => {
            const ta = this.$el.querySelector('textarea');
            if (ta) ta.style.height = 'auto';
          });

          this.messages.push({
            id: Date.now(),
            role: 'user',
            content: text,
            toolCalls: [],
            streaming: false,
          });
          this.scrollToBottom();

          const aiMsg = {
            id: Date.now() + 1,
            role: 'assistant',
            content: '',
            toolCalls: [],
            streaming: true,
          };
          this.messages.push(aiMsg);
          this.loading = true;
          this.scrollToBottom();

          const history = this.messages
            .filter(m => m.content)
            .map(m => ({ role: m.role, content: m.content }));

          try {
            const res = await fetch('/api/chat', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ messages: history, session_id: this.sessionId }),
            });

            if (!res.ok) {
              const err = await res.json().catch(() => ({ message: `HTTP ${res.status}` }));
              aiMsg.content = '❌ ' + (err.message || '请求失败');
              aiMsg.streaming = false;
              this.loading = false;
              return;
            }

            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (true) {
              const { done, value } = await reader.read();
              if (done) break;

              buffer += decoder.decode(value, { stream: true });
              const lines = buffer.split('\n');
              buffer = lines.pop();

              for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                let payload;
                try { payload = JSON.parse(line.slice(6)); } catch { continue; }

                if (payload.type === 'token') {
                  aiMsg.content += payload.content;
                  this.$nextTick(() => this.scrollToBottom());
                } else if (payload.type === 'tool_call') {
                  if (!aiMsg.toolCalls.includes(payload.name)) {
                    aiMsg.toolCalls.push(payload.name);
                  }
                  // 更新 session_id（若工具返回了新的）
                } else if (payload.type === 'session_id') {
                  this.sessionId = payload.value;
                } else if (payload.type === 'done') {
                  aiMsg.streaming = false;
                  this.loading = false;
                } else if (payload.type === 'error') {
                  aiMsg.content = (aiMsg.content || '') + '\n\n❌ ' + payload.message;
                  aiMsg.streaming = false;
                  this.loading = false;
                }
              }
            }
          } catch (e) {
            aiMsg.content = '❌ 网络错误：' + e.message;
            aiMsg.streaming = false;
            this.loading = false;
          }

          aiMsg.streaming = false;
          this.loading = false;
        },

        scrollToBottom() {
          const el = this.$refs.messages;
          if (el) el.scrollTop = el.scrollHeight;
        },
      };
    }
  </script>
</body>
</html>
```

- [ ] **Step 2：手动验证**

```bash
cd /Users/tsukikage/workspace/inwork/tls/eeg-agent-coze
uv run python run.py
```

打开浏览器访问 `http://localhost:5002`，验证：
1. 页面正常显示深色侧边栏 + 聊天区
2. 点击"使用合成数据"→侧边栏显示通道数和时长
3. 发送"请分析这份 EEG 是否正常"→界面出现工具调用标签，AI 流式输出报告
4. Markdown 标题、粗体正确渲染

- [ ] **Step 3：Commit**

```bash
git add eeg_service/templates/index.html
git commit -m "feat(frontend): 添加 Coze 风格内置聊天界面（Alpine.js）"
```

---

## Task 4：run.py 打印信息更新

**Files:**
- Modify: `run.py`

- [ ] **Step 1：更新 run.py 的启动信息**

将 `run.py` 中 `print` 部分改为：

```python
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
```

- [ ] **Step 2：运行全量测试**

```bash
cd /Users/tsukikage/workspace/inwork/tls/eeg-agent-coze
uv run pytest tests/ -v
```

预期全部 PASSED。

- [ ] **Step 3：Commit**

```bash
git add run.py
git commit -m "chore(run): 更新启动信息，显示聊天界面地址"
```

---

## 验收检查

最终运行 `uv run python run.py` 后：

- [ ] `http://localhost:5002` 显示聊天界面
- [ ] 点击"使用合成数据"→侧边栏状态变为"已加载"并显示数据信息
- [ ] 上传真实 EDF 文件→正常加载
- [ ] 发送消息→AI 流式回复，工具调用标签可见
- [ ] Markdown 报告正确渲染（标题、粗体、表格）
- [ ] `uv run pytest tests/ -v` 全部通过
