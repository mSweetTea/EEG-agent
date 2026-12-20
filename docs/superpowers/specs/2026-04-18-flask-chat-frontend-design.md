# EEG Agent 内置前端设计文档

**日期**：2026-04-18  
**状态**：待实现

---

## 背景

原项目使用 Coze Studio（Docker 容器，端口 8888）作为对话前端，通义千问 LLM 驱动 Agent，通过插件调用 Flask EEG 分析服务（端口 5002）。

目标：去掉 Coze Studio，将聊天界面直接内置到 Flask 服务中，保留完整的 AI 对话与工具调用能力。

---

## 目标

- Flask 服务同时提供 EEG 分析 API 和聊天界面
- 用户通过浏览器访问 `http://localhost:5002` 即可使用
- 保留原有 AI 对话体验（通义千问 + 工具调用）
- 支持 EDF 文件上传
- 流式输出（SSE 打字机效果）
- Coze Studio 风格界面

---

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端 | Flask（现有），openai SDK（新增） |
| 前端 | HTML + CSS + Alpine.js（CDN）+ marked.js（CDN） |
| LLM | 通义千问 `qwen-plus`，via OpenAI 兼容 API |
| 流式 | Server-Sent Events（SSE） |

---

## 架构

```
浏览器（index.html + Alpine.js）
    │
    ├── GET  /                  → 返回 index.html（Flask templates）
    ├── POST /api/load_edf      → 上传 EDF，返回 session_id（已有）
    └── POST /api/chat          → SSE 流式对话（新增，请求体含消息历史）
              │
              └── Agent Loop（新增 eeg_service/agent.py）
                    ├── 维护消息历史（含 system prompt）
                    ├── 调 Qwen LLM（openai SDK，tool_choice=auto）
                    ├── 解析 tool_calls，直接调 Python 函数（不走 HTTP）
                    ├── 将工具结果追加到消息历史，再次调 LLM
                    └── 将最终文本 token 通过 SSE yield 给前端
```

**关键决策**：Agent Loop 直接调用 Python 工具函数（`analyze_mdd(raw, ...)` 等），不绕 HTTP 自调，减少延迟和复杂度。

---

## 新增文件

```
eeg_service/
├── agent.py              # Agent Loop：LLM 调用 + 工具执行 + SSE 生成
└── templates/
    └── index.html        # 单文件前端（Alpine.js + marked.js via CDN）
```

`app.py` 新增两个路由：
- `GET /` → `render_template("index.html")`
- `POST /api/chat` → `agent.chat_stream()`（SSE，请求体：`{messages: [...], session_id: "..."}`）

---

## Agent Loop 设计（`agent.py`）

### 工具定义（OpenAI function calling 格式）

共 8 个工具，对应现有 Flask API：

| 工具名 | 对应函数 | 必填参数 |
|--------|----------|----------|
| `load_edf` | `load_edf / load_synthetic_eeg` | `use_synthetic` 或 `edf_path` |
| `get_base_info` | `get_base_info(raw)` | `session_id` |
| `analyze_normal_abnormal` | `analyze_normal_abnormal(raw)` | `session_id` |
| `analyze_health_mdd` | `analyze_mdd(raw)` | `session_id` |
| `analyze_sleep_stage` | `analyze_sleep_stages(raw)` | `session_id`, `epoch_sec` |
| `analyze_single_channel` | `analyze_single_channel(raw)` | `session_id`, `channel` |
| `get_window_info` | `get_window_info(raw)` | `session_id`, `window_idx` |
| `get_polar_data` | `get_polar_data(raw)` | `session_id`, `band` |

### 循环逻辑

```
1. 接收用户消息，追加到 messages
2. 调用 Qwen（stream=False，工具阶段不流式，等结果再 SSE）
3. 若 response 含 tool_calls：
   a. 通过 SSE 发送工具调用标签事件（前端显示 "🔧 analyze_health_mdd"）
   b. 执行对应 Python 函数，拿到 JSON 结果
   c. 追加 tool 消息到 messages
   d. 回到步骤 2
4. 无 tool_calls 时，以流式（stream=True）再次调用 LLM 生成最终回复
5. 将每个 token 通过 SSE yield 给前端
```

### SSE 事件格式

```
data: {"type": "tool_call", "name": "analyze_health_mdd"}\n\n
data: {"type": "token", "content": "根据"}\n\n
data: {"type": "token", "content": "分析结果"}\n\n
data: {"type": "done"}\n\n
```

### 会话管理

- `session_id`（EEG 数据）由前端维护，随每次 `/api/chat` 请求一起发送
- 消息历史（`messages`）由前端维护，每次请求携带完整历史（POST body）
- `/api/chat` 请求体格式：`{"session_id": "...", "messages": [{"role": "user", "content": "..."}]}`
- 前端用 `fetch()` + `response.body.getReader()` 读取流（非 EventSource，因为需要 POST）
- 无服务端状态（除现有 EEG sessions 字典外）

---

## 界面设计

### 布局

```
┌──────────────────────────────────────────────────────┐
│  左侧栏（240px，深色 #1a1a2e）  │  主聊天区（白底）  │
│  ─────────────────────────────  │                    │
│  EEG Agent [Logo]               │  消息气泡列表      │
│                                 │                    │
│  ── 数据面板 ──                  │  工具调用标签      │
│  状态: 未加载                   │  流式文本输出      │
│  [上传 EDF 文件]                │                    │
│  [使用合成数据]                 │  ──────────────    │
│                                 │  输入框 + 发送按钮 │
│  ── 快捷指令 ──                  │                    │
│  · 分析是否正常                 │                    │
│  · MDD 抑郁筛查                 │                    │
│  · 睡眠质量分析                 │                    │
└──────────────────────────────────────────────────────┘
```

### 配色

| 元素 | 颜色 |
|------|------|
| 左侧栏背景 | `#1a1a2e` |
| 主区背景 | `#f8f9fc` |
| 强调色（按钮/链接） | `#4f6ef7` |
| AI 消息气泡 | `#ffffff` 带阴影 |
| 用户消息气泡 | `#4f6ef7` 白字 |
| 工具调用标签 | `#f0f4ff` 蓝色边框 |

### 交互细节

- EDF 上传：点击或拖拽，上传成功后侧边栏显示文件信息（通道数、时长）
- 合成数据：点击按钮直接加载，侧边栏更新状态
- 工具调用时显示 `🔧 正在调用 analyze_health_mdd...` 标签
- AI 回复支持 Markdown 渲染（marked.js），标题、表格、粗体正常显示
- 快捷指令点击后自动填入输入框并发送
- 输入框支持 `Enter` 发送、`Shift+Enter` 换行

---

## 不在本次范围内

- 多会话持久化（刷新页面后历史清空）
- 用户认证
- 移动端适配
- 深色模式切换

---

## 验收标准

1. 访问 `http://localhost:5002` 可看到聊天界面
2. 点击"使用合成数据"后侧边栏显示数据已加载
3. 发送"请分析这份 EEG 是否正常"后，界面依次显示工具调用标签和流式 AI 回复
4. 上传真实 EDF 文件后同样可以正常分析
5. AI 回复中的 Markdown（标题、粗体）正确渲染
