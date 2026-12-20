# EEG Agent

基于通义千问和 Function Calling 的脑电分析智能体。用户可以上传脑电文件或使用合成数据，通过自然语言调用分析工具，获取流式生成的中文分析报告。

> 本项目用于研究和功能演示，不构成医疗器械或临床诊断依据。当前仓库不包含训练好的模型权重，部分分类结果来自随机初始化模型，不能用于评估实际诊断性能。

## 功能

- 智能体调用：大模型根据用户请求选择工具，服务直接执行本地 Python 函数，将结果回填给模型，最多进行 8 轮工具调用。
- 脑电处理：支持文件加载、信号滤波与重采样、频带功率计算，以及时域和频域特征分析。
- 多任务分析：提供正常/异常分类、抑郁症相关特征分析、睡眠分期、时间窗统计和脑区功率分布数据。
- 对话界面：上传数据后进行多轮交流，使用 SSE 展示工具调用过程和流式回复。

## 工作流程

```text
浏览器上传脑电数据 / 选择合成数据
        ↓
Flask 加载数据并创建内存会话
        ↓
用户提问 → 通义千问选择工具 → 本地执行工具 → 结果回填模型
                      ↑__________________________↓
        ↓
SSE 返回工具调用状态与流式分析报告
```

工具集包含 `load_edf`、`get_base_info`、`analyze_normal_abnormal`、`analyze_health_mdd`、`analyze_sleep_stage`、`analyze_single_channel`、`get_window_info` 和 `get_polar_data`。项目使用 MNE、SciPy 处理信号，使用 PyTorch 定义分类模型。

## 快速开始

环境要求为 Python 3.11 及以上、[uv](https://docs.astral.sh/uv/) 和可用的通义千问 API Key。启动脚本使用 Python 标准库 `tomllib`，因此这里使用 Python 3.11。

```bash
git clone https://github.com/mSweetTea/EEG-agent.git
cd EEG-agent
uv sync
```

设置 API Key。以下 PowerShell 命令仅对当前终端会话生效：

```powershell
$env:DASHSCOPE_API_KEY = "你的 API Key"
uv run python run.py
```

macOS 或 Linux：

```bash
export DASHSCOPE_API_KEY="你的 API Key"
uv run python run.py
```

打开 <http://localhost:9999>，上传文件或选择合成数据，然后输入例如“介绍这段脑电数据的基本信息”或“分析 F3 通道的频带功率”。也可以将 `config.example.toml` 复制为 `config.toml` 并填写配置。`config.toml` 不应提交到仓库。

可选环境变量 `LLM_BASE_URL` 和 `LLM_MODEL` 分别设置兼容 OpenAI 接口的服务地址和模型名称，默认使用通义千问兼容接口及 `qwen-plus-2025-09-11`。配置文件中的服务端口默认为 `9999`。

## 数据与模型

- 仓库不包含原始脑电数据集和模型权重。可以在网页上传 EDF 文件，也可以使用合成数据体验流程。接口接受 `.edf`、`.bdf`、`.gdf` 扩展名，但当前加载器统一调用 MNE 的 EDF 读取函数，BDF/GDF 的兼容性需要自行验证。
- 智能体通过路径加载文件时限制在项目的 `data/` 目录内。网页上传文件不受该目录限制。
- 如有适配当前模型结构和输入通道数的权重，可分别放置于 `eeg_service/tools/localModels/normalAbnormal.pth`、`healthMDD.pth` 和 `sleepStage.pth`。未提供或加载失败时，代码仍可能使用随机初始化权重推理，输出仅供演示。
- 睡眠分期在数据中存在足够的睡眠标注时优先使用标注，否则使用模型预测。报告中的睡眠评分和部分风险判断包含启发式规则。
- 会话保存在服务进程内存中，重启后丢失。当前服务未提供用户认证，默认监听所有网络接口，适合受信任的本地环境；部署到公共网络前需补充认证、访问控制和安全加固。

## API

| 方法和路径 | 功能 |
| --- | --- |
| `GET /health` | 服务状态 |
| `POST /api/load_edf` | 上传文件、指定本地路径或创建合成数据，返回 `session_id` |
| `POST /api/chat` | 发送 `messages` 和可选的 `session_id`，以 SSE 返回对话 |
| `GET /api/base_info` | 数据基本信息 |
| `GET /api/normal_abnormal` | 正常/异常分析 |
| `GET /api/health_mdd` | 抑郁症相关分析 |
| `GET /api/sleep_stage` | 睡眠分期 |
| `GET /api/single_channel` | 单通道分析 |
| `GET /api/window_info` | 时间窗统计 |
| `GET /api/polar_data` | 频带脑区功率分布数据 |
| `GET /api/sessions` | 列出内存会话 |
| `DELETE /api/sessions/<session_id>` | 删除指定会话 |

分析接口使用查询参数 `session_id`。聊天接口的 SSE 事件类型包括 `tool_call`、`token`、`done` 和 `error`。

## 测试与评估

```bash
uv run pytest tests -q
```

评估脚本需要先启动服务，默认访问 `http://localhost:9999`，可通过 `EEG_SERVICE_URL` 修改地址：

```bash
uv run python eval/mdd_eval.py --data_dir data/MDD
uv run python eval/sleep_eval.py --data_dir data/sleep --max_files 10
```

MDD 脚本查找指定目录下的 EDF 文件，睡眠评估脚本查找 `*PSG.edf`。没有找到对应文件时会运行合成数据演示。合成演示结果不代表真实数据集上的性能。使用真实数据时，请自行准备并遵守数据集的使用条款。

## 项目结构

```text
eeg_service/
  agent.py          智能体循环、工具定义与调度
  app.py            Flask API 和 SSE 对话接口
  tools/            脑电加载、预处理与分析工具
  templates/        对话页面
  utils/            辅助工具
eval/               评估脚本
knowledge/          脑电知识资料
tests/              自动化测试
run.py              服务启动入口
```

`knowledge/` 存放参考资料，当前 Agent 调用链未接入检索增强生成（RAG）。
