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
                    n_channels=19,
                    seed=42,
                )
            elif args.get("edf_path"):
                edf_path = Path(args["edf_path"]).resolve()
                data_dir = Path(__file__).parent.parent / "data"
                try:
                    edf_path.relative_to(data_dir.resolve())
                except ValueError:
                    return {"error": f"路径不被允许，只能访问项目 data/ 目录下的文件"}
                if not edf_path.exists():
                    return {"error": f"文件不存在: {edf_path}"}
                raw = _load_edf_file(str(edf_path))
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

        full_messages.append({
            "role": "assistant",
            "content": msg.content or "",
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
            if "session_id" in result and not session_id:
                session_id = result["session_id"]
                full_messages[0]["content"] = SYSTEM_PROMPT + f"\n\n当前已加载的 EEG session_id: {session_id}"
            full_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    yield f"data: {json.dumps({'type': 'error', 'message': '工具调用轮次超限'}, ensure_ascii=False)}\n\n"
