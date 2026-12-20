"""
app.py - EEG 工具 Flask 服务
提供 REST API 供 聊天界面和 REST API
端口: 9999
"""
import os
import uuid
import tempfile
import traceback
from pathlib import Path
from typing import Optional

from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from flask_cors import CORS

# 添加父目录到 sys.path，确保工具模块可以被正确导入
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from eeg_service.tools.dataLoad import load_edf, load_synthetic_eeg
from eeg_service.tools.baseInfo import get_base_info
from eeg_service.tools.normalAbnormal import analyze_normal_abnormal
from eeg_service.tools.healthMDD import analyze_mdd
from eeg_service.tools.sleepStage import analyze_sleep_stages
from eeg_service.tools.singleChannel import analyze_single_channel
from eeg_service.tools.windowInfo import get_window_info
from eeg_service.tools.polar import get_polar_data
from eeg_service.agent import chat_stream

app = Flask(__name__, template_folder="templates")
CORS(app)  # 允许跨域（Coze Studio Docker 内访问）

# 内存 session 存储：session_id -> mne.io.BaseRaw
sessions: dict = {}

# 模型权重目录
MODEL_DIR = Path(__file__).parent / "tools" / "localModels"

# 临时文件目录
UPLOAD_DIR = Path(tempfile.gettempdir()) / "eeg_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def _get_session(session_id: str):
    """获取 session 中的 Raw 对象，不存在则返回 None"""
    return sessions.get(session_id)


def success(data: dict, status: int = 200):
    return jsonify({"status": "ok", "data": data}), status


def error(msg: str, status: int = 400):
    return jsonify({"status": "error", "message": msg}), status


# ─────────────────────────────────────────────
# 健康检查
# ─────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health_check():
    return success({"service": "EEG Analysis Service", "version": "1.0.0", "sessions_active": len(sessions)})


# ─────────────────────────────────────────────
# Phase 1：加载 EDF 文件
# ─────────────────────────────────────────────
@app.route("/api/load_edf", methods=["POST"])
def load_edf_endpoint():
    """
    加载 EDF 文件，返回 session_id

    请求格式（multipart/form-data）:
      - file: EDF 文件（binary）

    或 JSON body:
      - edf_path: 服务器本地 EDF 文件路径
      - use_synthetic: true/false（使用合成数据演示）
      - duration_sec: 合成数据时长（默认60秒）
    """
    try:
        session_id = str(uuid.uuid4())

        # 方式1：上传文件
        if "file" in request.files:
            f = request.files["file"]
            if f.filename == "":
                return error("未选择文件")
            ext = Path(f.filename).suffix.lower()
            if ext not in [".edf", ".bdf", ".gdf"]:
                return error(f"不支持的文件格式: {ext}")

            save_path = UPLOAD_DIR / f"{session_id}{ext}"
            f.save(str(save_path))
            raw = load_edf(str(save_path))
            source = f"uploaded:{f.filename}"

        # 方式2：服务器本地路径
        elif request.is_json and request.json.get("edf_path"):
            edf_path = request.json["edf_path"]
            raw = load_edf(edf_path)
            source = f"local:{edf_path}"

        # 方式3：合成数据（演示用）
        elif request.is_json and request.json.get("use_synthetic"):
            duration = float(request.json.get("duration_sec", 60.0))
            n_channels = int(request.json.get("n_channels", 19))
            seed = int(request.json.get("seed", 42))
            raw = load_synthetic_eeg(duration_sec=duration, n_channels=n_channels, seed=seed)
            source = "synthetic"
        else:
            return error("请提供 file（multipart上传）、edf_path（本地路径）或 use_synthetic=true")

        sessions[session_id] = raw

        # 返回基本信息
        base = get_base_info(raw)
        return success({
            "session_id": session_id,
            "source": source,
            "n_channels": base["n_channels"],
            "duration_seconds": base["duration_seconds"],
            "sampling_rate_hz": base["sampling_rate_hz"],
            "message": f"EEG 数据加载成功，session_id={session_id}"
        })

    except Exception as e:
        return error(f"加载失败: {str(e)}\n{traceback.format_exc()}", 500)


# ─────────────────────────────────────────────
# Phase 2：基本信息
# ─────────────────────────────────────────────
@app.route("/api/base_info", methods=["GET"])
def base_info_endpoint():
    """
    获取 EEG 基本元信息

    Query params:
      - session_id: str（必填）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        result = get_base_info(raw)
        return success(result)
    except Exception as e:
        return error(f"获取基本信息失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Phase 3：正常/异常分析
# ─────────────────────────────────────────────
@app.route("/api/normal_abnormal", methods=["GET"])
def normal_abnormal_endpoint():
    """
    EEG 正常/异常分类

    Query params:
      - session_id: str（必填）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        model_path = str(MODEL_DIR / "normalAbnormal.pth") if (MODEL_DIR / "normalAbnormal.pth").exists() else None
        result = analyze_normal_abnormal(raw, model_path=model_path)
        return success(result)
    except Exception as e:
        return error(f"正常/异常分析失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Phase 4：MDD 检测
# ─────────────────────────────────────────────
@app.route("/api/health_mdd", methods=["GET"])
def health_mdd_endpoint():
    """
    MDD 抑郁症筛查

    Query params:
      - session_id: str（必填）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        model_path = str(MODEL_DIR / "healthMDD.pth") if (MODEL_DIR / "healthMDD.pth").exists() else None
        result = analyze_mdd(raw, model_path=model_path)
        return success(result)
    except Exception as e:
        return error(f"MDD 分析失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Phase 5：睡眠分期
# ─────────────────────────────────────────────
@app.route("/api/sleep_stage", methods=["GET"])
def sleep_stage_endpoint():
    """
    睡眠分期分析

    Query params:
      - session_id: str（必填）
      - epoch_sec: float（默认30.0，AASM标准）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        epoch_sec = float(request.args.get("epoch_sec", 30.0))
        model_path = str(MODEL_DIR / "sleepStage.pth") if (MODEL_DIR / "sleepStage.pth").exists() else None
        result = analyze_sleep_stages(raw, model_path=model_path, epoch_sec=epoch_sec)
        return success(result)
    except Exception as e:
        return error(f"睡眠分期分析失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Phase 6：单通道分析
# ─────────────────────────────────────────────
@app.route("/api/single_channel", methods=["GET"])
def single_channel_endpoint():
    """
    单通道时域/频域分析

    Query params:
      - session_id: str（必填）
      - channel: str（通道名，默认 Cz）
      - start_sec: float（起始时间，默认0）
      - duration_sec: float（分析时长，默认10秒）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        channel = request.args.get("channel", raw.info["ch_names"][0] if raw.info["ch_names"] else "Cz")
        start_sec = float(request.args.get("start_sec", 0.0))
        duration_sec = float(request.args.get("duration_sec", 10.0))
        result = analyze_single_channel(raw, channel=channel, start_sec=start_sec, duration_sec=duration_sec)
        return success(result)
    except Exception as e:
        return error(f"单通道分析失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Phase 7：时间窗信息
# ─────────────────────────────────────────────
@app.route("/api/window_info", methods=["GET"])
def window_info_endpoint():
    """
    时间窗统计信息

    Query params:
      - session_id: str（必填）
      - window_sec: float（窗口大小，默认10秒）
      - window_idx: int（窗口索引，默认0）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        window_sec = float(request.args.get("window_sec", 10.0))
        window_idx = int(request.args.get("window_idx", 0))
        result = get_window_info(raw, window_sec=window_sec, window_idx=window_idx)
        return success(result)
    except Exception as e:
        return error(f"时间窗信息获取失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Phase 8：极坐标脑地形图数据
# ─────────────────────────────────────────────
@app.route("/api/polar_data", methods=["GET"])
def polar_data_endpoint():
    """
    极坐标脑地形图数据

    Query params:
      - session_id: str（必填）
      - band: str（频带，delta/theta/alpha/beta/gamma，默认alpha）
    """
    session_id = request.args.get("session_id")
    if not session_id:
        return error("缺少 session_id 参数")

    raw = _get_session(session_id)
    if raw is None:
        return error(f"session_id={session_id} 不存在或已过期", 404)

    try:
        band = request.args.get("band", "alpha")
        result = get_polar_data(raw, band=band)
        return success(result)
    except Exception as e:
        return error(f"脑地形图数据生成失败: {str(e)}", 500)


# ─────────────────────────────────────────────
# Session 管理
# ─────────────────────────────────────────────
@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    """列出所有活跃的 session"""
    session_list = []
    for sid, raw in sessions.items():
        session_list.append({
            "session_id": sid,
            "n_channels": len(raw.info["ch_names"]),
            "duration_sec": round(raw.times[-1], 2)
        })
    return success({"sessions": session_list, "count": len(session_list)})


@app.route("/api/sessions/<session_id>", methods=["DELETE"])
def delete_session(session_id: str):
    """删除指定 session，释放内存"""
    if session_id in sessions:
        del sessions[session_id]
        return success({"message": f"Session {session_id} 已删除"})
    return error(f"session_id={session_id} 不存在", 404)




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
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and "role" in m and "content" in m for m in messages
    ):
        return error("messages 必须是包含 role 和 content 字段的对象列表")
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 9999))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    print(f"EEG Analysis Service 启动在 http://localhost:{port}")
    print(f"模型目录: {MODEL_DIR}")
    print(f"上传目录: {UPLOAD_DIR}")
    app.run(host="0.0.0.0", port=port, debug=debug)
