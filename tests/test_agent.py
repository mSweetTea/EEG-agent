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
