"""
messageMerge.py - 合并多工具调用结果为 LLM 上下文消息
将多个工具调用的结果合并为结构化的分析摘要
"""
from typing import Any


def merge_analysis_results(results: dict[str, Any]) -> str:
    """
    将多个工具分析结果合并为供 LLM 使用的上下文文本

    Args:
        results: {tool_name: result_dict} 的字典

    Returns:
        格式化的分析摘要字符串
    """
    sections = []

    # 基本信息
    if "base_info" in results:
        info = results["base_info"]
        sections.append(
            f"【EEG 基本信息】\n"
            f"- 通道数：{info.get('n_channels', 'N/A')}\n"
            f"- 采样率：{info.get('sampling_rate_hz', 'N/A')} Hz\n"
            f"- 记录时长：{info.get('duration_minutes', 'N/A')} 分钟\n"
            f"- 通道列表：{', '.join(info.get('channel_names', [])[:10])}"
        )

    # 正常/异常
    if "normal_abnormal" in results:
        na = results["normal_abnormal"]
        sections.append(
            f"【正常/异常分析】\n"
            f"- 判断结果：{na.get('prediction', 'N/A')}\n"
            f"- 正常概率：{na.get('normal_prob', 0):.2%}\n"
            f"- 异常概率：{na.get('abnormal_prob', 0):.2%}\n"
            f"- 置信度：{na.get('confidence', 0):.2%}\n"
            f"- 分析说明：{na.get('analysis_note', '')}"
        )

    # MDD
    if "health_mdd" in results:
        mdd = results["health_mdd"]
        faa = mdd.get("frontal_asymmetry", {})
        sections.append(
            f"【MDD 抑郁症筛查】\n"
            f"- 筛查结果：{mdd.get('prediction', 'N/A')}\n"
            f"- MDD 概率：{mdd.get('mdd_prob', 0):.2%}\n"
            f"- 健康概率：{mdd.get('healthy_prob', 0):.2%}\n"
            f"- 前额叶 Alpha 非对称性（FAA）：{faa.get('frontal_alpha_asymmetry', 'N/A')}\n"
            f"- FAA 解读：{faa.get('faa_interpretation', 'N/A')}\n"
            f"- 生物标记摘要：{mdd.get('biomarkers_summary', '')}\n"
            f"- ⚠️ {mdd.get('clinical_note', '')}"
        )

    # 睡眠分期
    if "sleep_stage" in results:
        sleep = results["sleep_stage"]
        dist = sleep.get("stage_distribution", {})
        dist_str = "；".join(
            f"{stage}: {v.get('percentage', 0)}% ({v.get('duration_min', 0)} 分钟)"
            for stage, v in dist.items()
        )
        sections.append(
            f"【睡眠分期分析】\n"
            f"- 睡眠质量评分：{sleep.get('sleep_quality_score', 0)}/100\n"
            f"- 总睡眠时长：{sleep.get('total_sleep_time_min', 0)} 分钟\n"
            f"- 睡眠效率：{sleep.get('sleep_efficiency_pct', 0)}%\n"
            f"- REM 潜伏期：{sleep.get('rem_latency_min', 'N/A')} 分钟\n"
            f"- 分期分布：{dist_str}\n"
            f"- 数据来源：{sleep.get('data_source', 'N/A')}"
        )

    # 单通道
    if "single_channel" in results:
        ch = results["single_channel"]
        band_pct = ch.get("band_power_percentage", {})
        band_str = "  ".join(f"{b}: {p}%" for b, p in band_pct.items())
        sections.append(
            f"【单通道分析（{ch.get('channel', 'N/A')}）】\n"
            f"- 均值：{ch.get('time_domain', {}).get('mean_uv', 0):.3f} μV\n"
            f"- 峰峰值：{ch.get('time_domain', {}).get('peak_to_peak_uv', 0):.3f} μV\n"
            f"- 主频：{ch.get('dominant_frequency_hz', 'N/A')} Hz\n"
            f"- Alpha 峰频：{ch.get('alpha_peak_frequency_hz', 'N/A')} Hz\n"
            f"- 频带功率占比：{band_str}"
        )

    return "\n\n".join(sections) if sections else "暂无分析结果"


def format_report(analysis_summary: str, patient_id: str = "unknown") -> str:
    """
    格式化最终报告

    Args:
        analysis_summary: merge_analysis_results 的输出
        patient_id: 患者/受试者 ID

    Returns:
        Markdown 格式报告
    """
    return (
        f"# EEG 分析报告\n\n"
        f"**受试者 ID**：{patient_id}\n\n"
        f"---\n\n"
        f"{analysis_summary}\n\n"
        f"---\n\n"
        f"*本报告由 EEGAgent × Coze Studio AI 系统自动生成，仅供参考，不构成临床诊断依据。*"
    )
