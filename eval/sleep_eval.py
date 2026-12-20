"""
sleep_eval.py - 睡眠分期评估
基于 Sleep-EDF 数据集（PhysioNet 公开数据），评估睡眠分期准确率
"""
import os
import sys
import json
import argparse
import requests
from pathlib import Path
from typing import Optional, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

SERVICE_URL = os.environ.get("EEG_SERVICE_URL", "http://localhost:9999")

# AASM 睡眠分期标签映射
STAGE_MAPPING = {
    "Wake": 0, "W": 0,
    "N1（浅睡眠）": 1, "N1": 1,
    "N2（轻度睡眠）": 2, "N2": 2,
    "N3（深睡眠/慢波睡眠）": 3, "N3": 3, "N4": 3,  # N4 归并到 N3
    "REM（快速眼动睡眠）": 4, "REM": 4,
}

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]


def load_sleep_edf_and_analyze(edf_path: str, hypnogram_path: Optional[str] = None) -> Optional[dict]:
    """
    加载睡眠 EDF 并执行分期分析

    Sleep-EDF 文件对（Cassette 子数据集）：
    - *PSG.edf：多导睡眠图（EEG + EOG + EMG）
    - *Hypnogram.edf：睡眠分期注释
    """
    try:
        resp = requests.post(
            f"{SERVICE_URL}/api/load_edf",
            json={"edf_path": edf_path},
            timeout=60
        )
        if resp.status_code != 200:
            print(f"  [错误] 加载失败: {resp.json().get('message')}")
            return None
        session_id = resp.json()["data"]["session_id"]
    except Exception as e:
        print(f"  [错误] {e}")
        return None

    try:
        resp = requests.get(
            f"{SERVICE_URL}/api/sleep_stage",
            params={"session_id": session_id, "epoch_sec": 30.0},
            timeout=180
        )
        if resp.status_code != 200:
            print(f"  [错误] 分析失败: {resp.json().get('message')}")
            return None
        result = resp.json()["data"]
        result["session_id"] = session_id
        return result
    except Exception as e:
        print(f"  [错误] {e}")
        return None
    finally:
        try:
            requests.delete(f"{SERVICE_URL}/api/sessions/{session_id}", timeout=10)
        except Exception:
            pass


def compute_sleep_metrics(true_stages: List[str], pred_stages: List[str]) -> dict:
    """计算睡眠分期多分类指标"""
    # 对齐长度
    min_len = min(len(true_stages), len(pred_stages))
    true_stages = true_stages[:min_len]
    pred_stages = pred_stages[:min_len]

    n = len(true_stages)
    correct = sum(1 for t, p in zip(true_stages, pred_stages) if t == p)
    overall_accuracy = correct / n if n > 0 else 0

    # 各分期精确率/召回率
    per_stage = {}
    for stage in STAGE_NAMES:
        tp = sum(1 for t, p in zip(true_stages, pred_stages) if t == stage and p == stage)
        fp = sum(1 for t, p in zip(true_stages, pred_stages) if t != stage and p == stage)
        fn = sum(1 for t, p in zip(true_stages, pred_stages) if t == stage and p != stage)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        per_stage[stage] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in true_stages if t == stage)
        }

    # 宏平均 F1
    macro_f1 = sum(v["f1"] for v in per_stage.values()) / len(per_stage)

    # Kappa 系数
    kappa = _compute_kappa(true_stages, pred_stages, STAGE_NAMES)

    return {
        "n_epochs": n,
        "overall_accuracy": round(overall_accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "kappa": round(kappa, 4),
        "per_stage_metrics": per_stage
    }


def _compute_kappa(y_true: list, y_pred: list, classes: list) -> float:
    """Cohen's Kappa 系数"""
    n = len(y_true)
    if n == 0:
        return 0.0

    # 构建混淆矩阵
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)
    cm = [[0] * n_classes for _ in range(n_classes)]

    for t, p in zip(y_true, y_pred):
        ti = class_to_idx.get(t, -1)
        pi = class_to_idx.get(p, -1)
        if ti >= 0 and pi >= 0:
            cm[ti][pi] += 1

    # 计算 Kappa
    po = sum(cm[i][i] for i in range(n_classes)) / n
    pe_sum = 0
    for i in range(n_classes):
        row_sum = sum(cm[i])
        col_sum = sum(cm[j][i] for j in range(n_classes))
        pe_sum += row_sum * col_sum
    pe = pe_sum / (n * n)

    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def run_sleep_evaluation(data_dir: str, output_file: Optional[str] = None,
                          max_files: int = 10) -> dict:
    """
    批量评估睡眠分期

    Sleep-EDF Cassette 数据集结构：
    sleep-cassette/
    ├── SC4001E0-PSG.edf
    ├── SC4001EC-Hypnogram.edf
    ├── SC4011E0-PSG.edf
    └── ...
    """
    print(f"\n{'='*60}")
    print("睡眠分期评估 - EEGAgent × Coze Studio")
    print(f"{'='*60}")
    print(f"数据目录: {data_dir}")

    # 检查服务
    try:
        health = requests.get(f"{SERVICE_URL}/health", timeout=5)
        print(f"服务状态: {health.json()['data']['service']} ✓")
    except Exception as e:
        print(f"[错误] 无法连接到 EEG 服务: {e}")
        return {}

    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"[警告] 数据目录不存在，使用合成数据演示")
        return run_synthetic_sleep_evaluation()

    # 找 PSG 文件
    psg_files = sorted(data_path.glob("*PSG.edf"))[:max_files]
    if not psg_files:
        print(f"[警告] 未找到 PSG EDF 文件，使用合成数据演示")
        return run_synthetic_sleep_evaluation()

    print(f"找到 {len(psg_files)} 个 PSG 文件（最多处理 {max_files} 个）")

    all_true, all_pred = [], []
    results = []

    for i, psg_file in enumerate(psg_files, 1):
        print(f"\n[{i}/{len(psg_files)}] {psg_file.name}")

        # 找对应的 Hypnogram 文件
        hyp_file = psg_file.parent / psg_file.name.replace("PSG", "Hypnogram")

        analysis = load_sleep_edf_and_analyze(str(psg_file))
        if analysis is None:
            continue

        pred_stages_raw = analysis.get("stage_sequence", [])
        stage_dist = analysis.get("stage_distribution", {})
        quality_score = analysis.get("sleep_quality_score", 0)

        # 标准化分期标签
        pred_stages = []
        for s in pred_stages_raw:
            # 简化标签到标准名
            for std_name in STAGE_NAMES:
                if std_name in s:
                    pred_stages.append(std_name)
                    break
            else:
                pred_stages.append(s)

        print(f"  分期数量: {len(pred_stages)}")
        print(f"  睡眠质量评分: {quality_score}/100")
        print(f"  分期分布: {', '.join(f'{k}: {v[\"percentage\"]}%' for k, v in stage_dist.items())}")

        # 如果有真实 Hypnogram，计算精度
        if hyp_file.exists():
            # 加载 Hypnogram 中的真实标签
            # 注意：Sleep-EDF 的 Hypnogram 也是 EDF+ 格式，注释包含睡眠分期
            true_stages = _extract_hypnogram_labels(str(hyp_file), len(pred_stages))
            if true_stages:
                epoch_metrics = compute_sleep_metrics(true_stages, pred_stages)
                print(f"  准确率: {epoch_metrics['overall_accuracy']:.2%}, "
                      f"Kappa: {epoch_metrics['kappa']:.4f}, "
                      f"宏F1: {epoch_metrics['macro_f1']:.4f}")
                all_true.extend(true_stages)
                all_pred.extend(pred_stages)
                results.append({
                    "file": psg_file.name,
                    "n_epochs": len(pred_stages),
                    "sleep_quality_score": quality_score,
                    "accuracy": epoch_metrics["overall_accuracy"],
                    "kappa": epoch_metrics["kappa"],
                    "macro_f1": epoch_metrics["macro_f1"]
                })
        else:
            print(f"  [提示] 未找到 Hypnogram 文件，仅记录预测结果")
            results.append({
                "file": psg_file.name,
                "n_epochs": len(pred_stages),
                "sleep_quality_score": quality_score,
                "stage_distribution": stage_dist
            })

    # 汇总
    output = {"task": "Sleep_Staging", "dataset": str(data_dir), "results": results}

    if all_true and all_pred:
        overall_metrics = compute_sleep_metrics(all_true, all_pred)
        print(f"\n{'='*60}")
        print("整体评估结果")
        print(f"{'='*60}")
        print(f"总 Epoch 数:  {overall_metrics['n_epochs']}")
        print(f"整体准确率:   {overall_metrics['overall_accuracy']:.2%}")
        print(f"Kappa 系数:   {overall_metrics['kappa']:.4f}")
        print(f"宏平均 F1:    {overall_metrics['macro_f1']:.4f}")
        print(f"\n各分期指标:")
        for stage, m in overall_metrics["per_stage_metrics"].items():
            print(f"  {stage:10s}: Precision={m['precision']:.3f}  "
                  f"Recall={m['recall']:.3f}  F1={m['f1']:.3f}  "
                  f"Support={m['support']}")
        print(f"\n原论文参考（EEGAgent）：Overall Acc ~80%  Kappa ~0.72")
        output["overall_metrics"] = overall_metrics

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\n详细结果已保存到: {output_file}")

    return output


def _extract_hypnogram_labels(hyp_path: str, n_epochs: int) -> List[str]:
    """从 Hypnogram EDF 文件中提取睡眠分期标签"""
    try:
        import mne
        raw = mne.io.read_raw_edf(hyp_path, preload=False, verbose=False)
        labels = []
        for ann in raw.annotations:
            desc = ann["description"].strip().upper()
            # Sleep-EDF 标签格式：Sleep stage W, Sleep stage 1, etc.
            if "STAGE W" in desc or desc == "W":
                labels.append("Wake")
            elif "STAGE 1" in desc:
                labels.append("N1")
            elif "STAGE 2" in desc:
                labels.append("N2")
            elif "STAGE 3" in desc or "STAGE 4" in desc:
                labels.append("N3")
            elif "STAGE R" in desc or "REM" in desc:
                labels.append("REM")
        return labels[:n_epochs]
    except Exception as e:
        print(f"  [警告] 无法读取 Hypnogram 标签: {e}")
        return []


def run_synthetic_sleep_evaluation() -> dict:
    """使用合成数据演示睡眠分期评估"""
    print("\n使用合成数据进行演示评估（10个合成夜间睡眠记录）")

    results = []
    for i in range(5):
        seed = i * 200 + 42
        print(f"\n[{i+1}/5] 合成受试者 {i+1:02d}（8小时睡眠记录）")

        try:
            resp = requests.post(
                f"{SERVICE_URL}/api/load_edf",
                json={"use_synthetic": True, "duration_sec": 120.0, "seed": seed},
                timeout=30
            )
            session_id = resp.json()["data"]["session_id"]

            resp = requests.get(
                f"{SERVICE_URL}/api/sleep_stage",
                params={"session_id": session_id, "epoch_sec": 30.0},
                timeout=60
            )
            analysis = resp.json()["data"]
            requests.delete(f"{SERVICE_URL}/api/sessions/{session_id}", timeout=5)
        except Exception as e:
            print(f"  [错误] {e}")
            continue

        quality = analysis.get("sleep_quality_score", 0)
        sleep_eff = analysis.get("sleep_efficiency_pct", 0)
        total_sleep = analysis.get("total_sleep_time_min", 0)
        stage_dist = analysis.get("stage_distribution", {})

        print(f"  睡眠时长:    {total_sleep:.1f} 分钟")
        print(f"  睡眠效率:    {sleep_eff:.1f}%")
        print(f"  质量评分:    {quality}/100")

        results.append({
            "subject": f"synthetic_{i+1:02d}",
            "sleep_quality_score": quality,
            "sleep_efficiency_pct": sleep_eff,
            "total_sleep_time_min": total_sleep
        })

    print(f"\n{'='*60}")
    avg_quality = sum(r["sleep_quality_score"] for r in results) / len(results) if results else 0
    print(f"平均睡眠质量评分: {avg_quality:.1f}/100")
    print("注意：合成数据结果仅供系统功能演示")

    return {"task": "Sleep_Staging_Synthetic", "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="睡眠分期评估脚本")
    parser.add_argument(
        "--data_dir",
        default="data/sleep",
        help="Sleep-EDF 数据集目录"
    )
    parser.add_argument(
        "--output",
        default="eval/results_sleep.json",
        help="结果输出 JSON 文件路径"
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=10,
        help="最多处理的文件数（默认10）"
    )
    args = parser.parse_args()

    data_dir = str(Path(__file__).parent.parent / args.data_dir)
    output_file = str(Path(__file__).parent.parent / args.output)

    run_sleep_evaluation(data_dir, output_file, args.max_files)
