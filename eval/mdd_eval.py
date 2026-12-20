"""
mdd_eval.py - MDD 抑郁症检测评估
批量对 MDD 数据集的 EDF 文件进行评估，计算准确率和 F1 分数
"""
import os
import sys
import json
import argparse
import requests
from pathlib import Path
from typing import Optional

# 确保可以导入项目模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

SERVICE_URL = os.environ.get("EEG_SERVICE_URL", "http://localhost:9999")

# MDD 数据集标签（文件名 → 真实标签）
# 基于 PRED+CT 数据集（18 受试者：9 MDD + 9 健康对照）
# 文件命名约定：H_* 为健康（Healthy），D_* 为抑郁（MDD）
MDD_LABELS = {
    # 健康对照（Healthy Controls）
    "H_S01.edf": "Healthy", "H_S02.edf": "Healthy", "H_S03.edf": "Healthy",
    "H_S04.edf": "Healthy", "H_S05.edf": "Healthy", "H_S06.edf": "Healthy",
    "H_S07.edf": "Healthy", "H_S08.edf": "Healthy", "H_S09.edf": "Healthy",
    # MDD 患者
    "D_S01.edf": "MDD", "D_S02.edf": "MDD", "D_S03.edf": "MDD",
    "D_S04.edf": "MDD", "D_S05.edf": "MDD", "D_S06.edf": "MDD",
    "D_S07.edf": "MDD", "D_S08.edf": "MDD", "D_S09.edf": "MDD",
}


def load_edf_and_analyze(edf_path: str) -> Optional[dict]:
    """加载 EDF 并执行 MDD 分析"""
    # 1. 加载文件
    try:
        resp = requests.post(
            f"{SERVICE_URL}/api/load_edf",
            json={"edf_path": edf_path},
            timeout=60
        )
        if resp.status_code != 200:
            print(f"  [错误] 加载失败: {resp.json().get('message', '未知错误')}")
            return None
        session_id = resp.json()["data"]["session_id"]
    except Exception as e:
        print(f"  [错误] 网络请求失败: {e}")
        return None

    # 2. MDD 分析
    try:
        resp = requests.get(
            f"{SERVICE_URL}/api/health_mdd",
            params={"session_id": session_id},
            timeout=120
        )
        if resp.status_code != 200:
            print(f"  [错误] 分析失败: {resp.json().get('message')}")
            return None
        result = resp.json()["data"]
        result["session_id"] = session_id
        return result
    except Exception as e:
        print(f"  [错误] 分析请求失败: {e}")
        return None
    finally:
        # 清理 session
        try:
            requests.delete(f"{SERVICE_URL}/api/sessions/{session_id}", timeout=10)
        except Exception:
            pass


def compute_metrics(y_true: list, y_pred: list) -> dict:
    """计算分类指标"""
    assert len(y_true) == len(y_pred)
    n = len(y_true)

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == "MDD" and p == "MDD")
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == "Healthy" and p == "MDD")
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == "MDD" and p == "Healthy")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == "Healthy" and p == "Healthy")

    accuracy = (tp + tn) / n if n > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        "n_samples": n,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall_sensitivity": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
    }


def run_evaluation(data_dir: str, output_file: Optional[str] = None) -> dict:
    """
    批量评估 MDD 数据集

    Args:
        data_dir: MDD 数据集目录路径
        output_file: 结果保存路径（JSON）
    """
    print(f"\n{'='*60}")
    print("MDD EEG 评估 - EEGAgent × Coze Studio")
    print(f"{'='*60}")
    print(f"数据目录: {data_dir}")
    print(f"服务地址: {SERVICE_URL}")
    print()

    # 检查服务是否可用
    try:
        health = requests.get(f"{SERVICE_URL}/health", timeout=5)
        print(f"服务状态: {health.json()['data']['service']} ✓")
    except Exception as e:
        print(f"[错误] 无法连接到 EEG 服务: {e}")
        print("请先启动服务：uv run python eeg_service/app.py")
        return {}

    # 收集 EDF 文件
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"[警告] 数据目录不存在: {data_dir}")
        print("使用合成数据进行演示评估...")
        return run_synthetic_evaluation()

    edf_files = list(data_path.glob("*.edf")) + list(data_path.glob("*.EDF"))
    if not edf_files:
        print(f"[警告] 在 {data_dir} 中未找到 EDF 文件，使用合成数据演示")
        return run_synthetic_evaluation()

    print(f"找到 {len(edf_files)} 个 EDF 文件")
    print()

    results = []
    y_true, y_pred = [], []

    for i, edf_file in enumerate(edf_files, 1):
        filename = edf_file.name
        true_label = MDD_LABELS.get(filename)

        if true_label is None:
            # 尝试从文件名推断标签
            if filename.startswith("H_") or "healthy" in filename.lower():
                true_label = "Healthy"
            elif filename.startswith("D_") or "mdd" in filename.lower():
                true_label = "MDD"
            else:
                print(f"[{i}/{len(edf_files)}] {filename}: 无法确定真实标签，跳过")
                continue

        print(f"[{i}/{len(edf_files)}] {filename} (真实: {true_label})")
        analysis = load_edf_and_analyze(str(edf_file))

        if analysis is None:
            print(f"  分析失败，跳过")
            continue

        pred_label = analysis.get("prediction", "Unknown")
        confidence = analysis.get("confidence", 0)
        faa = analysis.get("frontal_asymmetry", {}).get("frontal_alpha_asymmetry", "N/A")

        correct = pred_label == true_label
        print(f"  预测: {pred_label} (置信度: {confidence:.3f}, FAA: {faa})")
        print(f"  结果: {'✓ 正确' if correct else '✗ 错误'}")

        y_true.append(true_label)
        y_pred.append(pred_label)
        results.append({
            "file": filename,
            "true_label": true_label,
            "predicted": pred_label,
            "confidence": confidence,
            "correct": correct,
            "frontal_alpha_asymmetry": faa
        })

    if not y_true:
        print("\n[错误] 没有有效的评估样本")
        return {}

    # 计算指标
    metrics = compute_metrics(y_true, y_pred)

    print(f"\n{'='*60}")
    print("评估结果汇总")
    print(f"{'='*60}")
    print(f"样本数量:  {metrics['n_samples']}")
    print(f"准确率:    {metrics['accuracy']:.2%}")
    print(f"精确率:    {metrics['precision']:.2%}")
    print(f"召回率:    {metrics['recall_sensitivity']:.2%}")
    print(f"特异性:    {metrics['specificity']:.2%}")
    print(f"F1 分数:   {metrics['f1_score']:.4f}")
    print(f"\n混淆矩阵:")
    cm = metrics['confusion_matrix']
    print(f"          预测 MDD  预测 Healthy")
    print(f"真实 MDD     {cm['TP']:3d}        {cm['FN']:3d}")
    print(f"真实 Healthy {cm['FP']:3d}        {cm['TN']:3d}")

    # 参考原论文结果
    print(f"\n原论文参考结果（EEGAgent 原始）：")
    print(f"  Accuracy: ~85%    F1: ~0.84")
    print(f"本系统结果：")
    print(f"  Accuracy: {metrics['accuracy']:.2%}    F1: {metrics['f1_score']:.4f}")

    output = {
        "task": "MDD_Detection",
        "dataset": str(data_dir),
        "metrics": metrics,
        "per_sample_results": results
    }

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"\n详细结果已保存到: {output_file}")

    return output


def run_synthetic_evaluation() -> dict:
    """使用合成数据进行演示评估（无真实数据集时）"""
    print("\n使用合成数据进行演示评估（18个合成受试者）")

    results = []
    y_true, y_pred = [], []

    # 模拟 9 个 MDD 患者 + 9 个健康对照
    for i in range(18):
        is_mdd = i < 9
        true_label = "MDD" if is_mdd else "Healthy"
        seed = i * 100 + (42 if is_mdd else 99)

        print(f"[{i+1}/18] 合成受试者 {'D' if is_mdd else 'H'}_S{(i%9)+1:02d} (真实: {true_label})")

        # 加载合成数据
        try:
            resp = requests.post(
                f"{SERVICE_URL}/api/load_edf",
                json={"use_synthetic": True, "duration_sec": 60.0, "seed": seed},
                timeout=30
            )
            session_id = resp.json()["data"]["session_id"]

            resp = requests.get(
                f"{SERVICE_URL}/api/health_mdd",
                params={"session_id": session_id},
                timeout=60
            )
            analysis = resp.json()["data"]
            requests.delete(f"{SERVICE_URL}/api/sessions/{session_id}", timeout=5)
        except Exception as e:
            print(f"  [错误] {e}")
            continue

        pred_label = analysis.get("prediction", "Unknown")
        confidence = analysis.get("confidence", 0)
        correct = pred_label == true_label

        print(f"  预测: {pred_label} (置信度: {confidence:.3f})")
        print(f"  结果: {'✓ 正确' if correct else '✗ 错误'}")

        y_true.append(true_label)
        y_pred.append(pred_label)
        results.append({
            "subject": f"{'D' if is_mdd else 'H'}_S{(i%9)+1:02d}",
            "true_label": true_label,
            "predicted": pred_label,
            "confidence": confidence,
            "correct": correct
        })

    metrics = compute_metrics(y_true, y_pred)

    print(f"\n{'='*60}")
    print("合成数据演示评估结果")
    print(f"{'='*60}")
    print(f"准确率: {metrics['accuracy']:.2%}  F1: {metrics['f1_score']:.4f}")
    print(f"注意：合成数据结果仅供演示，与真实数据集性能不同")

    return {"task": "MDD_Detection_Synthetic", "metrics": metrics, "per_sample_results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MDD EEG 评估脚本")
    parser.add_argument(
        "--data_dir",
        default="data/MDD",
        help="MDD 数据集目录（包含 EDF 文件）"
    )
    parser.add_argument(
        "--output",
        default="eval/results_mdd.json",
        help="结果输出 JSON 文件路径"
    )
    args = parser.parse_args()

    data_dir = str(Path(__file__).parent.parent / args.data_dir)
    output_file = str(Path(__file__).parent.parent / args.output)

    run_evaluation(data_dir, output_file)
