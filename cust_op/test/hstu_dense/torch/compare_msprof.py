#!/usr/bin/env python3
import os
import csv
import argparse
from collections import defaultdict

# 只看這個 op
TARGET_OP_NAME = "HstuDenseForward"

# 要比較的欄位
METRICS = [
    "Task Duration(us)",
    "aicore_time(us)",
    "aic_mac_time(us)",
    "aic_scalar_time(us)",
    "aic_mte1_time(us)",
    "aic_mte1_ratio",
    "aic_mte2_time(us)",
    "aic_mte2_ratio",
    "aic_fixpipe_time(us)",
    "aic_fixpipe_ratio",
    "aiv_time(us)",
    "aiv_vec_time(us)",
    "aiv_vec_ratio",
    "aiv_mte2_time(us)",
    "aiv_mte2_ratio",
    "aiv_mte3_time(us)",
    "aiv_mte3_ratio",
    "cube_utilization(%)",
]

# 哪些是「時間越小越好」的欄位 → 用 speedup (baseline/opt - 1) 表示
TIME_METRICS = {
    "Task Duration(us)",
    "aicore_time(us)",
    "aic_mac_time(us)",
    "aic_scalar_time(us)",
    "aic_mte1_time(us)",
    "aic_mte2_time(us)",
    "aic_fixpipe_time(us)",
    "aiv_time(us)",
    "aiv_vec_time(us)",
    "aiv_mte2_time(us)",
    "aiv_mte3_time(us)",
}


def find_op_summary_csvs(root_dir: str):
    """在 root_dir 底下遞迴找所有 op_summary*.csv"""
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.startswith("op_summary") and name.endswith(".csv"):
                paths.append(os.path.join(dirpath, name))
    return sorted(paths)


def safe_float(x):
    """字串轉 float, 遇到空字串/NA 直接回傳 None"""
    try:
        x = x.strip()
    except AttributeError:
        return None
    if not x or x.upper() == "NA":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def collect_metrics_from_dir(root_dir: str):
    """
    從一個 msprof 輸出目錄底下的所有 op_summary*.csv，
    把 HstuDenseForward 對應的 METRICS 統計平均值。
    """
    csv_paths = find_op_summary_csvs(root_dir)
    if not csv_paths:
        raise FileNotFoundError(f"No op_summary*.csv found under {root_dir}")

    sums = defaultdict(float)
    counts = defaultdict(int)

    for path in csv_paths:
        with open(path, "r", newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                continue

            col_idx = {name: i for i, name in enumerate(header)}

            # 確認至少有 Op Name 或 OP Type 其中之一
            if "Op Name" not in col_idx and "OP Type" not in col_idx:
                continue

            for row in reader:
                op_name = row[col_idx.get("Op Name")] if "Op Name" in col_idx else ""
                op_type = row[col_idx.get("OP Type")] if "OP Type" in col_idx else ""
                if TARGET_OP_NAME not in (op_name, op_type):
                    continue

                for m in METRICS:
                    idx = col_idx.get(m)
                    if idx is None or idx >= len(row):
                        continue
                    v = safe_float(row[idx])
                    if v is None:
                        continue
                    sums[m] += v
                    counts[m] += 1

    averages = {}
    for m in METRICS:
        if counts[m]:
            averages[m] = sums[m] / counts[m]
        else:
            averages[m] = None
    return averages


def format_float(x):
    if x is None:
        return "NA"
    return f"{x:.3f}"


def main():
    parser = argparse.ArgumentParser(
        description="Compare msprof op_summary metrics for HstuDenseForward."
    )
    parser.add_argument("baseline", help="Baseline msprof output root directory")
    parser.add_argument("optimized", help="Optimized msprof output root directory")
    args = parser.parse_args()

    base_avg = collect_metrics_from_dir(args.baseline)
    opt_avg = collect_metrics_from_dir(args.optimized)

    print(f"Baseline dir : {args.baseline}")
    print(f"Optimized dir: {args.optimized}")
    print()
    print(f"{'Metric':30s} {'Baseline':>15s} {'Optimized':>15s} {'Change%':>12s}")
    print("-" * 78)

    for m in METRICS:
        b = base_avg.get(m)
        o = opt_avg.get(m)

        if b is None or o is None or b == 0.0:
            change = None
        else:
            if m in TIME_METRICS:
                # 時間類：時間越小越好 → speedup > 0 表示變快
                change = (o / b - 1.0) * 100.0
            else:
                # 比例/利用率：越大越好 → > 0 表示提升
                change = (o / b - 1.0) * 100.0

        change_str = "NA" if change is None else f"{change:+.2f}"
        print(
            f"{m:30s} {format_float(b):>15s} {format_float(o):>15s} {change_str:>12s}"
        )


if __name__ == "__main__":
    main()

