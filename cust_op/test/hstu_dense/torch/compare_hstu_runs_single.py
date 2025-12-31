import sys
import pandas as pd

def load_hstu_row(path):
    df = pd.read_csv(path)
    # 只抓 HstuDenseForward 那一列
    hstu = df[df["OP Type"] == "HstuDenseForward"]
    if hstu.empty:
        raise RuntimeError(f"No HstuDenseForward row found in {path}")
    # 假設只有一筆
    row = hstu.iloc[0]
    return {
        "Task Duration(us)": float(row["Task Duration(us)"]),
        "aicore_time(us)": float(row["aicore_time(us)"]),
        "aiv_time(us)": float(row["aiv_time(us)"]),
        "aic_total_cycles": float(row["aic_total_cycles"]),
        "aiv_total_cycles": float(row["aiv_total_cycles"]),
        "cube_utilization(%)": float(row["cube_utilization(%)"]),
    }

def main():
    if len(sys.argv) != 3:
        print("Usage: python compare_hstu_runs.py baseline_op_summary.csv new_op_summary.csv")
        sys.exit(1)

    base_path, new_path = sys.argv[1], sys.argv[2]
    base = load_hstu_row(base_path)
    new = load_hstu_row(new_path)

    print("=== Baseline ===")
    for k, v in base.items():
        print(f"{k:20s}: {v}")

    print("\n=== New ===")
    for k, v in new.items():
        print(f"{k:20s}: {v}")

    print("\n=== Speedup (baseline / new) ===")
    for key in ["Task Duration(us)", "aicore_time(us)", "aic_total_cycles"]:
        s = base[key] / new[key]
        print(f"{key:20s}: x{s:.3f}  ({(s-1)*100:.1f}% faster)")

if __name__ == "__main__":
    main()

