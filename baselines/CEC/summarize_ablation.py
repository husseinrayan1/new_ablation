import argparse
import glob
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_METHODS = ["oc_base", "oc_macro", "oc_micro", "oc_stations", "oc_starts"]


def newest(paths):
    paths = list(paths)
    if not paths:
        return None
    return max(paths, key=lambda p: os.path.getmtime(p))


def find_eval_csv(root_ckpts, env_name, method, ik=None):
    """
    Finds the newest eval CSV for a given method (EXP_NAME).
    Assumes your path structure includes:
      ckpts/ippo/{ENV_NAME}/{EXP_NAME}/...
    and eval files contain 'eval_on_ik' in their name.
    """
    base = Path(root_ckpts) / "ippo" / env_name / method
    if not base.exists():
        return None

    if ik is None:
        pattern = str(base / "**" / "*eval_on_ik*_ckpt*improved*.csv")
    else:
        pattern = str(base / "**" / f"*eval_on_ik{ik}_ckpt*improved*.csv")

    matches = glob.glob(pattern, recursive=True)
    return newest(matches)


def summarize_one(csv_path):
    df = pd.read_csv(csv_path)

    if "reward" not in df.columns:
        raise ValueError(f"'reward' column not found in {csv_path}. Columns: {list(df.columns)}")

    return {
        "csv": str(csv_path),
        "n": int(len(df)),
        "mean_reward": float(df["reward"].mean()),
        "std_reward": float(df["reward"].std(ddof=1)) if len(df) > 1 else 0.0,
        "min_reward": float(df["reward"].min()) if len(df) > 0 else None,
        "max_reward": float(df["reward"].max()) if len(df) > 0 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="overcooked", help="ENV_NAME used in ckpts/ippo/<env>/...")
    ap.add_argument("--ckpts_root", default="ckpts", help="Path to ckpts folder (default: ckpts)")
    ap.add_argument("--methods", nargs="*", default=DEFAULT_METHODS, help="EXP_NAME list")
    ap.add_argument("--ik", default=None, choices=[None, "True", "False"],
                    help="Filter eval CSVs by ik flag. Use 'True' or 'False'. Default: latest of any.")
    ap.add_argument("--plot", action="store_true", help="Also save a bar plot PNG.")
    args = ap.parse_args()

    ik = None if args.ik is None else (args.ik == "True")

    rows = []
    for m in args.methods:
        csv_path = find_eval_csv(args.ckpts_root, args.env, m, ik=ik)
        if csv_path is None:
            rows.append({
                "method": m,
                "found": False,
                "csv": None,
                "n": 0,
                "mean_reward": None,
                "std_reward": None,
                "min_reward": None,
                "max_reward": None,
            })
            continue

        stats = summarize_one(csv_path)
        rows.append({"method": m, "found": True, **stats})

    out = pd.DataFrame(rows)
    # Keep your preferred ordering
    out["method"] = pd.Categorical(out["method"], categories=args.methods, ordered=True)
    out = out.sort_values("method")

    out_csv = "ablation_summary.csv" if ik is None else f"ablation_summary_ik{ik}.csv"
    out.to_csv(out_csv, index=False)

    print(out.to_string(index=False))
    print(f"\nSaved summary: {out_csv}")

    if args.plot:
        plot_df = out[out["found"] & out["mean_reward"].notna()].copy()
        if len(plot_df) == 0:
            print("No data to plot.")
            return

        plt.figure()
        plt.bar(plot_df["method"].astype(str), plot_df["mean_reward"])
        plt.ylabel("Mean reward")
        plt.title(f"Ablation results ({args.env})" + ("" if ik is None else f", ik={ik}"))
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        out_png = "ablation_summary.png" if ik is None else f"ablation_summary_ik{ik}.png"
        plt.savefig(out_png, dpi=200)
        print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()
