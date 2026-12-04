import argparse
import math
import os
from typing import Dict, List

import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = {
    "Beijing": 126,
    "Chengdu": 59,
    "Porto": 110,
    "SanFrancisco": 238,
    "Xian": 59,
}


def get_args():
    parser = argparse.ArgumentParser(description="Filter overlong trajectories by per-city hop thresholds.")
    parser.add_argument("--root_path", type=str, default="../dataset", help="dataset root directory")
    parser.add_argument("--dataset_name", type=str, default="all",
                        help='city dataset folder name; use "all" to scan all dataset folders')
    parser.add_argument("--dataset_names", type=str, nargs="*",
                        default=["Beijing", "Chengdu", "Xian", "Porto", "SanFrancisco"],
                        help='city dataset folder names; overrides --dataset_name when provided; use "all" to scan all')
    parser.add_argument("--traj_file", type=str, default="traj_11.csv", help="source trajectory csv file name")
    parser.add_argument("--output_file", type=str, default="traj_filter.csv", help="filtered trajectory csv file name")
    parser.add_argument("--strategy", type=str, default="p995", choices=["fixed", "p99", "p995", "p999"],
                        help="threshold strategy; fixed uses the built-in per-city thresholds")
    parser.add_argument("--save_stats", action="store_true", default=True,
                        help="save per-city filter summary json next to the filtered csv")
    return parser.parse_args()


def resolve_dataset_names(args) -> List[str]:
    dataset_names = [args.dataset_name] if args.dataset_name else args.dataset_names
    if len(dataset_names) == 1 and dataset_names[0].lower() == "all":
        if not os.path.isdir(args.root_path):
            raise FileNotFoundError(f"Dataset root not found: {args.root_path}")
        dataset_names = [
            name for name in sorted(os.listdir(args.root_path))
            if os.path.isdir(os.path.join(args.root_path, name))
        ]
    return dataset_names


def quantile_threshold(hops: np.ndarray, strategy: str) -> int:
    q_map = {
        "p99": 0.99,
        "p995": 0.995,
        "p999": 0.999,
    }
    return int(math.ceil(float(np.quantile(hops, q_map[strategy]))))


def resolve_threshold(city: str, hops: np.ndarray, strategy: str) -> int:
    if strategy == "fixed":
        if city not in DEFAULT_THRESHOLDS:
            raise KeyError(f"Missing fixed threshold for city: {city}")
        return int(DEFAULT_THRESHOLDS[city])
    return quantile_threshold(hops, strategy)


def build_summary(city: str, source_file: str, output_file: str, total_rows: int, kept_rows: int, threshold: int) -> Dict[str, object]:
    removed_rows = total_rows - kept_rows
    return {
        "city": city,
        "source_file": source_file,
        "output_file": output_file,
        "threshold": int(threshold),
        "total_rows": int(total_rows),
        "kept_rows": int(kept_rows),
        "removed_rows": int(removed_rows),
        "kept_ratio_pct": round(100.0 * kept_rows / total_rows, 6) if total_rows else 0.0,
        "removed_ratio_pct": round(100.0 * removed_rows / total_rows, 6) if total_rows else 0.0,
    }


def save_summary(summary: Dict[str, object], dataset_root: str):
    summary_path = os.path.join(dataset_root, "traj_filter_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        import json
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Filter] Saved summary to {summary_path}")


def filter_dataset(args, city: str):
    dataset_root = os.path.join(args.root_path, city)
    traj_path = os.path.join(dataset_root, args.traj_file)
    output_path = os.path.join(dataset_root, args.output_file)
    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

    print(f"\n========== {city} ==========")
    traj_df = pd.read_csv(traj_path, sep=";")
    if "hop" not in traj_df.columns:
        raise KeyError(f"'hop' column not found in {traj_path}")

    hops = traj_df["hop"].to_numpy()
    threshold = resolve_threshold(city, hops, args.strategy)
    filtered_df = traj_df.loc[traj_df["hop"] <= threshold].reset_index(drop=True)
    filtered_df.to_csv(output_path, sep=";", index=False)

    summary = build_summary(city, traj_path, output_path, len(traj_df), len(filtered_df), threshold)
    print(
        f"[Filter] threshold={summary['threshold']}, "
        f"kept={summary['kept_rows']:,}/{summary['total_rows']:,} "
        f"({summary['kept_ratio_pct']:.4f}%), removed={summary['removed_rows']:,}"
    )
    print(f"[Filter] Saved filtered trajectories to {output_path}")

    if args.save_stats:
        save_summary(summary, dataset_root)


def main():
    args = get_args()
    for city in resolve_dataset_names(args):
        filter_dataset(args, city)


if __name__ == "__main__":
    main()
