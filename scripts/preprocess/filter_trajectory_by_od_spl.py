import argparse
import ast
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd


def get_args():
    parser = argparse.ArgumentParser(
        description="Filter trajectories with same OD, zero OD SPL, or unreachable OD SPL."
    )
    parser.add_argument("--root_path", type=str, default="../dataset", help="dataset root directory")
    parser.add_argument("--dataset_name", type=str, default="SanFrancisco", help="city dataset folder name")
    parser.add_argument("--traj_file", type=str, default="traj_filter.csv", help="source trajectory csv file")
    parser.add_argument(
        "--output_file",
        type=str,
        default="traj_filter_spl_valid.csv",
        help="filtered trajectory csv file; set to traj_file name to overwrite",
    )
    parser.add_argument("--spl_file", type=str, default="SPL.npy", help="shortest-path matrix file")
    parser.add_argument("--eps", type=float, default=1e-8, help="threshold for treating OD SPL as zero")
    parser.add_argument("--save_removed", action="store_true", default=False, help="save removed rows with reasons")
    return parser.parse_args()


def parse_path(path_text: str) -> List[int]:
    return [int(road_id) for road_id in ast.literal_eval(path_text)]


def build_summary(
    city: str,
    traj_path: str,
    spl_path: str,
    output_path: str,
    total_rows: int,
    kept_rows: int,
    reason_counts: Dict[str, int],
) -> Dict[str, object]:
    removed_rows = total_rows - kept_rows
    return {
        "city": city,
        "source_file": traj_path,
        "spl_file": spl_path,
        "output_file": output_path,
        "total_rows": int(total_rows),
        "kept_rows": int(kept_rows),
        "removed_rows": int(removed_rows),
        "kept_ratio_pct": round(100.0 * kept_rows / total_rows, 6) if total_rows else 0.0,
        "removed_ratio_pct": round(100.0 * removed_rows / total_rows, 6) if total_rows else 0.0,
        "reason_counts": {key: int(value) for key, value in reason_counts.items()},
    }


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def filter_dataset(args):
    dataset_root = os.path.join(args.root_path, args.dataset_name)
    traj_path = os.path.join(dataset_root, args.traj_file)
    output_path = os.path.join(dataset_root, args.output_file)
    spl_path = os.path.join(dataset_root, args.spl_file)

    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Trajectory file not found: {traj_path}")
    if not os.path.exists(spl_path):
        raise FileNotFoundError(f"SPL file not found: {spl_path}")

    print(f"\n========== {args.dataset_name} ==========")
    traj = pd.read_csv(traj_path, sep=";")
    if "path" not in traj.columns:
        raise KeyError(f"'path' column not found in {traj_path}")

    spl = np.load(spl_path, mmap_mode="r")
    if spl.ndim != 2 or spl.shape[0] != spl.shape[1]:
        raise ValueError(f"SPL matrix must be square, got shape={spl.shape}")

    keep_mask = []
    primary_reasons = []
    reason_counts = {
        "parse_error": 0,
        "too_short": 0,
        "road_id_out_of_range": 0,
        "same_od": 0,
        "od_spl_zero": 0,
        "od_spl_inf": 0,
    }

    for path_text in traj["path"]:
        reason = ""
        try:
            path = parse_path(path_text)
        except Exception:
            reason = "parse_error"
        else:
            if len(path) < 2:
                reason = "too_short"
            else:
                origin, dest = path[0], path[-1]
                if origin < 0 or dest < 0 or origin >= spl.shape[0] or dest >= spl.shape[1]:
                    reason = "road_id_out_of_range"
                elif origin == dest:
                    reason = "same_od"
                else:
                    od_spl = float(spl[origin, dest])
                    if np.isinf(od_spl):
                        reason = "od_spl_inf"
                    elif od_spl <= args.eps:
                        reason = "od_spl_zero"

        if reason:
            keep_mask.append(False)
            primary_reasons.append(reason)
            reason_counts[reason] += 1
        else:
            keep_mask.append(True)
            primary_reasons.append("")

    kept = traj.loc[keep_mask].reset_index(drop=True)
    kept.to_csv(output_path, sep=";", index=False)

    summary = build_summary(
        city=args.dataset_name,
        traj_path=traj_path,
        spl_path=spl_path,
        output_path=output_path,
        total_rows=len(traj),
        kept_rows=len(kept),
        reason_counts=reason_counts,
    )
    summary_path = os.path.splitext(output_path)[0] + "_summary.json"
    save_json(summary_path, summary)

    if args.save_removed:
        removed = traj.loc[[not keep for keep in keep_mask]].copy().reset_index(drop=True)
        removed["remove_reason"] = [reason for reason in primary_reasons if reason]
        removed_path = os.path.splitext(output_path)[0] + "_removed.csv"
        removed.to_csv(removed_path, sep=";", index=False)
        print(f"[FilterODSPL] Saved removed rows to {removed_path}")

    print(
        f"[FilterODSPL] kept={summary['kept_rows']:,}/{summary['total_rows']:,} "
        f"({summary['kept_ratio_pct']:.4f}%), removed={summary['removed_rows']:,}"
    )
    print(f"[FilterODSPL] reason_counts={summary['reason_counts']}")
    print(f"[FilterODSPL] Saved filtered trajectories to {output_path}")
    print(f"[FilterODSPL] Saved summary to {summary_path}")


def main():
    args = get_args()
    filter_dataset(args)


if __name__ == "__main__":
    main()
