import argparse
import ast
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

if __package__:
    from .build_dist_matrix import build_distance_matrix, load_edge_arrays
else:
    from build_dist_matrix import build_distance_matrix, load_edge_arrays


def get_args():
    parser = argparse.ArgumentParser(
        description="Remove SanFrancisco roads whose highway type is 14 and rebuild all dependent files."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="../dataset/SanFrancisco",
        help="source SanFrancisco dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../dataset/SanFrancisco_no_highway14",
        help="output directory for the cleaned dataset",
    )
    parser.add_argument(
        "--traj_files",
        type=str,
        nargs="*",
        default=["traj_11.csv", "traj_filter.csv"],
        help="trajectory csv files to rewrite if present",
    )
    return parser.parse_args()


def parse_path(text: str) -> List[int]:
    return [int(x) for x in ast.literal_eval(text)]


def remap_path(path_text: str, old_to_new: Dict[int, int], removed_roads: set[int]) -> str | None:
    roads = parse_path(path_text)
    if any(road in removed_roads for road in roads):
        return None
    return str([old_to_new[road] for road in roads])


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def build_road_mapping(road_info: pd.DataFrame) -> tuple[pd.DataFrame, set[int], Dict[int, int]]:
    removed_mask = road_info["highway"] == 14
    removed_roads = set(road_info.loc[removed_mask, "geo_id"].astype(int))
    kept = road_info.loc[~removed_mask].copy().reset_index(drop=True)

    old_geo_ids = kept["geo_id"].astype(int).tolist()
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(old_geo_ids)}
    kept["geo_id"] = np.arange(len(kept), dtype=np.int64)
    return kept, removed_roads, old_to_new


def rewrite_adj_info(adj_info: pd.DataFrame, removed_roads: set[int], old_to_new: Dict[int, int]) -> pd.DataFrame:
    keep_mask = (~adj_info["origin_id"].isin(removed_roads)) & (~adj_info["destination_id"].isin(removed_roads))
    kept = adj_info.loc[keep_mask].copy().reset_index(drop=True)
    kept["origin_id"] = kept["origin_id"].map(old_to_new).astype(np.int64)
    kept["destination_id"] = kept["destination_id"].map(old_to_new).astype(np.int64)
    kept["rel_id"] = np.arange(len(kept), dtype=np.int64)
    return kept


def rewrite_road_neighbor(path: str, removed_roads: set[int], old_to_new: Dict[int, int]) -> Dict[str, List[int]]:
    with open(path, "r", encoding="utf-8") as f:
        road_neighbor = json.load(f)

    rewritten = {}
    for key, values in road_neighbor.items():
        old_key = int(key)
        if old_key in removed_roads:
            continue
        new_key = old_to_new[old_key]
        new_values = [old_to_new[int(v)] for v in values if int(v) not in removed_roads]
        rewritten[str(new_key)] = new_values
    return rewritten


def update_road_degrees(road_info: pd.DataFrame, adj_info: pd.DataFrame) -> pd.DataFrame:
    outdegree = adj_info.groupby("origin_id").size()
    indegree = adj_info.groupby("destination_id").size()
    road_info["outdegree"] = road_info["geo_id"].map(outdegree).fillna(0).astype(np.int64)
    road_info["indegree"] = road_info["geo_id"].map(indegree).fillna(0).astype(np.int64)
    return road_info


def rewrite_trajectory_file(
    input_path: str,
    output_path: str,
    removed_roads: set[int],
    old_to_new: Dict[int, int],
) -> dict:
    traj = pd.read_csv(input_path, sep=";")
    total_rows = len(traj)

    remapped_paths = []
    keep_mask = []
    for path_text in traj["path"]:
        new_path = remap_path(path_text, old_to_new, removed_roads)
        keep_mask.append(new_path is not None)
        remapped_paths.append(new_path)

    kept = traj.loc[keep_mask].copy().reset_index(drop=True)
    kept["path"] = [path for path in remapped_paths if path is not None]
    kept.to_csv(output_path, sep=";", index=False)

    return {
        "file": os.path.basename(input_path),
        "total_rows": int(total_rows),
        "kept_rows": int(len(kept)),
        "removed_rows": int(total_rows - len(kept)),
        "removed_ratio_pct": round(100.0 * (total_rows - len(kept)) / total_rows, 6) if total_rows else 0.0,
    }


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def main():
    args = get_args()
    ensure_dir(args.output_dir)

    road_info_path = os.path.join(args.input_dir, "road_info.csv")
    adj_info_path = os.path.join(args.input_dir, "adj_info.csv")
    road_neighbor_path = os.path.join(args.input_dir, "road_neighbor.json")

    road_info = pd.read_csv(road_info_path)
    cleaned_road_info, removed_roads, old_to_new = build_road_mapping(road_info)

    cleaned_adj_info = rewrite_adj_info(pd.read_csv(adj_info_path), removed_roads, old_to_new)
    cleaned_road_info = update_road_degrees(cleaned_road_info, cleaned_adj_info)
    cleaned_road_neighbor = rewrite_road_neighbor(road_neighbor_path, removed_roads, old_to_new)

    output_roads = os.path.join(args.output_dir, "road_info.csv")
    output_edges = os.path.join(args.output_dir, "adj_info.csv")
    cleaned_road_info.to_csv(output_roads, index=False)
    cleaned_adj_info.to_csv(output_edges, index=False)
    save_json(os.path.join(args.output_dir, "road_neighbor.json"), cleaned_road_neighbor)
    for weight_mode, filename in (("edge_dist", "dist_matrix.npy"), ("dst_length", "SPL.npy")):
        num_roads, src, dst, weights = load_edge_arrays(output_roads, output_edges, weight_mode)
        build_distance_matrix(num_roads, src, dst, weights, os.path.join(args.output_dir, filename))

    traj_summaries = []
    for traj_file in args.traj_files:
        input_path = os.path.join(args.input_dir, traj_file)
        if not os.path.exists(input_path):
            continue
        output_path = os.path.join(args.output_dir, traj_file)
        traj_summaries.append(rewrite_trajectory_file(input_path, output_path, removed_roads, old_to_new))

    summary = {
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "removed_highway_type": 14,
        "removed_road_count": len(removed_roads),
        "original_road_count": int(len(road_info)),
        "cleaned_road_count": int(len(cleaned_road_info)),
        "original_adj_edge_count": int(len(pd.read_csv(adj_info_path))),
        "cleaned_adj_edge_count": int(len(cleaned_adj_info)),
        "trajectory_files": traj_summaries,
    }
    save_json(os.path.join(args.output_dir, "sanitize_summary.json"), summary)

    print(f"[Sanitize] Removed {summary['removed_road_count']} roads with highway=14.")
    print(f"[Sanitize] Saved cleaned dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
