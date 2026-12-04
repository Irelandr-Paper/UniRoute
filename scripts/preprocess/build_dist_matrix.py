import argparse
import json
import math
import operator
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm


def get_args():
    parser = argparse.ArgumentParser(
        description="Build a directed all-pairs road distance matrix with NetworkX Dijkstra."
    )
    parser.add_argument("--root_path", type=str, default="../dataset", help="dataset root directory")
    parser.add_argument("--dataset_name", type=str, required=True, help="city dataset folder name")
    parser.add_argument(
        "--weight_mode",
        type=str,
        default="dst_length",
        choices=["dst_length", "edge_dist"],
        help=(
            "edge weight definition: "
            "dst_length uses cost(src->dst)=road_info.length[dst]; "
            "edge_dist uses adj_info.geographical_dist"
        ),
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="",
        help="output .npy file name or path; defaults to SPL.npy for dst_length and dist_matrix.npy for edge_dist",
    )
    parser.add_argument("--overwrite", action="store_true", default=False, help="overwrite output file if it exists")
    parser.add_argument("--no_summary", action="store_true", default=False, help="do not save a JSON summary")
    return parser.parse_args()


def resolve_paths(args):
    dataset_root = os.path.join(args.root_path, args.dataset_name)
    road_path = os.path.join(dataset_root, "road_info.csv")
    adj_path = os.path.join(dataset_root, "adj_info.csv")

    if args.output_file:
        output_path = args.output_file
        if not os.path.isabs(output_path):
            output_path = os.path.join(dataset_root, output_path)
    else:
        default_name = "SPL.npy" if args.weight_mode == "dst_length" else "dist_matrix.npy"
        output_path = os.path.join(dataset_root, default_name)

    return dataset_root, road_path, adj_path, output_path


def load_edge_arrays(road_path, adj_path, weight_mode):
    road_info = pd.read_csv(road_path, dtype={"geo_id": "int64"}, float_precision="round_trip")
    adj_info = pd.read_csv(adj_path, dtype={"origin_id": "int64", "destination_id": "int64"},
                           float_precision="round_trip")

    required_road_cols = {"geo_id"}
    required_adj_cols = {"origin_id", "destination_id"}
    if weight_mode == "dst_length":
        required_road_cols.add("length")
    elif weight_mode == "edge_dist":
        required_adj_cols.add("geographical_dist")
    else:
        raise ValueError(f"Unknown edge weight mode: {weight_mode}")
    missing_road = required_road_cols - set(road_info.columns)
    missing_adj = required_adj_cols - set(adj_info.columns)
    if missing_road:
        raise KeyError(f"Missing road_info columns: {sorted(missing_road)}")
    if missing_adj:
        raise KeyError(f"Missing adj_info columns: {sorted(missing_adj)}")

    num_roads = len(road_info)
    if num_roads == 0:
        raise ValueError("road_info.csv contains no roads.")
    src = adj_info["origin_id"].to_numpy(dtype=np.int64)
    dst = adj_info["destination_id"].to_numpy(dtype=np.int64)
    if len(src) and (src.min() < 0 or dst.min() < 0 or src.max() >= num_roads or dst.max() >= num_roads):
        raise ValueError(
            f"adj_info road ids out of range for num_roads={num_roads}: "
            f"src=[{src.min()}, {src.max()}], dst=[{dst.min()}, {dst.max()}]"
        )

    geo_ids = road_info["geo_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.sort(geo_ids), np.arange(num_roads)):
        raise ValueError("road_info.geo_id must contain each road ID from 0 to num_roads - 1 once.")

    if weight_mode == "edge_dist":
        edge_cost = adj_info["geographical_dist"].to_numpy(dtype=np.float64)
    else:
        road_lengths = np.empty(num_roads, dtype=np.float64)
        road_lengths[geo_ids] = road_info["length"].to_numpy(dtype=np.float64)
        edge_cost = road_lengths[dst]

    return num_roads, src, dst, edge_cost


def build_distance_matrix(num_roads, src, dst, edge_cost, output_path, desc="APSP", *, overwrite=True):
    """Write directed shortest-path lengths indexed by road ID and return the matrix and its metadata."""
    if num_roads < 1:
        raise ValueError("A distance matrix requires at least one road.")
    graph = nx.DiGraph(backend="networkx")
    graph.add_nodes_from(range(num_roads))
    for source, target, weight in zip(src, dst, edge_cost, strict=True):
        source, target, weight = operator.index(source), operator.index(target), float(weight)
        if not (0 <= source < num_roads and 0 <= target < num_roads):
            raise ValueError(f"Road IDs out of range: {source} -> {target}")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Dijkstra edge weights must be finite and nonnegative.")
        edge = graph.get_edge_data(source, target)
        if edge is None or weight < edge["weight"]:
            graph.add_edge(source, target, weight=weight)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".road-distance-") as directory:
        temporary_path = Path(directory) / "matrix.npy"
        matrix = np.lib.format.open_memmap(temporary_path, mode="w+", dtype=np.float32,
                                           shape=(num_roads, num_roads))
        for source in tqdm(graph, total=num_roads, desc=desc, dynamic_ncols=True):
            distances = nx.multi_source_dijkstra_path_length(
                graph, {source}, weight="weight", backend="networkx"
            )
            destinations = np.fromiter(distances, dtype=np.intp, count=len(distances))
            values = np.fromiter(distances.values(), dtype=np.float64, count=len(distances))
            if not np.isfinite(values).all() or values.max() > np.finfo(np.float32).max:
                raise ValueError("A reachable path length exceeds the float32 matrix range.")
            matrix[source].fill(np.inf)
            matrix[source, destinations] = values
        matrix.flush()
        del matrix
        if overwrite:
            os.replace(temporary_path, path)
        else:
            os.link(temporary_path, path)
    return np.load(path, mmap_mode="r"), {
        "backend": "networkx", "networkx_version": nx.__version__,
        "source_count": num_roads, "graph_num_edges": graph.number_of_edges(),
        "precision": "float64 edge weights and accumulation, float32 output",
    }


def save_summary(summary_path, args, dataset_root, road_path, adj_path, output_path,
                 num_roads, num_edges, mat, backend_info):
    finite_count, inf_count = 0, 0
    max_finite, min_finite = None, None
    for offset in range(0, num_roads, 256):
        block = mat[offset:offset + 256]
        finite_mask = np.isfinite(block)
        finite_values = block[finite_mask]
        finite_count += int(finite_mask.sum())
        inf_count += int(np.isinf(block).sum())
        if finite_values.size:
            maximum, minimum = float(finite_values.max()), float(finite_values.min())
            max_finite = maximum if max_finite is None else max(max_finite, maximum)
            min_finite = minimum if min_finite is None else min(min_finite, minimum)
    if finite_count + inf_count != num_roads * num_roads:
        raise ValueError("Distance matrix contains NaN values")
    diag_zero = int((np.diag(mat) == 0).sum())

    summary = {
        "city": args.dataset_name,
        "dataset_root": dataset_root,
        "road_info": road_path,
        "adj_info": adj_path,
        "output_file": output_path,
        "weight_mode": args.weight_mode,
        "num_roads": int(num_roads),
        "num_edges": int(num_edges),
        "finite_count": finite_count,
        "inf_count": inf_count,
        "min_finite": min_finite,
        "max_finite": max_finite,
        "diag_zero": diag_zero,
        **backend_info,
    }

    with TemporaryDirectory(dir=Path(summary_path).parent, prefix=".road-distance-") as directory:
        temporary_path = Path(directory) / "summary.json"
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, ensure_ascii=False)
        os.replace(temporary_path, summary_path)


def main():
    args = get_args()
    dataset_root, road_path, adj_path, output_path = resolve_paths(args)
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if not os.path.exists(road_path):
        raise FileNotFoundError(f"road_info.csv not found: {road_path}")
    if not os.path.exists(adj_path):
        raise FileNotFoundError(f"adj_info.csv not found: {adj_path}")
    if os.path.exists(output_path) and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")

    start_time = time.perf_counter()
    num_roads, src, dst, edge_cost = load_edge_arrays(road_path, adj_path, args.weight_mode)
    print(
        f"[BuildDist] city={args.dataset_name}, roads={num_roads:,}, edges={len(src):,}, "
        f"weight_mode={args.weight_mode}, backend=networkx"
    )

    mat, backend_info = build_distance_matrix(
        num_roads=num_roads,
        src=src,
        dst=dst,
        edge_cost=edge_cost,
        output_path=output_path,
        desc=f"APSP[{args.dataset_name}:{args.weight_mode}]",
        overwrite=args.overwrite,
    )

    print(f"[BuildDist] Saved matrix to {output_path}")

    if not args.no_summary:
        summary_path = os.path.splitext(output_path)[0] + "_summary.json"
        save_summary(summary_path, args, dataset_root, road_path, adj_path, output_path,
                     num_roads, len(src), mat, backend_info)
        print(f"[BuildDist] Saved summary to {summary_path}")

    del mat
    print(f"[BuildDist] Finished in {time.perf_counter() - start_time:.2f}s")


if __name__ == "__main__":
    main()
