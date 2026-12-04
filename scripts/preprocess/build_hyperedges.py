import argparse
import ast
import heapq
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd


CITY_ALIASES = {
    "BJ": "Beijing",
    "CD": "Chengdu",
    "XA": "Xian",
    "PRT": "Porto",
    "SF": "SanFrancisco",
}

DEFAULT_CITIES = ["BJ", "CD", "XA", "PRT", "SF"]
POI_DIM = 15


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build structural and functional road hyperedges for each city."
    )
    parser.add_argument("--dataset-root", type=str, default="../dataset")
    parser.add_argument("--cities", nargs="*", default=DEFAULT_CITIES)
    parser.add_argument("--threads", type=int, default=0,
                        help="Exact NetworKit CPU threads; 0 selects up to 32 available CPUs")
    parser.add_argument("--centrality-backend", choices=["networkit", "networkx"], default="networkit",
                        help="Exact betweenness backend (default: parallel NetworKit)")
    parser.add_argument(
        "--skip-betweenness",
        action="store_true",
        help="Reuse existing edge_betweenness in road_info.csv and do not recompute it.",
    )
    parser.add_argument("--giant-component-limit", type=int, default=100)
    parser.add_argument(
        "--function-graph-mode",
        choices=["mutual_knn", "threshold"],
        default="mutual_knn",
        help="Build function region graph with mutual top-k neighbors or all threshold-qualified pairs.",
    )
    parser.add_argument(
        "--function-knn-k",
        type=int,
        default=3,
        help="Top-k semantic neighbors per region used when --function-graph-mode=mutual_knn.",
    )
    parser.add_argument("--max-hyperedge-size-warning", type=int, default=1000)
    args = parser.parse_args()
    if args.threads < 0:
        parser.error("--threads must be non-negative")
    return args


def resolve_city(city: str) -> str:
    return CITY_ALIASES.get(city, city)


def normalize_key(value) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def sort_key(value):
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def format_label(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    if text.endswith(".0"):
        return text[:-2]
    return text


def find_column(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    lowered = {col.lower(): col for col in df.columns}
    compact = {col.lower().replace("_", "").replace("-", ""): col for col in df.columns}
    for candidate in candidates:
        key = candidate.lower()
        if key in lowered:
            return lowered[key]
        compact_key = key.replace("_", "").replace("-", "")
        if compact_key in compact:
            return compact[compact_key]
    if required:
        raise KeyError(f"Cannot find any column from {list(candidates)}. Existing columns: {list(df.columns)}")
    return None


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path, low_memory=False)


def parse_list_value(value) -> List:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return parsed
        except (SyntaxError, ValueError):
            return [item.strip() for item in text.split(",") if item.strip()]
    return [value]


def read_pair_mapping(
    city_dir: Path,
    stem: str,
    key_candidates: Sequence[str],
    value_candidates: Sequence[str],
) -> Dict[str, str]:
    json_path = city_dir / f"{stem}.json"
    csv_path = city_dir / f"{stem}.csv"
    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {normalize_key(k): normalize_key(v) for k, v in data.items()}
    if csv_path.exists():
        df = read_csv(csv_path)
        key_col = find_column(df, key_candidates)
        value_col = find_column(df, value_candidates)
        return {
            normalize_key(row[key_col]): normalize_key(row[value_col])
            for _, row in df.iterrows()
            if normalize_key(row[key_col]) and normalize_key(row[value_col])
        }
    raise FileNotFoundError(f"Missing {stem}.json or {stem}.csv under {city_dir}")


def read_group_mapping(
    city_dir: Path,
    stem: str,
    key_candidates: Sequence[str],
    value_candidates: Sequence[str],
) -> Dict[str, List[str]]:
    json_path = city_dir / f"{stem}.json"
    csv_path = city_dir / f"{stem}.csv"
    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            normalize_key(k): [normalize_key(v) for v in parse_list_value(values) if normalize_key(v)]
            for k, values in data.items()
        }
    if csv_path.exists():
        df = read_csv(csv_path)
        key_col = find_column(df, key_candidates)
        value_col = find_column(df, value_candidates)
        grouped: Dict[str, List[str]] = defaultdict(list)
        for _, row in df.iterrows():
            key = normalize_key(row[key_col])
            if not key:
                continue
            values = parse_list_value(row[value_col])
            for value in values:
                item = normalize_key(value)
                if item:
                    grouped[key].append(item)
        return {k: sorted(set(v), key=sort_key) for k, v in grouped.items()}
    raise FileNotFoundError(f"Missing {stem}.json or {stem}.csv under {city_dir}")


def invert_road2region(road2region: Dict[str, str]) -> Dict[str, List[str]]:
    region2road: Dict[str, List[str]] = defaultdict(list)
    for road_id, region_id in road2region.items():
        region2road[region_id].append(road_id)
    return {k: sorted(set(v), key=sort_key) for k, v in region2road.items()}


def save_json(path: Path, obj):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


class CityLog:
    def __init__(self, city: str):
        self.city = city
        self.messages: List[str] = []
        self.warnings: List[str] = []

    def info(self, message: str):
        text = f"[{self.city}] {message}"
        self.messages.append(text)
        print(text)

    def warning(self, message: str):
        text = f"[{self.city}] WARNING: {message}"
        self.warnings.append(text)
        self.messages.append(text)
        print(text)


def build_road_graph(city_dir: Path, road_ids: Sequence[str]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(road_ids)

    neighbor_path = city_dir / "road_neighbor.json"
    if neighbor_path.exists():
        with neighbor_path.open("r", encoding="utf-8") as f:
            neighbors = json.load(f)
        road_id_set = set(road_ids)
        for src, dsts in neighbors.items():
            src_key = normalize_key(src)
            if src_key not in road_id_set:
                continue
            for dst in dsts:
                dst_key = normalize_key(dst)
                if dst_key in road_id_set:
                    graph.add_edge(src_key, dst_key)
        return graph

    adj_path = city_dir / "adj_info.csv"
    if adj_path.exists():
        adj = read_csv(adj_path)
        src_col = find_column(adj, ["origin_id", "src", "source", "from"])
        dst_col = find_column(adj, ["destination_id", "dst", "target", "to"])
        road_id_set = set(road_ids)
        for row in adj[[src_col, dst_col]].itertuples(index=False):
            src_key = normalize_key(row[0])
            dst_key = normalize_key(row[1])
            if src_key in road_id_set and dst_key in road_id_set:
                graph.add_edge(src_key, dst_key)
        return graph

    raise FileNotFoundError(f"Missing road_neighbor.json or adj_info.csv under {city_dir}")


def exact_betweenness_networkit(graph: nx.DiGraph, threads: int = 0, log=None) -> dict:
    if not graph.is_directed() or graph.is_multigraph():
        raise ValueError("Expected a simple directed road-node graph")
    if threads < 0:
        raise ValueError("threads must be non-negative")
    try:
        import networkit as nk
    except ImportError as error:
        raise ImportError("Install the preprocessing dependency: pip install networkit==11.2.2") from error
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    selected = threads if threads else min(32, available)
    nk.setNumberOfThreads(selected)
    nodes = list(graph.nodes())
    indices = {node: index for index, node in enumerate(nodes)}
    native = nk.Graph(len(nodes), weighted=False, directed=True)
    for source, target in graph.edges():
        native.addEdge(indices[source], indices[target])
    algorithm = nk.centrality.Betweenness(native, normalized=False, computeEdgeCentrality=False)
    algorithm.run()
    scores = algorithm.scores()
    if log is not None:
        log.info(f"centrality backend=NetworKit {nk.__version__}, threads={selected}, exact all-source Brandes")
    return {node: scores[index] for index, node in enumerate(nodes)}


def ensure_edge_betweenness(
    city: str,
    city_dir: Path,
    road_info: pd.DataFrame,
    road_id_col: str,
    skip: bool,
    log: CityLog,
    threads: int = 0,
    backend: str = "networkit",
) -> pd.DataFrame:
    if skip and "edge_betweenness" in road_info.columns:
        log.info("reusing existing edge_betweenness from road_info.csv")
        return road_info

    road_ids = [normalize_key(value) for value in road_info[road_id_col].tolist()]
    graph = build_road_graph(city_dir, road_ids)
    n = graph.number_of_nodes()
    if n <= 1:
        road_info["edge_betweenness"] = 0.0
    else:
        log.info(f"computing exact edge_betweenness on road graph: nodes={n}, edges={graph.number_of_edges()}")
        if backend == "networkit":
            centrality = exact_betweenness_networkit(graph, threads=threads, log=log)
        elif backend == "networkx":
            log.info("centrality backend=NetworkX, exact")
            centrality = nx.betweenness_centrality(graph, normalized=False, endpoints=False, backend="networkx")
        else:
            raise ValueError(f"Unknown centrality backend: {backend}")
        denominator = float(n * (n - 1))
        road_info["edge_betweenness"] = [centrality.get(road_id, 0.0) / denominator for road_id in road_ids]

    road_info.to_csv(city_dir / "road_info.csv", index=False, encoding="utf-8-sig")
    log.info(f"saved edge_betweenness to {city_dir / 'road_info.csv'}")
    return road_info


def make_hyperedge(hyperedge_id: str, hyperedge_type: str, road_ids: Iterable[str]) -> Optional[dict]:
    unique_roads = sorted({normalize_key(road_id) for road_id in road_ids if normalize_key(road_id)}, key=sort_key)
    if len(unique_roads) < 2:
        return None
    return {
        "hyperedge_id": hyperedge_id,
        "hyperedge_type": hyperedge_type,
        "road_ids": str([int(x) if str(x).isdigit() else x for x in unique_roads]),
        "_size": len(unique_roads),
    }


def build_road_type_edges(road_info: pd.DataFrame, road_id_col: str, highway_col: str) -> List[dict]:
    edges = []
    valid = road_info.dropna(subset=[highway_col])
    for highway, group in valid.groupby(highway_col):
        label = format_label(highway)
        edge = make_hyperedge(f"ROAD_TYPE_{label}", "ROAD_TYPE", group[road_id_col].tolist())
        if edge:
            edges.append(edge)
    return edges


def build_degree_edges(road_info: pd.DataFrame, road_id_col: str, degree_col: str, edge_type: str) -> List[dict]:
    edges = []
    valid = road_info.dropna(subset=[degree_col])
    for degree, group in valid.groupby(degree_col):
        label = format_label(degree)
        edge = make_hyperedge(f"{edge_type}_{label}", edge_type, group[road_id_col].tolist())
        if edge:
            edges.append(edge)
    return edges


def build_betweenness_edges(road_info: pd.DataFrame, road_id_col: str) -> List[dict]:
    valid = road_info.dropna(subset=["edge_betweenness"]).copy()
    if len(valid) < 2:
        return []
    labels = ["Q1", "Q2", "Q3", "Q4"]
    try:
        valid["_betweenness_bin"] = pd.qcut(valid["edge_betweenness"], q=4, labels=labels)
    except ValueError:
        valid["_betweenness_bin"] = pd.qcut(
            valid["edge_betweenness"].rank(method="first"), q=4, labels=labels
        )

    edges = []
    for idx, label in enumerate(labels):
        group = valid[valid["_betweenness_bin"] == label]
        edge = make_hyperedge(f"BETWEENNESS_{label}_{idx}", "CENTRALITY", group[road_id_col].tolist())
        if edge:
            edges.append(edge)
    return edges


def build_region_edges(region2road: Dict[str, List[str]], road_ids: set[str], log: CityLog) -> List[dict]:
    mapped_roads = set()
    edges = []
    for region_id, roads in sorted(region2road.items(), key=lambda item: sort_key(item[0])):
        valid_roads = [road for road in roads if road in road_ids]
        mapped_roads.update(valid_roads)
        edge = make_hyperedge(f"SAME_REGION_{format_label(region_id)}", "SAME_REGION", valid_roads)
        if edge:
            edges.append(edge)

    missing = road_ids - mapped_roads
    if missing:
        sample = sorted(missing, key=sort_key)[:10]
        log.warning(f"{len(missing)} roads have no region in region2road. Sample: {sample}")
    return edges


def build_region_poi_vectors(
    region2poi: Dict[str, List[str]],
    poi_info: pd.DataFrame,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], Dict[str, set[int]], int]:
    poi_id_col = find_column(poi_info, ["poi_id", "id", "POI_ID"])
    poi_type_col = find_column(poi_info, ["POI_TYPE_ID", "poi_type_id", "type_id"])

    poi_type = {}
    for _, row in poi_info[[poi_id_col, poi_type_col]].dropna().iterrows():
        poi_id = normalize_key(row[poi_id_col])
        try:
            type_id = int(row[poi_type_col])
        except (TypeError, ValueError):
            continue
        if 0 <= type_id < POI_DIM:
            poi_type[poi_id] = type_id

    vectors: Dict[str, np.ndarray] = {}
    dominant: Dict[str, int] = {}
    top2: Dict[str, set[int]] = {}
    invalid_regions = 0

    for region_id, poi_ids in region2poi.items():
        counts = np.zeros(POI_DIM, dtype=np.float64)
        for poi_id in poi_ids:
            type_id = poi_type.get(normalize_key(poi_id))
            if type_id is not None:
                counts[type_id] += 1.0
        total = counts.sum()
        if total <= 0:
            invalid_regions += 1
            continue
        vector = counts / total
        vectors[region_id] = vector
        dominant[region_id] = int(np.argmax(vector))
        sorted_ids = np.argsort(-vector)
        top2[region_id] = {int(sorted_ids[0]), int(sorted_ids[1])}

    return vectors, dominant, top2, invalid_regions


def hellinger_similarity(p: np.ndarray, q: np.ndarray) -> float:
    distance = math.sqrt(0.5 * np.square(np.sqrt(p) - np.sqrt(q)).sum())
    return 1.0 - distance


def similarity_stats(values: Sequence[float]) -> dict:
    if len(values) == 0:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "p97": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p97": float(np.percentile(arr, 97)),
    }


def semantic_consistent(
    a: str,
    b: str,
    dominant: Dict[str, int],
    top2: Dict[str, set[int]],
) -> bool:
    return dominant[a] == dominant[b] or bool(top2[a] & top2[b])


def split_giant_component(
    component: set[str],
    graph: nx.Graph,
    stats: dict,
    giant_limit: int,
    dominant: Dict[str, int],
) -> List[set[str]]:
    tau_high = stats["p97"]
    subgraph = graph.subgraph(component).copy()
    weak_edges = [
        (u, v)
        for u, v, data in subgraph.edges(data=True)
        if float(data.get("similarity", 0.0)) < tau_high
    ]
    subgraph.remove_edges_from(weak_edges)
    split_components = [set(c) for c in nx.connected_components(subgraph) if len(c) >= 2]
    if split_components and max(len(c) for c in split_components) <= giant_limit:
        return split_components

    grouped: Dict[int, set[str]] = defaultdict(set)
    for region_id in component:
        grouped[dominant[region_id]].add(region_id)
    return [group for group in grouped.values() if len(group) >= 2 and len(group) <= giant_limit]


def component_road_ids(component: Iterable[str], region2road: Dict[str, List[str]]) -> List[str]:
    roads = []
    for region_id in component:
        roads.extend(region2road.get(region_id, []))
    return sorted(set(roads), key=sort_key)


def push_top_neighbor(heap: List[Tuple[float, int]], item: Tuple[float, int], k: int):
    if k <= 0:
        return
    if len(heap) < k:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def build_function_region_graph(
    regions: List[str],
    similarities: np.ndarray,
    tau: float,
    dominant: Dict[str, int],
    top2: Dict[str, set[int]],
    mode: str,
    knn_k: int,
) -> Tuple[nx.Graph, int]:
    graph = nx.Graph()
    graph.add_nodes_from(regions)
    n_regions = len(regions)
    threshold_semantic_edge_count = 0

    if mode == "threshold":
        cursor = 0
        for i in range(n_regions):
            region_a = regions[i]
            for j in range(i + 1, n_regions):
                sim = float(similarities[cursor])
                cursor += 1
                region_b = regions[j]
                if sim >= tau and semantic_consistent(region_a, region_b, dominant, top2):
                    threshold_semantic_edge_count += 1
                    graph.add_edge(region_a, region_b, similarity=sim)
        return graph, threshold_semantic_edge_count

    top_heaps: List[List[Tuple[float, int]]] = [[] for _ in regions]
    cursor = 0
    for i in range(n_regions):
        region_a = regions[i]
        for j in range(i + 1, n_regions):
            sim = float(similarities[cursor])
            cursor += 1
            region_b = regions[j]
            if sim >= tau and semantic_consistent(region_a, region_b, dominant, top2):
                threshold_semantic_edge_count += 1
                push_top_neighbor(top_heaps[i], (sim, j), knn_k)
                push_top_neighbor(top_heaps[j], (sim, i), knn_k)

    top_sets = [set(neighbor_idx for _, neighbor_idx in heap) for heap in top_heaps]
    for i, neighbors in enumerate(top_sets):
        region_a = regions[i]
        for j in neighbors:
            if i < j and i in top_sets[j]:
                sim = next(score for score, neighbor_idx in top_heaps[i] if neighbor_idx == j)
                graph.add_edge(region_a, regions[j], similarity=float(sim))

    return graph, threshold_semantic_edge_count


def build_function_similarity_edges(
    city: str,
    region2road: Dict[str, List[str]],
    region2poi: Dict[str, List[str]],
    poi_info: pd.DataFrame,
    total_road_count: int,
    giant_limit: int,
    function_graph_mode: str,
    function_knn_k: int,
    log: CityLog,
) -> Tuple[List[dict], dict, List[dict]]:
    vectors, dominant, top2, invalid_regions = build_region_poi_vectors(region2poi, poi_info)
    road_regions = {
        region_id
        for region_id, roads in region2road.items()
        if len([road for road in roads if normalize_key(road)]) >= 2
    }
    regions = sorted((region_id for region_id in vectors if region_id in road_regions), key=sort_key)
    excluded_no_road_regions = len(vectors) - len(regions)
    n_regions = len(regions)
    n_pairs = n_regions * (n_regions - 1) // 2
    sqrt_vectors = np.vstack([np.sqrt(vectors[region_id]) for region_id in regions]) if regions else np.empty((0, POI_DIM))
    similarities = np.empty(n_pairs, dtype=np.float64)

    cursor = 0
    for i in range(n_regions):
        if i + 1 >= n_regions:
            continue
        diffs = sqrt_vectors[i + 1 :] - sqrt_vectors[i]
        sims = 1.0 - np.sqrt(0.5 * np.square(diffs).sum(axis=1))
        similarities[cursor : cursor + len(sims)] = sims
        cursor += len(sims)

    stats = similarity_stats(similarities if n_pairs else [])
    tau = stats["p95"]
    initial_edges_at_tau = int(np.sum(similarities >= tau)) if n_pairs else 0
    if tau > 0.98 or initial_edges_at_tau < max(1, len(regions) // 20):
        tau = stats["p90"]

    graph, threshold_semantic_edge_count = build_function_region_graph(
        regions,
        similarities,
        tau,
        dominant,
        top2,
        function_graph_mode,
        function_knn_k,
    )

    raw_components = [set(c) for c in nx.connected_components(graph)]
    final_components = []
    component_rows = []
    filtered_components = 0
    giant_components = 0
    for component in raw_components:
        if len(component) < 2:
            filtered_components += 1
            continue
        if len(component) > giant_limit:
            giant_components += 1
            log.warning(
                f"function-sim component size {len(component)} > {giant_limit}; "
                "splitting with p97 threshold and dominant_function fallback."
            )
            split_components = split_giant_component(component, graph, stats, giant_limit, dominant)
            if not split_components:
                filtered_components += 1
            final_components.extend(split_components)
            continue
        final_components.append(component)

    edges = []
    filtered_by_roads = 0
    for idx, component in enumerate(final_components):
        roads = component_road_ids(component, region2road)
        road_ratio = len(roads) / total_road_count if total_road_count else 0.0
        edge = make_hyperedge(f"FUNCTION_SIM_GROUP_{idx}", "FUNCTION_SIMILAR_REGION", roads)
        if edge:
            edges.append(edge)
            component_rows.append(
                {
                    "status": "kept",
                    "hyperedge_id": edge["hyperedge_id"],
                    "region_count": len(component),
                    "road_count": len(roads),
                    "road_ratio": road_ratio,
                    "dominant_functions": str(sorted({dominant[region_id] for region_id in component})),
                    "region_ids": str(sorted(component, key=sort_key)),
                }
            )
        else:
            filtered_by_roads += 1
            component_rows.append(
                {
                    "status": "filtered_too_few_roads",
                    "region_count": len(component),
                    "road_count": len(roads),
                    "road_ratio": road_ratio,
                    "region_ids": str(sorted(component, key=sort_key)),
                }
            )

    component_sizes = [len(c) for c in final_components]
    info = {
        "valid_region_count": len(regions),
        "road_mapped_region_count": len(road_regions),
        "excluded_no_road_region_count": excluded_no_road_regions,
        "invalid_region_count": invalid_regions,
        "similarity_stats": stats,
        "tau": float(tau),
        "region_similarity_edge_count": graph.number_of_edges(),
        "threshold_semantic_edge_count": threshold_semantic_edge_count,
        "function_graph_mode": function_graph_mode,
        "function_knn_k": function_knn_k if function_graph_mode == "mutual_knn" else None,
        "candidate_component_count": len(final_components),
        "kept_component_count": len(edges),
        "component_count": len(edges),
        "raw_component_count": len(raw_components),
        "max_component_size": max(component_sizes) if component_sizes else 0,
        "avg_component_size": float(np.mean(component_sizes)) if component_sizes else 0.0,
        "filtered_component_count": filtered_components + filtered_by_roads,
        "giant_component_count": giant_components,
    }
    return edges, info, component_rows


def warn_large_edges(log: CityLog, edges: List[dict], max_size: int) -> List[dict]:
    large_edges = [edge for edge in edges if edge["_size"] > max_size]
    for edge in large_edges[:10]:
        log.warning(f"hyperedge {edge['hyperedge_id']} size={edge['_size']} > {max_size}; kept.")
    if len(large_edges) > 10:
        log.warning(f"{len(large_edges) - 10} additional hyperedges exceed {max_size}; kept.")
    return [
        {
            "hyperedge_id": edge["hyperedge_id"],
            "hyperedge_type": edge["hyperedge_type"],
            "size": edge["_size"],
        }
        for edge in large_edges
    ]


def build_type_stats(edges: List[dict]) -> Tuple[dict, dict]:
    type_counts = Counter(edge["hyperedge_type"] for edge in edges)
    type_sizes: Dict[str, List[int]] = defaultdict(list)
    for edge in edges:
        type_sizes[edge["hyperedge_type"]].append(edge["_size"])
    avg_sizes = {k: round(float(np.mean(v)), 4) for k, v in type_sizes.items()}
    return dict(type_counts), avg_sizes


def print_city_stats(log: CityLog, num_roads: int, region_count: int, poi_count: int, edges: List[dict], function_info: dict):
    type_counts, avg_sizes = build_type_stats(edges)

    print("")
    log.info(f"road count: {num_roads}")
    log.info(f"region count: {region_count}")
    log.info(f"POI count: {poi_count}")
    log.info(f"hyperedge counts by type: {type_counts}")
    log.info(f"avg hyperedge size by type: {avg_sizes}")
    log.info(f"FUNCTION_SIMILAR_REGION tau: {function_info.get('tau', 0.0):.6f}")
    log.info(f"FUNCTION_SIMILAR_REGION components: {function_info.get('component_count', 0)}")
    log.info(
        f"function stats: valid_regions={function_info.get('valid_region_count', 0)}, "
        f"road_mapped_regions={function_info.get('road_mapped_region_count', 0)}, "
        f"excluded_no_road_regions={function_info.get('excluded_no_road_region_count', 0)}, "
        f"sim_stats={function_info.get('similarity_stats', {})}, "
        f"region_edges={function_info.get('region_similarity_edge_count', 0)}, "
        f"threshold_semantic_edges={function_info.get('threshold_semantic_edge_count', 0)}, "
        f"graph_mode={function_info.get('function_graph_mode', '')}, "
        f"max_component={function_info.get('max_component_size', 0)}, "
        f"avg_component={function_info.get('avg_component_size', 0.0):.4f}, "
        f"filtered_components={function_info.get('filtered_component_count', 0)}"
    )


def build_city_hyperedges(
    city_arg: str,
    dataset_root: Path,
    skip_betweenness: bool,
    giant_limit: int,
    function_graph_mode: str,
    function_knn_k: int,
    max_size_warning: int,
    threads: int = 0,
    centrality_backend: str = "networkit",
) -> dict:
    city = resolve_city(city_arg)
    log = CityLog(city)
    city_dir = dataset_root / city
    if not city_dir.exists():
        raise FileNotFoundError(f"Missing city directory: {city_dir}")

    road_info = read_csv(city_dir / "road_info.csv")
    road_id_col = find_column(road_info, ["road_id", "rid", "ROAD_ID", "geo_id", "id"])
    highway_col = find_column(road_info, ["highway", "road_highway"])
    indegree_col = find_column(road_info, ["indegree", "in_degree", "in"])
    outdegree_col = find_column(road_info, ["outdegree", "out_degree", "out"])

    road_info = ensure_edge_betweenness(
        city, city_dir, road_info, road_id_col, skip_betweenness, log,
        threads=threads, backend=centrality_backend,
    )

    road_ids = {normalize_key(value) for value in road_info[road_id_col].tolist()}
    road2region = read_pair_mapping(
        city_dir,
        "road2region",
        ["road_id", "rid", "ROAD_ID", "geo_id"],
        ["region_id", "region", "REGION_ID"],
    )
    try:
        region2road = read_group_mapping(
            city_dir,
            "region2road",
            ["region_id", "region", "REGION_ID"],
            ["road_ids", "road_id", "roads", "rid"],
        )
    except FileNotFoundError:
        region2road = invert_road2region(road2region)
        log.info("region2road not found; built it from road2region in memory.")

    region2poi = read_group_mapping(
        city_dir,
        "region2poi",
        ["region_id", "region", "REGION_ID"],
        ["poi_ids", "poi_id", "pois", "id"],
    )
    poi_info = read_csv(city_dir / "poi_info_unified.csv")

    edges = []
    edges.extend(build_road_type_edges(road_info, road_id_col, highway_col))
    edges.extend(build_degree_edges(road_info, road_id_col, indegree_col, "INDEGREE"))
    edges.extend(build_degree_edges(road_info, road_id_col, outdegree_col, "OUTDEGREE"))
    edges.extend(build_betweenness_edges(road_info, road_id_col))
    edges.extend(build_region_edges(region2road, road_ids, log))
    function_edges, function_info, function_component_rows = build_function_similarity_edges(
        city,
        region2road,
        region2poi,
        poi_info,
        len(road_info),
        giant_limit,
        function_graph_mode,
        function_knn_k,
        log,
    )
    edges.extend(function_edges)

    large_edges = warn_large_edges(log, edges, max_size_warning)
    output = pd.DataFrame(edges)[["hyperedge_id", "hyperedge_type", "road_ids"]]
    output.to_csv(city_dir / "hyperedges.csv", index=False, encoding="utf-8-sig")

    component_path = city_dir / "function_similarity_components.csv"
    pd.DataFrame(function_component_rows).to_csv(component_path, index=False, encoding="utf-8-sig")

    type_counts, avg_sizes = build_type_stats(edges)
    sizes = [edge["_size"] for edge in edges]
    process_log = {
        "city": city,
        "input_files": {
            "road_info": str(city_dir / "road_info.csv"),
            "road2region": str(city_dir / "road2region.json"),
            "region2road": str(city_dir / "region2road.json"),
            "region2poi": str(city_dir / "region2poi.json"),
            "poi_info_unified": str(city_dir / "poi_info_unified.csv"),
        },
        "num_roads": int(len(road_info)),
        "num_regions_with_roads": int(len(region2road)),
        "num_pois": int(len(poi_info)),
        "num_hyperedges_total": int(len(edges)),
        "num_hyperedges_by_type": type_counts,
        "avg_hyperedge_size_by_type": avg_sizes,
        "avg_hyperedge_size": float(np.mean(sizes)) if sizes else 0.0,
        "max_hyperedge_size": int(max(sizes)) if sizes else 0,
        "large_hyperedges": large_edges,
        "function_similarity": function_info,
        "outputs": {
            "hyperedges": str(city_dir / "hyperedges.csv"),
            "function_components": str(component_path),
            "process_log": str(city_dir / "hyperedge_process_log.json"),
        },
        "warnings": log.warnings,
        "messages": log.messages,
    }
    print_city_stats(log, len(road_info), len(region2road), len(poi_info), edges, function_info)
    log.info(f"saved {len(edges)} hyperedges to {city_dir / 'hyperedges.csv'}")
    log.info(f"saved process log to {city_dir / 'hyperedge_process_log.json'}")
    log.info(f"saved function component details to {component_path}")
    process_log["warnings"] = log.warnings
    process_log["messages"] = log.messages
    save_json(city_dir / "hyperedge_process_log.json", process_log)

    return {
        "city": city,
        "num_roads": int(len(road_info)),
        "num_hyperedges_total": int(len(edges)),
        "num_hyperedges_by_type": json.dumps(type_counts, ensure_ascii=False),
        "avg_hyperedge_size": float(np.mean(sizes)) if sizes else 0.0,
        "max_hyperedge_size": int(max(sizes)) if sizes else 0,
    }


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    summaries = []
    for city in args.cities:
        summaries.append(
            build_city_hyperedges(
                city,
                dataset_root,
                args.skip_betweenness,
                args.giant_component_limit,
                args.function_graph_mode,
                args.function_knn_k,
                args.max_hyperedge_size_warning,
                threads=args.threads,
                centrality_backend=args.centrality_backend,
            )
        )

    summary_path = dataset_root / "hyperedge_global_summary.csv"
    pd.DataFrame(summaries).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n[Global] saved summary to {summary_path}")


if __name__ == "__main__":
    main()
