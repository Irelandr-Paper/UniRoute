import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


CITY_CONFIG = {
    "Porto": {"grel": "prt.grel", "geo": "prt.geo"},
    "SanFrancisco": {"grel": "sf.grel", "geo": "sf.geo"},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract road2region.json, region2road.json, and region2poi.json for Porto/SanFrancisco "
            "from VecCity grel relationship files."
        )
    )
    parser.add_argument("--dataset-root", type=str, default="./dataset", help="Dataset root directory.")
    parser.add_argument("--cities", nargs="*", default=list(CITY_CONFIG), choices=list(CITY_CONFIG))
    parser.add_argument("--no-backup", action="store_true", help="Do not backup existing output json files.")
    return parser.parse_args()


def read_grel(city_dir: Path, grel_name: str) -> pd.DataFrame:
    grel_path = city_dir / grel_name
    if not grel_path.exists():
        raise FileNotFoundError(f"Missing grel file: {grel_path}")
    required_cols = {"orig_geo_id", "dest_geo_id", "rel_type"}
    grel = pd.read_csv(grel_path, low_memory=False)
    missing_cols = required_cols - set(grel.columns)
    if missing_cols:
        raise KeyError(f"{grel_path} missing required columns: {sorted(missing_cols)}")
    return grel


def read_geo_roads(city_dir: Path, geo_name: str) -> pd.DataFrame:
    geo_path = city_dir / geo_name
    if not geo_path.exists():
        raise FileNotFoundError(f"Missing geo file: {geo_path}")
    required_cols = {"geo_uid", "traffic_type"}
    geo = pd.read_csv(geo_path, low_memory=False)
    missing_cols = required_cols - set(geo.columns)
    if missing_cols:
        raise KeyError(f"{geo_path} missing required columns: {sorted(missing_cols)}")

    road = geo[geo["traffic_type"] == "road"].copy().reset_index(drop=True)
    if "road_id" not in road.columns or road["road_id"].isna().all():
        road["road_id"] = range(len(road))
    road["geo_uid"] = pd.to_numeric(road["geo_uid"], errors="raise").astype(int)
    road["road_id"] = pd.to_numeric(road["road_id"], errors="raise").astype(int)
    if "road_highway" in road.columns:
        road["road_highway"] = pd.to_numeric(road["road_highway"], errors="coerce").fillna(0).astype(int)
    else:
        road["road_highway"] = 0
    return road.sort_values("road_id").reset_index(drop=True)


def normalize_int(value) -> int:
    return int(value)


def build_one_to_one_mapping(
    grel: pd.DataFrame,
    forward_rel: str,
    reverse_rel: str,
    mapping_name: str,
) -> Dict[str, int]:
    forward = grel[grel["rel_type"] == forward_rel][["orig_geo_id", "dest_geo_id"]].copy()
    if forward.empty:
        reverse = grel[grel["rel_type"] == reverse_rel][["orig_geo_id", "dest_geo_id"]].copy()
        if reverse.empty:
            raise ValueError(f"Cannot find either {forward_rel} or {reverse_rel} relationships.")
        forward = reverse.rename(columns={"orig_geo_id": "dest_geo_id", "dest_geo_id": "orig_geo_id"})

    mapping: Dict[str, int] = {}
    conflicts = []
    for row in forward.itertuples(index=False):
        src = str(normalize_int(row.orig_geo_id))
        dst = normalize_int(row.dest_geo_id)
        if src in mapping and mapping[src] != dst:
            conflicts.append((src, mapping[src], dst))
            continue
        mapping[src] = dst

    if conflicts:
        sample = conflicts[:10]
        raise ValueError(f"{mapping_name} has conflicting one-to-one mappings. Sample: {sample}")
    return dict(sorted(mapping.items(), key=lambda item: int(item[0])))


def build_group_mapping(
    grel: pd.DataFrame,
    forward_rel: str,
    reverse_rel: str,
    mapping_name: str,
) -> Dict[str, List[int]]:
    forward = grel[grel["rel_type"] == forward_rel][["orig_geo_id", "dest_geo_id"]].copy()
    if forward.empty:
        reverse = grel[grel["rel_type"] == reverse_rel][["orig_geo_id", "dest_geo_id"]].copy()
        if reverse.empty:
            raise ValueError(f"Cannot find either {forward_rel} or {reverse_rel} relationships.")
        forward = reverse.rename(columns={"orig_geo_id": "dest_geo_id", "dest_geo_id": "orig_geo_id"})

    grouped: Dict[str, List[int]] = defaultdict(list)
    seen_pairs = set()
    for row in forward.itertuples(index=False):
        src = str(normalize_int(row.orig_geo_id))
        dst = normalize_int(row.dest_geo_id)
        pair = (src, dst)
        if pair in seen_pairs:
            continue
        grouped[src].append(dst)
        seen_pairs.add(pair)

    if not grouped:
        raise ValueError(f"{mapping_name} is empty.")
    return dict(sorted(grouped.items(), key=lambda item: int(item[0])))


def read_id_set(path: Path, id_col: str) -> set[int]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path, usecols=[id_col], low_memory=False)
    return set(df[id_col].astype(int).tolist())


def read_poi_id_set(city_dir: Path) -> set[int]:
    poi_path = city_dir / "poi_info.csv"
    if not poi_path.exists():
        poi_path = city_dir / "poi_info_unified.csv"
    return read_id_set(poi_path, "id")


def build_geo_uid_to_current_road_id(
    city: str,
    city_dir: Path,
    geo_roads: pd.DataFrame,
) -> Dict[str, int]:
    road_info = pd.read_csv(city_dir / "road_info.csv", usecols=["geo_id", "highway"], low_memory=False)
    road_info["geo_id"] = road_info["geo_id"].astype(int)
    road_info["highway"] = road_info["highway"].astype(int)

    initial_road_ids = set(geo_roads["road_id"].astype(int))
    current_road_ids = set(road_info["geo_id"].astype(int))
    geo_uid_to_initial_road = geo_roads.set_index("geo_uid")["road_id"].astype(int).to_dict()

    if current_road_ids == initial_road_ids and len(road_info) == len(geo_roads):
        print(f"[{city}] road_info uses original local road_id from {CITY_CONFIG[city]['geo']}.")
        return {str(int(geo_uid)): int(road_id) for geo_uid, road_id in geo_uid_to_initial_road.items()}

    kept_roads = geo_roads[geo_roads["road_highway"] != 14].copy().sort_values("road_id").reset_index(drop=True)
    expected_sanitized_ids = set(range(len(kept_roads)))
    if current_road_ids == expected_sanitized_ids and len(road_info) == len(kept_roads) and not (road_info["highway"] == 14).any():
        old_to_new = {
            int(old_road_id): int(new_road_id)
            for new_road_id, old_road_id in enumerate(kept_roads["road_id"].astype(int).tolist())
        }
        print(
            f"[{city}] detected sanitized road_info: removed {len(geo_roads) - len(kept_roads)} "
            "highway=14 roads and remapped old road_id -> current geo_id."
        )
        return {
            str(int(row.geo_uid)): old_to_new[int(row.road_id)]
            for row in kept_roads.itertuples(index=False)
        }

    raise ValueError(
        f"[{city}] Cannot safely map grel geo_uid to current road_info.geo_id. "
        f"geo roads={len(geo_roads)}, current roads={len(road_info)}, "
        f"current id range=({min(current_road_ids)}, {max(current_road_ids)})."
    )


def convert_road2region_to_current_road_ids(
    city: str,
    road2region_by_geo_uid: Dict[str, int],
    geo_uid_to_current_road: Dict[str, int],
) -> Dict[str, int]:
    converted: Dict[str, int] = {}
    skipped = []
    for geo_uid, region_id in road2region_by_geo_uid.items():
        if geo_uid not in geo_uid_to_current_road:
            skipped.append(int(geo_uid))
            continue
        converted[str(geo_uid_to_current_road[geo_uid])] = int(region_id)

    if skipped:
        print(f"[{city}] skipped {len(skipped)} road2region rows for roads absent from current road_info. Sample: {skipped[:10]}")
    return dict(sorted(converted.items(), key=lambda item: int(item[0])))


def convert_region2road_to_current_road_ids(
    city: str,
    region2road_by_geo_uid: Dict[str, List[int]],
    geo_uid_to_current_road: Dict[str, int],
) -> Dict[str, List[int]]:
    converted: Dict[str, List[int]] = {}
    skipped = []
    for region_id, road_geo_uids in region2road_by_geo_uid.items():
        current_road_ids = []
        for road_geo_uid in road_geo_uids:
            road_geo_uid_key = str(int(road_geo_uid))
            if road_geo_uid_key not in geo_uid_to_current_road:
                skipped.append(int(road_geo_uid))
                continue
            current_road_ids.append(int(geo_uid_to_current_road[road_geo_uid_key]))
        if current_road_ids:
            converted[str(int(region_id))] = sorted(current_road_ids)

    if skipped:
        print(f"[{city}] skipped {len(skipped)} region2road links for roads absent from current road_info. Sample: {skipped[:10]}")
    return dict(sorted(converted.items(), key=lambda item: int(item[0])))


def validate_mappings(
    city: str,
    city_dir: Path,
    road2region: Dict[str, int],
    region2road: Dict[str, List[int]],
    region2poi: Dict[str, List[int]],
) -> None:
    road_ids = read_id_set(city_dir / "road_info.csv", "geo_id")
    poi_ids = read_poi_id_set(city_dir)

    mapped_roads = {int(key) for key in road2region}
    grouped_roads = {road for values in region2road.values() for road in values}
    mapped_pois = {poi for values in region2poi.values() for poi in values}

    missing_roads = road_ids - mapped_roads
    extra_roads = mapped_roads - road_ids
    missing_grouped_roads = road_ids - grouped_roads
    extra_grouped_roads = grouped_roads - road_ids
    missing_pois = poi_ids - mapped_pois
    extra_pois = mapped_pois - poi_ids

    print(f"\n[{city}] road2region entries: {len(road2region)}")
    print(f"[{city}] region2road regions: {len(region2road)}")
    print(f"[{city}] region2road road links: {sum(len(values) for values in region2road.values())}")
    print(f"[{city}] region2poi regions: {len(region2poi)}")
    print(f"[{city}] region2poi poi links: {sum(len(values) for values in region2poi.values())}")
    print(f"[{city}] road_info roads: {len(road_ids)}")
    print(f"[{city}] poi_info POIs: {len(poi_ids)}")

    if missing_roads:
        print(f"[{city}] warning: {len(missing_roads)} roads have no road2region mapping. Sample: {sorted(missing_roads)[:10]}")
    if extra_roads:
        print(f"[{city}] warning: {len(extra_roads)} mapped roads are absent from road_info.csv. Sample: {sorted(extra_roads)[:10]}")
    if missing_grouped_roads:
        print(f"[{city}] warning: {len(missing_grouped_roads)} roads have no region2road mapping. Sample: {sorted(missing_grouped_roads)[:10]}")
    if extra_grouped_roads:
        print(f"[{city}] warning: {len(extra_grouped_roads)} region2road roads are absent from road_info.csv. Sample: {sorted(extra_grouped_roads)[:10]}")
    if missing_pois:
        print(f"[{city}] warning: {len(missing_pois)} POIs have no region2poi mapping. Sample: {sorted(missing_pois)[:10]}")
    if extra_pois:
        print(f"[{city}] warning: {len(extra_pois)} mapped POIs are absent from poi_info.csv. Sample: {sorted(extra_pois)[:10]}")


def backup_if_needed(path: Path, no_backup: bool) -> None:
    if no_backup or not path.exists():
        return
    backup_path = path.with_suffix(path.suffix + ".backup")
    if not backup_path.exists():
        shutil.copy2(path, backup_path)
        print(f"Backed up existing file: {backup_path}")


def write_json(path: Path, data, no_backup: bool) -> None:
    backup_if_needed(path, no_backup)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"Saved: {path}")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing json file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def invert_road2region(road2region: Dict[str, int]) -> Dict[str, List[int]]:
    region2road: Dict[str, List[int]] = defaultdict(list)
    for road_id, region_id in road2region.items():
        region2road[str(int(region_id))].append(int(road_id))
    return {
        region_id: sorted(road_ids)
        for region_id, road_ids in sorted(region2road.items(), key=lambda item: int(item[0]))
    }


def process_city(
    city: str,
    dataset_root: Path,
    no_backup: bool = False,
) -> Tuple[Dict[str, int], Dict[str, List[int]], Dict[str, List[int]]]:
    city_dir = dataset_root / city
    if not city_dir.exists():
        raise FileNotFoundError(f"Missing city directory: {city_dir}")

    grel_path = city_dir / CITY_CONFIG[city]["grel"]
    geo_path = city_dir / CITY_CONFIG[city]["geo"]
    if not grel_path.exists() or not geo_path.exists():
        print(
            f"[{city}] missing {CITY_CONFIG[city]['grel']} or {CITY_CONFIG[city]['geo']}; "
            "building region2road.json by inverting existing road2region.json."
        )
        road2region = {str(int(k)): int(v) for k, v in load_json(city_dir / "road2region.json").items()}
        region2road = invert_road2region(road2region)
        region2poi = load_json(city_dir / "region2poi.json")
        validate_mappings(city, city_dir, road2region, region2road, region2poi)
        write_json(city_dir / "region2road.json", region2road, no_backup=no_backup)
        return road2region, region2road, region2poi

    grel = read_grel(city_dir, CITY_CONFIG[city]["grel"])
    geo_roads = read_geo_roads(city_dir, CITY_CONFIG[city]["geo"])
    geo_uid_to_current_road = build_geo_uid_to_current_road_id(city, city_dir, geo_roads)
    road2region_by_geo_uid = build_one_to_one_mapping(grel, "road2region", "region2road", "road2region")
    road2region = convert_road2region_to_current_road_ids(city, road2region_by_geo_uid, geo_uid_to_current_road)
    region2road_by_geo_uid = build_group_mapping(grel, "region2road", "road2region", "region2road")
    region2road = convert_region2road_to_current_road_ids(city, region2road_by_geo_uid, geo_uid_to_current_road)
    region2poi = build_group_mapping(grel, "region2poi", "poi2region", "region2poi")
    validate_mappings(city, city_dir, road2region, region2road, region2poi)

    write_json(city_dir / "road2region.json", road2region, no_backup=no_backup)
    write_json(city_dir / "region2road.json", region2road, no_backup=no_backup)
    write_json(city_dir / "region2poi.json", region2poi, no_backup=no_backup)
    return road2region, region2road, region2poi


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    for city in args.cities:
        process_city(city, dataset_root, no_backup=args.no_backup)


if __name__ == "__main__":
    main()
