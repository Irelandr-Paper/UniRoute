import argparse
import ast
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


CITY_NAME_MAP = {
    'bj': 'Beijing',
    'cd': 'Chengdu',
    'prt': 'Porto',
    'sf': 'SanFrancisco',
    'xa': 'Xian',
}

ROAD_COLUMNS = [
    'geo_id', 'type', 'coordinates', 'highway', 'lanes', 'tunnel', 'bridge', 'roundabout',
    'oneway', 'maxspeed', 'indegree', 'outdegree', 'length', 'u', 'v', 's_lon', 's_lat',
    'e_lon', 'e_lat', 'm_lon', 'm_lat'
]
POI_COLUMNS = ['id', 'name', 'type', 'lon', 'lat']


def parse_args():
    parser = argparse.ArgumentParser(description='Convert VecCity datasets into minimal unified road/traj/poi files.')
    parser.add_argument('--vecity-root', type=str, default='../VecCity_raw_data')
    parser.add_argument('--output-root', type=str, default='./dataset_convert')
    cities = parser.add_mutually_exclusive_group()
    cities.add_argument('--prefix', choices=['', *CITY_NAME_MAP], metavar='CODE',
                        help=f"city code ({', '.join(CITY_NAME_MAP)}), defaults to xa (Xian)")
    cities.add_argument('--all-cities', action='store_true', help='convert all five cities')
    parser.add_argument('--summary-path', type=str, default='')
    return parser.parse_args()


def discover_prefixes(args) -> List[str]:
    if args.all_cities or args.prefix == '':
        return list(CITY_NAME_MAP)
    return [args.prefix or 'xa']


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def load_tables(city_dir: Path, prefix: str) -> Dict[str, pd.DataFrame]:
    base = city_dir / prefix
    tables = {
        'geo': read_csv(base.with_suffix('.geo')),
        'grel': read_csv(base.with_suffix('.grel')),
        'cdtraj': read_csv(base.with_suffix('.cdtraj')),
    }
    citraj_path = base.with_suffix('.citraj')
    if citraj_path.exists():
        tables['citraj'] = read_csv(citraj_path)
    return tables


def normalize_nested_coordinates(obj):
    cur = obj
    while isinstance(cur, list) and len(cur) == 1 and isinstance(cur[0], list):
        cur = cur[0]
    if isinstance(cur, list) and cur and all(isinstance(x, (list, tuple)) and len(x) >= 2 for x in cur):
        return [[float(pt[0]), float(pt[1])] for pt in cur]
    return []


def parse_coords(value) -> List[List[float]]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        return normalize_nested_coordinates(value)
    text = str(value).strip()
    if not text or text.lower() == 'nan':
        return []
    if text[0] == '[':
        try:
            return normalize_nested_coordinates(json.loads(text))
        except Exception:
            try:
                return normalize_nested_coordinates(ast.literal_eval(text))
            except Exception:
                return []
    upper = text.upper()
    if upper.startswith('LINESTRING'):
        body = text[text.find('(') + 1:text.rfind(')')]
    elif upper.startswith('POLYGON'):
        body = text[text.find('((') + 2:text.rfind('))')]
        body = body.split('),(')[0]
    elif upper.startswith('POINT'):
        body = text[text.find('(') + 1:text.rfind(')')]
    else:
        return []
    coords = []
    for part in body.split(','):
        nums = part.strip().split()
        if len(nums) >= 2:
            coords.append([float(nums[0]), float(nums[1])])
    return coords


def haversine_km(lon1, lat1, lon2, lat2):
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))


def path_length_m(coords: Sequence[Sequence[float]]) -> float:
    if len(coords) < 2:
        return 0.0
    arr = np.asarray(coords, dtype=float)
    return float(haversine_km(arr[:-1, 0], arr[:-1, 1], arr[1:, 0], arr[1:, 1]).sum() * 1000.0)


def midpoint(coords: Sequence[Sequence[float]]) -> Tuple[float, float]:
    if not coords:
        return 0.0, 0.0
    arr = np.asarray(coords, dtype=float)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def endpoints(coords: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    if not coords:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(coords, dtype=float)
    return float(arr[0, 0]), float(arr[0, 1]), float(arr[-1, 0]), float(arr[-1, 1])


def synthesize_node_ids(starts: Sequence[Tuple[float, float]], ends: Sequence[Tuple[float, float]]) -> Tuple[List[int], List[int]]:
    node_map: Dict[Tuple[float, float], int] = {}
    next_id = 0
    u_list: List[int] = []
    v_list: List[int] = []
    for start, end in zip(starts, ends):
        s_key = (round(float(start[0]), 7), round(float(start[1]), 7))
        e_key = (round(float(end[0]), 7), round(float(end[1]), 7))
        if s_key not in node_map:
            node_map[s_key] = next_id
            next_id += 1
        if e_key not in node_map:
            node_map[e_key] = next_id
            next_id += 1
        u_list.append(node_map[s_key])
        v_list.append(node_map[e_key])
    return u_list, v_list


def as_int(df: pd.DataFrame, col: str, default: int = 0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=np.int64)
    return pd.to_numeric(df[col], errors='coerce').fillna(default).astype(np.int64)


def as_float(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors='coerce').fillna(default).astype(float)


def as_str(df: pd.DataFrame, col: str, default: str = '') -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=object)
    return df[col].where(df[col].notna(), default).astype(str)


def normalize_poi_id(value, fallback: int) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return str(fallback)
    text = str(value).strip()
    if not text or text.lower() == 'nan':
        return str(fallback)
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def split_geo(geo: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    road = geo[geo['traffic_type'] == 'road'].copy().reset_index(drop=True)
    poi = geo[geo['traffic_type'] == 'poi'].copy().reset_index(drop=True)
    if 'road_id' not in road.columns or road['road_id'].isna().all():
        road['road_id'] = np.arange(len(road), dtype=np.int64)
    road['road_id'] = pd.to_numeric(road['road_id'], errors='coerce').fillna(-1).astype(int)
    road = road.sort_values('road_id').reset_index(drop=True)
    if len(poi) > 0:
        raw_ids = poi['poi_id'] if 'poi_id' in poi.columns else pd.Series([None] * len(poi), index=poi.index)
        poi['poi_id'] = [normalize_poi_id(value, idx) for idx, value in enumerate(raw_ids.tolist())]
        poi = poi.sort_values('poi_id').reset_index(drop=True)
    return road, poi


def build_road_info(road: pd.DataFrame, grel: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    road2road = grel[grel['rel_type'] == 'road2road'].copy()
    geo_to_road = road.set_index('geo_uid')['road_id'].astype(int).to_dict()
    road2road['origin_id'] = road2road['orig_geo_id'].map(geo_to_road)
    road2road['destination_id'] = road2road['dest_geo_id'].map(geo_to_road)
    indegree = road2road.groupby('destination_id').size()
    outdegree = road2road.groupby('origin_id').size()

    coords_list = []
    for _, row in road.iterrows():
        coords = []
        for col in ['road_coordinates', 'road_geometry', 'geo_location']:
            if col in row.index:
                coords = parse_coords(row[col])
                if len(coords) >= 2:
                    break
        coords_list.append(coords)

    starts, ends, mids = [], [], []
    for coords in coords_list:
        s_lon, s_lat, e_lon, e_lat = endpoints(coords)
        m_lon, m_lat = midpoint(coords)
        starts.append((s_lon, s_lat))
        ends.append((e_lon, e_lat))
        mids.append((m_lon, m_lat))

    synth_u, synth_v = synthesize_node_ids(starts, ends)
    computed_length = pd.Series([path_length_m(coords) for coords in coords_list], index=road.index, dtype=float)
    raw_length = as_float(road, 'road_length', default=np.nan)
    final_length = raw_length.where(raw_length > 0, computed_length).fillna(0.0)

    road_info = pd.DataFrame({
        'geo_id': road['road_id'].astype(int),
        'type': as_str(road, 'type', 'LineString').where(as_str(road, 'type', 'LineString') != '', 'LineString'),
        'coordinates': [json.dumps(coords, ensure_ascii=False) for coords in coords_list],
        'highway': as_int(road, 'road_highway', 0),
        'lanes': as_int(road, 'road_lanes', 0),
        'tunnel': as_int(road, 'road_tunnel', 0),
        'bridge': as_int(road, 'road_bridge', 0),
        'roundabout': as_int(road, 'road_roundabout', 0),
        'oneway': as_int(road, 'road_oneway', 0),
        'maxspeed': as_int(road, 'road_maxspeed', 0),
        'indegree': road['road_id'].map(indegree).fillna(0).astype(int),
        'outdegree': road['road_id'].map(outdegree).fillna(0).astype(int),
        'length': final_length.astype(float),
        'u': pd.Series(synth_u, index=road.index, dtype=np.int64),
        'v': pd.Series(synth_v, index=road.index, dtype=np.int64),
        's_lon': pd.Series([v[0] for v in starts], index=road.index, dtype=float),
        's_lat': pd.Series([v[1] for v in starts], index=road.index, dtype=float),
        'e_lon': pd.Series([v[0] for v in ends], index=road.index, dtype=float),
        'e_lat': pd.Series([v[1] for v in ends], index=road.index, dtype=float),
        'm_lon': pd.Series([v[0] for v in mids], index=road.index, dtype=float),
        'm_lat': pd.Series([v[1] for v in mids], index=road.index, dtype=float),
    })

    report = {
        'roads_total': int(len(road)),
        'roads_with_geometry': int(sum(1 for coords in coords_list if len(coords) >= 2)),
        'roads_missing_geometry': int(sum(1 for coords in coords_list if len(coords) < 2)),
        'synthesized_u_v': int(len(road)),
        'synthesized_length': int((raw_length.isna() | (raw_length <= 0)).sum()),
    }
    return road_info[ROAD_COLUMNS], report


def build_poi_info(poi: pd.DataFrame) -> pd.DataFrame:
    if len(poi) == 0:
        return pd.DataFrame(columns=POI_COLUMNS)
    xy = [parse_coords(v) for v in as_str(poi, 'geo_location', '').tolist()] if 'geo_location' in poi.columns else [[] for _ in range(len(poi))]
    xs = []
    ys = []
    for idx, coords in enumerate(xy):
        if len(coords) == 1:
            xs.append(float(coords[0][0]))
            ys.append(float(coords[0][1]))
        else:
            xs.append(float(as_float(poi.iloc[[idx]], 'poi_X', 0.0).iloc[0]))
            ys.append(float(as_float(poi.iloc[[idx]], 'poi_Y', 0.0).iloc[0]))
    poi_name = as_str(poi, 'poi_NAME', '') if 'poi_NAME' in poi.columns else pd.Series('', index=poi.index, dtype=object)
    poi_info = pd.DataFrame({
        'id': poi['poi_id'].astype(str),
        'name': poi_name,
        'type': as_str(poi, 'poi_type', ''),
        'lon': pd.Series(xs, index=poi.index, dtype=float),
        'lat': pd.Series(ys, index=poi.index, dtype=float),
    })
    return poi_info[POI_COLUMNS]


def build_relations(
    road: pd.DataFrame,
    poi: pd.DataFrame,
    road_info: pd.DataFrame,
    grel: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, List[int]], Dict[str, List[str]], Dict[str, int]]:
    geo_to_road = road.set_index('geo_uid')['road_id'].astype(int).to_dict()
    geo_to_poi = poi.set_index('geo_uid')['poi_id'].astype(str).to_dict() if len(poi) > 0 else {}

    road2road = grel[grel['rel_type'] == 'road2road'].copy()
    road2road['origin_id'] = road2road['orig_geo_id'].map(geo_to_road)
    road2road['destination_id'] = road2road['dest_geo_id'].map(geo_to_road)
    road2road = road2road.dropna(subset=['origin_id', 'destination_id'])[['origin_id', 'destination_id']].astype(int)

    road_neighbor_raw = road2road.groupby('origin_id')['destination_id'].apply(lambda s: [int(v) for v in s.tolist()]).to_dict()
    road_neighbor = {str(int(road_id)): road_neighbor_raw.get(int(road_id), []) for road_id in road['road_id'].astype(int).tolist()}

    road2poi: Dict[str, List[str]] = {str(int(road_id)): [] for road_id in road['road_id'].astype(int).tolist()}
    if len(poi) > 0 and 'road2poi' in set(grel['rel_type'].astype(str).tolist()):
        rel = grel[grel['rel_type'] == 'road2poi'].copy()
        rel['road_id'] = rel['orig_geo_id'].map(geo_to_road)
        rel['poi_id'] = rel['dest_geo_id'].map(geo_to_poi)
        rel = rel.dropna(subset=['road_id', 'poi_id'])
        road2poi_raw = rel.groupby('road_id')['poi_id'].apply(lambda s: list(dict.fromkeys(str(v) for v in s.tolist()))).to_dict()
        for key, value in road2poi_raw.items():
            road2poi[str(int(key))] = value

    indexer = road_info.set_index('geo_id')
    src = road2road['origin_id'].to_numpy(dtype=np.int64)
    dst = road2road['destination_id'].to_numpy(dtype=np.int64)
    src_lon = indexer.loc[src, 'm_lon'].to_numpy(dtype=float)
    src_lat = indexer.loc[src, 'm_lat'].to_numpy(dtype=float)
    dst_lon = indexer.loc[dst, 'm_lon'].to_numpy(dtype=float)
    dst_lat = indexer.loc[dst, 'm_lat'].to_numpy(dtype=float)
    dist_km = haversine_km(src_lon, src_lat, dst_lon, dst_lat)
    adj_info = pd.DataFrame({
        'rel_id': np.arange(len(road2road), dtype=np.int64),
        'type': 'geo',
        'origin_id': src,
        'destination_id': dst,
        'geographical_dist': dist_km,
        'geographical_weight': np.exp(-10.0 * dist_km),
    })
    relation_report = {
        'road2road_edges': int(len(road2road)),
        'has_explicit_road2poi': bool('road2poi' in set(grel['rel_type'].astype(str).tolist())),
        'roads_with_poi_links': int(sum(1 for v in road2poi.values() if len(v) > 0)),
    }
    return adj_info, road_neighbor, road2poi, relation_report


def build_traj(cdtraj: pd.DataFrame, road: pd.DataFrame) -> pd.DataFrame:
    geo_to_road = road.set_index('geo_uid')['road_id'].astype(int).to_dict()
    road_length = road.set_index('road_id')['road_length'].astype(float).to_dict() if 'road_length' in road.columns else {}

    traj = cdtraj.copy()
    if '' in traj.columns:
        traj = traj.drop(columns=[''])
    traj['road_id'] = traj['geo_id'].map(geo_to_road)
    if traj['road_id'].isna().any():
        missing = int(traj['road_id'].isna().sum())
        raise ValueError(f'Found {missing} trajectory points whose geo_id cannot map to road_id.')
    traj['timestamp'] = pd.to_datetime(traj['time']).astype('int64') // 10**9
    if 'sample_order' not in traj.columns:
        traj['sample_order'] = np.arange(len(traj), dtype=np.int64)
    traj['road_length'] = traj['road_id'].map(road_length).fillna(0.0).astype(float)
    traj = traj.sort_values(['user_id', 'traj_uid', 'sample_order', 'timestamp']).reset_index(drop=True)

    grouped = traj.groupby(['user_id', 'traj_uid'], sort=False)
    traj_df = grouped.agg(
        path=('road_id', lambda s: [int(v) for v in s.tolist()]),
        tlist=('timestamp', lambda s: [int(v) for v in s.tolist()]),
        length=('road_length', 'sum'),
        hop=('road_id', 'size'),
        start_ts=('timestamp', 'first'),
        end_ts=('timestamp', 'last'),
        first_order=('sample_order', 'first'),
    ).reset_index()
    traj_df = traj_df.sort_values('first_order').reset_index(drop=True)
    traj_df['duration'] = (traj_df['end_ts'] - traj_df['start_ts']).astype(int)
    traj_df['speed'] = (traj_df['length'] / traj_df['duration'].replace(0, np.nan)).fillna(0.0)
    traj_df['start_time'] = pd.to_datetime(traj_df['start_ts'], unit='s').dt.strftime('%Y-%m-%d')
    traj_df['path'] = traj_df['path'].apply(lambda x: json.dumps(x, ensure_ascii=False))
    traj_df['tlist'] = traj_df['tlist'].apply(lambda x: json.dumps(x, ensure_ascii=False))
    traj_df = traj_df.rename(columns={'user_id': 'usr_id', 'traj_uid': 'traj_id'})
    traj_df.insert(0, 'id', np.arange(len(traj_df), dtype=np.int64))
    return traj_df[['id', 'path', 'tlist', 'length', 'speed', 'duration', 'hop', 'usr_id', 'traj_id', 'start_time']]


def write_json(path: Path, obj: Dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_outputs(
    output_dir: Path,
    road_info: pd.DataFrame,
    poi_info: pd.DataFrame,
    adj_info: pd.DataFrame,
    traj_info: pd.DataFrame,
    road_neighbor: Dict[str, List[int]],
    road2poi: Dict[str, List[str]],
    report: Dict,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    road_info.to_csv(output_dir / 'road_info.csv', index=False)
    adj_info.to_csv(output_dir / 'adj_info.csv', index=False)
    traj_info.to_csv(output_dir / 'traj_11.csv', index=False, sep=';')
    poi_info.to_csv(output_dir / 'poi_info.csv', index=False)
    write_json(output_dir / 'road_neighbor.json', road_neighbor)
    write_json(output_dir / 'road2poi.json', road2poi)
    write_json(output_dir / 'conversion_report.json', report)


def convert_city(args, prefix: str) -> Dict:
    city_dir = Path(args.vecity_root) / prefix
    tables = load_tables(city_dir, prefix)
    road, poi = split_geo(tables['geo'])
    city_name = CITY_NAME_MAP[prefix]

    road_info, road_report = build_road_info(road, tables['grel'])
    poi_info = build_poi_info(poi)
    adj_info, road_neighbor, road2poi, relation_report = build_relations(
        road=road,
        poi=poi,
        road_info=road_info,
        grel=tables['grel'],
    )
    traj_info = build_traj(tables['cdtraj'], road)

    report = {
        'prefix': prefix,
        'city_name': city_name,
        'entity_counts': {
            'road': int(len(road)),
            'poi': int(len(poi)),
            'traj_points': int(len(tables['cdtraj'])),
            'trajs': int(len(traj_info)),
        },
        'core_outputs': [
            'road_info.csv',
            'adj_info.csv',
            'traj_11.csv',
            'road_neighbor.json',
            'poi_info.csv',
            'road2poi.json',
        ],
        'road_report': road_report,
        'relation_report': relation_report,
        'poi_schema': POI_COLUMNS,
        'poi_name_source': 'poi_NAME' if 'poi_NAME' in poi.columns else 'missing',
        'poi_name_missing_count': int((poi_info['name'] == '').sum()),
        'poi_coordinate_sources': {
            'primary': 'geo_location',
            'fallback': ['poi_X', 'poi_Y'],
        },
    }
    output_dir = Path(args.output_root) / city_name
    write_outputs(
        output_dir=output_dir,
        road_info=road_info,
        poi_info=poi_info,
        adj_info=adj_info,
        traj_info=traj_info,
        road_neighbor=road_neighbor,
        road2poi=road2poi,
        report=report,
    )
    print(f'[{prefix}] exported to {output_dir}')
    return report


def main():
    args = parse_args()
    reports = [convert_city(args, prefix) for prefix in discover_prefixes(args)]
    summary = {'cities': reports}
    if args.summary_path:
        write_json(Path(args.summary_path), summary)
    else:
        write_json(Path(args.output_root) / 'conversion_summary.json', summary)


if __name__ == '__main__':
    main()
