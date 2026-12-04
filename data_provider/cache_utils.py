import ast
import hashlib
import os
import pickle
import tempfile

import numpy as np
from tqdm import tqdm


TRAJ_CACHE_VERSION = 1
STATIC_CACHE_VERSION = 1


def _log(logger, message):
    if logger is not None:
        logger(message)
    else:
        print(message)


def _city_cache_dir(dataset_root):
    cache_dir = os.path.join(dataset_root, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _file_signature(path):
    stat = os.stat(path)
    return {
        "path": os.path.basename(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _fingerprint(payload):
    encoded = repr(payload).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:16]


def trajectory_key(path_text, tlist_text):
    raw = f"{path_text}\0{tlist_text}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def _atomic_pickle_dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pkl", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _pickle_load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def trajectory_cache_path(dataset_root, traj_file):
    traj_path = os.path.join(dataset_root, traj_file)
    payload = {
        "version": TRAJ_CACHE_VERSION,
        "traj_file": _file_signature(traj_path),
    }
    return os.path.join(_city_cache_dir(dataset_root), f"traj_cache_{_fingerprint(payload)}.pkl")


def load_or_build_trajectory_cache(dataset_root, traj_file, traj_df, logger=None):
    cache_path = trajectory_cache_path(dataset_root, traj_file)
    if os.path.exists(cache_path):
        cache = _pickle_load(cache_path)
        _log(logger, f"[DataCache] Use trajectory cache: {cache_path} ({cache['num_entries']} unique trajectories)")
        return cache

    _log(logger, f"[DataCache] Build trajectory cache: {cache_path}")
    entries = {}
    max_seq_len = 0
    for path_text, tlist_text in tqdm(
        zip(traj_df["path"], traj_df["tlist"]),
        total=traj_df.shape[0],
        desc="[DataCache] Parse full trajectories",
    ):
        key = trajectory_key(path_text, tlist_text)
        if key in entries:
            continue

        path_ids = np.fromiter(ast.literal_eval(path_text), dtype=np.int64)
        timestamps = np.fromiter(ast.literal_eval(tlist_text), dtype=np.int64)
        delta = np.zeros(len(path_ids), dtype=np.float32)
        delta[1:] = timestamps[1:] - timestamps[:-1]
        delta = np.log1p(delta)
        max_seq_len = max(max_seq_len, len(path_ids))
        entries[key] = (path_ids, timestamps, delta)

    cache = {
        "version": TRAJ_CACHE_VERSION,
        "num_entries": len(entries),
        "max_seq_len": max_seq_len,
        "entries": entries,
    }
    _atomic_pickle_dump(cache, cache_path)
    _log(logger, f"[DataCache] Saved trajectory cache: {cache_path} ({len(entries)} unique trajectories)")
    return cache


def get_cached_trajectory(cache, path_text, tlist_text):
    if cache is None:
        return None
    record = cache["entries"].get(trajectory_key(path_text, tlist_text))
    if record is None:
        return None
    return record


def static_cache_path(dataset_root):
    source_files = [
        "road_info.csv",
        "road_neighbor.json",
        "adj_info.csv",
        "SPL.npy",
        "hyperedges.csv",
    ]
    payload = {
        "version": STATIC_CACHE_VERSION,
        "files": [_file_signature(os.path.join(dataset_root, name)) for name in source_files],
    }
    return os.path.join(_city_cache_dir(dataset_root), f"static_cache_{_fingerprint(payload)}.pkl")


def load_or_build_static_cache(dataset_root, builder, logger=None):
    cache_path = static_cache_path(dataset_root)
    if os.path.exists(cache_path):
        static_info = _pickle_load(cache_path)
        _log(logger, f"[DataCache] Use static cache: {cache_path}")
        return static_info

    _log(logger, f"[DataCache] Build static cache: {cache_path}")
    static_info = builder()
    _atomic_pickle_dump(static_info, cache_path)
    _log(logger, f"[DataCache] Saved static cache: {cache_path}")
    return static_info
