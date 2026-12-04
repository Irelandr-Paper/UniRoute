from dataclasses import dataclass, field
import ast
import hashlib
import math
import os
from collections import Counter

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from data_provider.cache_utils import get_cached_trajectory, load_or_build_trajectory_cache
from data_provider.data_loader import DatasetVecCity, ZScoreNormalizer
from data_provider.transfer_test_sampler import (
    build_target_test_file,
    TARGET_TEST_TAG,
)
from utils.util import TIME_METADATA_VERSION, TIME_NORMALIZER_KIND, validate_time_metadata


def frame_hash(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=False).values.tobytes()
    ).hexdigest()


def trajectory_log_deltas(timestamps):
    """Match DatasetVecCity's float32 deltas, including the initial zero."""
    values = np.asarray(ast.literal_eval(timestamps), dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("A trajectory must have at least one timestamp")
    delta = np.zeros(values.size, dtype=np.float32)
    delta[1:] = np.diff(values)
    if np.any(delta < 0):
        raise ValueError("Trajectory timestamps must be nondecreasing")
    return np.log1p(delta)


def pooled_time_statistics(groups):
    """Population moments over all training points; never average city moments."""
    count, mean, m2 = 0, 0.0, 0.0
    for values in groups:
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite source training time")
        size = values.size
        if size == 0:
            continue
        batch_mean = float(values.mean())
        difference = batch_mean - mean
        total = count + size
        m2 += float(np.square(values - batch_mean).sum())
        m2 += difference * difference * count * size / total
        mean += difference * size / total
        count = total
    if count == 0:
        raise ValueError("No source training times")
    return {"count": int(count), "mean": float(mean),
            "std": float(np.sqrt(max(m2 / count, 0.0)) + 1e-8)}


def budget_split(frame, ratio, seed, city=None):
    """Use the first floor(ratio × N) reference training rows for adaptation.

    Shuffle their positions with the given seed. Training takes the first
    floor(0.9 × budget) positions and validation takes the rest.
    """
    if not 0 < ratio <= 1:
        raise ValueError("Few-shot ratio must be in (0, 1]")
    size = int(len(frame) * ratio)
    if size < 2:
        raise ValueError("Few-shot budget must contain at least two trajectories")
    positions = np.random.default_rng(seed).permutation(size)
    train_size = int(size * 0.9)
    train_positions, val_positions = positions[:train_size], positions[train_size:]
    train = frame.iloc[train_positions].reset_index(drop=True)
    val = frame.iloc[val_positions].reset_index(drop=True)
    metadata = {
        "city": city, "ratio": float(ratio), "seed": int(seed),
        "denominator": "fixed-test-excluded reference train split",
        "reference_train_rows": len(frame), "reference_train_sha256": frame_hash(frame),
        "total_budget": size, "train_rows": len(train), "val_rows": len(val),
        "train_positions": train_positions.tolist(), "val_positions": val_positions.tolist(),
        "train_sha256": frame_hash(train), "val_sha256": frame_hash(val),
    }
    return train, val, metadata


@dataclass
class CityDataContext:
    # Full runtime context for one city in the unified experiment.
    # The same structure serves source training, few-shot adaptation, and target inference.
    city: str
    train_loader: DataLoader | None
    val_loader: DataLoader | None
    test_loader: DataLoader | None
    static_info: tuple | None
    normalizer: object
    train_size: int = 0
    val_size: int = 0
    test_size: int = 0
    model_static_info: object | None = None
    metric_static_info: tuple | None = None
    split_metadata: dict | None = None
    static_cache: dict = field(default_factory=dict, repr=False)


@dataclass
class CityReference:
    # A reference contains fixed-test-excluded splits and optional shared caches.
    city: str
    dataset_root: str
    test_specs: list
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    static_info: tuple | None = None
    traj_cache: dict | None = None
    static_cache: dict = field(default_factory=dict, repr=False)


class CyclingBatchLoader:
    # Iterate through a city's batches without replacement for one epoch, then rebuild the
    # DataLoader iterator and continue. DataLoader handles shuffling, so restarting the
    # iterator begins a new random order.
    def __init__(self, loader: DataLoader):
        self.loader = loader
        self.iterator = iter(loader)

    def next_batch(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def _build_loader(dataset, batch_size, shuffle, num_workers, persistent=False):
    # Unified multi-city experiments can hold many train/val/test DataLoaders.
    # persistent_workers=True keeps num_workers processes alive for every loader that has been iterated;
    # universal or multi-target inference can easily accumulate many workers and exhaust memory or fd/shm.
    # Therefore only cyclic training loaders use persistent workers; val/test loaders release workers after use.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(persistent and num_workers > 0),
    )


def _load_city_df(root_path, city, traj_file):
    traj_path = os.path.join(root_path, city, traj_file)
    return pd.read_csv(traj_path, sep=';')


def _split_df(df, ratio):
    n_total = len(df)
    n_first = int(n_total * ratio[0])
    first = df.iloc[:n_first].reset_index(drop=True)
    second = df.iloc[n_first:].reset_index(drop=True)
    return first, second


def _subset_df(df, ratio):
    if not 0 < ratio <= 1 or len(df) == 0:
        raise ValueError("A training subset needs nonempty data and a ratio in (0, 1]")
    subset_size = max(1, int(len(df) * ratio))
    return df.iloc[:subset_size].reset_index(drop=True)


def _exclude_rows(full_df, part_df):
    # Sampled target tests come from the original full data, so few-shot/val construction
    # must exclude these rows exactly. Match by row content plus duplicate rank to avoid
    # deleting all duplicate trajectories at once.
    if len(part_df) == 0:
        return full_df.reset_index(drop=True)

    key_cols = list(full_df.columns)
    full_marked = full_df.copy()
    part_marked = part_df.copy()
    full_marked["_dup_rank"] = full_marked.groupby(key_cols, dropna=False).cumcount()
    part_marked["_dup_rank"] = part_marked.groupby(key_cols, dropna=False).cumcount()
    merged = full_marked.merge(
        part_marked[key_cols + ["_dup_rank"]],
        on=key_cols + ["_dup_rank"],
        how="left",
        indicator=True,
    )
    remaining = merged[merged["_merge"] == "left_only"][key_cols]
    return remaining.reset_index(drop=True)


def _concat_parts(parts):
    valid_parts = [part for part in parts if part is not None and len(part) > 0]
    if not valid_parts:
        return pd.DataFrame()
    return pd.concat(valid_parts, ignore_index=True)


def _build_road_to_grid(dataset_root, grid_size_m):
    road_info = pd.read_csv(os.path.join(dataset_root, "road_info.csv"))
    coords = road_info[["m_lon", "m_lat"]].to_numpy(dtype=np.float64)
    lon_min, lat_min = coords.min(axis=0)
    lon_max, lat_max = coords.max(axis=0)
    lat0 = math.radians((lat_min + lat_max) / 2)

    x = (coords[:, 0] - lon_min) * 111320.0 * math.cos(lat0)
    y = (coords[:, 1] - lat_min) * 110540.0
    nx = max(1, int(math.floor(x.max() / grid_size_m)) + 1)
    ny = max(1, int(math.floor(y.max() / grid_size_m)) + 1)

    ix = np.clip((x / grid_size_m).astype(np.int64), 0, nx - 1)
    iy = np.clip((y / grid_size_m).astype(np.int64), 0, ny - 1)
    return (iy * nx + ix).astype(np.int64)


def _parse_path(path_text):
    path = ast.literal_eval(path_text)
    if not path:
        return None
    return int(path[0]), int(path[-1])


def _build_grid_od_loss_weights(traj_df, dataset_root, grid_size_m, alpha=0.5, min_weight=0.5, max_weight=2.0):
    """
    Build mild inverse-frequency OD weights for source training trajectories.

    The implementation follows the OD-balanced training objective in the paper:
    map origin/destination roads to spatial grid cells, downweight frequent OD
    grid pairs by frequency^-1/2, normalize to unit mean, mix with 1.0, clip,
    and finally renormalize to unit mean to avoid over-amplifying noisy
    low-frequency ODs.
    """
    road_to_grid = _build_road_to_grid(dataset_root, grid_size_m)
    od_pairs = []
    for path_text in traj_df["path"]:
        endpoints = _parse_path(path_text)
        if endpoints is None:
            od_pairs.append(None)
            continue
        origin, dest = endpoints
        od_pairs.append((int(road_to_grid[origin]), int(road_to_grid[dest])))

    counts = Counter(pair for pair in od_pairs if pair is not None)
    raw_weights = np.ones(len(od_pairs), dtype=np.float32)
    for idx, pair in enumerate(od_pairs):
        if pair is not None:
            raw_weights[idx] = counts[pair] ** -0.5

    mean_weight = float(raw_weights.mean())
    if mean_weight > 0:
        # First normalize the raw inverse-frequency weights so alpha is comparable across cities.
        raw_weights = raw_weights / mean_weight
    weights = (1.0 - alpha) + alpha * raw_weights
    weights = np.clip(weights, min_weight, max_weight)
    # Normalize again after mix + clip because clipping changes the mean.
    # In multi-source training each source city contributes one batch per step; keeping the
    # within-city mean at 1 avoids changing average loss shares across cities.
    weights = weights / max(float(weights.mean()), 1e-6)
    return weights.astype(np.float32)


def _build_city_test_specs(args, city):
    # Each city has one fixed random natural test set.  Return (mode_tag, csv_path);
    # later train/val construction uses this csv file to exclude tests exactly.
    test_path, created = build_target_test_file(args, city)
    action = "Created" if created else "Reuse"
    args.logger(f"[FixedTest] {action} {city} test set {TARGET_TEST_TAG}: {test_path}")
    return [(TARGET_TEST_TAG, test_path)]


def _build_city_reference(args, city, reference_cache=None, cache_trajectories=False):
    if reference_cache is not None and city in reference_cache:
        return reference_cache[city]

    dataset_root = os.path.join(args.root_path, city)
    test_specs = _build_city_test_specs(args, city)
    city_df = _load_city_df(args.root_path, city, args.traj_file)
    traj_cache = None
    if cache_trajectories and args.data_cache:
        traj_cache = load_or_build_trajectory_cache(dataset_root, args.traj_file, city_df, logger=args.logger)
    excluded_test_paths = [path for _, path in test_specs]
    excluded_df = _concat_parts([pd.read_csv(path, sep=';') for path in excluded_test_paths])
    remaining_df = _exclude_rows(city_df, excluded_df)
    ref_train_df, ref_val_df = _split_df(remaining_df, args.transfer_split_ratio)
    if len(ref_train_df) == 0:
        raise ValueError(f"City {city} has no remaining training data after excluding fixed test sets.")

    reference = CityReference(
        city=city,
        dataset_root=dataset_root,
        test_specs=test_specs,
        train_df=ref_train_df,
        val_df=ref_val_df,
        traj_cache=traj_cache,
    )
    if reference_cache is not None:
        reference_cache[city] = reference
    return reference


def _build_train_context(args, city, dataset_root, train_df, val_df, normalizer, static_info,
                         flag='train', apply_od_reweight=True, traj_cache=None,
                         split_metadata=None, static_cache=None):
    # Source training and target adaptation share this path and its frozen time scale.
    if normalizer is None:
        raise ValueError("Training contexts require explicitly fitted time statistics")
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError(f"City {city} needs nonempty training and validation splits")
    train_set = DatasetVecCity(traj=train_df, path=dataset_root, flag=flag, norm=normalizer,
                               traj_cache=traj_cache)
    if apply_od_reweight and args.od_loss_reweight:
        loss_weights = _build_grid_od_loss_weights(
            train_df,
            dataset_root,
            args.od_reweight_grid_size_m,
            args.od_reweight_alpha,
            args.od_reweight_min,
            args.od_reweight_max,
        )
        train_set.set_loss_weights(loss_weights)
        weight_quantiles = np.quantile(loss_weights, [0.05, 0.25, 0.5, 0.75, 0.95])
        quantile_text = ", ".join(f"{q:.4f}" for q in weight_quantiles)
        args.logger(
            f"[ODReweight] city={city} train_size={len(loss_weights)} "
            f"weight_min={loss_weights.min():.4f}, weight_mean={loss_weights.mean():.4f}, "
            f"weight_max={loss_weights.max():.4f}, weight_quantiles=[{quantile_text}]"
        )
    val_set = DatasetVecCity(traj=val_df, path=dataset_root, flag='val', norm=normalizer,
                             traj_cache=traj_cache)
    context = CityDataContext(
        city=city,
        train_loader=_build_loader(train_set, args.train_bs, True, args.num_workers, persistent=True),
        val_loader=_build_loader(val_set, args.train_bs, False, args.num_workers, persistent=False),
        test_loader=None,
        static_info=static_info,
        normalizer=normalizer,
        train_size=len(train_set),
        val_size=len(val_set),
        test_size=0,
        split_metadata=split_metadata,
        static_cache=static_cache if static_cache is not None else {},
    )
    return context


def _build_city_test_context(city, normalizer, static_info, static_cache):
    if normalizer is None:
        raise ValueError("Evaluation requires source/checkpoint time statistics")
    return CityDataContext(
        city=city,
        train_loader=None,
        val_loader=None,
        test_loader=None,
        static_info=static_info,
        normalizer=normalizer,
        static_cache=static_cache,
    )


def materialize_static_info(args, context):
    """Construct a city's static network once, when training/adaptation/eval needs it."""
    if context.static_info is None:
        if "value" not in context.static_cache:
            context.static_cache["value"] = DatasetVecCity.load_static(
                os.path.join(args.root_path, context.city),
                use_cache=args.data_cache, logger=args.logger,
            )
        context.static_info = context.static_cache["value"]
    return context


def materialize_test_loader(args, context, test_path):
    # Target test sets are large and only needed after training. Build their Dataset/DataLoader
    # just before inference so they do not stay resident throughout source training.
    if context.model_static_info is None:
        materialize_static_info(args, context)
    if context.test_loader is not None:
        return context
    dataset_root = os.path.join(args.root_path, context.city)
    test_df = pd.read_csv(test_path, sep=';')
    test_set = DatasetVecCity(traj=test_df, path=dataset_root, flag='infer', norm=context.normalizer)
    context.test_loader = _build_loader(test_set, args.infer_bs, False, args.num_workers, persistent=False)
    context.test_size = len(test_set)
    args.logger(f"[TargetData] Materialized {context.city} test loader: {test_path} ({context.test_size} trajs)")
    return context


def normalizer_from_metadata(metadata):
    validate_time_metadata(metadata)
    return ZScoreNormalizer(mean=metadata["mean"], std=metadata["std"])


def _training_deltas(reference, train_df):
    for path_text, timestamps in zip(train_df["path"], train_df["tlist"]):
        cached = get_cached_trajectory(reference.traj_cache, path_text, timestamps)
        yield cached[2] if cached is not None else trajectory_log_deltas(timestamps)


def _fit_source_metadata(args, sources):
    moments = pooled_time_statistics(
        delta for reference, train_df in sources
        for delta in _training_deltas(reference, train_df)
    )
    return {
        "version": TIME_METADATA_VERSION, "kind": TIME_NORMALIZER_KIND,
        "source_cities": [reference.city for reference, _ in sources],
        "source_train_ratio": float(getattr(args, "source_train_ratio", 1.0)),
        "policy": "pooled_source_training_including_start_zero",
        **moments,
        "sources": [{"city": reference.city, "train_rows": len(train_df),
                     "train_sha256": frame_hash(train_df)} for reference, train_df in sources],
    }


def _source_context(args, reference, train_df, normalizer):
    source_train_ratio = getattr(args, "source_train_ratio", 1.0)
    args.logger(
        f"[SourceData] city={reference.city} source_train_ratio={source_train_ratio:.4f} "
        f"train_size={len(train_df)}/{len(reference.train_df)}"
    )
    context = _build_train_context(
        args,
        reference.city,
        reference.dataset_root,
        train_df,
        reference.val_df,
        normalizer,
        reference.static_info,
        traj_cache=reference.traj_cache,
        static_cache=reference.static_cache,
    )
    return materialize_static_info(args, context)


def build_fewshot_split(args, reference):
    return budget_split(reference.train_df, args.fewshot_ratio, args.seed, reference.city)


def _build_eval_plans(args, target_cities, cache, normalizer):
    plans = []
    for city in target_cities:
        reference = cache.get(city)
        shared_train_context = None
        if args.target_variant == 'fewshot':
            reference = _build_city_reference(args, city, cache)
            target_train_df, target_val_df, split_metadata = build_fewshot_split(args, reference)
            shared_train_context = _build_train_context(
                args, city, reference.dataset_root, target_train_df, target_val_df,
                normalizer, reference.static_info,
                flag='fewshot', apply_od_reweight=False, traj_cache=reference.traj_cache,
                split_metadata=split_metadata, static_cache=reference.static_cache,
            )
            args.logger(f"[TargetFewShot] {city} budget={split_metadata['total_budget']} "
                        f"train={len(target_train_df)} val={len(target_val_df)}; source time statistics frozen")

        # A zero-shot target only needs fixed test paths and, later, its road
        # network. In particular, do not parse its trajectory training pool.
        test_specs = reference.test_specs if reference is not None else _build_city_test_specs(args, city)
        static_cache = reference.static_cache if reference is not None else {}
        static_info = reference.static_info if reference is not None else None

        for mode_tag, test_path in test_specs:
            plans.append({
                "city": city,
                "mode": mode_tag,
                "path": test_path,
                "train_context": shared_train_context,
                "test_context": _build_city_test_context(
                    city, normalizer, static_info, static_cache,
                ),
            })
    return plans


def build_experiment_data(args, source_cities, target_cities, time_metadata=None):
    """Prepare one source time scale and reusable, lazy target evaluation plans.

    Checkpoint-only inference uses the time statistics stored with the model.
    """
    source_cities = list(source_cities or [])
    if len(source_cities) != len(set(source_cities)):
        raise ValueError("Source cities must be unique")
    cache = {}
    sources = []
    for city in source_cities:
        reference = _build_city_reference(args, city, cache, cache_trajectories=True)
        train_df = _subset_df(reference.train_df, getattr(args, "source_train_ratio", 1.0))
        sources.append((reference, train_df))
    if time_metadata is not None:
        validate_time_metadata(time_metadata)
        # A warm start uses the checkpoint's time scale for every source city.
        metadata = dict(time_metadata)
    elif sources:
        metadata = _fit_source_metadata(args, sources)
    else:
        raise ValueError("Inference requires checkpoint time_normalizer metadata; no target statistics are fitted")
    normalizer = normalizer_from_metadata(metadata)
    contexts = [_source_context(args, reference, frame, normalizer) for reference, frame in sources]
    plans = _build_eval_plans(args, target_cities, cache, normalizer)
    args.logger(f"[TimeNormalizer] sources={metadata['source_cities']} count={metadata['count']} "
                f"mean={metadata['mean']:.8g} std={metadata['std']:.8g}; frozen for validation and targets")
    return contexts, plans, metadata
