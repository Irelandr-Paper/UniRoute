import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F


# Compute the spherical distance between two points in meters.
def haversine_distance(lon1, lat1, lon2, lat2):
    R = 6371000  # Earth radius in meters.
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def calculate_bearing(lon1, lat1, lon2, lat2):
    """
    Initial great-circle bearing from point 1 to point 2, returned in radians in [-pi, pi].
    Formula: atan2(sin dlon * cos lat2, cos lat1 * sin lat2 - sin lat1 * cos lat2 * cos dlon).
    Inputs are degrees; output is radians.
    """
    lon1_r, lat1_r, lon2_r, lat2_r = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2_r - lon1_r
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    ang = np.arctan2(x, y)
    # Normalize angle to [-pi, pi].
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    return ang


def angle_diff(a, b):
    """Compute angle difference b - a, normalized to [-pi, pi]."""
    d = b - a
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return d


def angle_to_features(delta_theta):
    """
    Input: delta_theta in radians, in [-pi, pi].
    Output: three features [sin(delta), cos(delta), abs(delta)/pi].
    """
    return np.stack([np.sin(delta_theta), np.cos(delta_theta), np.abs(delta_theta) / np.pi], axis=-1)


def calculate_segment_tortuosity(seg):
    """Compute tortuosity for one road segment."""
    if len(seg) < 3:
        return 0.0  # At least three points are needed to compute turns.

    bearings = []
    # Compute bearing for each polyline segment.
    for i in range(len(seg) - 1):
        lon1, lat1 = seg[i]
        lon2, lat2 = seg[i + 1]
        bearing = calculate_bearing(lon1, lat1, lon2, lat2)
        bearings.append(bearing)

    # Compute turn magnitude as absolute angle difference between adjacent segments, normalized to 0~1 by pi.
    turn_magnitudes = []
    for i in range(len(bearings) - 1):
        turn_magnitude = np.abs(angle_diff(bearings[i], bearings[i + 1])) / np.pi
        turn_magnitudes.append(turn_magnitude)

    if not turn_magnitudes:
        return 0.0

    mean_turn_magnitude = np.mean(turn_magnitudes)
    return mean_turn_magnitude


# Set random seeds for reproducibility.
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Shift labels left to align with autoregressive predictions.
def shift_left(labels, PAD=0):
    shifted_labels = labels.clone()  # Explicit copy to avoid overwrite conflicts.
    shifted_labels[:, :-1] = labels[:, 1:]
    shifted_labels[:, -1] = PAD  # Ignore the last position.
    return shifted_labels


# Select the next-hop token by strategy.
def select_next_token(logits, temperature, top_k, top_p, strategy="greedy"):
    """
    Select the next token from logits according to the requested strategy.

    Args:
        logits: [B, N] unnormalized scores
        temperature: sampling temperature; >1 is more random and <1 is greedier
        top_k: parameter for top-k sampling
        top_p: parameter for top-p sampling (0<p<=1)
        strategy: selection strategy
            - "greedy": take argmax
            - "sample": sample from probabilities
            - "top-k": sample among the k highest-probability candidates
            - "top-p": nucleus sampling from the smallest prefix whose cumulative probability >= p
            - "top-k-p": combine top-k and top-p sampling
    Returns:
        next_token: [B] LongTensor
    """
    _, V = logits.shape
    valid_strategies = {"greedy", "sample", "top-k", "top-p", "top-k-p"}
    if strategy not in valid_strategies:
        raise ValueError(f"Unknown strategy: {strategy}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if strategy in {"top-k", "top-k-p"} and top_k <= 0:
        raise ValueError(f"top_k must be > 0 for strategy={strategy}, got {top_k}")
    if strategy in {"top-p", "top-k-p"} and not (0 < top_p <= 1):
        raise ValueError(f"top_p must be in (0, 1] for strategy={strategy}, got {top_p}")

    # Temperature scaling.
    if temperature != 1.0:
        logits = logits / temperature

    # Softmax probabilities.
    probs = F.softmax(logits, dim=-1)

    if strategy == "greedy":
        return logits.argmax(dim=-1)
    elif strategy == "sample":
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    elif strategy == "top-k":
        # ---- Step 1: select top-k ----
        k = min(top_k, V)
        topk_probs, topk_idx = torch.topk(probs, k, dim=-1)
        # ---- Step 2: normalize and sample ----
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(topk_probs, num_samples=1)
        return torch.gather(topk_idx, dim=-1, index=idx).squeeze(-1)

    elif strategy == "top-p":
        # ---- Step 1: sort probabilities ----
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = sorted_probs.cumsum(dim=-1)

        # ---- Step 2: find the smallest prefix set ----
        # cutoff: whether cumulative probability has exceeded p; discard later tokens once exceeded.
        cutoff = (cum_probs > top_p).float().cumsum(dim=-1)
        mask = cutoff <= 1  # Keep the <=p prefix plus the first token that exceeds p.

        # ---- Step 3: filter, normalize, and sample ----
        filtered_probs = sorted_probs * mask
        filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(filtered_probs, num_samples=1)
        return torch.gather(sorted_idx, dim=-1, index=idx).squeeze(-1)

    elif strategy == "top-k-p":
        # ---- Step 1: take top-k first ----
        k = min(top_k, V)
        topk_probs, topk_idx = torch.topk(probs, k, dim=-1)  # (B, k)

        # ---- Step 2: nucleus filtering ----
        sorted_probs, sorted_idx = torch.sort(topk_probs, descending=True, dim=-1)
        cum_probs = sorted_probs.cumsum(dim=-1)
        cutoff = (cum_probs > top_p).float().cumsum(dim=-1)
        mask = cutoff <= 1

        filtered_probs = sorted_probs * mask
        filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)

        # ---- Step 3: sample and map back to the original vocabulary ----
        idx = torch.multinomial(filtered_probs, num_samples=1)  # (B,1)
        chosen = torch.gather(sorted_idx, dim=-1, index=idx).squeeze(-1)  # (B,)
        return torch.gather(topk_idx, dim=-1, index=chosen.unsqueeze(-1)).squeeze(-1)


PROTOCOL_VERSION = "source_only_time_budget_val_v1"
TIME_METADATA_VERSION = 1
TIME_NORMALIZER_KIND = "zscore_log1p_delta"


def validate_time_metadata(metadata):
    """Validate the fitted time scale stored in a trajectory-model checkpoint."""
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing time_normalizer metadata")
    if metadata.get("version") != TIME_METADATA_VERSION or metadata.get("kind") != TIME_NORMALIZER_KIND:
        raise ValueError("Unsupported checkpoint time_normalizer metadata")
    mean, std = metadata.get("mean"), metadata.get("std")
    if type(mean) not in (int, float) or type(std) not in (int, float):
        raise ValueError("Checkpoint time statistics must be numeric")
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid checkpoint time statistics")
    count = metadata.get("count")
    if type(count) is not int or count <= 0:
        raise ValueError("Checkpoint time_normalizer.count must be a positive integer")
    sources = metadata.get("source_cities")
    _validate_city_names(sources, "time_normalizer.source_cities")
    if not sources:
        raise ValueError("Fitted time statistics must identify their source cities")
    return metadata


def _validate_city_names(cities, field):
    if not isinstance(cities, list) or any(not isinstance(city, str) or not city for city in cities):
        raise ValueError(f"Checkpoint {field} must be a list of city names")
    if len(cities) != len(set(cities)):
        raise ValueError(f"Checkpoint {field} must contain unique city names")


def transfer_mode(source_cities, target_variant, has_checkpoint):
    """Return the training, adaptation, or evaluation mode for a transfer run."""
    if target_variant == "fewshot":
        return "fewshot"
    if target_variant != "zeroshot":
        raise ValueError(f"Unsupported target variant: {target_variant}")
    if has_checkpoint and not source_cities:
        return "evaluation"
    return "source_training"


def make_checkpoint_metadata(time_metadata, trained_cities, tokenizer_cities=None, *, source_cities=None):
    return {
        "protocol_version": PROTOCOL_VERSION,
        "time_normalizer": time_metadata,
        "source_cities": list(time_metadata["source_cities"] if source_cities is None else source_cities),
        "trained_cities": sorted(set(trained_cities)),
        "tokenizer_cities": list(tokenizer_cities) if tokenizer_cities is not None else [],
    }


def read_checkpoint_metadata(checkpoint, path):
    """Read the trajectory model's time scale and city records."""
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError(f"Trajectory checkpoint requires model_state: {path}")
    metadata = checkpoint.get("protocol_metadata")
    if not isinstance(metadata, dict) or metadata.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"Trajectory checkpoint requires protocol_metadata with "
                         f"protocol_version={PROTOCOL_VERSION}: {path}")
    validate_time_metadata(metadata.get("time_normalizer"))
    for field in ("source_cities", "trained_cities", "tokenizer_cities"):
        _validate_city_names(metadata.get(field), field)
    return metadata


def save_checkpoint(model, path, optimizer=None, *, metadata):
    ckpt = {"model_state": model.state_dict(), "protocol_metadata": metadata}
    read_checkpoint_metadata(ckpt, path)
    if optimizer is not None:
        ckpt["optimizer_state"] = optimizer.state_dict()
    path = Path(path)
    with TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as directory:
        output = Path(directory) / path.name
        torch.save(ckpt, output)
        output.replace(path)
    model.logger(f"Saved trajectory checkpoint to {path}")


def load_checkpoint(model, path, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    read_checkpoint_metadata(ckpt, path)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        model.logger(f"Load checkpoint(model_state + optimizer_state) from {path}")
    else:
        model.logger(f"Load checkpoint(model_state) from {path}")
