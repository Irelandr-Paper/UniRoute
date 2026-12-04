import os

import numpy as np
import pandas as pd


TARGET_TEST_TAG = "natural"
FIXED_TARGET_TEST_SIZE = 10000


def _sample_natural(num_rows, sample_size, rng):
    if sample_size >= num_rows:
        return np.arange(num_rows)
    return np.sort(rng.choice(num_rows, size=sample_size, replace=False))


def resolve_target_test_dir(args, city):
    # The paper uses one fixed random natural test set per target city.  The
    # directory key keeps the seed and sample count explicit for reproducibility.
    dataset_root = os.path.join(args.root_path, city)
    base_dir = os.path.join(dataset_root, "transfer_test_sets")
    os.makedirs(base_dir, exist_ok=True)
    test_size = getattr(args, "target_test_size", FIXED_TARGET_TEST_SIZE)
    run_dir = os.path.join(base_dir, f"{city}_n{test_size}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def build_target_test_file(args, city):
    # Reuse an existing fixed random natural test file, or sample it once from
    # full trajectories and persist it.  Train/val construction excludes this
    # file exactly to avoid leakage.
    save_dir = resolve_target_test_dir(args, city)
    save_path = os.path.join(save_dir, f"{TARGET_TEST_TAG}.csv")
    if os.path.exists(save_path):
        return save_path, False

    traj_path = os.path.join(args.root_path, city, args.traj_file)
    traj_df = pd.read_csv(traj_path, sep=';')
    sample_size = min(getattr(args, "target_test_size", FIXED_TARGET_TEST_SIZE), len(traj_df))
    rng = np.random.default_rng(args.seed)
    selected_idx = _sample_natural(len(traj_df), sample_size, rng)

    sampled_df = traj_df.iloc[selected_idx].reset_index(drop=True)
    sampled_df.to_csv(save_path, sep=';', index=False)
    return save_path, True
