# UniRoute: A Universal Model for Road-Network-Constrained Trajectory Generation Across Cities

UniRoute is a PyTorch implementation for universal road-network-constrained trajectory generation across cities. It supports multi-city universal training and cross-city zero-shot / few-shot transfer under one unified experimental protocol.

The project follows a three-stage pipeline:

1. **Road tokenizer pretraining**: learn transferable road segment representations from multi-city static road networks.
2. **Teacher-forcing next-token training**: learn OD-conditioned trajectory transition dynamics from source-city trajectories.
3. **OD-conditioned constrained generation**: generate target-city trajectories on legal topology candidates with route-aware constraints.

## What to Run

Use `run.py` for all stages. The shell scripts in `scripts/` are the recommended entry points for the paper experiments:

- `scripts/run_tokenizer_pretrain.sh`: pretrain the road tokenizer.
- `scripts/run_universal.sh`: train and evaluate the universal multi-city model.
- `scripts/run_zeroshot_loco.sh`: leave-one-city-out zero-shot transfer.
- `scripts/run_fewshot_loco.sh`: few-shot target adaptation from saved zero-shot checkpoints.

The paper setting uses one fixed natural test set of 10,000 trajectories per city. With the default seed it is saved to `dataset/<City>/transfer_test_sets/<City>_n10000_seed42/natural.csv`. Training and validation exclude those trajectories. Use a smaller `--target_test_size` for the bundled example.

## Repository Structure

```text
UniRoute/
|-- run.py                         # Main entry point
|-- models/
|   |-- UniRoute.py                 # Trajectory generation model and constrained decoder
|   `-- TrajectoryEncoder.py        # Road tokenizer and sequence encoder
|-- exp/
|   |-- exp_tokenizer.py            # Road tokenizer pretraining
|   `-- exp_transfer.py             # Unified transfer and universal trajectory experiments
|-- data_provider/
|   |-- cache_utils.py              # Optional parsed-trajectory and static-road-network cache helpers
|   |-- data_loader.py              # Dataset and static road-network construction
|   |-- transfer_data.py            # Transfer dataloaders and OD loss weights
|   `-- transfer_test_sampler.py    # Fixed random natural target test set construction
|-- scripts/                        # Data preprocessing and diagnostics
|-- utils/                          # Metrics, logging, checkpoint helpers
`-- dataset/                        # Expected dataset root
```

## Environment

The reference environment uses Python 3.12 and PyTorch.

```bash
conda create -n uniroute python=3.12
conda activate uniroute

python -m pip install -r requirements.txt
python -m pip install -r requirements-preprocess.txt
```

For GPU training, install a PyTorch wheel matching your CUDA environment before installing the requirements. NetworkX 3.7 computes the road distance matrices. The preprocessing requirements add NetworKit for parallel exact betweenness centrality when building hyperedges.

## Data Layout

Each city should be placed under `dataset/<CityName>/`. The loader expects VecCity-style files:

```text
dataset/Xian/
|-- traj_filter.csv          # Trajectories, separated by ';'
|-- road_info.csv            # Road segment attributes and coordinates
|-- adj_info.csv             # Directed road adjacency edges
|-- road_neighbor.json       # Legal next-road candidates
|-- SPL.npy                  # All-pairs shortest-path length matrix
|-- hyperedges.csv           # Road hyperedges used by the tokenizer
|-- road2region.json
|-- region2road.json
|-- region2poi.json
`-- poi_info_unified.csv
```

The trajectory file should contain at least:

```text
path; tlist; length; speed; duration; hop; ...
```

where `path` and `tlist` are Python-list-style strings, for example:

```text
[12, 18, 23, 41];[1700000000, 1700000015, 1700000031, 1700000050]
```

If `SPL.npy` or `hyperedges.csv` is missing, use the scripts in `scripts/` to build them for your processed road network.

For faster experiment startup, data caching is enabled by default. The code will reuse cached parsed trajectories and static road-network data from `dataset/<CityName>/.cache/` when available, or build the cache automatically when it is missing. Cache keys depend on the raw trajectory/static files, so changing experiment splits, source/target cities, few-shot rates, or seeds does not invalidate reusable city-level caches. To force on-the-fly processing, pass `--no-data_cache`.

## Quick Start

### 1. Check the installation

```bash
python run.py --help
for script in scripts/*.sh; do bash -n "$script" || exit 1; done
for suite in tests/test_*.py; do
  python -m unittest discover -s tests -p "$(basename "$suite")" || exit 1
done
```

### 2. Check the data

The bundled Xian sample contains 3,830 trajectories and the road network. Build its all-pairs shortest-path matrix once from the repository root:

```bash
python scripts/preprocess/build_dist_matrix.py --root_path ./dataset --dataset_name Xian
```

The default output, `SPL.npy`, contains exact directed shortest-path lengths computed by NetworkX all-pairs Dijkstra. Each transition costs the length of the road it enters. For adjacency distances instead, pass `--weight_mode edge_dist` to write `dist_matrix.npy`. Both matrices use a zero diagonal and positive infinity for unreachable road pairs and are stored as float32.

### 3. Run a tiny tokenizer smoke test

This command only checks that tokenizer pretraining can start and write outputs.

```bash
python run.py \
  --stage tokenizer_pretrain \
  --tokenizer_cities Xian \
  --root_path ./dataset \
  --output_dir ./outputs/smoke_tokenizer \
  --traj_emb_dim 64 \
  --gat_layers 1 \
  --gat_heads 2 \
  --hyper_layers 1 \
  --ar_layers 1 \
  --ar_heads 2 \
  --tokenizer_bs 32 \
  --max_steps 2 \
  --min_steps 1 \
  --val_steps 1 \
  --patience 1 \
  --gpu 0
```

Expected output:

```text
outputs/smoke_tokenizer/
|-- tokenizer_pretrain.log
|-- best_tokenizer.pth
`-- args.json
```

### 4. Run a tiny transfer smoke test

Use the tokenizer checkpoint from step 3:

```bash
python run.py \
  --stage transfer \
  --target_variant zeroshot \
  --source_cities Xian \
  --target_cities Xian \
  --root_path ./dataset \
  --traj_file traj_filter.csv \
  --output_dir ./outputs/smoke_transfer \
  --tokenizer_ckpt_path ./outputs/smoke_tokenizer/best_tokenizer.pth \
  --freeze_tokenizer \
  --traj_emb_dim 64 \
  --gat_layers 1 \
  --gat_heads 2 \
  --hyper_layers 1 \
  --ar_layers 1 \
  --ar_heads 2 \
  --train_bs 8 \
  --infer_bs 8 \
  --target_test_size 16 \
  --num_samples 2 \
  --max_gen_len 30 \
  --max_steps 2 \
  --min_steps 1 \
  --val_steps 1 \
  --patience 1 \
  --gpu 0
```

This run reserves 16 natural test trajectories and evaluates the same conditions in two separate generation passes. It trains and evaluates on disjoint trajectories from Xian.

### 5. Pretrain the tokenizer for experiments

Edit `scripts/run_tokenizer_pretrain.sh` if your dataset path, GPU id, cities, or hyperparameters differ. Then run:

```bash
bash scripts/run_tokenizer_pretrain.sh
```

The checkpoint to use in later stages is:

```text
outputs/Tokenizer/<run_name>/best_tokenizer.pth
```

### 6. Run the paper experiment scripts

For universal training, use the tokenizer pretrained on all five cities:

```bash
TOKENIZER_CKPT=/path/to/five-city/best_tokenizer.pth bash scripts/run_universal.sh
```

Set `FREEZE_TOKENIZER=0` to fine-tune the pretrained tokenizer, or explicitly set `TOKENIZER_CKPT=""` to train from random initialization.

For strict leave-one-city-out transfer, pretrain a separate tokenizer for each target on the other four road networks:

```bash
for city in Beijing Chengdu Xian Porto SanFrancisco; do
  HOLDOUT_CITY="$city" bash scripts/run_tokenizer_pretrain.sh || exit 1
done
```

Set `TOKENIZER_CKPT_BEIJING`, `TOKENIZER_CKPT_CHENGDU`, `TOKENIZER_CKPT_XIAN`, `TOKENIZER_CKPT_PORTO` and `TOKENIZER_CKPT_SANFRANCISCO` in the environment or in the script. Each variable names the **held-out target** and should point to the `best_tokenizer.pth` pretrained on the other four cities. The generator uses the target map at inference.

```bash
bash scripts/run_zeroshot_loco.sh
```

Few-shot target adaptation:

1. Run `scripts/run_zeroshot_loco.sh` first.
2. Set each `SOURCE_CKPT_*` to the `best_source_model.pth` from that target's zero-shot run. It contains the full model, including the tokenizer, and the time scale fitted on the source-training samples. Validation, target evaluation and adaptation all read that scale from the checkpoint.
3. Run:

```bash
bash scripts/run_fewshot_loco.sh
```

### 7. Find results

Transfer outputs are written to:

```text
outputs/<TargetCity-or-Universal>/<run_name>/
|-- transfer.log
|-- args.json
|-- best_source_model.pth
|-- model_arch.txt
|-- model_state_shapes.json
`-- <City>_natural_*.pkl
```

Each generation pass writes its own result file. The primary scores are in `evaluation_pooled.csv`. Per-pass scores and their summary are in `evaluation_runs.csv` and `evaluation_summary.csv`. The full-precision values for all three reports are in `evaluation_metrics.json`.

## Important Arguments

| Argument | Meaning |
| --- | --- |
| `--stage` | `tokenizer_pretrain` or `transfer`; trajectory generation experiments use `transfer` |
| `--source_cities` | Cities used for source training. Omit with a full checkpoint for evaluation or few-shot adaptation. |
| `--target_cities` | One or more cities evaluated by the unified transfer stage |
| `--target_variant` | `zeroshot` for no target adaptation, `fewshot` for target adaptation after source training |
| `--ckpt_path` | Complete source or adapted checkpoint. Warm starts retain the checkpoint's time scale. |
| `--fewshot_ratio` | Fraction of the target reference training split allocated to adaptation, with 90% of that budget for training and 10% for validation. |
| `--target_test_size` | Number of fixed natural test conditions, default 10,000. |
| `--num_samples` | Number of generation passes on the same fixed conditions, default 3. |
| `--tokenizer_ckpt_path` | `best_tokenizer.pth` produced by `--stage tokenizer_pretrain`. Use `--ckpt_path` to load a complete trajectory model. |
| `--freeze_tokenizer` | Freeze pretrained road tokenizer branches |
| `--ar_layers`, `--ar_heads`, `--ar_dropout` | Shared autoregressive encoder depth, attention heads, and dropout |
| `--data_cache` / `--no-data_cache` | Enable or disable city-level parsed trajectory and static road-network caches; enabled by default |
| `--num_workers` | DataLoader worker count; default `0` is safest for concurrent universal runs |
| `--od_loss_reweight` | Enable grid-OD inverse-frequency source loss weights |
| `--od_reweight_grid_size_m` | Grid size used by source OD loss reweighting; default `500` |
| `--od_reweight_alpha` | Strength of OD reweighting; default `0.5` |
| `--od_reweight_min/max` | Clipping range before city-mean normalization |
| `--max_steps`, `--min_steps`, `--val_steps` | Step-based training and validation schedule for all trajectory experiments |
| `--strategy` | Generation strategy: `greedy`, `sample`, `top-k`, `top-p`, `top-k-p`, or `search` |
| `--temperature`, `--top_k`, `--top_p` | Sampling controls |
| `--use_amp` | Use bfloat16 autocast for lower memory usage |

## Metrics

Evaluation reports four macro distribution metrics:

- `js_distance`
- `js_radius`
- `js_duration`
- `js_locfreqs_grid`

Distance sums physical road lengths in meters. Generated duration follows the generator clock, summing the integer seconds for each valid transition and excluding the initial road, EOS and padding. Distance, radius and duration use the Jensen–Shannon distance between histogram probability masses, including generated samples outside the ground-truth range.

Per-trajectory diagnostics are destination accuracy (`Dest_ACC`) and exact road-ID sequence similarity (`LCSS`), averaged equally over test conditions. Lower is better for JS distances and higher is better for both diagnostics. Each pass generates one route per condition. The primary report pools these generated routes, counts each ground-truth route once, and includes the best destination accuracy and LCSS across samples per condition (Best@3 by default). The separate repeat summary gives the mean and sample standard deviation of the per-pass scores for a fixed checkpoint.

## Reproducibility Notes

- The default seed is `42`.
- Runtime arguments are saved to `args.json` in every output directory.
- Transfer runs save the model architecture and tensor shapes to `model_arch.txt` and `model_state_shapes.json`.
- Fixed natural test files are generated once under `dataset/<City>/transfer_test_sets/` and reused in later runs, so universal, zero-shot, and few-shot settings share identical test splits.
