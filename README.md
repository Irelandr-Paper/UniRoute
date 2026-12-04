# UniRoute

**A Universal Model for Road-Network-Constrained Trajectory Generation Across Cities** · AAAI 2027

Given an origin road, a destination road, and a departure time, UniRoute generates a connected sequence of road segments and predicts travel time along the route. Its road tokenizer builds embeddings from each city's road network, so a single trajectory generator can work across cities.

[📄 Paper with appendix](docs/UniRoute-extended.pdf) · [🚦 Xi’an demo](#xian-demo) · [🌍 Five-city experiments](#five-city-experiments) · [📊 Evaluation](#evaluation) · [📖 Citation](#citation)

![UniRoute framework showing the road tokenizer, the shared trajectory generator, and city- and OD-balanced training.](docs/framework.png)

## Installation

Run the commands below from the repository root. For GPU training, install PyTorch for your CUDA version in the new environment before running the pip command. The demo also runs on CPU.

```bash
conda create -n uniroute python=3.12 -y
conda activate uniroute
python -m pip install -r requirements.txt
```

If you rebuild the road hyperedges, also install `requirements-preprocess.txt`. See [preprocessing scripts](scripts/preprocess/) for the data preparation tools.

## Xi'an demo

The [bundled Xi’an sample](dataset/Xian/) includes the road network and 3,830 trajectories. Each training stage runs for two optimization steps.

**1. Build the road distance matrix once.** NetworkX computes exact directed shortest-path distances in meters and writes `dataset/Xian/SPL.npy`.

```bash
python scripts/preprocess/build_dist_matrix.py --root_path dataset --dataset_name Xian
```

**2. Pretrain the road tokenizer.**

```bash
python run.py --stage tokenizer_pretrain --tokenizer_cities Xian \
  --output_dir outputs/demo/tokenizer --tokenizer_bs 32 \
  --traj_emb_dim 64 --gat_layers 1 --gat_heads 2 --ar_layers 1 --ar_heads 2 \
  --max_steps 2 --min_steps 1 --val_steps 1
```

**3. Train the generator and evaluate it on held-out Xi’an trips.** The demo generates two routes for each of 16 test trips.

```bash
python run.py --stage transfer --source_cities Xian --target_cities Xian \
  --tokenizer_ckpt_path outputs/demo/tokenizer/best_tokenizer.pth --freeze_tokenizer \
  --output_dir outputs/demo/generator --train_bs 8 --infer_bs 8 \
  --traj_emb_dim 64 --gat_layers 1 --gat_heads 2 --ar_layers 1 --ar_heads 2 \
  --target_test_size 16 --num_samples 2 --max_gen_len 30 \
  --max_steps 2 --min_steps 1 --val_steps 1
```

Open `outputs/demo/generator/evaluation_pooled.csv` for scores. The same directory contains the generated trajectories (`.pkl`) and the run configuration (`args.json`).

## Five-city experiments

**Data acknowledgment.** We thank the VecCity team for sharing the road networks and trajectories that we adapted for our experiments in **Beijing, Chengdu, Xi’an, Porto, and San Francisco**. [VecCity project and datasets](https://github.com/Beihang-BIGSCity/VecCity)

**[⬇️ Download the five-city dataset (Google Drive, 556 MB)](https://drive.google.com/drive/folders/1i8P2s-VXjzYnsESDg12p4LcebB6Hcznc)**

Move the bundled `dataset/Xian` sample aside, then extract each city ZIP into `dataset/`. From the repository root, build the five shortest-path matrices once before training. Budget about 51 GB of disk space for the matrices (10.2 GB) and default static caches (about 41 GB), plus space for the extracted data, trajectory caches, and training outputs.

```bash
(
  set -e
  for city in Beijing Chengdu Xian Porto SanFrancisco; do
    python scripts/preprocess/build_dist_matrix.py --root_path dataset --dataset_name "$city"
  done
)
```

### Universal training

Pretrain one tokenizer on all five road networks, then train and evaluate one shared generator across the five cities.

```bash
EXTRA_ARGS="--output_dir outputs/tokenizer/all" bash scripts/run_tokenizer_pretrain.sh
TOKENIZER_CKPT=outputs/tokenizer/all/best_tokenizer.pth bash scripts/run_universal.sh
```

### Transfer to a held-out city

For each target, pretrain the tokenizer on the other four road networks. The block below passes all five checkpoints to the zero-shot script.

```bash
(
  set -e
  for city in Beijing Chengdu Xian Porto SanFrancisco; do
    dir="outputs/tokenizer/holdout-$city"
    HOLDOUT_CITY="$city" EXTRA_ARGS="--output_dir $dir" bash scripts/run_tokenizer_pretrain.sh
    key=$(printf '%s' "$city" | tr '[:lower:]' '[:upper:]')
    export "TOKENIZER_CKPT_$key=$dir/best_tokenizer.pth"
  done
  bash scripts/run_zeroshot_loco.sh
)
```

For **few-shot adaptation**, export `SOURCE_CKPT_BEIJING`, `SOURCE_CKPT_CHENGDU`, `SOURCE_CKPT_XIAN`, `SOURCE_CKPT_PORTO`, and `SOURCE_CKPT_SANFRANCISCO`. Each points to `outputs/<TargetCity>/<run_name>/best_source_model.pth` from that city's zero-shot run.

```bash
bash scripts/run_fewshot_loco.sh
```

The script evaluates target-city training budgets of 1%, 5%, 10%, and 25%. Use `python run.py --help` for model, training, and sampling options.

## Evaluation

The paper protocol fixes 10,000 test trips per city (seed 42) and generates three routes per trip. The first run samples and saves the test trips to `dataset/<City>/transfer_test_sets/<City>_n10000_seed42/natural.csv`. Later runs reuse them. The primary results are in `evaluation_pooled.csv` in each run directory.

| Metric | What it measures | Better |
| --- | --- | --- |
| Distance, Radius, Duration | Jensen–Shannon distance between real and generated distributions of trip length, spatial spread, and travel time | Lower |
| LocFreq | Jensen–Shannon distance between grid-cell visit frequencies | Lower |
| Dest_ACC, LCSS | Destination accuracy and normalized road-sequence similarity | Higher |

`Dest_ACC` and `LCSS` average scores across all generated routes, while their `_best` columns average the highest score for each test trip.

## Citation

```bibtex
@inproceedings{pang2027uniroute,
  title     = {{UniRoute}: A Universal Model for Road-Network-Constrained Trajectory Generation Across Cities},
  author    = {Pang, Shuangshuang and Tang, Haohan and Liu, Junting and Sun, Ruipeng and Cong, Li and Deng, Pan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
