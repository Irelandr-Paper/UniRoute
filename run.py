import argparse
import json
import math
import os
import re
import uuid
from datetime import datetime

from exp.exp_tokenizer import ExpTokenizer
from exp.exp_transfer import ExpTransfer
from utils.logger import Logger
from utils.util import PROTOCOL_VERSION, set_seed, transfer_mode


def get_args():
    p = argparse.ArgumentParser(description='Trajectory Generation with UniRoute')
    # basic exp args
    p.add_argument('--stage', type=str, default='transfer',
                   choices=['transfer', 'tokenizer_pretrain'],
                   help='experiment stage')
    p.add_argument('--des', type=str, default='', help='experiment description')
    p.add_argument('--output_dir', type=str, default='', help='where save checkpoints, logs...')
    p.add_argument('--ckpt_path', type=str, default='',
                   help='warm-start weights with frozen checkpoint time statistics, or evaluation weights when source_cities is omitted')
    # dataset
    p.add_argument("--root_path", type=str, default="./dataset")
    p.add_argument("--traj_file", type=str, default="traj_filter.csv")
    p.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    p.add_argument('--data_cache', action=argparse.BooleanOptionalAction, default=True,
                   help='cache parsed trajectories and static road-network tensors under each city .cache directory')
    # model
    p.add_argument("--model", type=str, default="UniRoute")
    p.add_argument("--traj_emb_dim", type=int, default=256, help='hidden layer dimensions')
    p.add_argument("--attr_dim", type=int, default=16)
    p.add_argument("--gat_layers", type=int, default=2, help='GNNs parameters')
    p.add_argument("--gat_heads", type=int, default=4)
    p.add_argument("--gnn_dropout", type=float, default=0.1, help='dropout used by road-level GNN branches')
    p.add_argument("--hyper_layers", type=int, default=1, help='number of road hypergraph message-passing layers')
    p.add_argument("--ar_layers", type=int, default=4,
                   help='number of shared autoregressive encoder layers')
    p.add_argument("--ar_heads", type=int, default=4,
                   help='attention head count of the shared autoregressive encoder')
    p.add_argument("--ar_dropout", type=float, default=0.1,
                   help='dropout used by the shared autoregressive encoder')
    p.add_argument('--lambda_time', type=float, default=0.25, help='loss ratio of time')
    # generate/inference
    p.add_argument("--infer_bs", type=int, default=1024, help='batch size for inference')
    p.add_argument('--num_samples', type=int, default=3,
                   help='trajectories per test OD; report pooled scores, each repeat, and repeat mean/sample SD')
    p.add_argument('--max_gen_len', type=int, default=250, help='max generate steps')
    p.add_argument('--strategy', type=str, default='top-k-p',
                   help='Next token selection strategy for trajectory generation. '
                        'Options: "greedy" (always choose highest probability), '
                        '"sample" (random sampling from distribution), '
                        '"top-k" (sample from top k candidates), '
                        '"top-p" (nucleus sampling from cumulative probability p), '
                        '"top-k-p" (top-k & top-p), '
                        '"search" (UCS by priority queue, available in UniRoute)')
    p.add_argument('--temperature', type=float, default=0.8, help='temperature parameter for sampling')
    p.add_argument('--top_k', type=int, default=4,
                   help='number of highest-probability candidates to consider for sampling')
    p.add_argument('--top_p', type=float, default=0.9,
                   help='sample from smallest set of candidates whose cumulative probability >= p')
    # optimization
    p.add_argument("--train_bs", type=int, default=128, help='batch size for training')
    p.add_argument('--patience', type=int, default=5, help='early stopping patience')
    p.add_argument("--lr", type=float, default=5e-4, help='optimizer learning rate')
    p.add_argument("--weight_decay", type=float, default=0.02)
    p.add_argument("--use_amp", action="store_true", default=False, help='use automatic mixed precision training')
    p.add_argument("--log_interval", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument('--gpu', type=int, default=0, help='CUDA device index')
    # Tokenizer pretraining
    p.add_argument('--tokenizer_cities', type=str, nargs='*',
                   default=['Beijing', 'Chengdu', 'Xian', 'Porto', 'SanFrancisco'],
                   help='cities used for road tokenizer self-supervised pretraining')
    p.add_argument('--tokenizer_bs', type=int, default=1024,
                   help='road minibatch size used by tokenizer contrastive loss')
    p.add_argument('--tokenizer_tau', type=float, default=0.4,
                   help='temperature used by tokenizer topo-hyper InfoNCE loss')
    p.add_argument('--tokenizer_recon_lambda', type=float, default=0.1,
                   help='weight for tokenizer attribute reconstruction auxiliary loss')
    p.add_argument('--tokenizer_ckpt_path', type=str, default='',
                   help='road tokenizer checkpoint produced by --stage tokenizer_pretrain')
    p.add_argument('--freeze_tokenizer', action='store_true', default=False,
                   help='freeze loaded/pretrained road-tokenizer branches during trajectory training')
    # Transfer pipeline
    p.add_argument('--source_cities', type=str, nargs='*', default=None,
                   help='source cities used for joint transfer training; can be empty when transfer directly loads --ckpt_path')
    p.add_argument('--target_cities', type=str, nargs='*', default=None,
                   help='target cities evaluated by the unified transfer stage')
    p.add_argument('--target_variant', type=str, default='zeroshot',
                   choices=['zeroshot', 'fewshot'],
                   help='target-city adaptation mode in transfer stage')
    p.add_argument('--fewshot_ratio', type=float, default=0.1,
                   help='total adaptation budget as a fraction of the fixed-test-excluded target train split; '
                        'training and validation split this budget internally 9:1')
    p.add_argument('--source_train_ratio', type=float, default=1.0,
                   help='ordered fraction of each source-city train split used for training, for data scalability experiment')
    p.add_argument('--city_sampling_strategy', type=str, default='balanced',
                   choices=['balanced', 'natural'],
                   help='multi-source training strategy: balanced uses one batch per city each step; '
                        'natural samples the same number of city batches per step proportional to train_size')
    p.add_argument('--transfer_split_ratio', type=float, nargs=2, default=[0.9, 0.1],
                   help='train/val split used by source-city transfer training and target adaptation')
    p.add_argument('--max_steps', type=int, default=100000,
                   help='maximum optimization steps for transfer training')
    p.add_argument('--min_steps', type=int, default=10000,
                   help='minimum optimization steps before transfer early stopping becomes active')
    p.add_argument('--val_steps', type=int, default=2000,
                   help='run transfer validation every N optimization steps')
    p.add_argument('--target_test_size', type=int, default=10000,
                   help='number of trajectories in each fixed natural target test set')
    p.add_argument('--od_loss_reweight', action='store_true', default=False,
                   help='apply grid-OD inverse-frequency loss weights to source-city transfer training, single&few-shot not use')
    p.add_argument('--od_reweight_grid_size_m', type=float, default=500.0,
                   help='grid size in meters used by --od_loss_reweight')
    p.add_argument('--od_reweight_alpha', type=float, default=0.5,
                   help='mixing strength for OD loss weights: 0 keeps uniform weights, 1 uses full inverse-sqrt-frequency weights')
    p.add_argument('--od_reweight_min', type=float, default=0.5,
                   help='minimum clipped trajectory loss weight for --od_loss_reweight')
    p.add_argument('--od_reweight_max', type=float, default=2.0,
                   help='maximum clipped trajectory loss weight for --od_loss_reweight')
    return p.parse_args()


def _format_ratio_tag(ratio: float) -> str:
    pct = ratio * 100
    pct_str = f"{pct:.2f}".rstrip('0').rstrip('.')
    return pct_str.replace('.', 'p')


def _safe_path_part(value: str) -> str:
    value = str(value).strip()
    value = re.sub(r'\s+', '-', value)
    value = re.sub(r'[\\/:\*\?"<>\|]+', '-', value)
    return value.strip('-') or 'debug'


CITY_ABBR = {
    "Beijing": "BJ",
    "Chengdu": "CD",
    "Xian": "XA",
    "Porto": "PRT",
    "SanFrancisco": "SF",
}


def _city_abbr(city: str) -> str:
    if city in CITY_ABBR:
        return CITY_ABBR[city]
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", city)
    if len(parts) >= 2:
        return "".join(part[0].upper() for part in parts)
    return re.sub(r"[^A-Za-z0-9]", "", city).upper()[:3] or "UNK"


def _cities_tag(label: str, cities) -> str:
    if not cities:
        return f"{label}_NONE"
    return f"{label}_{''.join(_city_abbr(city) for city in cities)}"


def _experiment_city_tag(args) -> str:
    # Prefix automatic output directories with the experiment city combination,
    # for example S_BJCDXAPRT_T_SF, so run type is readable without opening args.json.
    if args.stage == 'transfer':
        return "_".join([
            _cities_tag("S", args.source_cities or []),
            _cities_tag("T", args.target_cities or []),
        ])
    if args.stage == 'tokenizer_pretrain':
        return _cities_tag("TK", args.tokenizer_cities or [])
    return "Run"


def _mode_tag(args) -> str:
    if args.stage == 'transfer' and transfer_mode(args.source_cities, args.target_variant, bool(args.ckpt_path)) == 'evaluation':
        return 'evaluation'
    sampling_suffix = ""
    if args.stage == 'transfer' and getattr(args, "city_sampling_strategy", "balanced") != "balanced":
        sampling_suffix = f"_{args.city_sampling_strategy}"
    if args.stage == 'transfer' and args.target_variant == 'fewshot':
        return f"fewshot{_format_ratio_tag(args.fewshot_ratio)}{sampling_suffix}"
    if args.stage == 'transfer' and args.target_variant == 'zeroshot':
        return f"zeroshot{sampling_suffix}"
    return args.stage


def _serializable_args(args):
    skip_keys = {'logger'}
    result = {}
    for key, value in sorted(vars(args).items()):
        if key in skip_keys:
            continue
        try:
            json.dumps(value)
            result[key] = value
        except TypeError:
            result[key] = str(value)
    return result


def _write_args_json(args):
    args_path = os.path.join(args.output_dir, "args.json")
    with open(args_path, "w", encoding="utf-8") as f:
        json.dump(_serializable_args(args), f, indent=2, ensure_ascii=False)
    return args_path


def _log_args(args):
    args.logger("[Args] Registered arguments:")
    for key, value in _serializable_args(args).items():
        args.logger(f"  {key}: {value}")


def configure_runtime(args):
    args.protocol_version = PROTOCOL_VERSION
    if args.stage == 'transfer':
        args.experiment_mode = transfer_mode(args.source_cities, args.target_variant, bool(args.ckpt_path))
    # Group outputs by target city; multi-target runs are grouped under outputs/Universal/.
    if args.stage == 'transfer' and args.target_cities:
        output_group = args.target_cities[0] if len(args.target_cities) == 1 else 'Universal'
    else:
        output_group = 'Tokenizer'
    args.mode_tag = _mode_tag(args)
    args.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.run_id = uuid.uuid4().hex[:8]

    if args.output_dir:
        args.output_dir = os.path.normpath(args.output_dir)
    else:
        run_parts = [
            _safe_path_part(_experiment_city_tag(args)),
        ]
        if args.des:
            run_parts.append(_safe_path_part(args.des))
        run_parts.extend([
            _safe_path_part(args.model),
            _safe_path_part(args.mode_tag),
            args.timestamp,
            args.run_id,
        ])
        run_name = "_".join(run_parts)
        args.output_dir = os.path.join('outputs', output_group, run_name)

    args.inference_results = f"repeats{args.num_samples}_max{args.max_gen_len}_bs{args.infer_bs}_" \
                             f"{args.strategy}_t{args.temperature}_k{args.top_k}_p{args.top_p}"

    log_name_map = {
        'transfer': 'transfer.log',
        'tokenizer_pretrain': 'tokenizer_pretrain.log',
    }
    args.logger = Logger(os.path.join(args.output_dir, log_name_map[args.stage]), level="info")
    args.logger(f"[Runtime] Output dir: {args.output_dir}")
    args.logger(f"[Runtime] Mode: {args.mode_tag}, timestamp: {args.timestamp}, run_id: {args.run_id}")
    if args.data_cache:
        args.logger("[DataCache] Enabled. Cache files are stored under <root_path>/<city>/.cache/.")
    else:
        args.logger("[DataCache] Disabled. Raw trajectories and static road networks are processed on demand.")
    args_path = _write_args_json(args)
    args.logger(f"[Runtime] Saved args to {args_path}")
    _log_args(args)
    return args


def _validate_transfer_args(args):
    if not args.target_cities:
        raise ValueError("--stage transfer requires non-empty --target_cities.")
    if not args.source_cities and not args.ckpt_path:
        raise ValueError("--stage transfer requires --source_cities for training, or --ckpt_path for inference only.")
    if len(args.transfer_split_ratio) != 2:
        raise ValueError("--transfer_split_ratio must contain exactly two values: train val.")
    if (any(not 0.0 < ratio < 1.0 for ratio in args.transfer_split_ratio)
            or not math.isclose(sum(args.transfer_split_ratio), 1.0)):
        raise ValueError("--transfer_split_ratio must be positive train/val fractions summing to 1.")
    if args.target_variant == 'fewshot' and not 0.0 < args.fewshot_ratio <= 1.0:
        raise ValueError("--fewshot_ratio must be in (0, 1].")
    if len(args.target_cities) != len(set(args.target_cities)):
        raise ValueError("--target_cities must be unique.")
    if args.ckpt_path and args.tokenizer_ckpt_path:
        raise ValueError("A full --ckpt_path already contains its tokenizer; omit --tokenizer_ckpt_path.")
    if not 0.0 < args.source_train_ratio <= 1.0:
        raise ValueError("--source_train_ratio must be in (0, 1].")
    if args.max_steps <= 0:
        raise ValueError("--max_steps must be positive.")
    if args.num_samples <= 0:
        raise ValueError("--num_samples must be positive.")
    if args.target_test_size <= 0:
        raise ValueError("--target_test_size must be positive.")
    if args.min_steps <= 0:
        raise ValueError("--min_steps must be positive.")
    if args.max_steps < args.min_steps:
        raise ValueError("--max_steps must be greater than or equal to --min_steps.")
    if args.val_steps <= 0:
        raise ValueError("--val_steps must be positive.")
    if args.od_reweight_grid_size_m <= 0:
        raise ValueError("--od_reweight_grid_size_m must be positive.")
    if not 0.0 <= args.od_reweight_alpha <= 1.0:
        raise ValueError("--od_reweight_alpha must be in [0, 1].")
    if args.od_reweight_min <= 0 or args.od_reweight_max <= 0:
        raise ValueError("--od_reweight_min and --od_reweight_max must be positive.")
    if args.od_reweight_min > args.od_reweight_max:
        raise ValueError("--od_reweight_min must be less than or equal to --od_reweight_max.")
    if args.ckpt_path and not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"Warm-start checkpoint not found: {args.ckpt_path}")
    if args.tokenizer_ckpt_path and not os.path.exists(args.tokenizer_ckpt_path):
        raise FileNotFoundError(f"Tokenizer checkpoint not found: {args.tokenizer_ckpt_path}")


def _validate_tokenizer_args(args):
    if not args.tokenizer_cities:
        raise ValueError("--stage tokenizer_pretrain requires at least one --tokenizer_cities value.")


def run_transfer_pipeline(args):
    _validate_transfer_args(args)
    configure_runtime(args)
    set_seed(args.seed)
    args.logger(f'[Seed] Set {args.seed}')
    exp = ExpTransfer(args)
    exp.run()


def run_tokenizer_pipeline(args):
    _validate_tokenizer_args(args)
    configure_runtime(args)
    set_seed(args.seed)
    args.logger(f'[Seed] Set {args.seed}')
    exp = ExpTokenizer(args)
    exp.run()


def main():
    args = get_args()
    if args.stage == 'transfer':
        run_transfer_pipeline(args)
    elif args.stage == 'tokenizer_pretrain':
        run_tokenizer_pipeline(args)


if __name__ == "__main__":
    main()
