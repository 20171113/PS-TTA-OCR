import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def common_args(parser):
    parser.add_argument("--ckp", required=True, help="Path to a trusted checkpoint")
    parser.add_argument("--support", required=True, help="Support CSV")
    parser.add_argument(
        "--root", default=".", help="Base directory for image paths in CSVs"
    )
    parser.add_argument(
        "--gpu_num", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=2025)
