"""Tune a source checkpoint on a labeled target support set."""

import argparse
from pathlib import Path

import torch

from module.dataloader import get_transforms, make_dataloader
from module.model import PrototypicalNetworks_DANN, load_backbone
from module.pgat import train_dann
from module.utils import common_args, set_seed


def main(args):
    set_seed(args.seed)
    device = torch.device(args.gpu_num)
    ckp = torch.load(args.ckp, map_location="cpu")
    support = make_dataloader(args.root, args.support)
    num_fs = len(support.dataset)
    if not 10 <= num_fs <= 100:
        raise ValueError(
            "The original single-batch PGAT setup expects 10 to 100 support samples."
        )
    transform = get_transforms(support)
    loader = make_dataloader(args.root, args.support, transform=transform)
    x, y = next(iter(loader))
    model = PrototypicalNetworks_DANN(proto=ckp["extra_info"]["proto"])
    load_backbone(model, ckp)
    model.proto = model.proto.to(device)
    best_epoch, best_loss, best_model = train_dann(model, x, y, num_fs, device, args)
    observed = sorted(torch.unique(y).cpu().tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_model,
            "extra_info": {
                "proto": model.proto.detach().cpu(),
                "C_P": observed,
                "C_unseen": [c for c in range(10) if c not in observed],
            },
        },
        args.out,
    )
    print(f"Best epoch {best_epoch}, validation loss {best_loss:.6f}. Saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max_epoch", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--tgt_cov_shrink", type=float, default=0.4)
    main(parser.parse_args())
