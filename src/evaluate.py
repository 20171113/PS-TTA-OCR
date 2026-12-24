"""Evaluate continual DuRAT adaptation on a shuffled digit stream."""

import argparse

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from module.dataloader import (
    DigitData_TTAug_v2,
    get_transforms,
    make_dataloader,
    make_views,
)
from module.durat import DuRAT, configure_model
from module.model import PrototypicalNetworks, load_backbone
from module.utils import common_args, set_seed


def test_TTA(data_loader, adapt_model, device):
    preds, targets = [], []
    for data, target in data_loader:
        data = torch.stack(data).to(device)
        output = adapt_model(data)
        pred = torch.max(output.detach(), dim=1)[1]
        preds.extend(pred.cpu().numpy())
        targets.extend(target.numpy())
    print(f"Acc: {100 * accuracy_score(targets, preds):.2f}%")
    print("F1 : {:.2f}%".format(100 * f1_score(targets, preds, average="macro")))
    return preds, targets


def main(args):
    set_seed(args.seed)
    device = torch.device(args.gpu_num)
    ckp = torch.load(args.ckp, map_location="cpu")
    transform = get_transforms(make_dataloader(args.root, args.support))
    model = PrototypicalNetworks(proto=ckp["extra_info"]["proto"])
    load_backbone(model, ckp)
    dataset = DigitData_TTAug_v2(args.root, args.test, make_views(transform))
    if args.bsz < 2 or len(dataset) % args.bsz == 1:
        raise ValueError(
            "Batch normalization requires at least two samples in every minibatch."
        )
    model.proto = model.proto.to(device)
    model = configure_model(model).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    model.eval()
    adapt_model = DuRAT(
        model,
        optimizer,
        steps=args.n_steps,
        e_margin=args.e_margin,
        plpd_threshold=args.plpd_threshold,
    )
    data_loader = DataLoader(dataset, batch_size=args.bsz, shuffle=True)
    return test_TTA(data_loader, adapt_model, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--test", required=True, help="Test CSV")
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--bsz", type=int, default=64)
    parser.add_argument("--n_steps", type=int, default=5)
    parser.add_argument("--e_margin", type=float, default=2.2)
    parser.add_argument("--plpd_threshold", type=float, default=0.4)
    main(parser.parse_args())
