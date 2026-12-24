from copy import deepcopy

import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F


def estimate_target_cov(model, x, y, device, shrink=0.4):
    """Factor the shared covariance of centered target-to-prototype residuals."""
    model.eval()
    with torch.no_grad():
        z = F.normalize(model.backbone.forward(x.to(device)), dim=1)
        proto = model.proto.to(device)
        r = z - proto[y.to(device)]
        r = r - r.mean(dim=0, keepdim=True)
        N, D = r.shape
        sigma_raw = (r.t() @ r) / max(N - 1, 1)
        tr = torch.diagonal(sigma_raw).sum()
        sigma_iso = tr / D
        I = torch.eye(D, device=device, dtype=sigma_raw.dtype)
        sigma_t = (1.0 - shrink) * sigma_raw + shrink * sigma_iso * I
        sigma_t = sigma_t + 1e-6 * I
        try:
            L = torch.linalg.cholesky(sigma_t)
        except RuntimeError:
            eigvals, eigvecs = torch.linalg.eigh(sigma_t)
            eigvals = torch.clamp(eigvals, min=1e-8)
            L = eigvecs * eigvals.sqrt().unsqueeze(0)
    model.train()
    return L.detach()


def sample_anisotropic_noise(shape, L, device):
    D = L.shape[0]
    assert shape[-1] == D, f"last dim of shape ({shape[-1]}) must equal D ({D})"
    xi = torch.randn(shape, device=device, dtype=L.dtype)
    eps = xi @ L.t()
    return eps


def train_dann(model, x, y, num_fs, device, args):
    criterion1 = nn.CrossEntropyLoss()
    criterion2 = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters())

    best_loss = 10000

    epochs = args.max_epoch
    patience = args.patience
    model = model.to(device)

    num_fs_class = int(num_fs / 10)
    for epoch in range(1, epochs + 1):
        indices = np.arange(num_fs)
        np.random.shuffle(indices)
        split_idx = int(num_fs * 0.8)
        train_idx, valid_idx = indices[:split_idx], indices[split_idx:]
        x_train, y_train = x[train_idx].to(device), y[train_idx].to(device)
        x_valid, y_valid = x[valid_idx].to(device), y[valid_idx].to(device)

        d_train = torch.cat(
            (torch.zeros(int(num_fs * 0.8)), torch.ones(num_fs_class * 10)), dim=0
        ).to(device)
        d_valid = torch.cat(
            (torch.zeros(num_fs - int(num_fs * 0.8)), torch.ones(10)), dim=0
        ).to(device)

        L_cov = estimate_target_cov(model, x, y, device, shrink=args.tgt_cov_shrink)
        model.train()
        D = model.proto.shape[1]
        noise_train = sample_anisotropic_noise((num_fs_class, 10, D), L_cov, device)
        perturbs = model.proto + noise_train
        perturbs = F.normalize(perturbs, dim=2)
        perturbs = perturbs.view(-1, model.proto.shape[1])

        optimizer.zero_grad()
        outputs, domain_output = model.forward_dann(x_train, perturbs)
        c_loss = criterion1(outputs, y_train)
        d_loss = criterion2(domain_output, d_train)
        loss = c_loss + d_loss

        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            noise_valid = sample_anisotropic_noise((10, D), L_cov, device)
            perturbs = model.proto + noise_valid
            perturbs = F.normalize(perturbs, dim=1)

            outputs, domain_output = model.forward_dann(x_valid, perturbs)
            c_loss = criterion1(outputs, y_valid)
            d_loss = criterion2(domain_output, d_valid)
            loss = c_loss + d_loss
            epoch_loss = loss.item()
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model = deepcopy(model.state_dict())
            best_epoch = epoch

        if epoch - best_epoch > patience:
            break
    return best_epoch, best_loss, best_model
