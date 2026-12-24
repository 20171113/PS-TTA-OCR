"""DuRAT. Adaptation loop based on EATA (ICML 2022) and Tent (ICLR 2021)."""

import types

import torch
from torch import nn


def _modified_bn_forward(self, input):
    return nn.functional.batch_norm(
        input, None, None, self.weight, self.bias, True, 0.0, self.eps
    )


def configure_model(model):
    """Use current minibatch statistics and train all convolutional stages and BN affine terms."""
    model.train()
    model.requires_grad_(False)

    blocks = [
        model.backbone.conv1,
        model.backbone.layer1,
        model.backbone.layer2,
        model.backbone.layer3,
        model.backbone.layer4,
    ]

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.forward = types.MethodType(_modified_bn_forward, m)
            if m.weight is not None:
                m.weight.requires_grad = True
            if m.bias is not None:
                m.bias.requires_grad = True

    for block in blocks:
        for p in block.parameters():
            p.requires_grad = True
    return model


class DuRAT(nn.Module):
    def __init__(self, model, optimizer, steps=5, e_margin=2.2, plpd_threshold=0.4):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.e_margin = e_margin
        self.plpd_threshold = plpd_threshold
        assert steps > 0

    def forward(self, x):
        for _ in range(self.steps):
            outputs = forward_and_adapt(
                x, self.model, self.optimizer, self.e_margin, self.plpd_threshold
            )
        return outputs


def softmax_entropy_(output):
    p = output.softmax(dim=-1).mean(dim=0).clamp(min=1e-12)
    return -(p * torch.log(p)).sum(1)


@torch.enable_grad()
def forward_and_adapt(x, model, optimizer, e_margin, plpd_threshold):
    # The final view is used only for the consistency score.
    outs = []
    for i in range(len(x) - 1):
        outs.append(model(x[i]))
    outs = torch.stack(outs)

    entropys = softmax_entropy_(outs)
    outs0_all = outs[0]
    filter_ids = torch.where(entropys < e_margin)[0]
    if len(filter_ids) <= 1:
        return outs0_all
    sel_outs0 = outs0_all[filter_ids]
    sel_cls = sel_outs0.argmax(dim=1)
    with torch.no_grad():
        outputs_prime = model(x[-1][filter_ids])
        prob_outputs = sel_outs0.softmax(dim=-1).clamp(min=1e-12)
        prob_outputs_prime = outputs_prime.softmax(dim=-1).clamp(min=1e-12)

    p0 = torch.gather(prob_outputs, dim=1, index=sel_cls.view(-1, 1)).squeeze()
    p_prime = torch.gather(
        prob_outputs_prime, dim=1, index=sel_cls.view(-1, 1)
    ).squeeze()
    plpd = p0 - p_prime

    filter_ids2 = torch.where(plpd > plpd_threshold)[0]
    num_filter2 = len(filter_ids2)

    if num_filter2 <= 1:
        return outs0_all
    final_ids = filter_ids[filter_ids2]
    final_entropys = entropys[final_ids]
    final_plpd = plpd[filter_ids2]
    coeff = 1 / torch.exp(final_entropys.clone().detach() - e_margin)
    coeff = coeff + (1 / torch.exp(-1.0 * final_plpd.clone().detach()))
    loss = (final_entropys * coeff).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return model(x[0])
