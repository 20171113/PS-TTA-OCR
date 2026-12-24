import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F
from torchvision import models


class PrototypicalNetworks(nn.Module):
    def __init__(self, backbone=None, proto=None):
        super().__init__()
        if backbone:
            self.backbone = backbone
        else:
            resnet_pt = models.resnet18(weights=None)
            resnet_pt.fc = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512))
            self.backbone = resnet_pt
        self.proto = proto

    def forward(self, images):
        proto = self.proto

        z = F.normalize(self.backbone.forward(images))
        dists = self.euclidean_distance(z, proto)
        return -dists

    def euclidean_distance(self, x, y):
        n = x.shape[0]
        m = y.shape[0]
        d = x.shape[1]
        assert d == y.shape[1]

        x = x.unsqueeze(1).expand(n, m, d)
        y = y.unsqueeze(0).expand(n, m, d)

        return torch.pow(x - y, 2).sum(2)


class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha

        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha

        return output, None


class PrototypicalNetworks_DANN(PrototypicalNetworks):
    def __init__(self, backbone=None, proto=None):
        super().__init__(backbone, proto)
        self.dclassifier = nn.Sequential(
            nn.Linear(512, 64), nn.BatchNorm1d(64), nn.ReLU(True), nn.Linear(64, 1)
        )

    def forward_dann(self, images, perturbs):
        proto = self.proto

        z = F.normalize(self.backbone.forward(images))
        dists = self.euclidean_distance(z, proto)

        feature = torch.cat((z, perturbs), dim=0)
        reverse_feature = ReverseLayerF.apply(feature, 1)
        domain_output = self.dclassifier(reverse_feature)

        return -dists, domain_output.squeeze()


def load_backbone(model, checkpoint):
    missing, _ = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if any(key.startswith("backbone.") for key in missing):
        raise ValueError(f"Incomplete backbone checkpoint: {missing}")
