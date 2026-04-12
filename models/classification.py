
import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder


class VGG11Classifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 37,
        in_channels: int = 3,
        dropout_p: float = 0.5
    ):
        super().__init__()

        backbone = VGG11Encoder(
            num_classes=num_classes,
            dropout_p=dropout_p
        )

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = backbone.classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        pooled = self.avgpool(feats)
        flattened = torch.flatten(pooled, start_dim=1)
        logits = self.classifier(flattened)
        return logits
