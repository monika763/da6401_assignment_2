
import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder


class VGG11Localizer(nn.Module):
    def __init__(self, in_channels: int = 3, dropout_p: float = 0.5):
        super().__init__()

        backbone = VGG11Encoder(num_classes=37, dropout_p=dropout_p)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        reg_layers = [
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),

            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),

            nn.Linear(256, 4),
            nn.ReLU(inplace=True),
        ]

        self.regressor = nn.Sequential(*reg_layers)

    def load_pretrained_backbone(self, classifier_path: str, freeze: bool = False):
        state_dict = torch.load(classifier_path, map_location="cpu")

        feature_weights = {
            key.replace("features.", ""): value
            for key, value in state_dict.items()
            if key.startswith("features.")
        }

        self.features.load_state_dict(feature_weights)

        if freeze:
            for param in self.features.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        pooled = self.avgpool(feats)
        boxes = self.regressor(pooled)
        return boxes
