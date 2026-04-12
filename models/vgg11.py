
import torch
import torch.nn as nn
from models.layers import CustomDropout


class VGG11Encoder(nn.Module):
    def __init__(self, num_classes=37, dropout_p=0.5, use_batchnorm=True):
        super().__init__()

        def conv_block(in_ch, out_ch):
            layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.features = nn.Sequential(
            *conv_block(3, 64),
            nn.MaxPool2d(2, 2),
            *conv_block(64, 128),
            nn.MaxPool2d(2, 2),
            *conv_block(128, 256),
            *conv_block(256, 256),
            nn.MaxPool2d(2, 2),
            *conv_block(256, 512),
            *conv_block(512, 512),
            nn.MaxPool2d(2, 2),
            *conv_block(512, 512),
            *conv_block(512, 512),
            nn.MaxPool2d(2, 2),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
