
import os
import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder
from models.layers import CustomDropout

#ids
CLASSIFIER_DRIVE_ID='1boUvfU2L1vHK03qgjIBH0gdmcW_zz6Vy'
LOCALIZER_DRIVE_ID='1UrToKuThXbHgR0SJjgr55izqFeLZ3Nef'
UNET_DRIVE_ID='1VQHyTUT-MSaythg4sa0Yfs6tO83jfpci'

class MultiTaskPerceptionModel(nn.Module):
    def __init__(
        self,
        num_breeds: int = 37,
        seg_classes: int = 3,
        in_channels: int = 3,
        classifier_path: str = "classifier.pth",
        localizer_path: str = "localizer.pth",
        unet_path: str = "unet.pth"
    ):
        super().__init__()

        backbone = VGG11Encoder(num_classes=num_breeds)
        feature_layers = list(backbone.features.children())

        self.features = backbone.features
        self.avgpool = backbone.avgpool

        self.enc1 = nn.Sequential(*feature_layers[0:3])
        self.enc2 = nn.Sequential(*feature_layers[4:7])
        self.enc3 = nn.Sequential(*feature_layers[8:14])
        self.enc4 = nn.Sequential(*feature_layers[15:21])
        self.enc5 = nn.Sequential(*feature_layers[22:28])
        self.pool = nn.MaxPool2d(2)

        self.cls_head = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(0.5),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(0.5),
            nn.Linear(4096, num_breeds),
        )

        self.loc_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 4),
            nn.ReLU(inplace=True),
        )

        self.up5 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec5 = nn.Sequential(
            nn.Conv2d(768, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.up4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec4 = nn.Sequential(
            nn.Conv2d(384, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(192, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(96, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.seg_final = nn.Conv2d(32, seg_classes, 1)

        if os.path.exists(classifier_path):
            self._load_backbone(classifier_path)
            self._load_cls_head(classifier_path)

        if os.path.exists(localizer_path):
            self._load_loc_head(localizer_path)

        if os.path.exists(unet_path):
            self._load_seg_decoder(unet_path)

    def _load_backbone(self, path):
        weights = torch.load(path, map_location="cpu")
        feature_weights = {
            k.replace("features.", ""): v
            for k, v in weights.items()
            if k.startswith("features.")
        }
        self.features.load_state_dict(feature_weights)

    def _load_cls_head(self, path):
        weights = torch.load(path, map_location="cpu")
        cls_weights = {
            k.replace("classifier.", ""): v
            for k, v in weights.items()
            if k.startswith("classifier.")
        }
        self.cls_head.load_state_dict(cls_weights)

    def _load_loc_head(self, path):
        weights = torch.load(path, map_location="cpu")
        loc_weights = {
            k.replace("regressor.", ""): v
            for k, v in weights.items()
            if k.startswith("regressor.")
        }
        self.loc_head.load_state_dict(loc_weights)

    def _load_seg_decoder(self, path):
        weights = torch.load(path, map_location="cpu")
        self.load_state_dict(weights, strict=False)

    def forward(self, x: torch.Tensor):
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        skip4 = self.enc4(self.pool(skip3))
        bottleneck = self.enc5(self.pool(skip4))

        pooled = self.avgpool(bottleneck)
        flat_features = torch.flatten(pooled, start_dim=1)

        cls_logits = self.cls_head(flat_features)
        bbox_pred = self.loc_head(pooled)

        up = self.dec5(torch.cat([self.up5(bottleneck), skip4], dim=1))
        up = self.dec4(torch.cat([self.up4(up), skip3], dim=1))
        up = self.dec3(torch.cat([self.up3(up), skip2], dim=1))
        up = self.dec2(torch.cat([self.up2(up), skip1], dim=1))
        seg_logits = self.seg_final(up)

        return {
            "classification": cls_logits,
            "localization": bbox_pred,
            "segmentation": seg_logits,
        }
