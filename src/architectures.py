"""
Model architectures for the DR Screening System.

All architectures are reconstructed from checkpoint state_dict inspection.
Each model verified with 0 missing / 0 unexpected keys against actual checkpoints.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


# ─────────────────────────────────────────────────────────────
# 1. DR GRADING — EfficientNet-B0 (torchvision), 5 classes
#    state_dict: features.0–8, classifier.1 (Linear 1280→5)
# ─────────────────────────────────────────────────────────────
def build_grading_model(num_classes: int = 5):
    model = tv_models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, num_classes)
    return model


# ─────────────────────────────────────────────────────────────
# 2. QUALITY — ResNet18 (torchvision), 3 classes
#    state_dict: conv1, bn1, layer1–4, fc (Linear 512→3)
# ─────────────────────────────────────────────────────────────
def build_quality_model(num_classes: int = 3):
    model = tv_models.resnet18(weights=None)
    model.fc = nn.Linear(512, num_classes)
    return model


# ─────────────────────────────────────────────────────────────
# 3. LIGHTWEIGHT DEPTHWISE-SEPARABLE U-Net
#    Lesion model:  channels = (24, 48, 96, 192), out=4
#    Vessel model:  channels = (16, 32, 64, 128), out=1
# ─────────────────────────────────────────────────────────────

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, stride=stride,
                                   padding=padding, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.pointwise(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        return x


class DoubleConvDW(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_ch, out_ch)
        self.conv2 = DepthwiseSeparableConv(out_ch, out_ch)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class LightweightUNet(nn.Module):
    """
    Custom depthwise-separable U-Net with parameterizable channel widths.
    
    Lesion model checkpoint (best_lesion_model.pth):
        channels = (24, 48, 96, 192), out_classes = 4
    Vessel model checkpoint (best_vessel_model.pth):
        channels = (16, 32, 64, 128), out_classes = 1
    """
    def __init__(self, in_channels: int = 3, out_classes: int = 1,
                 channels: tuple = (16, 32, 64, 128)):
        super().__init__()
        c1, c2, c3, c4 = channels

        # Encoder
        self.enc1 = DoubleConvDW(in_channels, c1)
        self.enc2 = DoubleConvDW(c1, c2)
        self.enc3 = DoubleConvDW(c2, c3)
        self.bottleneck = DoubleConvDW(c3, c4)

        # Decoder
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConvDW(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConvDW(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConvDW(c1 * 2, c1)

        self.out_conv = nn.Conv2d(c1, out_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out_conv(d1)


# ─────────────────────────────────────────────────────────────
# 4. LOCALIZATION — Lightweight custom CNN
#    stem(3→16) → block1(16→32) → block2(32→64) →
#    block3(64→128) → block4(128→128) → GAP → head(128→256→4)
# ─────────────────────────────────────────────────────────────

class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                                   groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.pointwise(x)
        x = self.bn2(x)
        x = F.relu(x, inplace=True)
        return x


class LightweightLocalizationNet(nn.Module):
    def __init__(self, num_outputs: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.block1 = DepthwiseSeparableBlock(16, 32)
        self.block2 = DepthwiseSeparableBlock(32, 64)
        self.block3 = DepthwiseSeparableBlock(64, 128)
        self.block4 = DepthwiseSeparableBlock(128, 128)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = self.head(x)
        return torch.sigmoid(x)


# ─────────────────────────────────────────────────────────────
# 5. LOCALIZATION — ResNet18 backbone variant
#    backbone = ResNet18, head = Linear(512→256)→ReLU→Dropout→Linear(256→4)
# ─────────────────────────────────────────────────────────────

def build_resnet18_localizer(num_outputs: int = 4):
    class ResNet18Loc(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = tv_models.resnet18(weights=None)
            self.backbone.fc = nn.Identity()
            self.head = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, num_outputs),
            )

        def forward(self, x):
            x = self.backbone(x)
            x = self.head(x)
            return torch.sigmoid(x)

    return ResNet18Loc()
