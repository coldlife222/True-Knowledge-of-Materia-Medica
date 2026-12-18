"""模型：MobileNetV3-Large / ResNet18 / ShuffleNetV2 统一封装，返回 logits 与特征嵌入。"""
import torch.nn as nn
from torchvision import models


class HerbClassifier(nn.Module):
    def __init__(self, arch="mbv3_large", num_classes=13, pretrained=True):
        super().__init__()
        self.arch = arch
        if arch == "mbv3_large":
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            m = models.mobilenet_v3_large(weights=weights)
            self.embed_dim = m.classifier[0].in_features  # 576
            self.features = m.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            last_in = m.classifier[3].in_features
            self.head = nn.Sequential(
                m.classifier[0], m.classifier[1], m.classifier[2],
                nn.Linear(last_in, num_classes),
            )
        elif arch == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.resnet18(weights=weights)
            self.embed_dim = m.fc.in_features  # 512
            self.features = nn.Sequential(
                m.conv1, m.bn1, m.relu, m.maxpool,
                m.layer1, m.layer2, m.layer3, m.layer4,
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(self.embed_dim, num_classes)
        elif arch == "shufflenet_v2":
            weights = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.shufflenet_v2_x1_0(weights=weights)
            self.embed_dim = m.fc.in_features  # 1024
            self.features = nn.Sequential(m.conv1, m.maxpool, m.stage2, m.stage3, m.stage4, m.conv5)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(self.embed_dim, num_classes)
        else:
            raise ValueError(f"unknown arch: {arch}")

    def forward(self, x, return_embedding=False):
        f = self.features(x)
        f = self.pool(f).flatten(1)
        logits = self.head(f)
        if return_embedding:
            return logits, f
        return logits


def build_model(arch, num_classes, pretrained=True):
    return HerbClassifier(arch, num_classes, pretrained)


def set_backbone_frozen(model, frozen=True):
    """冻结除分类头以外的参数（用于快速热身）。"""
    params = list(model.features.parameters())
    if model.arch == "mbv3_large":
        params += list(model.head[:1].parameters())
    for p in params:
        p.requires_grad = not frozen