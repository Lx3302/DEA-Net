import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19
from torchvision.transforms import Normalize


class FeatureCRLoss(nn.Module):
    def __init__(self, vgg_layer_indices=None, weights=None):
        super(FeatureCRLoss, self).__init__()
        if vgg_layer_indices is None:
            vgg_layer_indices = [3, 8, 15, 22, 29]  # relu1_2, relu2_2, relu3_4, relu4_4, relu5_4
        if weights is None:
            weights = [1/32, 1/16, 1/8, 1/4, 1.0]
        
        self.vgg_layer_indices = vgg_layer_indices
        self.weights = weights
        
        # 初始化 VGG-19，但不立即加载，等到第一次 forward 时再加载到正确设备
        self.vgg = None
        self.vgg_features = None
        self.normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    def _init_vgg(self, device):
        if self.vgg is None:
            # 加载预训练 VGG-19
            try:
                self.vgg = vgg19(weights='IMAGENET1K_V1')
            except:
                # 兼容旧版本 torchvision
                self.vgg = vgg19(pretrained=True)
            self.vgg_features = nn.Sequential(*list(self.vgg.features.children()))
            # 冻结参数
            for param in self.vgg_features.parameters():
                param.requires_grad = False
            # 移动到指定设备
            self.vgg_features = self.vgg_features.to(device)
            # 设置评估模式
            self.vgg_features.eval()
    
    def forward(self, hazy_img, clear_img, feature_image):
        device = hazy_img.device
        self._init_vgg(device)
        
        # 归一化输入
        hazy_norm = self.normalize(hazy_img)
        clear_norm = self.normalize(clear_img)
        feature_norm = self.normalize(feature_image)
        
        # 提取特征
        feat_hazy = self._extract_features(hazy_norm)
        feat_clear = self._extract_features(clear_norm)
        feat_feature = self._extract_features(feature_norm)
        
        # 计算对比损失
        total_loss = 0.0
        for i in range(len(self.vgg_layer_indices)):
            pos_dist = F.l1_loss(feat_clear[i], feat_feature[i])
            neg_dist = F.l1_loss(feat_hazy[i], feat_feature[i])
            layer_loss = pos_dist / (neg_dist + 1e-7)
            total_loss += self.weights[i] * layer_loss
        
        return total_loss
    
    def _extract_features(self, x):
        features = []
        for i, layer in enumerate(self.vgg_features):
            x = layer(x)
            if i in self.vgg_layer_indices:
                features.append(x)
        return features
