#!/usr/bin/env python
# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np

# 尝试导入SSIM，如果失败则使用简化版本
try:

    import pytorch_msssim

    try:
        ssim_func = pytorch_msssim.ssim
    except:

        ssim_func = pytorch_msssim.msssim
    HAS_SSIM = True
except ImportError:
    try:

        from pytorch_ssim import ssim as ssim_func
        HAS_SSIM = True
    except ImportError:
        HAS_SSIM = False
        print("⚠️  警告: 未找到pytorch_msssim或pytorch_ssim，将使用简化SSIM计算")


class Gradient_Net_iqa(nn.Module):
    """梯度计算网络（用于自适应权重）"""
    def __init__(self, in_channel=1, out_channel=1):
        super(Gradient_Net_iqa, self).__init__()
        kernel_x = [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]
        kernel_x = torch.FloatTensor(kernel_x).unsqueeze(0).unsqueeze(0)
        kernel_x = kernel_x.expand(1, 1, 3, 3)
        
        kernel_y = [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]
        kernel_y = torch.FloatTensor(kernel_y).unsqueeze(0).unsqueeze(0)
        kernel_y = kernel_y.expand(1, 1, 3, 3)
        
        self.weight_x = nn.Parameter(data=kernel_x, requires_grad=False)
        self.weight_y = nn.Parameter(data=kernel_y, requires_grad=False)
    
    def forward(self, x):
        grad_x = F.conv2d(x, self.weight_x, stride=1, padding=1)
        grad_y = F.conv2d(x, self.weight_y, stride=1, padding=1)
        gradient = torch.abs(grad_x) + torch.abs(grad_y)
        return gradient + 0.00001


class Sobelxy(nn.Module):
    """Sobel梯度算子（用于纹理损失）"""
    def __init__(self):
        super().__init__()
        kernelx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        kernely = torch.tensor([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('weightx', kernelx)
        self.register_buffer('weighty', kernely)

    def forward(self, x):
        sobelx = F.conv2d(x, self.weightx, padding=1)
        sobely = F.conv2d(x, self.weighty, padding=1)
        return torch.abs(sobelx) + torch.abs(sobely)


class TextureLoss(nn.Module):
    """纹理损失（Sobel梯度 + TV）"""
    def __init__(self):
        super().__init__()
        self.sobel = Sobelxy()

    def forward(self, fused, src1, src2):
        fused = torch.clamp(fused, 0.0, 1.0)
        src1 = torch.clamp(src1, 0.0, 1.0)
        src2 = torch.clamp(src2, 0.0, 1.0)

        fused_grad = self.sobel(fused)
        grad_target = torch.max(self.sobel(src1), self.sobel(src2))
        grad_loss = F.l1_loss(fused_grad, grad_target)

        tv_loss = (
            torch.mean(torch.abs(fused[:, :, :, :-1] - fused[:, :, :, 1:])) +
            torch.mean(torch.abs(fused[:, :, :-1, :] - fused[:, :, 1:, :]))
        )
        return grad_loss, tv_loss


# ========== 原始实现：信息熵（EN）- 已替换为VIF，保留供对比 ==========
def calculate_entropy_original(x):

    batch_size = x.shape[0]
    entropies = np.zeros(shape=(batch_size))
    grey_level = 256
    counter = np.zeros(shape=(grey_level, 1))
    
    for i in range(batch_size):
        # 将图像转换为0-255范围
        if x[i, 0, :, :].max() <= 1.0:
            input_uint8 = (x[i, 0, :, :] * 255.0).cpu().detach().numpy().astype(np.uint8)
        else:
            input_uint8 = x[i, 0, :, :].cpu().detach().numpy().astype(np.uint8)
        
        W = x.shape[2]
        H = x.shape[3]
        counter.fill(0)
        for m in range(W):
            for n in range(H):
                indexx = input_uint8[m, n]
                counter[indexx] = counter[indexx] + 1
        
        total = np.sum(counter)
        p = counter / (total + 1e-10)
        for k in range(grey_level):
            if p[k] != 0:
                entropies[i] = entropies[i] - p[k] * np.log2(p[k])
        
        entropies[i] += 0.0001
    
    return torch.from_numpy(entropies).float().to(x.device)


def calculate_average_gradient(x, grad_model):

    with torch.no_grad():
        grad = grad_model(x)
        ag_values = grad.mean(dim=(1, 2, 3))  # 平均梯度
    return ag_values


def calculate_vif(x):

    batch_size = x.shape[0]
    vif_values = torch.zeros(batch_size, device=x.device)
    
    for i in range(batch_size):
        img = x[i, 0, :, :]  # (H, W)
        
        # 确保在[0,1]范围
        img = torch.clamp(img, 0.0, 1.0)
        

        scales = [1, 2, 4]  # 3个尺度
        vif_components = []
        
        for scale in scales:
            # 下采样
            if scale > 1:
                h, w = img.shape
                h_new, w_new = h // scale, w // scale
                if h_new > 0 and w_new > 0:
                    img_scaled = F.interpolate(
                        img.unsqueeze(0).unsqueeze(0),
                        size=(h_new, w_new),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze()
                else:
                    img_scaled = img
            else:
                img_scaled = img
            
            # 计算该尺度的方差（信息量）
            variance = torch.var(img_scaled)
            vif_components.append(variance)
        
        # VIF值：多尺度方差的加权平均（使用对数尺度，模拟VIF的对数特性）
        vif_components = torch.stack(vif_components)
        # 使用对数变换，模拟VIF的信息量计算
        vif_value = torch.mean(torch.log(1.0 + vif_components))
        vif_values[i] = vif_value
    
    return vif_values


def calculate_spatial_frequency(x):

    batch_size = x.shape[0]
    sf_values = torch.zeros(batch_size, device=x.device)
    
    for i in range(batch_size):
        img = x[i, 0, :, :]  # (H, W)
        
        # 确保在[0,1]范围
        img = torch.clamp(img, 0.0, 1.0)
        
        # 计算行频率（RF）：水平方向的差分
        # diff along columns (axis=1): I(i,j) - I(i,j-1)
        diff_col = img[:, 1:] - img[:, :-1]  # (H, W-1)
        rf = torch.sqrt(torch.mean(diff_col ** 2))
        
        # 计算列频率（CF）：垂直方向的差分
        # diff along rows (axis=0): I(i,j) - I(i-1,j)
        diff_row = img[1:, :] - img[:-1, :]  # (H-1, W)
        cf = torch.sqrt(torch.mean(diff_row ** 2))
        
        # 计算空间频率
        sf = torch.sqrt(rf ** 2 + cf ** 2)
        sf_values[i] = sf
    
    return sf_values


def measure_info(x, grad_model):

    with torch.no_grad():
        # 计算空间频率（SF）替代平均梯度（AG）
        sf_values = calculate_spatial_frequency(x)
        
        # 恢复到信息熵（EN），与1126 Baseline一致
        en_values = calculate_entropy_original(x)
        
        return sf_values, en_values


def compute_adaptive_weights(x1, x2, c1=0.5, c2=0.5):

    grad_model = Gradient_Net_iqa().to(x1.device)  # 保留以兼容接口，不再使用
    
    # 计算空间频率（SF）和信息熵（EN）
    sf1, en1 = measure_info(x1, grad_model)
    sf2, en2 = measure_info(x2, grad_model)
    

    sf1 = torch.nan_to_num(sf1, nan=0.1, posinf=1.0, neginf=0.1)
    sf2 = torch.nan_to_num(sf2, nan=0.1, posinf=1.0, neginf=0.1)
    en1 = torch.nan_to_num(en1, nan=1.0, posinf=5.0, neginf=1.0)
    en2 = torch.nan_to_num(en2, nan=1.0, posinf=5.0, neginf=1.0)
    
    # 确保最小值，避免除零
    sf1 = torch.clamp(sf1, min=1e-6, max=10.0)
    sf2 = torch.clamp(sf2, min=1e-6, max=10.0)
    en1 = torch.clamp(en1, min=1e-6, max=10.0)
    en2 = torch.clamp(en2, min=1e-6, max=10.0)
    
    output = []
    with torch.no_grad():
        m = nn.Softmax(dim=0)
        

        sum_sf = sf1 + sf2
        sum_sf = torch.clamp(sum_sf, min=1e-6, max=20.0)
        

        epsilon = 1e-6
        c1_safe = max(float(c1), epsilon)
        e_sf_1 = (sf1 + c1_safe) / (sum_sf + 2 * c1_safe + epsilon)
        e_sf_2 = (sf2 + c1_safe) / (sum_sf + 2 * c1_safe + epsilon)
        

        e_sf_1 = torch.clamp(e_sf_1, min=0.01, max=0.99)
        e_sf_2 = torch.clamp(e_sf_2, min=0.01, max=0.99)
        
        e_sf = torch.stack((e_sf_1, e_sf_2), 0)
        sf_weights = m(e_sf)  # (2, batch_size)

        if torch.isnan(sf_weights).any():

            batch_size = x1.shape[0]
            sf_weights = torch.ones(2, batch_size, device=x1.device) * 0.5

        sum_entropy = en1 + en2
        sum_entropy = torch.clamp(sum_entropy, min=1e-6, max=20.0)
        

        epsilon = 1e-6
        c2_safe = max(float(c2), epsilon)
        e_entropy_1 = (en1 + c2_safe) / (sum_entropy + 2 * c2_safe + epsilon)
        e_entropy_2 = (en2 + c2_safe) / (sum_entropy + 2 * c2_safe + epsilon)
        

        e_entropy_1 = torch.clamp(e_entropy_1, min=0.01, max=0.99)
        e_entropy_2 = torch.clamp(e_entropy_2, min=0.01, max=0.99)
        
        e_entropy = torch.stack((e_entropy_1, e_entropy_2), 0)
        en_weights = m(e_entropy)  # (2, batch_size)
        

        if torch.isnan(en_weights).any():

            batch_size = x1.shape[0]
            en_weights = torch.ones(2, batch_size, device=x1.device) * 0.5
        
        output.append(sf_weights)
        output.append(en_weights)
    
    return output


class Vgg19(nn.Module):

    def __init__(self, requires_grad=False):
        super(Vgg19, self).__init__()

        try:

            try:
                vgg_model = models.vgg19(weights='IMAGENET1K_V1')
            except:
                try:
                    vgg_model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
                except:

                    vgg_model = models.vgg19(pretrained=True)
        except Exception as e:

            print(f"⚠️  警告: 无法加载VGG19预训练权重 ({e})，使用随机初始化")
            vgg_model = models.vgg19(pretrained=False)
        
        pretrain_dict = vgg_model.state_dict()
        

        layer1 = pretrain_dict['features.0.weight']
        new = torch.zeros(64, 1, 3, 3)
        for i, output_channel in enumerate(layer1):
            # RGB转灰度: Grey = 0.299R + 0.587G + 0.114B
            new[i] = 0.299 * output_channel[0] + 0.587 * output_channel[1] + 0.114 * output_channel[2]
        
        pretrain_dict['features.0.weight'] = new
        vgg_model.features[0] = nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        vgg_model.load_state_dict(pretrain_dict)
        vgg_pretrained_features = vgg_model.features
        
        # 提取5个层级的特征
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()
        
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False
    
    def forward(self, x):
        h_relu1 = self.slice1(x)
        h_relu2 = self.slice2(h_relu1)
        h_relu3 = self.slice3(h_relu2)
        h_relu4 = self.slice4(h_relu3)
        h_relu5 = self.slice5(h_relu4)
        return [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]


class PerceptualLoss(nn.Module):

    def __init__(self):
        super(PerceptualLoss, self).__init__()
        self.vgg = Vgg19(requires_grad=False)
        self.criterion = nn.L1Loss()
        self.weights = [1.0/32, 1.0/16, 1.0/8, 1.0/4, 1.0]
    
    def forward(self, x, y):
        x_vgg = self.vgg(x)
        y_vgg = self.vgg(y)
        loss = 0
        for i in range(len(x_vgg)):
            loss += self.weights[i] * self.criterion(x_vgg[i], y_vgg[i].detach())
        return loss


class ContrastiveFeatureLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.vgg = Vgg19(requires_grad=False)
        self.criterion = nn.L1Loss()
        self.weights = [1.0/32, 1.0/16, 1.0/8, 1.0/4, 1.0]
        self.eps = 1e-6
    
    def forward(self, anchor, positive, negative):
        anchor_feats = self.vgg(anchor)
        positive_feats = self.vgg(positive)
        negative_feats = self.vgg(negative)
        loss = 0.0
        for a_feat, p_feat, n_feat in zip(anchor_feats, positive_feats, negative_feats):
            pos_dist = self.criterion(a_feat, p_feat.detach())
            neg_dist = self.criterion(a_feat, n_feat.detach()) + self.eps
            loss += pos_dist / neg_dist
        return loss


class CASMambaLoss(nn.Module):

    def __init__(
        self,
        use_perceptual=False,
        c1=0.5,
        c2=0.5,
        perceptual_weight=1.0,
        use_texture=False,
        texture_grad_weight=0.0,
        texture_tv_weight=0.0,
        texture_warmup_epochs=0,
        texture_decay_start=0,
        texture_decay_interval=0,
        texture_decay_gamma=1.0,
        weight_smooth_beta=0.0,
        use_contrastive=False,
        ssim_weight=20.0,
        contrastive_weight=0.0,
        mri_weight=1.0,
        use_max_fusion=False,
        use_adaptive_weights=True,
        mse_balance_weight=0.3,
        ssim_balance_weight=2.0,
    ):

        super(CASMambaLoss, self).__init__()
        self.use_perceptual = use_perceptual
        self.c1 = c1
        self.c2 = c2

        self.grad_model = Gradient_Net_iqa()
        self.perceptual_weight = perceptual_weight
        self.use_texture = use_texture
        self.texture_grad_weight_base = texture_grad_weight
        self.texture_tv_weight_base = texture_tv_weight
        self.texture_warmup_epochs = texture_warmup_epochs
        self.texture_loss_module = TextureLoss() if use_texture else None
        self._texture_device = None
        self.texture_decay_start = texture_decay_start
        self.texture_decay_interval = texture_decay_interval
        self.texture_decay_gamma = texture_decay_gamma
        self.weight_smooth_beta = weight_smooth_beta
        self._grad_weight_cache = None
        self._entropy_weight_cache = None
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight
        self.ssim_weight = ssim_weight
        self.mri_weight = mri_weight
        self.use_max_fusion = use_max_fusion
        self.use_adaptive_weights = use_adaptive_weights
        self.mse_balance_weight = mse_balance_weight
        self.ssim_balance_weight = ssim_balance_weight
        
        if use_perceptual:
            self.perceptual_loss = PerceptualLoss()
        else:
            self.perceptual_loss = None
        
        if use_contrastive:
            self.contrastive_loss = ContrastiveFeatureLoss()
        else:
            self.contrastive_loss = None
        
        self.mse_loss = nn.MSELoss()

    def _ensure_texture_module(self, device):
        if not self.use_texture:
            return None
        if self.texture_loss_module is None:
            self.texture_loss_module = TextureLoss()
        if self._texture_device != device:
            self.texture_loss_module = self.texture_loss_module.to(device)
            self._texture_device = device
        return self.texture_loss_module

    def _get_texture_warmup_factor(self, epoch):
        if (not self.use_texture) or (self.texture_warmup_epochs is None) or (self.texture_warmup_epochs <= 0):
            return 1.0
        if epoch is None:
            return 1.0
        return float(max(0.0, min(1.0, (epoch + 1) / float(self.texture_warmup_epochs))))

    def _get_texture_decay_factor(self, epoch):
        if (not self.use_texture) or (self.texture_decay_interval is None) or (self.texture_decay_interval <= 0):
            return 1.0
        if epoch is None:
            return 1.0
        if self.texture_decay_gamma is None or self.texture_decay_gamma <= 0:
            return 1.0
        if self.texture_decay_start is None or self.texture_decay_start <= 0:
            start = 0
        else:
            start = self.texture_decay_start
        if (epoch + 1) < start:
            return 1.0
        steps = (epoch + 1 - start) // self.texture_decay_interval + 1
        return float(self.texture_decay_gamma ** steps)

    def _get_texture_multiplier(self, epoch):
        warmup = self._get_texture_warmup_factor(epoch)
        decay = self._get_texture_decay_factor(epoch)
        return warmup * decay

    def adjust_texture_weights(self, scale_factor):
        """根据skip情况动态调整纹理权重"""
        if not self.use_texture:
            return
        self.texture_grad_weight_base *= scale_factor
        self.texture_tv_weight_base *= scale_factor

    def set_texture_weights(self, grad_weight=None, tv_weight=None):
        if not self.use_texture:
            return
        if grad_weight is not None:
            self.texture_grad_weight_base = grad_weight
        if tv_weight is not None:
            self.texture_tv_weight_base = tv_weight

    def _smooth_weights(self, weights, cache_attr):
        beta = self.weight_smooth_beta
        if beta is None or beta <= 0.0:
            return weights
        cache = getattr(self, cache_attr, None)
        if (cache is None or cache.shape != weights.shape or
                cache.device != weights.device):
            cache = weights.detach()
        else:
            cache = beta * cache + (1 - beta) * weights.detach()
        setattr(self, cache_attr, cache)
        smoothed = beta * cache + (1 - beta) * weights
        return smoothed
    
    def _simple_ssim(self, img1, img2):

        if img1.dim() == 2:
            img1 = img1.unsqueeze(0).unsqueeze(0)
        elif img1.dim() == 3:
            img1 = img1.unsqueeze(0)
        if img2.dim() == 2:
            img2 = img2.unsqueeze(0).unsqueeze(0)
        elif img2.dim() == 3:
            img2 = img2.unsqueeze(0)
        

        img1 = torch.clamp(img1, 0.0, 1.0)
        img2 = torch.clamp(img2, 0.0, 1.0)
        
        mu1 = img1.mean(dim=(2, 3), keepdim=True)
        mu2 = img2.mean(dim=(2, 3), keepdim=True)
        sigma1_sq = ((img1 - mu1) ** 2).mean(dim=(2, 3), keepdim=True)
        sigma2_sq = ((img2 - mu2) ** 2).mean(dim=(2, 3), keepdim=True)
        sigma12 = ((img1 - mu1) * (img2 - mu2)).mean(dim=(2, 3), keepdim=True)
        
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        

        numerator = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
        denominator = (mu1 ** 2 + mu2 ** 2 + c1) * (sigma1_sq + sigma2_sq + c2)
        denominator = torch.clamp(denominator, min=1e-10)  # 避免除零
        
        ssim_map = numerator / denominator
        

        ssim_map = torch.clamp(ssim_map, 0.0, 1.0)
        
        return ssim_map.squeeze()
    
    def forward(self, x1, x2, y, epoch=None):

        x1 = torch.clamp(x1, 0.0, 1.0)
        x2 = torch.clamp(x2, 0.0, 1.0)
        y = torch.clamp(y, 0.0, 1.0)
        
        # 🔍 激进的NaN清理
        x1 = torch.nan_to_num(x1, nan=0.5, posinf=1.0, neginf=0.0)
        x2 = torch.nan_to_num(x2, nan=0.5, posinf=1.0, neginf=0.0)
        y = torch.nan_to_num(y, nan=0.5, posinf=1.0, neginf=0.0)
        
        # 再次确保在有效范围内
        x1 = torch.clamp(x1, 0.0, 1.0)
        x2 = torch.clamp(x2, 0.0, 1.0)
        y = torch.clamp(y, 0.0, 1.0)
        

        if self.use_adaptive_weights:

            weights = compute_adaptive_weights(x1, x2, c1=self.c1, c2=self.c2)
            sf_weights = weights[0]  # (2, batch_size) - 基于空间频率，用于SSIM
            en_weights = weights[1]  # (2, batch_size) - 基于信息熵，用于MSE
            grad_weights = self._smooth_weights(sf_weights, '_grad_weight_cache')
            entropy_weights = self._smooth_weights(en_weights, '_entropy_weight_cache')
        else:

            batch_size = x1.shape[0]
            grad_weights = torch.ones(2, batch_size, device=x1.device) * 0.5
            entropy_weights = torch.ones(2, batch_size, device=x1.device) * 0.5
        

        if torch.isnan(grad_weights).any() or torch.isinf(grad_weights).any():
            if not hasattr(self, '_nan_warning_logged'):
                print("⚠️ grad_weights包含NaN/Inf（后续不再提示）")
                self._nan_warning_logged = True
        if torch.isnan(entropy_weights).any() or torch.isinf(entropy_weights).any():
            if not hasattr(self, '_en_warning_logged'):
                print("⚠️ entropy_weights包含NaN/Inf（后续不再提示）")
                self._en_warning_logged = True
        

        batch_size = x1.shape[0]
        mse_losses = []
        mse_balance_losses = []  # 🔧 用于监控平衡惩罚

        for i in range(batch_size):
            # 确保权重有效
            w1 = entropy_weights[0, i].clamp(0.0, 1.0)
            w2 = entropy_weights[1, i].clamp(0.0, 1.0)

            # 应用MRI权重
            w1_adjusted = self.mri_weight * w1
            w2_adjusted = w2
            weight_sum = w1_adjusted + w2_adjusted
            weight_sum = torch.clamp(weight_sum, min=1e-6)
            w1_final = w1_adjusted / weight_sum
            w2_final = w2_adjusted / weight_sum

            # 计算融合目标
            x1_i = x1[i:i+1] if x1.dim() == 4 else x1[i].unsqueeze(0)
            x2_i = x2[i:i+1] if x2.dim() == 4 else x2[i].unsqueeze(0)
            y_i = y[i:i+1] if y.dim() == 4 else y[i].unsqueeze(0)


            mse_1 = self.mse_loss(y_i, x1_i)
            mse_2 = self.mse_loss(y_i, x2_i)

            mse_i = 0.5 * mse_1 + 0.5 * mse_2
            

            balance_penalty = torch.abs(mse_1 - mse_2)
            mse_i = mse_i + self.mse_balance_weight * balance_penalty

            # 检查是否为NaN
            mse_i_safe = self.mse_loss(y_i, 0.5 * x1_i + 0.5 * x2_i)
            mse_i = torch.where(torch.isnan(mse_i) | torch.isinf(mse_i), mse_i_safe, mse_i)

            mse_losses.append(mse_i)
            

            mse_balance_losses.append(balance_penalty)

        mse_loss = torch.stack(mse_losses).mean()
        mse_balance = torch.stack(mse_balance_losses).mean() if mse_balance_losses else torch.tensor(0.0)
        

        if torch.isnan(mse_loss) or torch.isinf(mse_loss):
            # 如果MSE损失是NaN，使用可微分的替代值（均匀权重融合目标）
            fallback_target = 0.5 * x1 + 0.5 * x2
            fallback_mse = self.mse_loss(y, fallback_target)
            mse_loss = torch.where(torch.isnan(mse_loss) | torch.isinf(mse_loss),
                                   fallback_mse,
                                   mse_loss)
        

        x1_ssim = x1
        x2_ssim = x2
        y_ssim = y
        
        # 确保输入是4D tensor
        if x1_ssim.dim() == 2:
            x1_ssim = x1_ssim.unsqueeze(0).unsqueeze(0)
        elif x1_ssim.dim() == 3:
            x1_ssim = x1_ssim.unsqueeze(0)
        if x2_ssim.dim() == 2:
            x2_ssim = x2_ssim.unsqueeze(0).unsqueeze(0)
        elif x2_ssim.dim() == 3:
            x2_ssim = x2_ssim.unsqueeze(0)
        if y_ssim.dim() == 2:
            y_ssim = y_ssim.unsqueeze(0).unsqueeze(0)
        elif y_ssim.dim() == 3:
            y_ssim = y_ssim.unsqueeze(0)
        
        # 确保输入在有效范围内
        x1_clamped = torch.clamp(x1_ssim, 0.0, 1.0)
        x2_clamped = torch.clamp(x2_ssim, 0.0, 1.0)
        y_clamped = torch.clamp(y_ssim, 0.0, 1.0)
        

        ssim_losses = []
        ssim_balance_losses = []  # 🔧 用于监控平衡惩罚

        for i in range(batch_size):
            # 确保权重有效
            w1_raw = grad_weights[0, i].clamp(0.0, 1.0)
            w2_raw = grad_weights[1, i].clamp(0.0, 1.0)

            # 应用MRI权重
            w1_adjusted = self.mri_weight * w1_raw
            w2_adjusted = w2_raw
            weight_sum = w1_adjusted + w2_adjusted
            weight_sum = torch.clamp(weight_sum, min=1e-6)
            w1_final = w1_adjusted / weight_sum
            w2_final = w2_adjusted / weight_sum

            # 准备输入
            x1_i = x1_clamped[i:i+1] if x1_clamped.dim() == 4 else x1_clamped[i].unsqueeze(0)
            x2_i = x2_clamped[i:i+1] if x2_clamped.dim() == 4 else x2_clamped[i].unsqueeze(0)
            y_i = y_clamped[i:i+1] if y_clamped.dim() == 4 else y_clamped[i].unsqueeze(0)


            try:
                ssim_1 = ssim_func(x1_i, y_i, normalize=True)
            except:
                try:
                    ssim_1 = ssim_func(x1_i, y_i, val_range=1.0)
                except:
                    ssim_1 = self._simple_ssim(x1_i, y_i)
            if ssim_1.dim() == 0:
                ssim_1 = ssim_1.unsqueeze(0)
            elif ssim_1.dim() > 0:
                ssim_1 = ssim_1.mean()
            ssim_loss_1 = 1.0 - ssim_1.clamp(0.0, 1.0)
            
            # SSIM with x2
            try:
                ssim_2 = ssim_func(x2_i, y_i, normalize=True)
            except:
                try:
                    ssim_2 = ssim_func(x2_i, y_i, val_range=1.0)
                except:
                    ssim_2 = self._simple_ssim(x2_i, y_i)
            if ssim_2.dim() == 0:
                ssim_2 = ssim_2.unsqueeze(0)
            elif ssim_2.dim() > 0:
                ssim_2 = ssim_2.mean()
            ssim_loss_2 = 1.0 - ssim_2.clamp(0.0, 1.0)
            

            ssim_loss_i = 0.5 * ssim_loss_1 + 0.5 * ssim_loss_2
            

            balance_penalty = torch.abs(ssim_loss_1 - ssim_loss_2)
            ssim_loss_i = ssim_loss_i + self.ssim_balance_weight * balance_penalty

            # 检查是否为NaN
            ssim_loss_safe = torch.zeros_like(ssim_loss_i) + 0.5
            ssim_loss_i = torch.where(torch.isnan(ssim_loss_i) | torch.isinf(ssim_loss_i),
                                      ssim_loss_safe, ssim_loss_i)

            ssim_losses.append(ssim_loss_i)

            ssim_balance_losses.append(balance_penalty)

        ssim_loss = torch.stack(ssim_losses).mean()
        ssim_balance = torch.stack(ssim_balance_losses).mean() if ssim_balance_losses else torch.tensor(0.0)
        

        if torch.isnan(ssim_loss) or torch.isinf(ssim_loss):

            fallback_target = 0.5 * x1_clamped + 0.5 * x2_clamped
            try:
                try:
                    fallback_ssim = ssim_func(fallback_target, y_clamped, normalize=True)
                except:
                    try:
                        fallback_ssim = ssim_func(fallback_target, y_clamped, val_range=1.0)
                    except:
                        fallback_ssim = self._simple_ssim(fallback_target, y_clamped)
            except:
                fallback_ssim = self._simple_ssim(fallback_target, y_clamped)
            
            if fallback_ssim.dim() > 0:
                fallback_ssim = fallback_ssim.mean()
            fallback_ssim_loss = 1.0 - fallback_ssim.clamp(0.0, 1.0)
            
            ssim_loss = torch.where(torch.isnan(ssim_loss) | torch.isinf(ssim_loss),
                                    fallback_ssim_loss,
                                    ssim_loss)
        

        ssim_loss_safe = torch.zeros_like(ssim_loss) + 0.5
        mse_loss_safe = torch.zeros_like(mse_loss) + 0.1
        
        if torch.isnan(ssim_loss) or torch.isinf(ssim_loss):
            # 使用可微分的替代值
            ssim_loss = torch.where(torch.isnan(ssim_loss) | torch.isinf(ssim_loss),
                                   ssim_loss_safe,
                                   ssim_loss)
        if torch.isnan(mse_loss) or torch.isinf(mse_loss):
            mse_loss = torch.where(torch.isnan(mse_loss) | torch.isinf(mse_loss),
                                   mse_loss_safe,
                                   mse_loss)
        

        total_loss = self.ssim_weight * ssim_loss + mse_loss
        
        # 诊断：检查总损失计算后是否有NaN/Inf
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"⚠️ 总损失计算后包含NaN/Inf: NaN={torch.isnan(total_loss).item() if torch.is_tensor(total_loss) else False}, "
                  f"Inf={torch.isinf(total_loss).item() if torch.is_tensor(total_loss) else False}, "
                  f"ssim_loss={ssim_loss.item() if torch.is_tensor(ssim_loss) else ssim_loss}, "
                  f"mse_loss={mse_loss.item() if torch.is_tensor(mse_loss) else mse_loss}")
        
        # 最终检查总损失（使用可微分的操作）
        total_loss_safe = torch.zeros_like(total_loss) + 10.0
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            # 如果总损失是NaN，使用可微分的替代值
            total_loss = torch.where(torch.isnan(total_loss) | torch.isinf(total_loss),
                                     total_loss_safe,
                                     total_loss)
        
        # 感知损失（可选）
        perceptual_loss_val = 0.0
        if self.use_perceptual:
            # 与两个输入的平均计算感知损失
            perceptual_loss_val = (self.perceptual_loss(y, x1) + self.perceptual_loss(y, x2)) / 2
            total_loss = total_loss + self.perceptual_weight * perceptual_loss_val
        
        # 纹理损失（可选，含warmup）
        texture_grad_loss = torch.tensor(0.0, device=y.device)
        texture_tv_loss = torch.tensor(0.0, device=y.device)
        texture_term = torch.tensor(0.0, device=y.device)
        texture_factor = 1.0
        applied_grad_weight = 0.0
        applied_tv_weight = 0.0
        if self.use_texture and (self.texture_grad_weight_base > 0 or self.texture_tv_weight_base > 0):
            texture_module = self._ensure_texture_module(y.device)
            grad_loss_val, tv_loss_val = texture_module(y, x1, x2)
            texture_factor = self._get_texture_multiplier(epoch)
            applied_grad_weight = self.texture_grad_weight_base * texture_factor
            applied_tv_weight = self.texture_tv_weight_base * texture_factor
            texture_term = applied_grad_weight * grad_loss_val + applied_tv_weight * tv_loss_val
            total_loss = total_loss + texture_term
            texture_grad_loss = grad_loss_val.detach()
            texture_tv_loss = tv_loss_val.detach()
        
        contrastive_loss_val = torch.tensor(0.0, device=y.device)
        if (self.use_contrastive and self.contrastive_weight is not None and
                self.contrastive_weight > 0 and self.contrastive_loss is not None):
            # 使用梯度权重确定每个样本的主导模态
            dominant_mask = (grad_weights[0].detach() >= grad_weights[1].detach()).float().view(batch_size, 1, 1, 1)
            positive_sample = dominant_mask * x1 + (1.0 - dominant_mask) * x2
            negative_sample = dominant_mask * x2 + (1.0 - dominant_mask) * x1
            contrastive_loss_val = self.contrastive_loss(
                y, positive_sample.detach(), negative_sample.detach()
            )
            total_loss = total_loss + self.contrastive_weight * contrastive_loss_val
        
        # 诊断：检查最终损失值
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"⚠️ 最终损失值包含NaN/Inf: NaN={torch.isnan(total_loss).item() if torch.is_tensor(total_loss) else False}, "
                  f"Inf={torch.isinf(total_loss).item() if torch.is_tensor(total_loss) else False}")
        
        # 返回损失和分解
        loss_dict = {
            'total': total_loss.item(),
            'ssim': ssim_loss.item(),
            'mse': mse_loss.item(),
            'perceptual': perceptual_loss_val if isinstance(perceptual_loss_val, float) else perceptual_loss_val.item(),
            # 🔧 使用固定对称权重0.5，网络必须同时学习两个输入的特征
            'w1_mean': 0.5,  
            'w2_mean': 0.5,
            # 🔧 【20260215修订】：平衡惩罚监控（防止只匹配一个输入）
            'mse_balance': mse_balance.item() if isinstance(mse_balance, torch.Tensor) else mse_balance,
            'ssim_balance': ssim_balance.item() if isinstance(ssim_balance, torch.Tensor) else ssim_balance,
        }
        if self.use_texture:
            loss_dict.update({
                'texture_grad': texture_grad_loss.item(),
                'texture_tv': texture_tv_loss.item(),
                'texture_term': texture_term.item(),
                'texture_factor': texture_factor,
                'texture_weight_grad': applied_grad_weight,
                'texture_weight_tv': applied_tv_weight
            })
        if self.use_contrastive and self.contrastive_weight > 0:
            loss_dict['contrastive'] = contrastive_loss_val.item()
        
        return total_loss, loss_dict

