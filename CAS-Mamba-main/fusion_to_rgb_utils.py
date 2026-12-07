

import cv2
import numpy as np
import torch
from torchvision.utils import save_image


def convert_fusion_to_rgb_with_spe_yuv(fusion_gray, spe_rgb):

    # 转换为numpy array
    if isinstance(fusion_gray, torch.Tensor):
        fusion_gray = fusion_gray.cpu().numpy()
    if isinstance(spe_rgb, torch.Tensor):
        spe_rgb = spe_rgb.cpu().numpy()
    
    # 处理维度
    if fusion_gray.ndim == 4:  # (B, C, H, W)
        fusion_gray = fusion_gray[0]  # 取第一个batch
    if fusion_gray.ndim == 3:  # (C, H, W)
        fusion_gray = fusion_gray[0] if fusion_gray.shape[0] == 1 else fusion_gray
    if fusion_gray.ndim == 2:  # (H, W)
        pass
    
    if spe_rgb.ndim == 4:  # (B, C, H, W)
        spe_rgb = spe_rgb[0]
    if spe_rgb.ndim == 3:
        if spe_rgb.shape[0] == 1:  # (1, H, W) -> 错误，应该是RGB
            raise ValueError("SPE图像应该是RGB格式（3通道），但检测到单通道")
        elif spe_rgb.shape[0] == 3:  # (3, H, W) -> 正确
            pass
        elif spe_rgb.shape[2] == 3:  # (H, W, 3) -> 转换为 (3, H, W)
            spe_rgb = spe_rgb.transpose((2, 0, 1))
        else:
            raise ValueError(f"SPE图像维度不正确: {spe_rgb.shape}")
    
    # 归一化到[0, 255]
    if fusion_gray.max() <= 1.0:
        fusion_gray = (fusion_gray * 255).astype(np.uint8)
    else:
        fusion_gray = fusion_gray.astype(np.uint8)
    
    if spe_rgb.max() <= 1.0:
        spe_rgb = (spe_rgb * 255).astype(np.uint8)
    else:
        spe_rgb = spe_rgb.astype(np.uint8)
    
    # 确保尺寸一致
    fusion_h, fusion_w = fusion_gray.shape
    spe_h, spe_w = spe_rgb.shape[1], spe_rgb.shape[2]
    if (fusion_h, fusion_w) != (spe_h, spe_w):
        spe_rgb_3d = spe_rgb.transpose((1, 2, 0))  # (H, W, 3)
        spe_rgb_3d = cv2.resize(spe_rgb_3d, (fusion_w, fusion_h))
        spe_rgb = spe_rgb_3d.transpose((2, 0, 1))  # (3, H, W)
    
    # 将SPE图像转换为YUV
    spe_rgb_3d = spe_rgb.transpose((1, 2, 0))  # (H, W, 3)
    spe_yuv = cv2.cvtColor(spe_rgb_3d, cv2.COLOR_RGB2YUV)
    y, u, v = cv2.split(spe_yuv)
    
    # 用融合图像替换Y通道
    fusion_y = fusion_gray
    fusion_yuv = np.stack([fusion_y, u, v], axis=2)
    
    # 转换回RGB
    rgb_result = cv2.cvtColor(fusion_yuv, cv2.COLOR_YUV2RGB)
    
    return rgb_result


def convert_fusion_to_rgb_with_reference(fusion_gray, mri_reference_rgb):

    if isinstance(fusion_gray, torch.Tensor):
        fusion_gray = fusion_gray.cpu().numpy()
    if isinstance(mri_reference_rgb, torch.Tensor):
        mri_reference_rgb = mri_reference_rgb.cpu().numpy()
    
    # 处理维度
    if fusion_gray.ndim == 4:  # (B, C, H, W)
        fusion_gray = fusion_gray[0]  # 取第一个batch
    if fusion_gray.ndim == 3:  # (C, H, W)
        fusion_gray = fusion_gray[0] if fusion_gray.shape[0] == 1 else fusion_gray
    if fusion_gray.ndim == 2:  # (H, W)
        pass
    
    if mri_reference_rgb.ndim == 4:  # (B, C, H, W)
        mri_reference_rgb = mri_reference_rgb[0]
    if mri_reference_rgb.ndim == 3:
        if mri_reference_rgb.shape[0] == 1:  # (1, H, W) -> (H, W)
            mri_reference_rgb = mri_reference_rgb[0]
        elif mri_reference_rgb.shape[2] == 3:  # (H, W, 3) -> (H, W, 3)
            mri_reference_rgb = mri_reference_rgb.transpose((2, 0, 1))  # -> (3, H, W)
    
    # 归一化到[0, 255]
    if fusion_gray.max() <= 1.0:
        fusion_gray = (fusion_gray * 255).astype(np.uint8)
    else:
        fusion_gray = fusion_gray.astype(np.uint8)
    
    if mri_reference_rgb.max() <= 1.0:
        mri_reference_rgb = (mri_reference_rgb * 255).astype(np.uint8)
    else:
        mri_reference_rgb = mri_reference_rgb.astype(np.uint8)
    
    # 确保尺寸一致
    if fusion_gray.shape != mri_reference_rgb.shape[1:]:
        h, w = fusion_gray.shape
        mri_reference_rgb = cv2.resize(
            mri_reference_rgb.transpose((1, 2, 0)), (w, h)
        ).transpose((2, 0, 1))
    

    mri_rgb_3d = mri_reference_rgb.transpose((1, 2, 0))  # (H, W, 3)
    mri_yuv = cv2.cvtColor(mri_rgb_3d, cv2.COLOR_RGB2YUV)
    y, u, v = cv2.split(mri_yuv)
    
    # 用融合图像替换Y通道
    fusion_y = fusion_gray
    fusion_yuv = np.stack([fusion_y, u, v], axis=2)
    
    # 转换回RGB
    rgb_result = cv2.cvtColor(fusion_yuv, cv2.COLOR_YUV2RGB)
    
    return rgb_result


def convert_fusion_to_rgb_pseudocolor(fusion_gray, mri_reference_gray=None):

    if isinstance(fusion_gray, torch.Tensor):
        fusion_gray = fusion_gray.cpu().numpy()
    if mri_reference_gray is not None and isinstance(mri_reference_gray, torch.Tensor):
        mri_reference_gray = mri_reference_gray.cpu().numpy()
    
    # 处理维度
    if fusion_gray.ndim == 4:
        fusion_gray = fusion_gray[0]
    if fusion_gray.ndim == 3:
        fusion_gray = fusion_gray[0] if fusion_gray.shape[0] == 1 else fusion_gray
    
    # 归一化到[0, 255]
    if fusion_gray.max() <= 1.0:
        fusion_gray = (fusion_gray * 255).astype(np.uint8)
    else:
        fusion_gray = fusion_gray.astype(np.uint8)
    
    # 使用OpenCV的伪彩色映射（jet colormap）
    rgb_result = cv2.applyColorMap(fusion_gray, cv2.COLORMAP_JET)
    rgb_result = cv2.cvtColor(rgb_result, cv2.COLOR_BGR2RGB)
    
    return rgb_result


def convert_batch_to_rgb(fusion_batch, spe_batch=None, mri_batch=None, use_spe_yuv=True, use_pseudocolor=False):

    batch_size = fusion_batch.shape[0]
    rgb_results = []
    
    for i in range(batch_size):
        fusion_img = fusion_batch[i]
        spe_img = spe_batch[i] if spe_batch is not None else None
        mri_img = mri_batch[i] if mri_batch is not None else None
        

        if use_pseudocolor:

            rgb = convert_fusion_to_rgb_pseudocolor(fusion_img)

        elif use_spe_yuv and spe_img is not None:

            if spe_img.ndim == 3 and spe_img.shape[0] == 3:
                rgb = convert_fusion_to_rgb_with_spe_yuv(fusion_img, spe_img)
            else:

                rgb = convert_fusion_to_rgb_pseudocolor(fusion_img)
        elif spe_img is None and mri_img is None:
            rgb = convert_fusion_to_rgb_pseudocolor(fusion_img)
        elif mri_img is not None:
            # 检查MRI图像是否为RGB
            if mri_img.ndim == 3 and mri_img.shape[0] == 3:
                rgb = convert_fusion_to_rgb_with_reference(fusion_img, mri_img)
            else:
                rgb = convert_fusion_to_rgb_pseudocolor(fusion_img, mri_img)
        else:
            rgb = convert_fusion_to_rgb_pseudocolor(fusion_img)
        
        # 归一化到[0, 1]并转换为tensor
        rgb_normalized = (rgb.astype(np.float32) / 255.0).transpose((2, 0, 1))  # (3, H, W)
        rgb_results.append(torch.from_numpy(rgb_normalized))
    
    return torch.stack(rgb_results)  # (B, 3, H, W)

