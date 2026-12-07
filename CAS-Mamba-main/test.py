#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import sys
import argparse
import time
import json
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from models.cas_mamba import (
    cas_mamba_tiny,
    cas_mamba_small,
    cas_mamba_base,
    cas_mamba_large
)
from SPE_MRI_dataset import SPE_MRI_dataset
from pytorch_msssim import ssim
from fusion_to_rgb_utils import convert_batch_to_rgb
from logger import setup_logger
import cv2


class CASMambaEvaluator:
    """CAS-Mamba模型评估器"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        config_name = config.get('config_name', 'default')
        self.output_dir = config.get('output_dir', f'./test_results/optimized/{config_name}')
        self.vis_dir = os.path.join(self.output_dir, 'visualization')
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.vis_dir, exist_ok=True)

        self.log_file = os.path.join(self.output_dir, f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        setup_logger(os.path.dirname(self.log_file))
        self.logger = logging.getLogger()
        self.logger.setLevel(logging.INFO)
        fh = logging.FileHandler(self.log_file)
        fh.setLevel(logging.INFO)
        self.logger.addHandler(fh)

        self.metrics = {
            'mse_mri': [],
            'mse_spe': [],
            'ssim_mri': [],
            'ssim_spe': [],
            'psnr_mri': [],
            'psnr_spe': [],
            'entropy': [],
            'gradient': [],
        }

        self.logger.info("=" * 60)
        self.logger.info("开始测试 CAS-Mamba (优化版)")
        self.logger.info("=" * 60)
        self.logger.info(f"设备: {self.device}")
        self.logger.info(f"输出目录: {self.output_dir}")

    def _create_model(self, model_name, model_kwargs):
        """创建模型"""
        model_factory = {
            'tiny': cas_mamba_tiny,
            'small': cas_mamba_small,
            'base': cas_mamba_base,
            'large': cas_mamba_large
        }

        if model_name not in model_factory:
            raise ValueError(f"Unknown model name: {model_name}")

        model = model_factory[model_name](**model_kwargs)
        return model

    def _create_dataloader(self, dataset_root, split='test', length=0):
        """创建数据加载器"""
        img_size = int(self.config.get("img_size", int(os.getenv("IMG_SIZE", "256"))))
        os.environ["IMG_SIZE"] = str(img_size)

        dataset = SPE_MRI_dataset(
            split=split,
            dataset_root=dataset_root,
            length=length
        )

        loader = DataLoader(
            dataset,
            batch_size=self.config.get('batch_size', 4),
            shuffle=False,
            num_workers=self.config.get('num_workers', 4),
            pin_memory=True
        )

        self.logger.info(f"数据集: {len(dataset)} 样本, batch={loader.batch_size}")
        return loader

    def load_checkpoint(self, checkpoint_path):
        """加载checkpoint"""
        self.logger.info(f"加载checkpoint: {checkpoint_path}")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint文件不存在: {checkpoint_path}")

        time.sleep(0.5)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        saved_config = checkpoint.get('config', {})
        model_name = saved_config.get('model_name', self.config.get('model_name', 'base'))

        model_kwargs = {
            'debug_mode': saved_config.get('debug_mode', self.config.get('debug_mode', False)),
            'use_ape': saved_config.get('use_ape', self.config.get('use_ape', True)),
            'use_checkpoint': saved_config.get('use_checkpoint', self.config.get('use_checkpoint', False)),
            'num_tokens': saved_config.get('num_tokens', self.config.get('num_tokens', 64)),
            'sort_mode': saved_config.get('sort_mode', self.config.get('sort_mode', 'descending')),
            'use_count_sort': saved_config.get('use_count_sort', self.config.get('use_count_sort', True)),
            'use_gsc': saved_config.get('use_gsc', self.config.get('use_gsc', False)),
            'use_feb': saved_config.get('use_feb', self.config.get('use_feb', False)),
            'use_multiscale': saved_config.get('use_multiscale', self.config.get('use_multiscale', False)),
            'use_sgn_feb_parallel': saved_config.get('use_sgn_feb_parallel', self.config.get('use_sgn_feb_parallel', False)),
        }

        self.model = self._create_model(model_name, model_kwargs)
        self.model.to(self.device)
        self.model.eval()

        state = dict(checkpoint['model_state_dict'])
        ape_keys = ('absolute_pos_embed1', 'absolute_pos_embed2')
        if self.config.get('ape_policy', 'reset') == 'saved':
            for key in ape_keys:
                if key in state:
                    if hasattr(self.model, key):
                        delattr(self.model, key)
                    self.model.register_parameter(key, nn.Parameter(state[key].to(self.device)))
        else:
            # Historical export recreates APE at the inference resolution.
            for key in ape_keys:
                state.pop(key, None)
        self.model.load_state_dict(state, strict=True)

        if self.config.get('no_residual', False):
            print("注入patch: 禁用残差连接")
            original_forward = self.model.forward

            def forward_no_residual(x1, x2):
                x1, skip_list1 = self.model.forward_features_1(x1)
                x2, skip_list2 = self.model.forward_features_2(x2)
                x = x1 + x2
                skip_list = self.model.fusion_network(skip_list1, skip_list2)
                x = self.model.forward_features_up(x, skip_list)
                return self.model.forward_final(x)

            self.model.forward = forward_no_residual

        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"模型: {model_name}")
        self.logger.info(f"   参数量: {total_params:,}")
        self.logger.info(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
        self.logger.info(f"   Loss: {checkpoint.get('loss', 'N/A'):.6f}")

        self.logger.info(f"\n启用的模块:")
        self.logger.info(f"   GSC: {model_kwargs['use_gsc']}")
        self.logger.info(f"   FEB: {model_kwargs['use_feb']}")
        self.logger.info(f"   MultiScale: {model_kwargs['use_multiscale']}")
        self.logger.info(f"   SGN_FEB_Parallel: {model_kwargs['use_sgn_feb_parallel']}")

        return checkpoint

    @staticmethod
    def calculate_psnr(img1, img2, max_val=1.0):
        """计算PSNR"""
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return float('inf')
        return float(20 * torch.log10(max_val / torch.sqrt(mse)))

    @staticmethod
    def calculate_metrics(output, target, device):
        """计算所有指标"""
        output = output.clamp(0, 1)
        target = target.clamp(0, 1)

        mse = torch.mean((output - target) ** 2).item()
        mae = torch.mean(torch.abs(output - target)).item()
        psnr = CASMambaEvaluator.calculate_psnr(output, target).item()

        try:
            ssim_result = ssim(output, target, size_average=False)
            ssim_val = ssim_result.mean().item() if isinstance(ssim_result, torch.Tensor) else ssim_result
        except Exception:
            ssim_val = 0.0

        return {
            'psnr': psnr,
            'ssim': ssim_val,
            'mse': mse,
            'mae': mae
        }

    @staticmethod
    def calculate_entropy(img):
        """计算熵（信息量）"""
        original_dim = img.dim()

        if original_dim >= 5:
            if img.shape[2] > 1:
                img = img[:, :, 2:3, :, :]
            img = img.squeeze()
        elif original_dim == 4:
            img = img[0]
        elif original_dim == 3:
            if img.shape[0] > 1:
                img = img[0]
        else:
            img = img.squeeze()

        if img.dim() > 2:
            img = img.squeeze()

        arr = img.detach().cpu().numpy()
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        hist, _ = np.histogram(arr.flatten(), bins=256, range=(0, 256))
        hist = hist.astype(np.float64)
        hist /= hist.sum() + 1e-12
        hist = np.clip(hist, 1e-12, 1.0)
        return float(-(hist * np.log2(hist)).sum())

    @staticmethod
    def calculate_gradient(img):
        """计算梯度（清晰度）"""
        original_dim = img.dim()

        if original_dim >= 5:
            if img.shape[2] > 1:
                img = img[:, :, 2:3, :, :]
            else:
                img = img[:, :, :, :, :]
            img = img.squeeze()
        elif original_dim == 4:
            img = img[0]
        elif original_dim == 3:
            if img.shape[0] > 1:
                img = img[0]
        else:
            img = img.squeeze()

        if img.dim() > 2:
            img = img.squeeze()

        arr = img.detach().cpu().numpy()
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        grad_x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        grad_y = grad_x.clone()
        grad_x = torch.nn.functional.conv2d(
            grad_x, torch.tensor(sobel_x).view(1, 1, 3, 3), padding=1
        )
        grad_y = torch.nn.functional.conv2d(
            grad_y, torch.tensor(sobel_y).view(1, 1, 3, 3), padding=1
        )
        grad = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-8)
        return float(grad.mean().item())

    def patch_based_inference(self, mri, spe, patch_size=128):

        B, C, H, W = mri.shape

        if H <= patch_size and W <= patch_size:
            return self.model(mri, spe)

        h_patches = (H + patch_size - 1) // patch_size
        w_patches = (W + patch_size - 1) // patch_size

        if H == 256 and W == 256 and patch_size == 128:
            patches_mri = []
            patches_spe = []

            patches_mri.append(mri[:, :, 0:128, 0:128])
            patches_spe.append(spe[:, :, 0:128, 0:128])
            patches_mri.append(mri[:, :, 0:128, 128:256])
            patches_spe.append(spe[:, :, 0:128, 128:256])
            patches_mri.append(mri[:, :, 128:256, 0:128])
            patches_spe.append(spe[:, :, 128:256, 0:128])
            patches_mri.append(mri[:, :, 128:256, 128:256])
            patches_spe.append(spe[:, :, 128:256, 128:256])

            output_patches = []
            for p_mri, p_spe in zip(patches_mri, patches_spe):
                patch_output = self.model(p_mri, p_spe)
                output_patches.append(patch_output)

            top = torch.cat([output_patches[0], output_patches[1]], dim=3)
            bottom = torch.cat([output_patches[2], output_patches[3]], dim=3)
            output = torch.cat([top, bottom], dim=2)

            return output
        else:
            pad_h = h_patches * patch_size - H
            pad_w = w_patches * patch_size - W

            if pad_h > 0 or pad_w > 0:
                mri = torch.nn.functional.pad(mri, (0, pad_w, 0, pad_h), mode='reflect')
                spe = torch.nn.functional.pad(spe, (0, pad_w, 0, pad_h), mode='reflect')

            output_patches = []
            for i in range(h_patches):
                row_patches = []
                for j in range(w_patches):
                    h_start = i * patch_size
                    h_end = h_start + patch_size
                    w_start = j * patch_size
                    w_end = w_start + patch_size

                    patch_mri = mri[:, :, h_start:h_end, w_start:w_end]
                    patch_spe = spe[:, :, h_start:h_end, w_start:w_end]

                    patch_output = self.model(patch_mri, patch_spe)
                    row_patches.append(patch_output)

                row = torch.cat(row_patches, dim=3)
                output_patches.append(row)

            output = torch.cat(output_patches, dim=2)

            if pad_h > 0 or pad_w > 0:
                output = output[:, :, :H, :W]

            return output

    def evaluate(self, checkpoint_path, dataset_root, split='test', limit=0, save_images=True):
        """执行评估"""
        import shutil
        if os.path.exists(self.output_dir):
            self.logger.info(f"清理输出目录: {self.output_dir}")
            shutil.rmtree(self.output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.vis_dir = os.path.join(self.output_dir, 'visualization')
        os.makedirs(self.vis_dir, exist_ok=True)

        checkpoint = self.load_checkpoint(checkpoint_path)

        test_loader = self._create_dataloader(dataset_root, split=split, length=limit)

        self.model.eval()

        use_patch_inference = self.config.get('use_patch_inference', False)
        patch_size = self.config.get('patch_size', 128)

        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始推理测试")
        self.logger.info("=" * 60)
        if use_patch_inference:
            self.logger.info(f"使用Patch-based推理: patch_size={patch_size}")
        else:
            self.logger.info("使用标准推理（整图推理）")

        total_samples = 0
        start_time = time.time()

        dataset = test_loader.dataset
        sample_names = getattr(dataset, 'filenames_spe', None)
        filepaths_spe = getattr(dataset, 'filepath_spe', None)

        if filepaths_spe and len(filepaths_spe) > 0:
            inferred_root = os.path.dirname(os.path.dirname(filepaths_spe[0]))
        else:
            inferred_root = dataset_root

        spe_rgb_dir = os.path.join(inferred_root, "test_spect_renum")
        use_spe_rgb = os.path.exists(spe_rgb_dir)

        if use_spe_rgb:
            self.logger.info(f"找到SPE RGB目录: {spe_rgb_dir}")
        else:
            self.logger.warning(f"未找到SPE RGB目录: {spe_rgb_dir}")

        with torch.no_grad():
            for batch_idx, (mri, spe) in enumerate(tqdm(test_loader, desc="Testing")):
                mri = mri.to(self.device, non_blocking=True)
                spe = spe.to(self.device, non_blocking=True)

                batch_size = mri.shape[0]

                use_patch_inference = self.config.get('use_patch_inference', False)
                patch_size = self.config.get('patch_size', 128)

                if use_patch_inference:
                    _, _, H, W = mri.shape
                    if H > patch_size or W > patch_size:
                        output = self.patch_based_inference(mri, spe, patch_size=patch_size)
                    else:
                        output = self.model(mri, spe)
                else:
                    output = self.model(mri, spe)

                mse_mri = torch.mean((output - mri) ** 2).item()
                psnr_mri = self.calculate_psnr(output, mri)
                ssim_mri_result = ssim(output, mri, size_average=False)
                ssim_mri = ssim_mri_result.mean().item() if isinstance(ssim_mri_result, torch.Tensor) else ssim_mri_result

                mse_spe = torch.mean((output - spe) ** 2).item()
                psnr_spe = self.calculate_psnr(output, spe)
                ssim_spe_result = ssim(output, spe, size_average=False)
                ssim_spe = ssim_spe_result.mean().item() if isinstance(ssim_spe_result, torch.Tensor) else ssim_spe_result

                entropy = self.calculate_entropy(output)
                gradient = self.calculate_gradient(output)

                self.metrics['mse_mri'].append(mse_mri)
                self.metrics['mse_spe'].append(mse_spe)
                self.metrics['ssim_mri'].append(ssim_mri)
                self.metrics['ssim_spe'].append(ssim_spe)
                self.metrics['psnr_mri'].append(psnr_mri)
                self.metrics['psnr_spe'].append(psnr_spe)
                self.metrics['entropy'].append(entropy)
                self.metrics['gradient'].append(gradient)

                total_samples += batch_size

                if save_images:
                    for i in range(batch_size):
                        if sample_names and (batch_idx * test_loader.batch_size + i) < len(sample_names):
                            sample_name = sample_names[batch_idx * test_loader.batch_size + i]
                            base_name = os.path.splitext(sample_name)[0]
                        else:
                            base_name = f"{total_samples - batch_size + i:04d}"

                        mri_single = mri[i:i+1]
                        spe_single = spe[i:i+1]
                        output_single = output[i:i+1]

                        mri_3ch = mri_single.repeat(1, 3, 1, 1)

                        spe_color_rgb = None
                        if use_spe_rgb and sample_names:
                            spe_color_path = os.path.join(spe_rgb_dir, sample_name)
                            if os.path.exists(spe_color_path):
                                try:
                                    spe_color_img = cv2.imread(spe_color_path)
                                    if spe_color_img is not None:
                                        spe_color_img = cv2.cvtColor(spe_color_img, cv2.COLOR_BGR2RGB)
                                        spe_color_img = cv2.resize(spe_color_img, (mri_single.shape[3], mri_single.shape[2]))
                                        spe_color_tensor = torch.from_numpy(
                                            spe_color_img.astype(np.float32) / 255.0
                                        ).permute(2, 0, 1).unsqueeze(0).to(self.device)
                                        spe_color_rgb = spe_color_tensor
                                except Exception as e:
                                    self.logger.warning(f"读取彩色SPE失败: {spe_color_path}")

                        if spe_color_rgb is not None:
                            spe_vis = spe_color_rgb
                        else:
                            spe_vis = convert_batch_to_rgb(
                                spe_single[:1].cpu(),
                                use_pseudocolor=True,
                            ).to(self.device)

                        if spe_color_rgb is not None:
                            output_rgb = convert_batch_to_rgb(
                                output_single[:1].cpu(),
                                spe_batch=spe_color_rgb[:1].cpu(),
                                use_spe_yuv=True,
                            ).to(self.device)
                        else:
                            output_rgb = convert_batch_to_rgb(
                                output_single[:1].cpu(),
                                use_pseudocolor=True,
                            ).to(self.device)

                        error_single = torch.abs(spe_single - output_single)
                        error_3ch = error_single.repeat(1, 3, 1, 1)

                        show_error = bool(self.config.get("vis_show_error", True))
                        if show_error:
                            combined = torch.cat([mri_3ch, spe_vis, output_rgb, error_3ch], dim=3)
                        else:
                            combined = torch.cat([mri_3ch, spe_vis, output_rgb], dim=3)

                        upscale_factor = self.config.get('vis_upscale', 1)
                        output_rgb_vis = output_rgb
                        if isinstance(upscale_factor, (int, float)) and upscale_factor > 1:
                            try:
                                import torch.nn.functional as F
                                combined = F.interpolate(
                                    combined,
                                    scale_factor=upscale_factor,
                                    mode='bicubic',
                                    align_corners=False,
                                )
                                output_vis = F.interpolate(
                                    output_single,
                                    scale_factor=upscale_factor,
                                    mode='bicubic',
                                    align_corners=False,
                                )
                                output_rgb_vis = F.interpolate(
                                    output_rgb,
                                    scale_factor=upscale_factor,
                                    mode='bicubic',
                                    align_corners=False,
                                )
                            except Exception:
                                output_vis = output_single
                                output_rgb_vis = output_rgb
                        else:
                            output_vis = output_single
                            output_rgb_vis = output_rgb

                        combined = combined.clamp(0.0, 1.0)
                        output_vis = output_vis.clamp(0.0, 1.0)
                        output_rgb_vis = output_rgb_vis.clamp(0.0, 1.0)

                        save_path_rgb = os.path.join(self.vis_dir, f"{base_name}_rgb.png")
                        save_image(combined, save_path_rgb, normalize=False)

                        save_path_gray = os.path.join(self.vis_dir, f"{base_name}_gray.png")
                        save_image(output_vis, save_path_gray, normalize=False)

                        save_path_fusion_rgb = os.path.join(self.vis_dir, f"{base_name}_fusion_rgb.png")
                        save_image(output_rgb_vis, save_path_fusion_rgb, normalize=False)

                if limit > 0 and total_samples >= limit:
                    self.logger.info(f"已达到样本限制: {limit}")
                    break

        elapsed_time = time.time() - start_time

        avg_mse_mri = np.mean(self.metrics['mse_mri'])
        std_mse_mri = np.std(self.metrics['mse_mri'])
        avg_ssim_mri = np.mean(self.metrics['ssim_mri'])
        std_ssim_mri = np.std(self.metrics['ssim_mri'])
        avg_psnr_mri = np.mean(self.metrics['psnr_mri'])
        std_psnr_mri = np.std(self.metrics['psnr_mri'])

        avg_mse_spe = np.mean(self.metrics['mse_spe'])
        std_mse_spe = np.std(self.metrics['mse_spe'])
        avg_ssim_spe = np.mean(self.metrics['ssim_spe'])
        std_ssim_spe = np.std(self.metrics['ssim_spe'])
        avg_psnr_spe = np.mean(self.metrics['psnr_spe'])
        std_psnr_spe = np.std(self.metrics['psnr_spe'])

        avg_entropy = np.mean(self.metrics['entropy'])
        std_entropy = np.std(self.metrics['entropy'])
        avg_gradient = np.mean(self.metrics['gradient'])
        std_gradient = np.std(self.metrics['gradient'])

        ssim_gap = abs(avg_ssim_mri - avg_ssim_spe)

        self.logger.info("\n" + "=" * 60)
        self.logger.info("测试结果汇总")
        self.logger.info("=" * 60)
        self.logger.info(f"测试样本数: {total_samples}")
        self.logger.info(f"耗时: {elapsed_time:.2f}秒 ({elapsed_time/total_samples*1000:.2f}ms/样本)")

        self.logger.info("\nMRI保真度指标:")
        self.logger.info(f"   PSNR_MRI: {avg_psnr_mri:.4f} +/- {std_psnr_mri:.4f}")
        self.logger.info(f"   SSIM_MRI: {avg_ssim_mri:.4f} +/- {std_ssim_mri:.4f}")
        self.logger.info(f"   MSE_MRI:  {avg_mse_mri:.6f} +/- {std_mse_mri:.6f}")

        self.logger.info("\nSPE保真度指标:")
        self.logger.info(f"   PSNR_SPE: {avg_psnr_spe:.4f} +/- {std_psnr_spe:.4f}")
        self.logger.info(f"   SSIM_SPE: {avg_ssim_spe:.4f} +/- {std_ssim_spe:.4f}")
        self.logger.info(f"   MSE_SPE:  {avg_mse_spe:.6f} +/- {std_mse_spe:.6f}")

        self.logger.info("\n整体质量指标:")
        self.logger.info(f"   Entropy:  {avg_entropy:.4f} +/- {std_entropy:.4f}")
        self.logger.info(f"   Gradient: {avg_gradient:.4f} +/- {std_gradient:.4f}")

        self.logger.info("\n模态平衡:")
        self.logger.info(f"   SSIM差距: {ssim_gap:.4f} ({ssim_gap*100:.2f}%)")

        self.logger.info(f"\n可视化结果: {self.vis_dir}")
        self.logger.info("=" * 60)

        results = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'checkpoint': checkpoint_path,
            'dataset': {
                'root': dataset_root,
                'split': split,
                'samples': total_samples
            },
            'metrics': {
                'mri': {
                    'psnr': {'mean': avg_psnr_mri, 'std': std_psnr_mri},
                    'ssim': {'mean': avg_ssim_mri, 'std': std_ssim_mri},
                    'mse': {'mean': avg_mse_mri, 'std': std_mse_mri}
                },
                'spe': {
                    'psnr': {'mean': avg_psnr_spe, 'std': std_psnr_spe},
                    'ssim': {'mean': avg_ssim_spe, 'std': std_ssim_spe},
                    'mse': {'mean': avg_mse_spe, 'std': std_mse_spe}
                },
                'quality': {
                    'entropy': {'mean': avg_entropy, 'std': std_entropy},
                    'gradient': {'mean': avg_gradient, 'std': std_gradient}
                },
                'balance': {
                    'ssim_gap': ssim_gap,
                    'ssim_gap_percent': ssim_gap * 100
                }
            },
            'training_info': {
                'epoch': checkpoint.get('epoch', 'N/A'),
                'loss': checkpoint.get('loss', 'N/A')
            },
            'time': {
                'total_seconds': elapsed_time,
                'ms_per_sample': elapsed_time / total_samples * 1000
            }
        }

        epoch = checkpoint.get('epoch', 'unknown')
        results_path = os.path.join(self.output_dir, f'evaluation_results_epoch{epoch}.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        self.logger.info(f"结果已保存: {results_path}")

        legacy_path = os.path.join(self.output_dir, 'evaluation_results.json')
        try:
            with open(legacy_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            self.logger.info(f"(兼容) 结果已保存: {legacy_path}")
        except Exception as e:
            self.logger.warning(f"保存兼容JSON失败: {e}")

        avg_metrics = {
            'psnr': avg_psnr_mri,
            'ssim': (avg_ssim_mri + avg_ssim_spe) / 2,
            'mse': (avg_mse_mri + avg_mse_spe) / 2,
            'mae': 0.0,
            'psnr_mri': avg_psnr_mri,
            'ssim_mri': avg_ssim_mri,
            'psnr_spe': avg_psnr_spe,
            'ssim_spe': avg_ssim_spe,
            'entropy': avg_entropy,
            'gradient': avg_gradient,
        }

        return avg_metrics, results


def find_latest_checkpoint(output_dir):
    """查找最新的checkpoint"""
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')

    if not os.path.exists(checkpoint_dir):
        return None

    best_path = os.path.join(checkpoint_dir, 'best_loss.pth')
    if os.path.exists(best_path):
        return best_path

    checkpoints = []
    for f in os.listdir(checkpoint_dir):
        if f.endswith('.pth'):
            checkpoints.append(os.path.join(checkpoint_dir, f))

    if checkpoints:
        return max(checkpoints, key=os.path.getmtime)

    return None


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CAS-Mamba 优化版测试')

    parser.add_argument('--checkpoint', type=str, default=None,
                        help='checkpoint路径 (默认: 自动查找outputs目录)')

    parser.add_argument('--dataset-root', type=str,
                        default='./dataset/SPE_MRI',
                        help='数据集根目录')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='数据集split')
    parser.add_argument('--limit', type=int, default=0,
                        help='限制测试样本数量 (0表示全部)')

    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录')

    parser.add_argument('--batch-size', type=int, default=4,
                        help='批次大小')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--img-size', type=int, default=256,
                        help='输入图像尺寸（默认256）')
    parser.add_argument('--vis-upscale', type=float, default=1,
                        help='仅用于保存可视化的上采样倍率（不影响模型输入/指标），例如2表示128->256')
    parser.add_argument('--no-save-images', action='store_true',
                        help='不保存可视化图像')
    parser.add_argument('--save-images', action='store_true', default=True,
                        help='保存可视化图像 (默认启用)')
    parser.add_argument('--no-residual', action='store_true',
                        help='禁用残差连接，只输出神经网络特征')
    parser.add_argument('--use-patch-inference', action='store_true',
                        help='使用patch-based推理：将256x256图像切成4个128x128的patch分别融合后拼接')
    parser.add_argument('--patch-size', type=int, default=128,
                        help='patch-based推理的patch尺寸（默认128）')

    parser.add_argument('--ape-policy', choices=['reset', 'saved'], default='reset')
    parser.add_argument('--seed', type=int, default=3407)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        possible_paths = [
            './outputs/base_gsc_quick/checkpoints/best_loss.pth',
            './outputs/base_gsc_opt/checkpoints/best_loss.pth',
            './outputs/base_gsc_opt_v2/checkpoints/best_loss.pth',
            './outputs/tiny_gsc_opt/checkpoints/best_loss.pth',
            './outputs/base_feb_opt/checkpoints/best_loss.pth',
            './outputs/base_all_opt/checkpoints/best_loss.pth',
        ]

        for path in possible_paths:
            if os.path.exists(path):
                checkpoint_path = path
                print(f"自动找到checkpoint: {checkpoint_path}")
                break

        if checkpoint_path is None:
            print("未找到checkpoint，请使用 --checkpoint 指定")
            print("\n可用的checkpoint:")
            for path in possible_paths:
                status = "存在" if os.path.exists(path) else "不存在"
                print(f"   {status}: {path}")
            sys.exit(1)

    output_dir = args.output_dir
    config_name = 'default'
    checkpoint_epoch = None
    checkpoint_loss = None

    if output_dir is None:
        path_parts = checkpoint_path.split(os.sep)
        if 'outputs' in path_parts:
            idx = path_parts.index('outputs')
            if idx + 1 < len(path_parts):
                config_name = path_parts[idx + 1]

        checkpoint_temp = torch.load(checkpoint_path, map_location='cpu')
        checkpoint_epoch = checkpoint_temp.get('epoch', 'unknown')
        checkpoint_loss = checkpoint_temp.get('loss', 'unknown')

        output_dir = f'./test_results/optimized/{config_name}/epoch_{checkpoint_epoch}_loss_{checkpoint_loss:.4f}'
    else:
        path_parts = output_dir.split(os.sep)
        if 'test_results' in path_parts:
            idx = path_parts.index('test_results')
            if idx + 2 < len(path_parts):
                config_name = path_parts[idx + 2]
            else:
                config_name = path_parts[-1] if path_parts[-1] else 'default'
        else:
            config_name = path_parts[-1] if path_parts[-1] else 'default'

    config = {
        'output_dir': output_dir,
        'config_name': config_name,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'img_size': args.img_size,
        'vis_upscale': args.vis_upscale,
        'use_gsc': False,
        'use_feb': False,
        'use_multiscale': False,
        'use_sgn_feb_parallel': False,
        'no_residual': args.no_residual,
        'ape_policy': args.ape_policy,
        'use_patch_inference': args.use_patch_inference,
        'patch_size': args.patch_size,
    }

    if args.no_residual:
        print("警告: 残差连接已禁用，只输出神经网络特征！")

    evaluator = CASMambaEvaluator(config)

    try:
        avg_metrics, results = evaluator.evaluate(
            checkpoint_path=checkpoint_path,
            dataset_root=args.dataset_root,
            split=args.split,
            limit=args.limit,
            save_images=not args.no_save_images
        )

        print("\n" + "=" * 60)
        print("测试完成!")
        print(f"结果目录: {output_dir}")

        print("\nMRI保真度指标:")
        print(f"   PSNR_MRI: {avg_metrics['psnr_mri']:.4f}")
        print(f"   SSIM_MRI: {avg_metrics['ssim_mri']:.4f}")

        print("\nSPE保真度指标:")
        print(f"   PSNR_SPE: {avg_metrics['psnr_spe']:.4f}")
        print(f"   SSIM_SPE: {avg_metrics['ssim_spe']:.4f}")

        print("\n整体质量指标:")
        print(f"   Entropy: {avg_metrics['entropy']:.4f}")
        print(f"   Gradient: {avg_metrics['gradient']:.4f}")

        ssim_gap = abs(avg_metrics['ssim_mri'] - avg_metrics['ssim_spe'])
        print(f"\n模态平衡:")
        print(f"   SSIM差距: {ssim_gap:.4f} ({ssim_gap*100:.2f}%)")

        print("=" * 60)

    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
