#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CAS-Mamba 训练脚本

使用方法:
    python train.py --config main
"""

import os
import sys
import time
import argparse
import json
import logging
from datetime import datetime
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda import amp
from torchvision.utils import save_image

# ==================== CUDA 优化配置 ====================
os.environ['TORCH_COMPILE_LOG_LEVEL'] = 'WARNING'
os.environ['TORCHINDUCTOR_LOG_LEVEL'] = 'WARNING'

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    if hasattr(torch.backends.cuda, 'matmul'):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, 'allow_tf32'):
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cudnn, 'math_mode'):
        torch.backends.cudnn.math_mode = torch.backends.cudnn.DEFAULT_MATH_TYPE

    print("=" * 60)
    print("CUDA 优化已启用")
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA版本: {torch.version.cuda}")
    print(f"   cuDNN版本: {torch.backends.cudnn.version()}")
    print("=" * 60)
else:
    print("CUDA 不可用，将使用 CPU 训练")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from models.cas_mamba import (
    cas_mamba_tiny,
    cas_mamba_small,
    cas_mamba_base,
    cas_mamba_large
)
from SPE_MRI_dataset import SPE_MRI_dataset
from losses import CASMambaLoss
from logger import setup_logger
from fusion_to_rgb_utils import convert_batch_to_rgb


class CASMambaTrainer:
    """优化版CAS-Mamba训练器"""

    def __init__(self, config, enable_eval=True):
        self.config = config
        self.enable_eval = enable_eval
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        save_dir = config['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'vis'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'checkpoints'), exist_ok=True)
        self.vis_dir = os.path.join(save_dir, 'vis')
        self.ckpt_dir = os.path.join(save_dir, 'checkpoints')

        log_file = os.path.join(save_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        setup_logger(os.path.dirname(log_file))
        self.logger = logging.getLogger()
        self.logger.setLevel(logging.INFO)
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)
        self.logger.addHandler(fh)

        self.current_epoch = 0
        self.best_loss = float('inf')
        self.train_losses = []
        self.start_time = time.time()

        self.logger.info("=" * 60)
        self.logger.info("开始训练 CAS-Mamba (优化版)")
        self.logger.info("=" * 60)
        self.logger.info(f"设备: {self.device}")
        self.logger.info(f"模型: {config['model_name']}")
        self.logger.info(f"保存目录: {save_dir}")

        self.logger.info("\n损失函数配置:")
        self.logger.info(f"   ssim_weight: {config.get('ssim_weight', 10.0)}")
        self.logger.info(f"   mri_weight: {config.get('mri_weight', 1.0)}")
        self.logger.info(f"   c1: {config.get('c1', 0.5)}")
        self.logger.info(f"   c2: {config.get('c2', 0.5)}")

        self.model = self._create_model()
        self.model.to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"\n模型参数量: {total_params:,} (可训练: {trainable_params:,})")

        self.train_loader = self._create_dataloader()
        self.criterion = self._create_criterion()
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        self.scaler = amp.GradScaler() if config.get('use_amp', True) else None
        self.grad_clip = config.get('grad_clip', 0.1)

        self.logger.info("\n训练器初始化完成!")

    def _create_model(self):
        """创建模型"""
        model_factory = {
            'tiny': cas_mamba_tiny,
            'small': cas_mamba_small,
            'base': cas_mamba_base,
            'large': cas_mamba_large
        }

        model_name = self.config['model_name']
        if model_name not in model_factory:
            raise ValueError(f"Unknown model name: {model_name}")

        model_kwargs = {
            'debug_mode': self.config.get('debug_mode', False),
            'use_ape': self.config.get('use_ape', True),
            'use_checkpoint': self.config.get('use_checkpoint', False),
            'num_tokens': self.config.get('num_tokens', 64),
            'sort_mode': self.config.get('sort_mode', 'descending'),
            'use_count_sort': self.config.get('use_count_sort', False),
            'use_gsc_classification': self.config.get('use_gsc_classification', False),
        }

        model = model_factory[model_name](**model_kwargs)
        self.logger.info(f"创建模型: {model_name}")

        nan_count = 0
        inf_count = 0
        for name, param in model.named_parameters():
            if torch.isnan(param).any():
                nan_count += 1
                param.data = torch.nan_to_num(param, nan=0.0)
            if torch.isinf(param).any():
                inf_count += 1
                param.data = torch.nan_to_num(param, posinf=1.0, neginf=-1.0)
        if nan_count > 0 or inf_count > 0:
            self.logger.warning(f"模型参数包含 {nan_count} 个NaN和 {inf_count} 个Inf，已清理")

        return model

    def _create_dataloader(self):
        """创建优化的数据加载器"""
        dataset = SPE_MRI_dataset(
            split='train',
            dataset_root=self.config.get('dataset_root'),
            length=self.config.get('dataset_length', 0)
        )

        batch_size = self.config.get('batch_size', 4)
        num_workers = self.config.get('num_workers', 4)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=2 if num_workers > 0 else None
        )

        self.logger.info(f"数据: {len(dataset)} 样本, batch={batch_size}, workers={num_workers}")
        return loader

    def _create_criterion(self):
        """创建优化后的损失函数"""
        config = self.config
        use_max_fusion = config.get('use_max_fusion', False)

        print(f"\n{'='*60}")
        print("训练配置确认:")
        print(f"   损失函数: CASMambaLoss")
        print(f"   融合方式: {'max(x1,x2) 目标' if use_max_fusion else '自适应权重融合 (w1*x1 + w2*x2)'}")
        print(f"   残差连接: {'有' if config.get('use_residual', True) else '无'}")
        print(f"   SSIM权重: {config.get('ssim_weight', 10.0)}")
        print(f"   MRI权重: {config.get('mri_weight', 1.0)}")
        print(f"{'='*60}\n")

        return CASMambaLoss(
            use_perceptual=config.get('use_perceptual', False),
            c1=config.get('c1', 0.5),
            c2=config.get('c2', 0.5),
            perceptual_weight=config.get('perceptual_weight', 1.0),
            ssim_weight=config.get('ssim_weight', 10.0),
            mri_weight=config.get('mri_weight', 1.0),
            use_max_fusion=use_max_fusion,
            use_adaptive_weights=config.get('use_adaptive_weights', True),
            mse_balance_weight=config.get('mse_balance_weight', 0.3),
            ssim_balance_weight=config.get('ssim_balance_weight', 2.0),
            use_texture=config.get('use_texture_loss', False),
            texture_grad_weight=config.get('texture_grad_weight', 0.0),
            texture_tv_weight=config.get('texture_tv_weight', 0.0),
        ).to(self.device)

    def _create_optimizer(self):
        """创建优化器"""
        return optim.AdamW(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 2e-4),
            weight_decay=self.config.get('weight_decay', 1e-4),
            betas=(0.9, 0.999)
        )

    def _create_scheduler(self):
        """创建学习率调度器"""
        scheduler_type = self.config.get('scheduler', 'cosine')

        if scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('epochs', 50),
                eta_min=self.config.get('min_lr', 1e-6)
            )
        elif scheduler_type == 'onecycle':
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.get('learning_rate', 2e-4),
                total_steps=self.config.get('epochs', 50) * len(self.train_loader),
                pct_start=0.1,
                anneal_strategy='cos'
            )
        else:
            return None

    def _reset_nan_weights(self):
        """检测并重置GSC模块中的NaN权重"""
        reset_count = 0
        if hasattr(self.model, 'gsc_modules'):
            for i, gsc_module in enumerate(self.model.gsc_modules):
                for name, param in gsc_module.named_parameters():
                    if torch.isnan(param).any():
                        if 'weight' in name and param.dim() >= 2:
                            nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
                        elif 'bias' in name:
                            nn.init.zeros_(param)
                        reset_count += 1
                        self.logger.info(f"重置GSC[{i}] {name}")
        return reset_count

    def _monitor_gsc(self, epoch):
        """监控GSC模块的状态"""
        if not hasattr(self.model, 'gsc_modules') or len(self.model.gsc_modules) == 0:
            return

        first_weight = None
        has_nan = False
        for param in self.model.gsc_modules[0].parameters():
            if param.dim() == 4:
                first_weight = param
                has_nan = torch.isnan(param).any().item()
                break

        if has_nan:
            status = "NaN"
        else:
            status = f"mean={first_weight.mean().item():.4f}"

        print(f"GSC[{epoch}]: {status}")
        self.logger.info(f"GSC[{epoch}]: {status}")

    def _monitor_feb(self, epoch):
        """监控FEB模块的状态"""
        if not hasattr(self.model, 'feb_modules') or len(self.model.feb_modules) == 0:
            return

        first_weight = None
        has_nan = False
        for param in self.model.feb_modules[0].parameters():
            if param.dim() == 4:
                first_weight = param
                has_nan = torch.isnan(param).any().item()
                break

        if has_nan:
            status = "NaN"
        else:
            status = f"mean={first_weight.mean().item():.4f}"

        print(f"FEB[{epoch}]: {status}")
        self.logger.info(f"FEB[{epoch}]: {status}")

    def _monitor_multiscale(self, epoch):
        """监控MultiScale模块的状态"""
        if not hasattr(self.model, 'multiscale_modules') or len(self.model.multiscale_modules) == 0:
            return

        first_weight = None
        has_nan = False
        for param in self.model.multiscale_modules[0].parameters():
            if param.dim() == 4:
                first_weight = param
                has_nan = torch.isnan(param).any().item()
                break

        if has_nan:
            status = "NaN"
        else:
            status = f"mean={first_weight.mean().item():.4f}"

        print(f"MultiScale[{epoch}]: {status}")
        self.logger.info(f"MultiScale[{epoch}]: {status}")

    def train(self):
        """优化后的训练流程"""
        epochs = self.config.get('epochs', 50)
        save_interval = self.config.get('save_interval', 5)
        warmup_epochs = self.config.get('warmup_epochs', 3)
        use_amp = self.config.get('use_amp', True)

        if hasattr(self, '_last_first_layer_mean'):
            delattr(self, '_last_first_layer_mean')

        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始训练 (优化版)")
        self.logger.info(f"总轮数: {epochs}")
        self.logger.info(f"学习率预热: {warmup_epochs} epochs")
        self.logger.info(f"混合精度: {'是' if use_amp else '否'}")
        self.logger.info(f"实时评估: {'开启' if self.enable_eval else '关闭'}")
        self.logger.info("=" * 60)

        reset_count = self._reset_nan_weights()
        if reset_count > 0:
            self.logger.warning(f"检测到 {reset_count} 个GSC权重为NaN，已重置")

        current_lr = self.optimizer.param_groups[0]['lr']
        print(f'初始学习率: {current_lr:.2e}')

        latest_path = os.path.join(self.ckpt_dir, 'latest.pth')
        start_epoch = 1
        saved_epoch = 0
        if os.path.exists(latest_path):
            try:
                checkpoint = torch.load(latest_path, map_location=self.device)
                load_result = self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)

                missing_keys = load_result.missing_keys
                unexpected_keys = load_result.unexpected_keys

                if missing_keys or unexpected_keys:
                    self.logger.info(f"加载权重 (缺失: {len(missing_keys)}, 多余: {len(unexpected_keys)})")
                    if unexpected_keys:
                        self.logger.info(f"   多余的键: {unexpected_keys[:5]}...")

                if 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict']:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] and self.scheduler:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                if 'epoch' in checkpoint:
                    saved_epoch = checkpoint['epoch']
                    start_epoch = saved_epoch + 1
                    self.logger.info(f"从 epoch {saved_epoch} 恢复训练，将从 epoch {start_epoch} 开始")
                if 'loss' in checkpoint:
                    self.logger.info(f"   上次损失: {checkpoint['loss']:.6f}")
            except Exception as e:
                self.logger.warning(f"恢复checkpoint失败，将从头开始训练: {e}")
                saved_epoch = 0

        if self.enable_eval and os.path.exists(latest_path) and saved_epoch > 0:
            config_name = os.path.basename(self.config['save_dir'])
            print("\n" + "="*70)
            print("初始评估（从最新checkpoint恢复）")
            print("="*70)
            current_metrics = self._evaluate_checkpoint(latest_path, config_name, current_epoch=saved_epoch)
            if current_metrics:
                comparison = self._compare_with_previous(current_metrics, config_name)
                self._print_evaluation_report(comparison, epoch=saved_epoch, loss=self.best_loss)
            else:
                print("初始评估失败，跳过")
            print("="*70 + "\n")

        for epoch in range(start_epoch, epochs + 1):
            self.current_epoch = epoch

            if epoch <= warmup_epochs:
                warmup_factor = epoch / warmup_epochs
                lr = self.config.get('learning_rate', 2e-4) * warmup_factor
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr

            train_loss = self._train_epoch()

            if self.scheduler and not isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
                self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(f"   LR: {current_lr:.2e}")

            self.train_losses.append(train_loss)
            self.logger.info(f"Epoch [{epoch}/{epochs}] Loss: {train_loss:.6f}")

            if epoch % 5 == 0 and hasattr(self.model, 'gsc_modules'):
                self._monitor_gsc(epoch)

            if epoch % 5 == 0 and hasattr(self.model, 'feb_modules'):
                self._monitor_feb(epoch)

            if epoch % 5 == 0 and hasattr(self.model, 'multiscale_modules'):
                self._monitor_multiscale(epoch)

            if self.enable_eval:
                latest_path = os.path.join(self.ckpt_dir, 'latest.pth')

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'loss': train_loss,
                    'config': self.config
                }, latest_path)

                if epoch == 1 or train_loss < self.best_loss:
                    self.best_loss = train_loss
                    best_path = os.path.join(self.ckpt_dir, 'best_loss.pth')
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                        'loss': train_loss,
                        'config': self.config
                    }, best_path)
                    self.logger.info(f"保存最佳模型 (epoch={epoch}, loss={train_loss:.4f})")

                config_name = os.path.basename(self.config['save_dir'])
                current_metrics = self._evaluate_checkpoint(latest_path, config_name, epoch)
                if current_metrics:
                    comparison = self._compare_with_previous(current_metrics, config_name)
                    self._print_evaluation_report(comparison, epoch, train_loss)

            if epoch % (save_interval * 2) == 0:
                self._visualize(epoch)

        total_time = time.time() - self.start_time
        self.logger.info("\n" + "=" * 60)
        self.logger.info("训练完成!")
        self.logger.info(f"总时间: {total_time/3600:.2f} 小时")
        self.logger.info(f"最佳Loss: {self.best_loss:.6f}")
        self.logger.info("=" * 60)

    def _train_epoch(self):
        """优化后的训练epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        use_amp = self.config.get('use_amp', True)
        grad_clip = self.grad_clip

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, (mri, spe) in enumerate(pbar):
            mri = mri.to(self.device, non_blocking=True)
            spe = spe.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            loss = None
            output = None
            nan_output_count = 0

            for retry_attempt in range(3):
                try:
                    output = self.model(mri, spe)

                    if torch.isnan(output).any() or torch.isinf(output).any():
                        nan_output_count += 1
                        if nan_output_count == 1:
                            self.logger.warning(f"模型输出包含NaN/Inf (尝试 {retry_attempt+1}/3)")
                        elif nan_output_count >= 3:
                            self.logger.warning(f"连续3次输出NaN，跳过这个batch")
                            break

                        for name, param in self.model.named_parameters():
                            if torch.isnan(param.data).any() or torch.isinf(param.data).any():
                                param.data = torch.nan_to_num(param.data, nan=0.0, posinf=1.0, neginf=-1.0)
                        continue

                    nan_output_count = 0

                    if use_amp and self.scaler:
                        with amp.autocast():
                            loss_result = self.criterion(output, mri, spe)
                    else:
                        loss_result = self.criterion(output, mri, spe)

                    if isinstance(loss_result, (tuple, list)):
                        loss = loss_result[0]
                    else:
                        loss = loss_result

                    if torch.isnan(loss) or torch.isinf(loss):
                        if retry_attempt == 0:
                            self.logger.warning(f"Loss为NaN/Inf (尝试 {retry_attempt+1}/3)")
                        for name, param in self.model.named_parameters():
                            if torch.isnan(param.data).any() or torch.isinf(param.data).any():
                                param.data = torch.nan_to_num(param.data, nan=0.0, posinf=1.0, neginf=-1.0)
                        continue

                    break

                except Exception as e:
                    import traceback
                    if retry_attempt == 0:
                        self.logger.warning(f"前向传播异常: {e}")
                        tb_str = traceback.format_exc()
                        for line in tb_str.split('\n'):
                            if line.strip():
                                self.logger.warning(f"      {line}")
                    if retry_attempt >= 2:
                        self.logger.warning(f"连续3次异常，跳过这个batch")
                        break

            if output is None:
                self.logger.warning(f"前向传播连续失败，跳过该batch")
                continue

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                self.logger.warning(f"使用fallback损失")
                target = 0.5 * mri + 0.5 * spe
                loss = F.mse_loss(output.clamp(0, 1), target)

            if not loss.requires_grad:
                self.logger.warning(f"Loss没有梯度，重新计算")
                loss = self.criterion(output, mri, spe)
                if isinstance(loss, (tuple, list)):
                    loss = loss[0]

            if use_amp and self.scaler:
                self.scaler.scale(loss).backward()

                if grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
                self.optimizer.step()

            nan_detected = False
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=1.0, neginf=-1.0)
                        nan_detected = True
                if torch.isnan(param.data).any() or torch.isinf(param.data).any():
                    param.data = torch.nan_to_num(param.data, nan=0.0, posinf=1.0, neginf=-1.0)
                    nan_detected = True
            if nan_detected:
                self.logger.warning(f"检测到NaN/Inf，已清理参数")

            output_stats = {
                'output_mean': output.mean().item(),
                'output_std': output.std().item(),
                'output_min': output.min().item(),
                'output_max': output.max().item(),
            }

            if output_stats['output_mean'] == 0 and output_stats['output_std'] == 0:
                print(f"警告: 输出全为0！正在收集调试信息...")
                self.logger.warning(f"Epoch {self.current_epoch}, Batch {batch_idx}: 输出全为0！")

                original_debug = self.model.debug_mode
                self.model.debug_mode = True
                with torch.no_grad():
                    _ = self.model(mri[:1], spe[:1])
                self.model.debug_mode = original_debug

            input_stats = {
                'mri_mean': mri.mean().item(),
                'mri_std': mri.std().item(),
                'spe_mean': spe.mean().item(),
                'spe_std': spe.std().item(),
            }

            loss_info = {}
            if isinstance(loss_result, (tuple, list)) and len(loss_result) >= 2:
                if isinstance(loss_result[1], dict):
                    loss_info = loss_result[1]

            if batch_idx % 100 == 0:
                msg1 = f'[Epoch {self.current_epoch}, Batch {batch_idx}]'
                msg2 = f'   输出统计: mean={output_stats["output_mean"]:.6f}, std={output_stats["output_std"]:.6f}, range=[{output_stats["output_min"]:.4f}, {output_stats["output_max"]:.4f}]'
                msg3 = f'   输入统计: MRI mean={input_stats["mri_mean"]:.4f}, SPE mean={input_stats["spe_mean"]:.4f}'
                print(msg1)
                print(msg2)
                print(msg3)
                self.logger.info(msg1)
                self.logger.info(msg2)
                self.logger.info(msg3)
                if loss_info:
                    loss_str = ', '.join([f'{k}={v:.6f}' for k, v in loss_info.items() if isinstance(v, float)])
                    msg4 = f'   损失分解: {loss_str}'
                    print(msg4)
                    self.logger.info(msg4)

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.0e}'
            })

            if batch_idx % 200 == 0 and batch_idx > 0:
                grad_norms = {}
                key_layers = ['patch_embed', 'final_conv', 'Cross_block', 'decoder']
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        for key in key_layers:
                            if key in name:
                                grad_norm = param.grad.norm().item()
                                grad_norms[name] = grad_norm
                                break
                if grad_norms:
                    patch_embed_grad = {k: v for k, v in grad_norms.items() if 'patch_embed' in k}
                    final_grad = {k: v for k, v in grad_norms.items() if 'final' in k}
                    decoder_grad = {k: v for k, v in grad_norms.items() if 'decoder' in k or 'up' in k}

                    msg_parts = ['梯度范数:']
                    if patch_embed_grad:
                        avg_grad = sum(patch_embed_grad.values()) / len(patch_embed_grad)
                        msg_parts.append(f'patch_embed_avg={avg_grad:.6f}')
                    if final_grad:
                        avg_grad = sum(final_grad.values()) / len(final_grad)
                        msg_parts.append(f'final_avg={avg_grad:.6f}')
                    if decoder_grad:
                        avg_grad = sum(decoder_grad.values()) / len(decoder_grad)
                        msg_parts.append(f'decoder_avg={avg_grad:.6f}')

                    msg = ' '.join(msg_parts)
                    print(msg)
                    self.logger.info(msg)

        return total_loss / max(1, num_batches)

    def _visualize(self, epoch):
        """可视化"""
        self.model.eval()
        with torch.no_grad():
            mri, spe = next(iter(self.train_loader))
            mri = mri.to(self.device)
            spe = spe.to(self.device)
            output = self.model(mri, spe)

            mri_rgb = convert_batch_to_rgb(mri)
            spe_rgb = convert_batch_to_rgb(spe)
            output_rgb = convert_batch_to_rgb(output)

            vis_path = os.path.join(self.vis_dir, f'epoch_{epoch}.png')
            save_image(
                torch.cat([mri_rgb, spe_rgb, output_rgb], dim=3),
                vis_path,
                nrow=1,
                padding=5,
                normalize=True
            )
        self.model.train()

    def _evaluate_checkpoint(self, checkpoint_path, config_name, current_epoch=None):
        """评估指定checkpoint并返回指标"""
        import subprocess

        if not os.path.exists(checkpoint_path):
            self.logger.warning(f"Checkpoint不存在: {checkpoint_path}")
            return None

        script_dir = os.path.dirname(os.path.abspath(__file__))
        test_script = os.path.join(script_dir, 'test.py')

        epoch_name = f'epoch_{current_epoch}' if current_epoch is not None else os.path.splitext(os.path.basename(checkpoint_path))[0]
        output_dir = f'./test_results/optimized/{config_name}/{epoch_name}'

        cmd = f'python "{test_script}" --checkpoint "{checkpoint_path}" --output-dir "{output_dir}"'

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, shell=True)

            if result.returncode != 0:
                self.logger.warning(f"评估失败 (checkpoint={checkpoint_path}):")
                for line in result.stderr.strip().split('\n')[-5:]:
                    if line.strip():
                        self.logger.warning(f"  {line}")
                return None

            json_path = f'{output_dir}/evaluation_results.json'
            metrics = {}

            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        results = json.load(f)

                    metrics_data = results.get('metrics', {})
                    balance_data = metrics_data.get('balance', {})

                    mri_data = metrics_data.get('mri', {})
                    spe_data = metrics_data.get('spe', {})

                    metrics = {
                        'psnr': mri_data.get('psnr', {}).get('mean', 0),
                        'ssim': (mri_data.get('ssim', {}).get('mean', 0) + spe_data.get('ssim', {}).get('mean', 0)) / 2,
                        'psnr_mri': mri_data.get('psnr', {}).get('mean', 0),
                        'ssim_mri': mri_data.get('ssim', {}).get('mean', 0),
                        'psnr_spe': spe_data.get('psnr', {}).get('mean', 0),
                        'ssim_spe': spe_data.get('ssim', {}).get('mean', 0),
                        'ssim_gap': balance_data.get('ssim_gap', 0),
                    }

                    self.logger.info(f"   评估完成 (epoch={epoch_name})")
                    return metrics
                except Exception as e:
                    self.logger.warning(f"读取JSON文件失败: {e}")

            self.logger.warning(f"JSON文件不存在: {json_path}")
            return None
        except Exception as e:
            self.logger.warning(f"评估出错: {str(e)}")
            return None

    def _compare_with_previous(self, current_metrics, config_name):
        """与上一次评估结果对比"""
        if current_metrics is None:
            return None

        prev_path = f'./test_results/optimized/{config_name}/latest_eval.json'
        prev_metrics = None

        if os.path.exists(prev_path):
            try:
                import json
                with open(prev_path, 'r') as f:
                    prev_metrics = json.load(f)
            except:
                pass

        import json
        with open(prev_path, 'w') as f:
            json.dump(current_metrics, f)

        if prev_metrics is None:
            return {'type': 'first', 'current': current_metrics}

        comparison = {
            'type': 'compare',
            'previous': prev_metrics,
            'current': current_metrics,
            'changes': {}
        }

        for key in current_metrics:
            if key in prev_metrics:
                curr = current_metrics[key]
                prev = prev_metrics[key]
                change = ((curr - prev) / max(prev, 0.001)) * 100
                comparison['changes'][key] = change

        return comparison

    def _print_evaluation_report(self, comparison, epoch, loss):
        """打印评估报告"""
        if comparison is None:
            return

        def fmt(val, fmt_str='.4f'):
            if val is None:
                return 'N/A'
            if isinstance(val, str):
                try:
                    return format(float(val), fmt_str)
                except:
                    return val
            return format(val, fmt_str)

        print("\n" + "="*70)
        print("实时评估报告")
        print("="*70)
        print(f"Epoch: {epoch}, Loss: {loss:.6f}")

        if comparison['type'] == 'first':
            print("\n首次评估结果:")
            current = comparison['current']
            psnr = current.get('psnr', current.get('psnr_mri', 'N/A'))
            ssim = current.get('ssim', current.get('ssim_mri', 'N/A'))
            print(f"   整体质量: PSNR={fmt(psnr, '.2f')}, SSIM={fmt(ssim, '.4f')}")

            has_detailed = 'psnr_mri' in current
            if has_detailed:
                print(f"   MRI保真度: PSNR={fmt(current.get('psnr_mri', 'N/A'), '.2f')}, "
                      f"SSIM={fmt(current.get('ssim_mri', 'N/A'), '.4f')}")
                print(f"   SPE保真度: PSNR={fmt(current.get('psnr_spe', 'N/A'), '.2f')}, "
                      f"SSIM={fmt(current.get('ssim_spe', 'N/A'), '.4f')}")
                print(f"   模态差距: {fmt(current.get('ssim_gap', 'N/A'), '.2f')}%")
            else:
                print(f"   (详细MRI/SPE保真度将在后续评估中显示)")

        else:
            print("\n与上一次评估对比:")
            changes = comparison['changes']

            if 'psnr' in changes:
                key = 'psnr'
                change = changes[key]
                arrow = "up" if change > 0 else "down" if change < 0 else "same"
                status = "ok" if abs(change) < 1 else "warn"
                print(f"   {status} {key}: {change:+.2f}% ({arrow})")
            if 'ssim' in changes:
                key = 'ssim'
                change = changes[key]
                arrow = "up" if change > 0 else "down" if change < 0 else "same"
                status = "ok" if abs(change) < 1 else "warn"
                print(f"   {status} {key}: {change:+.2f}% ({arrow})")

            print(f"\n当前指标:")
            current = comparison['current']
            psnr = current.get('psnr', current.get('psnr_mri', 'N/A'))
            ssim = current.get('ssim', current.get('ssim_mri', 'N/A'))
            print(f"   整体质量: PSNR={fmt(psnr, '.2f')}, SSIM={fmt(ssim, '.4f')}")

            has_detailed = 'psnr_mri' in current
            if has_detailed:
                print(f"   MRI保真度: PSNR={fmt(current.get('psnr_mri', 'N/A'), '.2f')}, "
                      f"SSIM={fmt(current.get('ssim_mri', 'N/A'), '.4f')}")
                print(f"   SPE保真度: PSNR={fmt(current.get('psnr_spe', 'N/A'), '.2f')}, "
                      f"SSIM={fmt(current.get('ssim_spe', 'N/A'), '.4f')}")
                print(f"   模态差距: {fmt(current.get('ssim_gap', 'N/A'), '.2f')}%")

                ssim_gap_str = current.get('ssim_gap', '100')
                ssim_gap = float(ssim_gap_str) if ssim_gap_str != 'N/A' else 100
                ssim_mri_str = current.get('ssim_mri', '0')
                ssim_mri = float(ssim_mri_str) if ssim_mri_str != 'N/A' else 0

                print("\n建议:")
                if ssim_gap > 30:
                    print("   模态差距过大！SPE过拟合，建议:")
                    print("   - 降低 ssim_weight")
                    print("   - 提高 mri_weight")
                elif ssim_gap < 10:
                    print("   模态平衡良好")
                elif ssim_mri < 0.5:
                    print("   MRI保真度偏低，建议:")
                    print("   - 提高 mri_weight")
                    print("   - 检查是否需要调整损失函数")
                else:
                    print("   训练方向正确，继续训练")
            else:
                print(f"   (详细指标将在完整测试中显示)")

        print("="*70 + "\n")


# ==================== 消融实验配置 ====================

with open(os.path.join(PROJECT_DIR, "configs", "main.json"), encoding="utf-8") as _config_file:
    OPTIMIZED_CONFIGS = {"main": json.load(_config_file)}


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CAS-Mamba 优化训练')

    parser.add_argument('--config', type=str, default='main',
                        choices=list(OPTIMIZED_CONFIGS.keys()),
                        help='训练配置')

    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的checkpoint')

    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率')
    parser.add_argument('--ssim-weight', type=float, default=None,
                        help='SSIM权重')

    parser.add_argument('--eval', action='store_true', default=True,
                        help='启用实时评估 (默认启用)')
    parser.add_argument('--no-eval', action='store_false', dest='eval',
                        help='禁用实时评估')

    return parser.parse_args()


def main():
    args = parse_args()

    if args.config in OPTIMIZED_CONFIGS:
        config = OPTIMIZED_CONFIGS[args.config].copy()
        print(f"\n使用优化配置: {args.config}")
    else:
        config = OPTIMIZED_CONFIGS['main'].copy()
        print(f"\n使用默认配置: ablation_baseline")

    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.lr:
        config['learning_rate'] = args.lr
    if args.ssim_weight:
        config['ssim_weight'] = args.ssim_weight

    env_dataset = os.getenv('SPE_MRI_DATASET_ROOT')
    if env_dataset:
        config['dataset_root'] = env_dataset
        print(f"使用环境变量数据集路径: {env_dataset}")

    print(f"\n模型: {config['model_name']}")
    print(f"轮数: {config['epochs']}")
    print(f"批次: {config['batch_size']}")
    print(f"学习率: {config['learning_rate']}")
    print(f"SSIM权重: {config['ssim_weight']}")
    print(f"保存: {config['save_dir']}")
    print(f"\nGSC: {config.get('use_gsc', False)}")
    print(f"实时评估: {'开启' if args.eval else '关闭'}")

    trainer = CASMambaTrainer(config, enable_eval=args.eval)

    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"\n恢复训练 (epoch={checkpoint['epoch']})")

        reset_count = trainer._reset_nan_weights()
        if reset_count > 0:
            print(f"检测到 {reset_count} 个GSC权重为NaN，已重置")

    trainer.train()
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
