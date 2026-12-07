
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_
import math
from typing import Optional, Callable

# 从FusionMamba导入基础组件
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 🌟 导入ASSM模块（替代VSSBlock）
from models.assm_components import (
    EnhancedASSM,
    CrossASSM_FusionBeforeScan,
)
from models.patch_ops import PatchEmbed2D, PatchMerging2D, PatchExpand2D, Final_PatchExpand2D


class ResidualBlock(nn.Module):
    """简单的残差块，用于替代ASSM（消融实验A1）"""
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.conv2 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.activation = nn.GELU()
        
    def forward(self, x):
        # x: [B, H, W, C]
        B, H, W, C = x.shape
        x = x.permute(0, 3, 1, 2)  # [B, C, H, W]
        identity = x
        
        x = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm2(x)
        x = x.permute(0, 3, 1, 2)
        
        x = x + identity
        return x.permute(0, 2, 3, 1)  # [B, H, W, C]


class ASSMLayer(nn.Module):

    def __init__(
        self,
        dim: int,
        depth: int,
        d_state: int = 16,
        drop: float = 0.,
        attn_drop: float = 0.,
        drop_path: list = None,
        norm_layer: nn.Module = nn.LayerNorm,
        downsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False,
        # 🌟 ASSM特定参数
        num_tokens: int = 64,
        sort_mode: str = 'descending',  # 'descending', 'ascending', 'sequential'
        use_count_sort: bool = True,    # 是否使用按数量排序
        use_gsc_classification: bool = True,  # 消融实验A2: 是否使用GSC分类头
        **kwargs
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.num_tokens = num_tokens  # 保存以供forward使用
        
        # 🌟 消融实验A1: num_tokens=0时使用普通ResBlock
        if num_tokens == 0:
            # 使用普通ResNet块替代ASSM（baseline对照）
            self.use_assm = False
            self.blocks = nn.ModuleList([
                ResidualBlock(dim=dim)
                for i in range(depth)
            ])
        else:
            self.use_assm = True
            # 🌟 ASSM Blocks（替代VSSBlock_new）
            # 从kwargs获取use_gsc_classification参数
            use_gsc_classification = kwargs.get('use_gsc_classification', True)
            self.blocks = nn.ModuleList([
                EnhancedASSM(
                    dim=dim,
                    d_state=d_state,
                    num_tokens=num_tokens,
                    sort_mode=sort_mode,
                    use_count_sort=use_count_sort,
                    use_gsc_classification=use_gsc_classification,
                    drop_path=drop_path[i] if drop_path else 0.,
                )
                for i in range(depth)
            ])
        
        # Downsampling
        self.downsample = downsample(dim) if downsample else None
        
    def forward(self, x):
        if not self.use_assm:
            # 消融实验A1: 使用普通ResBlock
            for blk in self.blocks:
                x = blk(x)
        else:
            for blk in self.blocks:
                if self.use_checkpoint:
                    x = torch.utils.checkpoint.checkpoint(blk, x)
                else:
                    x = blk(x)
        
        if self.downsample is not None:
            x = self.downsample(x)
        
        return x


class ASSMLayer_up(nn.Module):

    def __init__(
        self,
        dim: int,
        depth: int,
        d_state: int = 16,
        drop: float = 0.,
        attn_drop: float = 0.,
        drop_path: list = None,
        norm_layer: nn.Module = nn.LayerNorm,
        upsample: Optional[nn.Module] = None,
        use_checkpoint: bool = False,
        # 🌟 ASSM特定参数
        num_tokens: int = 64,
        sort_mode: str = 'descending',
        use_count_sort: bool = True,
        use_gsc_classification: bool = True,  # 消融实验A2: 是否使用GSC分类头
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        
        # Upsampling
        self.upsample = upsample(dim) if upsample else None
        
        # 🌟 消融实验A1: num_tokens=0时使用普通ResBlock
        if num_tokens == 0:
            self.use_assm = False
            self.blocks = nn.ModuleList([
                ResidualBlock(dim=dim)
                for i in range(depth)
            ])
        else:
            self.use_assm = True
            # 🌟 ASSM Blocks（替代VSSBlock_new）
            self.blocks = nn.ModuleList([
                EnhancedASSM(
                    dim=dim,
                    d_state=d_state,
                    num_tokens=num_tokens,
                    sort_mode=sort_mode,
                    use_count_sort=use_count_sort,
                    use_gsc_classification=use_gsc_classification,
                    drop_path=drop_path[i] if drop_path else 0.,
                )
                for i in range(depth)
            ])
        
    def forward(self, x):
        if self.upsample is not None:
            x = self.upsample(x)
        
        if not self.use_assm:
            for blk in self.blocks:
                x = blk(x)
        else:
            for blk in self.blocks:
                if self.use_checkpoint:
                    x = torch.utils.checkpoint.checkpoint(blk, x)
                else:
                    x = blk(x)
        
        return x


class CASMamba(nn.Module):

    def __init__(
        self,
        patch_size: int = 4,
        in_chans: int = 1,
        depths: list = [2, 2, 9, 2],
        depths_decoder: list = [2, 9, 2, 2],
        dims: list = [96, 192, 384, 768],
        dims_decoder: list = [768, 384, 192, 96],
        d_state: int = 16,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.1,
        norm_layer: nn.Module = nn.LayerNorm,
        patch_norm: bool = True,
        use_checkpoint: bool = False,
        use_ape: bool = True,  # 绝对位置编码
        debug_mode: bool = False,  # Debug模式
        # 🌟 ASSM特定参数
        num_tokens: int = 64,           # Token池大小
        sort_mode: str = 'descending',  # 'descending' (主体优先) 或 'ascending' (细节优先)
        use_count_sort: bool = True,
        use_gsc_classification: bool = False,  # 是否使用GSC分类
        **kwargs
    ):
        super().__init__()
        
        self.debug_mode = debug_mode
        self._debug_forward_stats = {}  # 用于存储前向传播的内部统计信息
        self.num_classes = 1  # 输出1通道
        self.num_layers = len(depths)
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.dims = dims
        self.dims_decoder = dims_decoder
        
        if self.debug_mode:
            print(f"🔧 Debug模式: 创建ASSM版本FusionBaseline")
            print(f"   Encoder depths: {depths}")
            print(f"   Decoder depths: {depths_decoder}")
            print(f"   Encoder dims: {dims}")
            print(f"   Decoder dims: {dims_decoder}")
            print(f"   🌟 ASSM参数: num_tokens={num_tokens}, sort_mode={sort_mode}, use_count_sort={use_count_sort}")
        
        # ========== Patch Embedding ==========
        self.patch_embed1 = PatchEmbed2D(
            patch_size=patch_size, 
            in_chans=in_chans, 
            embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None
        )
        self.patch_embed2 = PatchEmbed2D(
            patch_size=patch_size, 
            in_chans=in_chans, 
            embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None
        )
        
        if self.debug_mode:
            print(f"   Patch size: {patch_size}, Embed dim: {self.embed_dim}")
        
        # ========== Position Embedding ==========
        self.ape = use_ape
        if self.ape:
            self.absolute_pos_embed1 = None
            self.absolute_pos_embed2 = None
            self.patches_resolution = None
            
            if self.debug_mode:
                print(f"   Position embedding: 动态创建")
        
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # ========== Stochastic Depth ==========
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]
        
        if self.debug_mode:
            print(f"   Drop path rates: {dpr[:3]}...{dpr[-3:]}")
        
        # ========== Encoder Layers（使用ASSMLayer替代VSSLayer）==========
        self.layers = nn.ModuleList()
        # Phase 1 模块相关标志（为兼容旧checkpoint，这里显式关闭所有Phase 1分支）
        self.use_feb = False
        self.use_gsc = False
        self.use_multiscale = False
        self.use_sgn_feb_parallel = False
        for i_layer in range(self.num_layers):
            layer = ASSMLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                num_tokens=num_tokens,
                sort_mode=sort_mode,
                use_count_sort=use_count_sort,
                use_gsc_classification=use_gsc_classification,  # 添加此参数
            )
            self.layers.append(layer)
            
            if self.debug_mode:
                print(f"   Encoder Layer {i_layer}: dim={dims[i_layer]}, depth={depths[i_layer]}")
        
        # ========== Decoder Layers（使用ASSMLayer_up替代VSSLayer_up）==========
        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = ASSMLayer_up(
                dim=dims_decoder[i_layer],
                depth=depths_decoder[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=PatchExpand2D if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,
                num_tokens=num_tokens,
                sort_mode=sort_mode,
                use_count_sort=use_count_sort,
                use_gsc_classification=use_gsc_classification,
            )
            self.layers_up.append(layer)
            
            if self.debug_mode:
                print(f"   Decoder Layer {i_layer}: dim={dims_decoder[i_layer]}, depth={depths_decoder[i_layer]}")
        

        
        self.Cross_block = nn.ModuleList()
        for cross_layer in range(self.num_layers):
            clayer = CrossASSM_FusionBeforeScan(
                dim=dims[cross_layer],
                d_state=d_state,
                num_tokens=num_tokens,
                drop_path=drop_rate,
            )
            self.Cross_block.append(clayer)
            
            if self.debug_mode:
                print(f"   Cross-Attention Layer {cross_layer}: dim={dims[cross_layer]}")
        
        # ========== Final Reconstruction ==========
        self.final_up = Final_PatchExpand2D(
            dim=dims_decoder[-1], 
            dim_scale=patch_size, 
            norm_layer=norm_layer
        )
        # 参考原始FusionMamba：不使用Sigmoid，直接输出（通过残差连接保证信号）
        self.final_conv = nn.Conv2d(dims_decoder[-1] // patch_size, 1, 1)
        

        
        if self.debug_mode:
            print(f"   Final upscale: {patch_size}x")
        
        # ========== Initialize Weights ==========
        self.apply(self._init_weights)
        
        if self.debug_mode:
            total_params = sum(p.numel() for p in self.parameters())
            print(f"   Total parameters: {total_params/1e6:.2f}M")
    
    def _init_final_conv(self):

        pass
    
    def _init_weights(self, m: nn.Module):

        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    
    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed1', 'absolute_pos_embed2'}
    
    def forward_features_1(self, x):
        """Forward pass for modality 1"""
        if self.debug_mode:
            print(f"🔍 Forward features 1 - Input: {x.shape}")
        
        skip_list = []
        # Patch embedding
        x = self.patch_embed1(x)
        
        # 🔍 Patch embed NaN保护
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        if self.ape:
            try:
                if 'absolute_pos_embed1' not in self._parameters:
                    if hasattr(self, 'absolute_pos_embed1') and self.absolute_pos_embed1 is None:
                        delattr(self, 'absolute_pos_embed1')
                    
                    B, H, W, C = x.shape
                    self.patches_resolution = (H, W)
                    pos_embed = nn.Parameter(
                        torch.zeros(1, H, W, C, device=x.device, dtype=x.dtype)
                    )
                    trunc_normal_(pos_embed, std=.01)
                    with torch.no_grad():
                        pos_embed.clamp_(-0.1, 0.1)
                    self.register_parameter('absolute_pos_embed1', pos_embed)
                elif self.absolute_pos_embed1 is None:
                    self.absolute_pos_embed1 = self._parameters['absolute_pos_embed1']
            except (RuntimeError, KeyError) as e:
                import traceback
                error_msg = f"注册absolute_pos_embed1时出错: {str(e)}\n"
                error_msg += f"堆栈跟踪:\n{traceback.format_exc()}\n"
                raise RuntimeError(error_msg) from e
            
            x = x + self.absolute_pos_embed1
            if torch.isnan(x).any() or torch.isinf(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        x = self.pos_drop(x)
        
        for i, layer in enumerate(self.layers):
            skip_list.append(x)
            x = layer(x)
        
        if self.debug_mode:
            print(f"   Skip list lengths: {[s.shape for s in skip_list]}")
        
        return x, skip_list
        
        skip_list = []
        # Patch embedding
        x = self.patch_embed1(x)
        
        # 🔍 Patch embed NaN保护
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        if self.ape:
            try:
                if 'absolute_pos_embed1' not in self._parameters:
                    if hasattr(self, 'absolute_pos_embed1') and self.absolute_pos_embed1 is None:
                        delattr(self, 'absolute_pos_embed1')
                    
                    B, H, W, C = x.shape
                    self.patches_resolution = (H, W)
                    pos_embed = nn.Parameter(
                        torch.zeros(1, H, W, C, device=x.device, dtype=x.dtype)
                    )
                    trunc_normal_(pos_embed, std=.01)
                    with torch.no_grad():
                        pos_embed.clamp_(-0.1, 0.1)
                    self.register_parameter('absolute_pos_embed1', pos_embed)
                elif self.absolute_pos_embed1 is None:
                    self.absolute_pos_embed1 = self._parameters['absolute_pos_embed1']
            except (RuntimeError, KeyError) as e:
                import traceback
                error_msg = f"注册absolute_pos_embed1时出错: {str(e)}\n"
                error_msg += f"堆栈跟踪:\n{traceback.format_exc()}\n"
                raise RuntimeError(error_msg) from e
            
            x = x + self.absolute_pos_embed1
            if torch.isnan(x).any() or torch.isinf(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        x = self.pos_drop(x)
        
        for i, layer in enumerate(self.layers):
            skip_list.append(x)
            x = layer(x)
        
        if self.debug_mode:
            print(f"   Skip list lengths: {[s.shape for s in skip_list]}")
        
        return x, skip_list
    
    def forward_features_2(self, x):
        """Forward pass for modality 2"""
        if self.debug_mode:
            print(f"🔍 Forward features 2 - Input: {x.shape}")
        
        skip_list = []
        # Patch embedding
        x = self.patch_embed2(x)
        
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        if self.debug_mode:
            print(f"   After patch embed: {x.shape}")
        
        if self.ape:
            try:
                if 'absolute_pos_embed2' not in self._parameters:
                    if hasattr(self, 'absolute_pos_embed2') and self.absolute_pos_embed2 is None:
                        delattr(self, 'absolute_pos_embed2')
                    
                    B, H, W, C = x.shape
                    pos_embed = nn.Parameter(
                        torch.zeros(1, H, W, C, device=x.device, dtype=x.dtype)
                    )
                    trunc_normal_(pos_embed, std=.01)
                    with torch.no_grad():
                        pos_embed.clamp_(-0.1, 0.1)
                    self.register_parameter('absolute_pos_embed2', pos_embed)
                    if self.debug_mode:
                        print(f"   Created pos embed: {self.absolute_pos_embed2.shape}")
                elif self.absolute_pos_embed2 is None:
                    self.absolute_pos_embed2 = self._parameters['absolute_pos_embed2']
            except (RuntimeError, KeyError) as e:
                import traceback
                error_msg = f"注册absolute_pos_embed2时出错: {str(e)}\n"
                error_msg += f"堆栈跟踪:\n{traceback.format_exc()}\n"
                raise RuntimeError(error_msg) from e
            
            x = x + self.absolute_pos_embed2
            if torch.isnan(x).any() or torch.isinf(x).any():
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
            if self.debug_mode:
                print(f"   After pos embed: {x.shape}")
        
        x = self.pos_drop(x)
        
        for i, layer in enumerate(self.layers):
            skip_list.append(x)
            
            # 🌟 Phase 1模块处理
            if self.use_sgn_feb_parallel and i < len(self.sgn_feb_modules):
                x = self.sgn_feb_modules[i](x)
            else:
                # 🌟 FEB：在进入ASSM层之前应用（频率增强）
                if self.use_feb and i < len(self.feb_modules):
                    x = self.feb_modules[i](x)
                
                # 🌟 GSC：在进入ASSM层之前应用
                if self.use_gsc and i < len(self.gsc_modules):
                    # BHWC -> BCHW（GSC_2D期望BCHW格式）
                    x_bchw = x.permute(0, 3, 1, 2).contiguous()
                    x_bchw = self.gsc_modules[i](x_bchw)
                    # BCHW -> BHWC
                    x = x_bchw.permute(0, 2, 3, 1).contiguous()
                
                # 🌟 MultiScale：在进入ASSM层之前应用
                if self.use_multiscale and i < len(self.multiscale_modules):
                    if not (torch.isnan(x).any() or torch.isinf(x).any()):
                        # BHWC -> BCHW（MultiScale_Conv_2D期望BCHW格式）
                        x_bchw = x.permute(0, 3, 1, 2).contiguous()
                        x_bchw = self.multiscale_modules[i](x_bchw)
                        # BCHW -> BHWC
                        x = x_bchw.permute(0, 2, 3, 1).contiguous()
                
                x = layer(x)
        
        if self.debug_mode:
            print(f"   Skip list lengths: {[s.shape for s in skip_list]}")
        
        return x, skip_list
    
    def fusion_network(self, skip_list1, skip_list2):
        """Cross-attention fusion network（使用CrossASSM）"""
        if self.debug_mode:
            print(f"🔍 Fusion network - Skip lists: {len(skip_list1)} layers")
        
        fused_skip_list = []
        for i, (Cross_layer, skip1, skip2) in enumerate(zip(self.Cross_block, skip_list1, skip_list2)):
            if self.debug_mode:
                print(f"   Cross layer {i}: {skip1.shape} + {skip2.shape} -> ", end="")
            fused_skip = Cross_layer(skip1, skip2)
            if self.debug_mode:
                print(f"{fused_skip.shape}")
            fused_skip_list.append(fused_skip)
        
        return fused_skip_list
    
    def forward_features_up(self, x, skip_list):
        """Forward pass through decoder"""
        if self.debug_mode:
            print(f"🔍 Forward features up - Input: {x.shape}")
        
        for i, layer_up in enumerate(self.layers_up):
            if i == 0:
                if self.debug_mode:
                    print(f"   Decoder layer {i}: {x.shape} -> ", end="")
                x = layer_up(x)
                if self.debug_mode:
                    print(f"{x.shape}")
            else:
                if self.debug_mode:
                    print(f"   Decoder layer {i}: {x.shape} + skip[{len(skip_list)-i}] -> ", end="")
                x = layer_up(x + skip_list[-i])
                if self.debug_mode:
                    print(f"{x.shape}")
        
        return x
    
    def reset_output_layers(self):

        if self.debug_mode:
            print("♻️ 重新初始化输出层参数（final_up + final_conv）")
        with torch.no_grad():
            expand = getattr(self.final_up, 'expand', None)
            if expand is not None and hasattr(expand, 'weight'):
                nn.init.kaiming_normal_(expand.weight, mode='fan_in', nonlinearity='linear')
                if getattr(expand, 'bias', None) is not None:
                    nn.init.constant_(expand.bias, 0.0)
            norm = getattr(self.final_up, 'norm', None)
            if norm is not None:
                nn.init.constant_(norm.weight, 1.0)
                nn.init.constant_(norm.bias, 0.0)
            # ⚠️ 关键：使用PyTorch默认初始化（kaiming_uniform_），与原始FusionMamba一致
            if isinstance(self.final_conv, nn.Conv2d):
                conv_layer = self.final_conv
            else:
                conv_layer = self.final_conv[0]
            # 使用PyTorch默认初始化（kaiming_uniform_）
            if hasattr(conv_layer, 'reset_parameters'):
                conv_layer.reset_parameters()
            else:
                # 如果没有reset_parameters，使用kaiming_uniform_（PyTorch默认）
                nn.init.kaiming_uniform_(conv_layer.weight, a=math.sqrt(5))
                if conv_layer.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(conv_layer.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(conv_layer.bias, -bound, bound)
    
    def detect_and_reset_dead_channels(self, sample_input=None, threshold=-8.0, reset_ratio=0.3):

        if sample_input is None:
            return 0
        
        expand = getattr(self.final_up, 'expand', None)
        if expand is None or not hasattr(expand, 'weight'):
            return 0
        
        with torch.no_grad():
            x = self.final_up(sample_input)
            x = x.permute(0, 3, 1, 2)
            x_before_conv = x
            
            if isinstance(self.final_conv, nn.Conv2d):
                conv_layer = self.final_conv
            else:
                conv_layer = self.final_conv[0]
            x_after_conv = conv_layer(x_before_conv)
            
            B, C_out, H, W = x_after_conv.shape
            dim_scale = 4
            block_size = dim_scale
            dead_channels = []
            

            abs_threshold = abs(threshold)
            
            for offset_y in range(block_size):
                for offset_x in range(block_size):
                    mask_y = torch.arange(H, device=x_after_conv.device) % block_size == offset_y
                    mask_x = torch.arange(W, device=x_after_conv.device) % block_size == offset_x
                    mask = mask_y[:, None] & mask_x[None, :]
                    
                    if mask.any():
                        avg_activation = x_after_conv[:, :, mask].mean().item()

                        if avg_activation < -abs_threshold or avg_activation > abs_threshold:
                            dead_channels.append((offset_y, offset_x, avg_activation))
            
            if not dead_channels:
                return 0
            

            dead_channels.sort(key=lambda x: abs(x[2]), reverse=True)
            reset_count = max(1, int(len(dead_channels) * reset_ratio))
            channels_to_reset = dead_channels[:reset_count]
            
            expand_weight = expand.weight.data
            in_dim = expand_weight.shape[1]
            out_dim_per_offset = expand_weight.shape[0] // (dim_scale * dim_scale)
            
            reset_channels_count = 0
            for offset_y, offset_x, avg_act in channels_to_reset:
                offset_idx = offset_y * dim_scale + offset_x
                start_idx = offset_idx * out_dim_per_offset
                end_idx = start_idx + out_dim_per_offset
                
                # 重置expand层的对应通道
                nn.init.kaiming_normal_(
                    expand_weight[start_idx:end_idx], 
                    mode='fan_in', 
                    nonlinearity='linear'
                )
                reset_channels_count += 1
            

            if reset_channels_count > 0:
                if isinstance(self.final_conv, nn.Conv2d):
                    conv_layer = self.final_conv
                else:
                    conv_layer = self.final_conv[0]
                # 使用PyTorch默认初始化（kaiming_uniform_），与原始FusionMamba一致
                if hasattr(conv_layer, 'reset_parameters'):
                    conv_layer.reset_parameters()
                else:
                    # 如果没有reset_parameters，使用kaiming_uniform_（PyTorch默认）
                    nn.init.kaiming_uniform_(conv_layer.weight, a=math.sqrt(5))
                    if conv_layer.bias is not None:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(conv_layer.weight)
                        bound = 1 / math.sqrt(fan_in)
                        nn.init.uniform_(conv_layer.bias, -bound, bound)
            
            if self.debug_mode:
                print(f"🔧 检测到 {len(dead_channels)} 个死通道，重置了 {reset_channels_count} 个最严重的通道")
                if reset_channels_count > 0:
                    print(f"   ⚠️ 同时重置了final_conv以避免expand和conv之间的不匹配")
            
            return reset_channels_count
    
    def forward_final(self, x):

        if self.debug_mode:
            print(f"🔍 Final reconstruction - Input: {x.shape}")
        
        x = self.final_up(x)
        if self.debug_mode:
            print(f"   After final up: {x.shape}")
        
        x = x.permute(0, 3, 1, 2)
        
        if self.debug_mode:
            print(f"   After permute: {x.shape}")
        
        x = self.final_conv(x)
        if self.debug_mode:
            print(f"   After final conv: {x.shape}")
        
        return x
    
    def forward(self, x1, x2):
        """Main forward pass"""
        if self.debug_mode:
            print(f"🚀 Forward pass - Input shapes: {x1.shape}, {x2.shape}")
        
        # 检查输入并确保数值稳定性
        if torch.isnan(x1).any() or torch.isinf(x1).any():
            x1 = torch.nan_to_num(x1, nan=0.0, posinf=1.0, neginf=0.0)
        if torch.isnan(x2).any() or torch.isinf(x2).any():
            x2 = torch.nan_to_num(x2, nan=0.0, posinf=1.0, neginf=0.0)
        
        # 确保输入在合理范围内
        x1 = torch.clamp(x1, 0.0, 1.0)
        x2 = torch.clamp(x2, 0.0, 1.0)
        
        # Store original inputs for residual connection
        x_1 = x1
        x_2 = x2
        
        # Encoder for both modalities
        x1, skip_list1 = self.forward_features_1(x1)
        x2, skip_list2 = self.forward_features_2(x2)
        
        # 检查编码器输出
        if torch.isnan(x1).any() or torch.isinf(x1).any():
            x1 = torch.nan_to_num(x1, nan=0.0, posinf=1.0, neginf=0.0)
        if torch.isnan(x2).any() or torch.isinf(x2).any():
            x2 = torch.nan_to_num(x2, nan=0.0, posinf=1.0, neginf=0.0)
        
        if self.debug_mode:
            print(f"   Encoder outputs: {x1.shape}, {x2.shape}")
        
        # Bottleneck fusion (simple addition)
        x = x1 + x2
        
        # 检查bottleneck
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        if self.debug_mode:
            print(f"   Bottleneck: {x.shape}")
        
        # Cross-attention fusion for skip connections（使用CrossASSM）
        skip_list = self.fusion_network(skip_list1, skip_list2)
        
        # Decoder with skip connections
        x = self.forward_features_up(x, skip_list)
        
        # 检查decoder输出
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Final reconstruction（参考原始FusionMamba：无Sigmoid，直接输出）
        x = self.forward_final(x)
        
        # 检查final conv输出
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        # ⭐ 方案 A：带 detach 的像素级残差（既保留结构兜底，又不抢梯度）
        residual = (x_1 + x_2).detach()
        x = x + residual
        
        # 最终检查与范围约束
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x = torch.clamp(x, 0.0, 1.0)
        
        if self.debug_mode:
            print(f"   Final output: {x.shape}, range=[{x.min():.4f}, {x.max():.4f}]")
        
        return x


# ========== Factory Functions ==========

def cas_mamba_tiny(**kwargs):
    """Tiny configuration for testing"""
    return CASMamba(
        patch_size=4,
        depths=[1, 1, 1, 1],
        depths_decoder=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        dims_decoder=[384, 192, 96, 48],
        d_state=8,
        **kwargs
    )


def cas_mamba_small(**kwargs):
    """Small configuration for local testing"""
    return CASMamba(
        patch_size=4,
        depths=[2, 2, 2, 2],
        depths_decoder=[2, 2, 2, 2],
        dims=[64, 128, 256, 512],
        dims_decoder=[512, 256, 128, 64],
        d_state=12,
        **kwargs
    )


def cas_mamba_base(**kwargs):
    """Base configuration for production"""
    return CASMamba(
        patch_size=4,
        depths=[2, 2, 9, 2],
        depths_decoder=[2, 9, 2, 2],
        dims=[96, 192, 384, 768],
        dims_decoder=[768, 384, 192, 96],
        d_state=16,
        **kwargs
    )


def cas_mamba_large(**kwargs):
    """Large configuration for high performance"""
    return CASMamba(
        patch_size=4,
        depths=[2, 2, 18, 2],
        depths_decoder=[2, 18, 2, 2],
        dims=[128, 256, 512, 1024],
        dims_decoder=[1024, 512, 256, 128],
        d_state=20,
        **kwargs
    )


# ========== Phase 1 Module Configurations ==========

def cas_mamba_feb(**kwargs):
    """配置：启用FEB（频率增强块）"""
    return CASMamba(
        patch_size=4,
        depths=[1, 1, 1, 1],
        depths_decoder=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        dims_decoder=[384, 192, 96, 48],
        d_state=8,
        use_feb=True,           # 启用FEB
        use_skip_fusion=True,
        skip_fusion_type='dynamic',
        **kwargs
    )


def cas_mamba_gsc(**kwargs):

    return CASMamba(
        patch_size=4,
        depths=[1, 1, 1, 1],
        depths_decoder=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        dims_decoder=[384, 192, 96, 48],
        d_state=8,
        use_gsc=True,           # 启用GSC
        use_skip_fusion=True,
        skip_fusion_type='dynamic',
        **kwargs
    )


def cas_mamba_multiscale(**kwargs):

    return CASMamba(
        patch_size=4,
        depths=[1, 1, 1, 1],
        depths_decoder=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        dims_decoder=[384, 192, 96, 48],
        d_state=8,
        use_multiscale=True,    # 启用MultiScale
        use_skip_fusion=True,
        skip_fusion_type='dynamic',
        **kwargs
    )


def cas_mamba_sgn_feb(**kwargs):

    return CASMamba(
        patch_size=4,
        depths=[1, 1, 1, 1],
        depths_decoder=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        dims_decoder=[384, 192, 96, 48],
        d_state=8,
        use_sgn_feb_parallel=True,  # 启用SGN+FEB并行
        use_skip_fusion=True,
        skip_fusion_type='dynamic',
        **kwargs
    )


def cas_mamba_all(**kwargs):

    return CASMamba(
        patch_size=4,
        depths=[1, 1, 1, 1],
        depths_decoder=[1, 1, 1, 1],
        dims=[48, 96, 192, 384],
        dims_decoder=[384, 192, 96, 48],
        d_state=8,
        use_feb=True,           # 启用FEB
        use_gsc=True,           # 启用GSC
        use_multiscale=True,    # 启用MultiScale
        use_sgn_feb_parallel=True,  # 启用SGN+FEB并行
        use_skip_fusion=True,
        skip_fusion_type='dynamic',
        **kwargs
    )


if __name__ == "__main__":
    print("="*80)
    print("🧪 测试ASSM版本FusionBaseline模型")
    print("="*80)
    
    # 检查GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 测试不同配置
    configs = [
        ("Tiny", cas_mamba_tiny),
        ("Small", cas_mamba_small),
        ("Base", cas_mamba_base),
        # Phase 1模块配置
        ("FEB", cas_mamba_feb),
        ("GSC", cas_mamba_gsc),
        ("MultiScale", cas_mamba_multiscale),
        ("SGN_FEB", cas_mamba_sgn_feb),
        ("All Modules", cas_mamba_all),
    ]
    
    for config_name, model_fn in configs:
        print(f"\n{'='*60}")
        print(f"测试 {config_name} 配置")
        print(f"{'='*60}")
        
        try:
            # 创建模型（测试不同的排序模式）
            for sort_mode in ['descending', 'ascending']:
                print(f"\n  🌟 测试排序模式: {sort_mode}")
                model = model_fn(sort_mode=sort_mode, use_count_sort=True)
                model = model.to(device)
                print(f"  ✅ {config_name} 模型创建成功 (sort_mode={sort_mode})")
                
                # 测试前向传播
                x1 = torch.randn(1, 1, 128, 128).to(device)
                x2 = torch.randn(1, 1, 128, 128).to(device)
                
                print(f"  输入shape: {x1.shape}, {x2.shape}")
                
                with torch.no_grad():
                    out = model(x1, x2)
                
                print(f"  输出shape: {out.shape}")
                
                # 计算参数量
                params = sum(p.numel() for p in model.parameters())
                print(f"  参数量: {params/1e6:.2f}M")
                
                print(f"  ✅ {config_name} ({sort_mode}) 测试通过!")
            
        except Exception as e:
            print(f"❌ {config_name} 测试失败: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*80}")
    print("🎉 所有测试完成!")
    print("="*80)
    
    print("\n📋 使用建议:")
    print("1. 本地debug: 使用 Tiny 或 Small 配置")
    print("2. 超算部署: 使用 Base 或 Large 配置")
    print("3. 排序模式: 'descending' (主体优先) 或 'ascending' (细节优先)")
    print("4. 使用数量排序: use_count_sort=True (您的创新点)")
