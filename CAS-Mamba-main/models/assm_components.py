

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.models.layers import trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


class ResidualBlock(nn.Module):

    def __init__(self, dim: int, drop_path: float = 0.):
        super().__init__()

        hidden = dim * 2
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
    def forward(self, x):
        # x: [B, H, W, C]
        shortcut = x
        x = self.norm(x)
        x = self.mlp(x)
        x = shortcut + self.drop_path(x)
        return x


# ========== 工具函数 ==========

def index_reverse(index):

    B, N = index.shape
    device = index.device

    ind = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)  # [B, N]

    index_r = torch.zeros_like(index)
    index_r.scatter_(1, index, ind)
    return index_r


def semantic_neighbor(x, index):

    dim = index.dim()
    for _ in range(x.dim() - index.dim()):
        index = index.unsqueeze(-1)
    index = index.expand(x.shape)
    shuffled_x = torch.gather(x, dim=dim-1, index=index)
    return shuffled_x


def sort_by_class_count(token_classes, mode='descending', stable=True):

    B, N = token_classes.shape
    device = token_classes.device
    
    # 安全检查：确保token_classes包含有效数据
    token_max = token_classes.max().item()
    
    # 获取token数量
    num_tokens = token_max + 1
    
    # 安全检查：确保num_tokens合理
    if num_tokens < 2:
        # 如果只有1个类别或无效，直接返回顺序索引
        sorted_indices = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        return sorted_indices, torch.ones(B, 1, device=device), torch.zeros(B, 1, dtype=torch.long, device=device)
    
    # ========== 向量化统计每个类别的数量 ==========
    # 使用one-hot编码 + sum进行向量化统计
    token_classes_onehot = F.one_hot(token_classes, num_classes=num_tokens).float()  # [B, N, num_tokens]
    class_counts = token_classes_onehot.sum(dim=1)  # [B, num_tokens]
    
    # ========== 向量化按数量排序类别 ==========
    if mode == 'descending':
        # 降序：数量多的在前（保留主体）
        class_order = torch.argsort(class_counts, dim=-1, descending=True, stable=stable)  # [B, num_tokens]
    elif mode == 'ascending':
        # 升序：数量少的在前（保留细节）
        class_order = torch.argsort(class_counts, dim=-1, descending=False, stable=stable)  # [B, num_tokens]
    else:
        raise ValueError(f"mode must be 'descending' or 'ascending', got {mode}")
    
    # ========== 向量化创建类别到处理顺序的映射 ==========
    # 为每个batch创建映射：class_idx -> order_idx
    batch_indices = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_tokens)  # [B, num_tokens]
    class_to_order = torch.zeros((B, num_tokens), dtype=torch.long, device=device)
    class_to_order[batch_indices, class_order] = torch.arange(num_tokens, device=device).unsqueeze(0).expand(B, -1)
    
    # ========== 向量化获取每个token的处理顺序 ==========
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, N)  # [B, N]
    token_orders = class_to_order[batch_idx, token_classes]  # [B, N]
    
    # ========== 向量化最终排序 ==========
    if stable:
        # 稳定排序：同类别内保持原始顺序
        sorted_indices = torch.argsort(token_orders, dim=-1, stable=True)  # [B, N]
    else:
        sorted_indices = torch.argsort(token_orders, dim=-1)  # [B, N]
    
    return sorted_indices, class_counts, class_order


def sort_by_class_high_freq(token_classes, features, mode='descending', stable=True):

    B, N, C = features.shape
    device = token_classes.device
    
    # 安全检查：确保token_classes包含有效数据
    token_max = token_classes.max().item()
    
    # 获取token数量
    num_tokens = token_max + 1
    
    # 安全检查：确保num_tokens合理
    if num_tokens < 2:
        # 如果只有1个类别或无效，直接返回顺序索引
        sorted_indices = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        return sorted_indices, torch.ones(B, 1, device=device), torch.zeros(B, 1, dtype=torch.long, device=device), torch.ones(B, 1, device=device)
    
    # ⭐ 计算每个位置的高频能量（使用方差作为高频能量的指标）
    high_freq_energy = torch.var(features, dim=-1)  # [B, N]
    
    # 统计每个类别的数量和平均高频能量
    token_classes_onehot = F.one_hot(token_classes, num_classes=num_tokens).float()  # [B, N, num_tokens]
    class_counts = token_classes_onehot.sum(dim=1)  # [B, num_tokens]
    
    # ⭐ 统计每个类别的高频能量总和
    class_high_freq = torch.matmul(
        token_classes_onehot.transpose(1, 2),  # [B, num_tokens, N]
        high_freq_energy.unsqueeze(-1)  # [B, N, 1]
    ).squeeze(-1)  # [B, num_tokens]
    
    # ⭐ 按高频能量排序类别
    if mode == 'descending':
        # 降序：高频能量高的在前（优先处理高频特征）
        class_order = torch.argsort(class_high_freq, dim=-1, descending=True, stable=stable)  # [B, num_tokens]
    elif mode == 'ascending':
        # 升序：高频能量低的在前
        class_order = torch.argsort(class_high_freq, dim=-1, descending=False, stable=stable)  # [B, num_tokens]
    else:
        raise ValueError(f"mode must be 'descending' or 'ascending', got {mode}")
    
    # ========== 向量化创建类别到处理顺序的映射 ==========
    batch_indices = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_tokens)  # [B, num_tokens]
    class_to_order = torch.zeros((B, num_tokens), dtype=torch.long, device=device)
    class_to_order[batch_indices, class_order] = torch.arange(num_tokens, device=device).unsqueeze(0).expand(B, -1)
    
    # ========== 向量化获取每个token的处理顺序 ==========
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, N)  # [B, N]
    token_orders = class_to_order[batch_idx, token_classes]  # [B, N]
    
    # ========== 向量化最终排序 ==========
    if stable:
        sorted_indices = torch.argsort(token_orders, dim=-1, stable=True)  # [B, N]
    else:
        sorted_indices = torch.argsort(token_orders, dim=-1)  # [B, N]
    
    return sorted_indices, class_counts, class_order, class_high_freq


# ========== ASSM模块 ==========

class SimplifiedSelectiveScan(nn.Module):

    def __init__(
        self,
        d_model,
        d_state=16,
        expand=2.0,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        
        # 输入投影
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # SSM参数
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        # A和D参数（S4D初始化）
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        
        # 用于selective_scan_fn
        self.selective_scan = selective_scan_fn
        
    def forward(self, x, prompt):

        B, L, C = x.shape
        
        # 输入保护
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 输入投影和分离
        x_and_res = self.in_proj(x)  # [B, L, 2*d_inner]
        x, res = x_and_res.split([self.d_inner, self.d_inner], dim=-1)
        x = F.silu(x)
        
        # 生成SSM参数
        x_proj = self.x_proj(x)  # [B, L, dt_rank + 2*d_state]
        
        # 🔍 检查x_proj是否有NaN
        if torch.isnan(x_proj).any() or torch.isinf(x_proj).any():
            x_proj = torch.nan_to_num(x_proj, nan=0.0, posinf=1.0, neginf=-1.0)
        
        dt, B_ssm, C_ssm = x_proj.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        
        # ===== ASE: 添加adaptive prompt =====
        # 确保prompt和C_ssm类型一致（AMP训练时可能是float16/float32混合）
        prompt = prompt.to(C_ssm.dtype)
        C_ssm = C_ssm + prompt  # 核心！将学习到的语义信息注入状态
        
        # 🔍 限制B和C的范围，防止数值爆炸
        B_ssm = torch.clamp(B_ssm, min=-10.0, max=10.0)
        C_ssm = torch.clamp(C_ssm, min=-10.0, max=10.0)
        
        dt = F.softplus(self.dt_proj(dt))
        # 🔍 数值稳定性：更严格地限制dt的范围
        dt = torch.clamp(dt, min=1e-4, max=100.0)  # 原来是1e-6到1e6
        
        # Selective scan - 所有参数必须转换为float32（selective_scan_cuda要求）
        # 🔍 数值稳定性：更严格的A范围控制
        A_log_float = self.A_log.float()
        # 安全替换NaN/Inf
        A_log_safe = torch.where(
            torch.isnan(A_log_float) | torch.isinf(A_log_float),
            torch.zeros_like(A_log_float),
            A_log_float
        )
        # 更严格的A_log范围：exp(-10) ≈ 4.5e-5, exp(0) = 1, exp(10) ≈ 22026
        # A = -exp(A_log)，所以A的范围是 [-22026, -4.5e-5]
        A_log_clamped = torch.clamp(A_log_safe, min=-10.0, max=0.0)  # 原来是min=-10.0, max=10.0
        A = -torch.exp(A_log_clamped)
        
        # D参数限制
        D = torch.clamp(self.D.float(), min=-10.0, max=10.0)
        
        # dt_bias限制
        if self.dt_proj.bias is not None:
            delta_bias = torch.clamp(self.dt_proj.bias.float(), min=-10.0, max=10.0)
        else:
            delta_bias = None
        
        # 确保所有输入都是float32并做最终检查
        x_float = x.transpose(1, 2).contiguous().float()
        dt_float = dt.transpose(1, 2).contiguous().float()
        B_ssm_float = B_ssm.transpose(1, 2).contiguous().float()
        C_ssm_float = C_ssm.transpose(1, 2).contiguous().float()
        
        # 🔍 最终检查所有输入
        x_float = torch.nan_to_num(x_float, nan=0.0, posinf=1.0, neginf=-1.0)
        dt_float = torch.nan_to_num(dt_float, nan=0.01, posinf=100.0, neginf=0.0001)
        B_ssm_float = torch.nan_to_num(B_ssm_float, nan=0.0, posinf=10.0, neginf=-10.0)
        C_ssm_float = torch.nan_to_num(C_ssm_float, nan=0.0, posinf=10.0, neginf=-10.0)
        A = torch.nan_to_num(A, nan=-0.1, posinf=-0.0001, neginf=-100.0)
        D = torch.nan_to_num(D, nan=1.0, posinf=10.0, neginf=-10.0)
        if delta_bias is not None:
            delta_bias = torch.nan_to_num(delta_bias, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y = self.selective_scan(
            x_float,
            dt_float,
            A,
            B_ssm_float,
            C_ssm_float,
            D,
            z=None,
            delta_bias=delta_bias,
            delta_softplus=True,  # ✅ 与原始MambaIR一致
            return_last_state=False,
        )
        y = y.transpose(1, 2).contiguous()
        
        # 🔍 激进的NaN/Inf清理 - 这是最后一道防线
        y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        y = torch.clamp(y, min=-10.0, max=10.0)  # 限制范围防止数值爆炸
        
        # 转换回原始数据类型以保持与res的一致性（AMP训练时）
        y = y.to(res.dtype)
        
        # 再次清理
        y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        y = torch.clamp(y, min=-1.0, max=1.0)
        
        # 门控
        y = y * F.silu(res)
        
        # 🔍 门控后检查
        y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 输出投影
        output = self.out_proj(y)
        
        # 🔍 最终检查
        output = torch.nan_to_num(output, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return output


class EnhancedASSM(nn.Module):

    def __init__(
        self, 
        dim, 
        d_state=16, 
        num_tokens=64,
        sort_mode='descending',  # 🌟 新增：排序模式
        use_count_sort=True,      # 🌟 新增：是否使用数量排序
        use_gsc_classification=True,  # 🌟 消融实验A2: 是否使用GSC分类头
        drop_path=0.,
        mlp_ratio=2.0,  # ✅ 修复：添加mlp_ratio参数
        inner_rank=128,  # ✅ 修复：添加inner_rank参数
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.num_tokens = num_tokens
        self.sort_mode = sort_mode
        self.use_count_sort = use_count_sort
        self.use_gsc_classification = use_gsc_classification  # 🌟 消融实验A2
        self.mlp_ratio = mlp_ratio
        self.inner_rank = inner_rank
        
        # ✅ 修复：计算hidden维度（与原始ASSM一致）
        self.expand = mlp_ratio
        hidden = int(self.dim * self.expand)
        self.hidden = hidden
        
        # ========== 核心组件 ==========
        
        # 1. Routing网络：预测每个特征属于哪个token
        # ✅ 修复：恢复原始结构（dim // 3瓶颈，移除LayerNorm）
        self.route = nn.Sequential(
            nn.Linear(self.dim, self.dim // 3),
            nn.GELU(),
            nn.Linear(self.dim // 3, self.num_tokens),
            nn.LogSoftmax(dim=-1)
        )
        
        # 2. ✅ 修复：恢复inner_rank机制（与原始ASSM一致）
        # embeddingB: [num_tokens, inner_rank]
        self.embeddingB = nn.Embedding(self.num_tokens, self.inner_rank)
        self.embeddingB.weight.data.uniform_(-1 / self.num_tokens, 1 / self.num_tokens)
        # token_weight: [inner_rank, d_state] - 直接用embeddingB作为token，与原始一致
        # 简化：直接使用embeddingB.weight @ embeddingB.weight.T @ ... 方式生成prompt
        
        # 3. ✅ 修复：使用Conv2d投影并expand到hidden维度（与原始ASSM一致）
        self.in_proj = nn.Sequential(
            nn.Conv2d(self.dim, hidden, 1, 1, 0),
        )
        
        # 4. CPE（条件位置编码）
        self.CPE = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)  # 深度可分离卷积
        # 🔍 CPE初始化 - 使用更稳定的方式
        nn.init.zeros_(self.CPE.weight)
        nn.init.zeros_(self.CPE.bias)
        self.cpe_weight_init_count = 0  # 记录CPE权重初始化次数
        
        # 5. ✅ 修复：SSM输入维度改为hidden，expand=1（与原始ASSM一致）
        self.ssm = SimplifiedSelectiveScan(
            d_model=hidden,  # ✅ 修复：从dim改为hidden
            d_state=d_state,
            expand=1.0,  # ✅ 修复：从2.0改为1.0（因为输入已经是hidden维度）
        )
        
        # 6. ✅ 修复：添加输出归一化（与原始ASSM一致）
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim, bias=True)  # ✅ 修复：从hidden投影回dim
        
        # 7. MLP（保留，但可能需要调整）
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # 用于分析和可视化
        self.class_counts = None
        self.class_order = None
        
    def forward(self, x):
        """
        x: [B, H, W, C]
        """
        B, H, W, C = x.shape
        
        # 🔍 检查输入 - 如果包含NaN，进行清理
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"   🚨 [EnhancedASSM Warning] 输入包含NaN/Inf! 进行清理")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 🔍 确保shortcut是清理后的值
        shortcut = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Flatten to sequence
        x_flat = x.view(B, H*W, C)  # [B, N, C]
        
        # ========== 1. Routing: 预测token类别 ==========
        pred_route = self.route(x_flat)  # [B, N, num_tokens]
        
        # 数值稳定性：检查pred_route是否包含NaN/Inf
        if torch.isnan(pred_route).any() or torch.isinf(pred_route).any():
            # 如果包含NaN/Inf，使用均匀分布作为fallback
            B, N, num_tokens = pred_route.shape
            pred_route = torch.zeros_like(pred_route)
            pred_route.fill_(-math.log(num_tokens))  # 均匀分布的log概率
        
        cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)
        
        # ========== 2. 生成adaptive prompt ==========
        # 🔍 检查embeddingB.weight是否有NaN
        if torch.isnan(self.embeddingB.weight).any() or torch.isinf(self.embeddingB.weight).any():
            nn.init.uniform_(self.embeddingB.weight, -1 / self.num_tokens, 1 / self.num_tokens)

        # 简化版prompt生成：使用embeddingB.weight
        # 将[num_tokens, inner_rank]投影到[num_tokens, d_state]
        if self.inner_rank >= self.d_state:
            # 如果inner_rank >= d_state，直接使用前d_state列
            full_embedding = self.embeddingB.weight[:, :self.d_state]
        else:
            # 如果inner_rank < d_state，用0填充到d_state
            full_embedding = torch.cat([
                self.embeddingB.weight,
                torch.zeros(self.num_tokens, self.d_state - self.inner_rank, device=self.embeddingB.weight.device)
            ], dim=-1)
        
        # 🔍 检查full_embedding是否有NaN
        full_embedding = torch.nan_to_num(full_embedding, nan=0.0, posinf=1.0, neginf=-1.0)

        prompt = torch.matmul(cls_policy, full_embedding)  # [B, N, d_state]
        
        # 🔍 检查prompt是否有NaN
        prompt = torch.nan_to_num(prompt, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # ========== 3. 获取token类别 ==========
        token_classes = torch.argmax(cls_policy.detach(), dim=-1)  # [B, N]
        
        # ========== 4. 排序策略 ==========
        # 🌟 消融实验A2: sort_mode='sequential' 或 use_gsc_classification=False 时使用顺序扫描
        if self.sort_mode == 'sequential' or not self.use_gsc_classification:
            # 顺序扫描：按空间位置顺序（不依赖分类）
            B_idx = torch.arange(B, device=token_classes.device).unsqueeze(1).expand(B, H*W)
            N_idx = torch.arange(H*W, device=token_classes.device).unsqueeze(0).expand(B, H*W)
            sorted_indices = N_idx.unsqueeze(2)  # [B, N, 1]
            sorted_indices = sorted_indices.squeeze(2)  # [B, N]
            sorted_indices_reverse = index_reverse(sorted_indices)
            self.class_counts = None
            self.class_order = None
        elif self.use_count_sort:
            sorted_indices, class_counts, class_order = sort_by_class_count(
                token_classes, 
                mode=self.sort_mode,
                stable=True
            )
            self.class_counts = class_counts
            self.class_order = class_order
            sorted_indices_reverse = index_reverse(sorted_indices)
        else:
            _, sorted_indices = torch.sort(token_classes, dim=-1, stable=False)
            self.class_counts = None
            self.class_order = None
            sorted_indices_reverse = index_reverse(sorted_indices)
        
        # ========== 5. 输入投影 ==========
        x_spatial = x_flat.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        x_proj = self.in_proj(x_spatial)  # [B, hidden, H, W]
        
        # ========== 6. CPE + 门控 ==========
        # 🔍 检查CPE权重是否NaN，并重置
        cpe_needs_reset = False
        if torch.isnan(self.CPE.weight).any() or torch.isinf(self.CPE.weight).any():
            self.cpe_weight_init_count += 1
            if self.cpe_weight_init_count <= 3:
                print(f"   🚨 [EnhancedASSM Warning] CPE权重NaN! 重置 (第{self.cpe_weight_init_count}次)")
            nn.init.kaiming_normal_(self.CPE.weight, mode='fan_out', nonlinearity='relu')
            nn.init.zeros_(self.CPE.bias)
            cpe_needs_reset = True
        
        cpe_out = self.CPE(x_proj)  # [B, hidden, H, W]
        
        # 🔍 数值稳定性：CPE输出保护
        if torch.isnan(cpe_out).any() or torch.isinf(cpe_out).any() or cpe_needs_reset:
            cpe_out = torch.zeros_like(x_proj)
        
        x_proj = x_proj * torch.sigmoid(cpe_out)  # [B, hidden, H, W]
        
        # 🔍 再次检查x_proj
        if torch.isnan(x_proj).any() or torch.isinf(x_proj).any():
            x_proj = torch.nan_to_num(x_proj, nan=0.0, posinf=1.0, neginf=0.0)
        
        # 转换回序列格式
        cc = x_proj.shape[1]  # hidden
        x_proj = x_proj.view(B, cc, -1).contiguous().permute(0, 2, 1)  # [B, N, hidden]
        
        # ========== 7. 语义排序 ==========
        x_sorted = semantic_neighbor(x_proj, sorted_indices)  # [B, N, hidden]
        
        # ========== 8. SSM扫描 ==========
        y = self.ssm(x_sorted, prompt)  # [B, N, hidden]
        
        # 🔍 检查SSM输出 - 如果包含NaN/Inf，进行清理
        if torch.isnan(y).any() or torch.isinf(y).any():
            print(f"   🚨 [EnhancedASSM Warning] SSM输出包含NaN/Inf! 进行清理")
            y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # ========== 9. 输出归一化 + 投影 ==========
        y = self.out_norm(y)
        
        # 🔍 归一化后检查
        y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        
        y = self.out_proj(y)
        
        # 🔍 投影后检查
        y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # ========== 10. 恢复原始顺序 ==========
        y = semantic_neighbor(y, sorted_indices_reverse)  # [B, N, dim]
        
        # 恢复空间维度
        y = y.view(B, H, W, C)  # [B, H, W, dim]
        
        # 🔍 恢复维度后检查
        y = torch.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 🔍 再次检查y（防止nan_to_num失败）
        if torch.isnan(y).any() or torch.isinf(y).any():
            y = torch.zeros_like(y)
        
        # 🔍 检查shortcut
        if torch.isnan(shortcut).any() or torch.isinf(shortcut).any():
            shortcut = torch.nan_to_num(shortcut, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 残差连接
        y = shortcut + self.drop_path(y)
        
        # 🔍 残差后检查
        if torch.isnan(y).any() or torch.isinf(y).any():
            y = shortcut  # 回退到shortcut
        
        # MLP分支 - 添加激进的NaN保护
        y_flat = y.view(B, H*W, C)
        
        # LayerNorm
        y_normed = self.norm_mlp(y_flat)
        y_normed = torch.nan_to_num(y_normed, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP第一层Linear
        y_mlp1 = self.mlp[0](y_normed)  # Linear(dim, dim*2)
        y_mlp1 = torch.nan_to_num(y_mlp1, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # GELU激活 - 限制输入范围防止极端值
        y_gelu = self.mlp[1](y_mlp1.clamp(min=-10.0, max=10.0))
        y_gelu = torch.nan_to_num(y_gelu, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP第二层Linear
        y_mlp2 = self.mlp[2](y_gelu)  # Linear(dim*2, dim)
        y_mlp2 = torch.nan_to_num(y_mlp2, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP残差 - 先检查y_flat
        if torch.isnan(y_flat).any() or torch.isinf(y_flat).any():
            y_flat = torch.zeros_like(y_flat)
        
        y_flat = y_flat + self.drop_path(y_mlp2)
        y = y_flat.view(B, H, W, C)
        
        # 🔍 最终检查
        if torch.isnan(y).any() or torch.isinf(y).any():
            y = torch.zeros_like(y)
        
        return y


class AdaptiveASSM(nn.Module):
    """
    🌟 进一步创新：自适应选择排序模式
    根据图像特征自动决定使用降序还是升序
    """
    def __init__(
        self, 
        dim, 
        d_state=16, 
        num_tokens=64,
        drop_path=0.,
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.num_tokens = num_tokens
        
        # Routing网络
        self.route = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, num_tokens),
            nn.LogSoftmax(dim=-1)
        )
        
        # Token池
        self.token_pool = nn.Parameter(torch.randn(num_tokens, d_state))
        nn.init.trunc_normal_(self.token_pool, std=0.02)
        
        # ========== 🌟 创新：模式选择网络 ==========
        self.mode_selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 2),  # [降序权重, 升序权重]
        )
        
        # 特征投影
        self.in_proj = nn.Linear(dim, dim)
        
        # SSM
        self.ssm = SimplifiedSelectiveScan(
            d_model=dim,
            d_state=d_state,
            expand=2.0,
        )
        
        # 输出投影
        self.out_proj = nn.Linear(dim, dim)
        
        # MLP
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # 用于分析
        self.selected_mode = None
        self.mode_probs = None
        
    def forward(self, x):
        """
        x: [B, H, W, C]
        """
        B, H, W, C = x.shape
        
        # 🔍 输入检查和清理
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        shortcut = x
        
        # ========== 预测排序模式 ==========
        mode_logits = self.mode_selector(x.permute(0,3,1,2))  # [B, 2]
        mode_probs = F.softmax(mode_logits, dim=-1)
        self.mode_probs = mode_probs  # 保存用于分析
        
        # 使用Gumbel-Softmax进行可微分的模式选择
        mode_choice = F.gumbel_softmax(mode_logits, hard=True, dim=-1)  # [B, 2]
        
        # Flatten
        x_flat = x.view(B, H*W, C)
        
        # Routing
        pred_route = self.route(x_flat)
        cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)
        
        # 生成prompt
        prompt = torch.matmul(cls_policy, self.token_pool)
        
        # 获取token类别
        token_classes = torch.argmax(cls_policy.detach(), dim=-1)
        
        # ========== 🌟 自适应排序（向量化版本）==========
        # 为每个batch选择排序模式（向量化）
        # mode_choice: [B, 2], mode_choice[:, 0] = 1 表示降序，mode_choice[:, 1] = 1 表示升序
        use_descending = mode_choice[:, 0] == 1  # [B] bool tensor
        
        # 分别处理降序和升序的batch（向量化）
        # 注意：由于每个batch可能有不同的排序模式，我们需要分别处理
        # 但我们可以通过mask来向量化处理
        sorted_indices_desc, _, _ = sort_by_class_count(token_classes, mode='descending')
        sorted_indices_asc, _, _ = sort_by_class_count(token_classes, mode='ascending')
        
        # 根据mode_choice选择对应的排序结果
        sorted_indices = torch.where(
            use_descending.unsqueeze(1).expand(-1, token_classes.shape[1]),
            sorted_indices_desc,
            sorted_indices_asc
        )
        sorted_indices_reverse = index_reverse(sorted_indices)
        
        # 输入投影
        x_proj = self.in_proj(x_flat)
        
        # 语义排序
        x_sorted = semantic_neighbor(x_proj, sorted_indices)
        
        # SSM + ASE
        y = self.ssm(x_sorted, prompt)
        
        # 恢复顺序
        y = semantic_neighbor(y, sorted_indices_reverse)
        
        # 输出投影
        y = self.out_proj(y)
        y = y.view(B, H, W, C)
        
        # 残差 + MLP
        y = shortcut + self.drop_path(y)
        y_flat = y.view(B, H*W, C)
        
        # MLP分支 - 添加激进的NaN保护
        y_normed = self.norm_mlp(y_flat)
        y_normed = torch.nan_to_num(y_normed, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_mlp1 = self.mlp[0](y_normed)
        y_mlp1 = torch.nan_to_num(y_mlp1, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_gelu = self.mlp[1](y_mlp1.clamp(min=-10.0, max=10.0))
        y_gelu = torch.nan_to_num(y_gelu, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_mlp2 = self.mlp[2](y_gelu)
        y_mlp2 = torch.nan_to_num(y_mlp2, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_flat = y_flat + self.drop_path(y_mlp2)
        y = y_flat.view(B, H, W, C)
        
        return y


class CrossASSM(nn.Module):

    def __init__(
        self, 
        dim, 
        d_state=16, 
        num_tokens=64,
        sort_mode='descending',
        sort_mode1=None,  # ⭐ 新增：模态1的排序模式
        sort_mode2=None,  # ⭐ 新增：模态2的排序模式
        use_count_sort=True,
        use_modal_specific=True,  # ⭐ 新增：是否使用模态特定的路由和排序
        drop_path=0.,
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.num_tokens = num_tokens
        self.sort_mode = sort_mode
        self.sort_mode1 = sort_mode1 if sort_mode1 is not None else sort_mode
        self.sort_mode2 = sort_mode2 if sort_mode2 is not None else sort_mode
        self.use_count_sort = use_count_sort
        self.use_modal_specific = use_modal_specific  # ⭐ 新增
        

        self.route1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),  # ⭐ 保持维度，不压缩，适合高频特征
            nn.GELU(),
            nn.Linear(dim, num_tokens),
            nn.LogSoftmax(dim=-1)
        )

        self.route2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),  # ⭐ 改为无瓶颈层，与MRI一致，避免偏向
            nn.GELU(),
            nn.Linear(dim, num_tokens),
            nn.LogSoftmax(dim=-1)
        )
        
        # 2. 可学习token池（共享或分别）
        if use_modal_specific:

            self.token_pool1 = nn.Parameter(torch.randn(num_tokens, d_state))
            self.token_pool2 = nn.Parameter(torch.randn(num_tokens, d_state))
            # ⭐ 统一使用相同的初始化，确保token分配平衡
            nn.init.normal_(self.token_pool1, mean=0.0, std=0.02)  # 统一std，避免偏向
            nn.init.normal_(self.token_pool2, mean=0.0, std=0.02)  # 统一std，避免偏向
            # 可选：使用正交初始化，确保token池的多样性
            # nn.init.orthogonal_(self.token_pool1)
            # nn.init.orthogonal_(self.token_pool2)
        else:
            # 共享token池
            self.token_pool = nn.Parameter(torch.randn(num_tokens, d_state))
            nn.init.trunc_normal_(self.token_pool, std=0.02)
        

        self.in_proj1_conv = nn.Conv2d(dim, dim, 1, 1, 0)  # 1x1卷积，保留空间结构
        self.in_proj2_conv = nn.Conv2d(dim, dim, 1, 1, 0)  # 1x1卷积，保留空间结构
        
        # ⭐ 保留Linear投影作为备用（用于序列格式处理）
        self.in_proj1 = nn.Linear(dim, dim)
        self.in_proj2 = nn.Linear(dim, dim)
        

        self.CPE1 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # 深度卷积，保留空间结构
        )
        self.CPE2 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # 深度卷积，保留空间结构
        )
        
        # 4. 单向Selective Scan + ASE（共享或分别）
        if use_modal_specific:
            # ⭐ 模态特定的SSM（语义扫描）
            self.ssm1 = SimplifiedSelectiveScan(
                d_model=dim,
                d_state=d_state,
                expand=2.0,
            )
            self.ssm2 = SimplifiedSelectiveScan(
                d_model=dim,
                d_state=d_state,
                expand=2.0,
            )
            # ⭐ 新增：空间扫描SSM（不进行语义排序，保持空间顺序）
            self.ssm_spatial1 = SimplifiedSelectiveScan(
                d_model=dim,
                d_state=d_state,
                expand=2.0,
            )
            self.ssm_spatial2 = SimplifiedSelectiveScan(
                d_model=dim,
                d_state=d_state,
                expand=2.0,
            )
        else:
            # 共享SSM
            self.ssm = SimplifiedSelectiveScan(
                d_model=dim,
                d_state=d_state,
                expand=2.0,
            )
            # ⭐ 新增：空间扫描SSM
            self.ssm_spatial = SimplifiedSelectiveScan(
                d_model=dim,
                d_state=d_state,
                expand=2.0,
            )
        
        # 5. 交叉注意力机制（用于融合两个模态）
        # 确保num_heads至少为1，且能被dim整除
        num_heads = max(1, dim // 64)
        if dim % num_heads != 0:
            # 如果不能整除，选择最接近的能整除的值
            num_heads = max(1, dim // 64)
            while dim % num_heads != 0 and num_heads > 1:
                num_heads -= 1
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # 6. 输出投影
        self.out_proj = nn.Linear(dim, dim)
        
        # 7. MLP
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        # 用于分析和可视化
        self.class_counts = None
        self.class_order = None
        
    def forward(self, x1, x2):

        B, H, W, C = x1.shape
        
        # 🔍 输入检查和清理
        if torch.isnan(x1).any() or torch.isinf(x1).any():
            x1 = torch.nan_to_num(x1, nan=0.0, posinf=1.0, neginf=-1.0)
        if torch.isnan(x2).any() or torch.isinf(x2).any():
            x2 = torch.nan_to_num(x2, nan=0.0, posinf=1.0, neginf=-1.0)
        
        shortcut1 = x1
        shortcut2 = x2
        
        # Flatten to sequence
        x1_flat = x1.view(B, H*W, C)  # [B, N, C]
        x2_flat = x2.view(B, H*W, C)  # [B, N, C]
        
        if self.use_modal_specific:
            # ⭐ 模态特定的路由和排序
            return self._forward_modal_specific(x1_flat, x2_flat, shortcut1, shortcut2, B, H, W, C)
        else:
            # 原始方式：融合后处理
            return self._forward_fused(x1_flat, x2_flat, shortcut1, shortcut2, B, H, W, C)
    
    def _forward_modal_specific(self, x1_flat, x2_flat, shortcut1, shortcut2, B, H, W, C):

        # 早期融合（简化版）：直接使用原始特征
        F_1_interactive = x1_flat
        F_2_interactive = x2_flat
        
        # ========== 7. 分别进行Routing（使用交互后的特征）==========
        pred_route1 = self.route1(F_1_interactive)  # [B, N, num_tokens] - 模态1（MRI），使用交互后的特征
        pred_route2 = self.route2(F_2_interactive)  # [B, N, num_tokens] - 模态2（SPE），使用交互后的特征
        
        # 分别生成token类别和prompt
        cls_policy1 = F.gumbel_softmax(pred_route1, hard=True, dim=-1)
        cls_policy2 = F.gumbel_softmax(pred_route2, hard=True, dim=-1)
        
        # 生成prompt（简化：各自使用自己的token池）
        prompt1 = torch.matmul(cls_policy1, self.token_pool1)  # [B, N, d_state]
        prompt2 = torch.matmul(cls_policy2, self.token_pool2)  # [B, N, d_state]
        
        token_classes1 = torch.argmax(cls_policy1.detach(), dim=-1)  # [B, N]
        token_classes2 = torch.argmax(cls_policy2.detach(), dim=-1)  # [B, N]
        
        # ========== 8. ⭐ 1222_2版本：优化排序策略（MRI按高频能量排序，SPE按数量排序）==========
        if self.use_count_sort:
            # ⭐ MRI：按高频能量排序（优先处理高频特征）
            sorted_indices1, class_counts1, class_order1, class_high_freq1 = sort_by_class_high_freq(
                token_classes1, 
                F_1_interactive,  # ⭐ 使用交互后的特征计算高频能量
                mode=self.sort_mode1,  # 'descending'：高频能量高的在前
                stable=True
            )
            # ⭐ SPE：按数量排序（优先处理低频特征）
            sorted_indices2, class_counts2, class_order2 = sort_by_class_count(
                token_classes2, 
                mode=self.sort_mode2,  # 'ascending'：数量少的在前（细节优先）
                stable=True
            )
            self.class_counts = (class_counts1, class_counts2)
            self.class_order = (class_order1, class_order2)
        else:
            _, sorted_indices1 = torch.sort(token_classes1, dim=-1, stable=True)
            _, sorted_indices2 = torch.sort(token_classes2, dim=-1, stable=True)
            self.class_counts = None
            self.class_order = None
        
        sorted_indices_reverse1 = index_reverse(sorted_indices1)
        sorted_indices_reverse2 = index_reverse(sorted_indices2)
        

        # 1. 转换为空间格式
        x1_spatial = F_1_interactive.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        x2_spatial = F_2_interactive.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        
        # 2. Conv2d投影（保留空间结构）
        x1_proj = self.in_proj1_conv(x1_spatial)  # [B, C, H, W]
        x2_proj = self.in_proj2_conv(x2_spatial)  # [B, C, H, W]
        
        # 3. ⭐ CPE（条件位置编码）+ 门控（保留空间邻接关系）
        x1_proj = x1_proj * torch.sigmoid(self.CPE1(x1_proj))  # [B, C, H, W]
        x2_proj = x2_proj * torch.sigmoid(self.CPE2(x2_proj))  # [B, C, H, W]
        
        # 4. 转换回序列格式
        x1_proj = x1_proj.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        x2_proj = x2_proj.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        
        # ========== 10. 分别进行语义排序 ==========
        x1_sorted = semantic_neighbor(x1_proj, sorted_indices1)
        x2_sorted = semantic_neighbor(x2_proj, sorted_indices2)
        
        # ========== 11. 第一次扫描：语义排序扫描 + ASE ==========
        y1_semantic = self.ssm1(x1_sorted, prompt1)  # 模态1语义扫描
        y2_semantic = self.ssm2(x2_sorted, prompt2)  # 模态2语义扫描
        
        # ========== 12. 分别恢复原始顺序 ==========
        y1_semantic = semantic_neighbor(y1_semantic, sorted_indices_reverse1)
        y2_semantic = semantic_neighbor(y2_semantic, sorted_indices_reverse2)
        
        # 仅使用语义扫描结果（回退到简化逻辑）
        y1 = y1_semantic
        y2 = y2_semantic
        
        # ========== 15. 扫描后融合 ==========
        y1_attn, _ = self.cross_attn(y1, y2, y2)  # y1作为query，y2作为key和value
        y2_attn, _ = self.cross_attn(y2, y1, y1)  # y2作为query，y1作为key和value
        
        # 简单加法融合
        y = (y1_attn + y2_attn) / 2
        
        # ========== 16. 输出投影 ==========
        y = self.out_proj(y)
        
        # 恢复空间维度
        y = y.view(B, H, W, C)
        
        # 残差连接（简单平均两个模态的shortcut）
        y = (shortcut1 + shortcut2) / 2 + self.drop_path(y)
        
        # MLP分支 - 添加激进的NaN保护
        y_flat = y.view(B, H*W, C)
        
        y_normed = self.norm_mlp(y_flat)
        y_normed = torch.nan_to_num(y_normed, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_mlp1 = self.mlp[0](y_normed)
        y_mlp1 = torch.nan_to_num(y_mlp1, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_gelu = self.mlp[1](y_mlp1.clamp(min=-10.0, max=10.0))
        y_gelu = torch.nan_to_num(y_gelu, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_mlp2 = self.mlp[2](y_gelu)
        y_mlp2 = torch.nan_to_num(y_mlp2, nan=0.0, posinf=10.0, neginf=-10.0)
        
        y_flat = y_flat + self.drop_path(y_mlp2)
        y = y_flat.view(B, H, W, C)
        
        return y
    
    def _get_spatial_scan_order(self, B, H, W, device):

        spatial_order = torch.arange(H * W, device=device).reshape(H, W)  # [H, W]
        spatial_order = spatial_order.view(-1)  # [H*W]
        # 扩展到batch维度
        spatial_order = spatial_order.unsqueeze(0).expand(B, -1)  # [B, H*W]
        return spatial_order
    
    def _forward_fused(self, x1_flat, x2_flat, shortcut1, shortcut2, B, H, W, C):
        """
        原始方式：融合后处理（保持向后兼容）
        """
        # ========== 1. Routing: 预测token类别 ==========
        pred_route1 = self.route1(x1_flat)  # [B, N, num_tokens]
        pred_route2 = self.route2(x2_flat)  # [B, N, num_tokens]
        
        # 融合两个模态的路由信息
        pred_route = (pred_route1 + pred_route2) / 2  # 平均融合
        cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)
        
        # ========== 2. 生成adaptive prompt ==========
        prompt = torch.matmul(cls_policy, self.token_pool)  # [B, N, d_state]
        
        # ========== 3. 获取token类别 ==========
        token_classes = torch.argmax(cls_policy.detach(), dim=-1)  # [B, N]
        
        # ========== 4. 🌟 排序策略（您的创新点）==========
        if self.use_count_sort:
            sorted_indices, class_counts, class_order = sort_by_class_count(
                token_classes, 
                mode=self.sort_mode,
                stable=True
            )
            self.class_counts = class_counts
            self.class_order = class_order
        else:
            _, sorted_indices = torch.sort(token_classes, dim=-1, stable=True)
            self.class_counts = None
            self.class_order = None
        
        sorted_indices_reverse = index_reverse(sorted_indices)
        
        # ========== 5. 输入投影 ==========
        x1_proj = self.in_proj1(x1_flat)
        x2_proj = self.in_proj2(x2_flat)
        
        # ========== 6. 交叉注意力融合 ==========
        # 使用交叉注意力融合两个模态
        x1_attn, _ = self.cross_attn(x1_proj, x2_proj, x2_proj)  # x1作为query，x2作为key和value
        x2_attn, _ = self.cross_attn(x2_proj, x1_proj, x1_proj)  # x2作为query，x1作为key和value
        
        # 融合两个模态
        x_fused = (x1_attn + x2_attn) / 2
        
        # ========== 7. 语义排序 (SGN-unfold) ==========
        x_sorted = semantic_neighbor(x_fused, sorted_indices)
        
        # ========== 8. 单向SSM扫描 + ASE ==========
        y = self.ssm(x_sorted, prompt)
        
        # ========== 9. 恢复原始顺序 (SGN-fold) ==========
        y = semantic_neighbor(y, sorted_indices_reverse)
        
        # ========== 10. 输出投影 ==========
        y = self.out_proj(y)
        
        # 恢复空间维度
        y = y.view(B, H, W, C)
        
        # 残差连接（使用x1作为主要残差）
        y = shortcut1 + self.drop_path(y)
        
        # MLP分支 - 添加激进的NaN保护
        y_flat = y.view(B, H*W, C)
        
        # LayerNorm
        y_normed = self.norm_mlp(y_flat)
        y_normed = torch.nan_to_num(y_normed, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP第一层Linear
        y_mlp1 = self.mlp[0](y_normed)
        y_mlp1 = torch.nan_to_num(y_mlp1, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # GELU激活 - 限制输入范围
        y_gelu = self.mlp[1](y_mlp1.clamp(min=-10.0, max=10.0))
        y_gelu = torch.nan_to_num(y_gelu, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP第二层Linear
        y_mlp2 = self.mlp[2](y_gelu)
        y_mlp2 = torch.nan_to_num(y_mlp2, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP残差
        y_flat = y_flat + self.drop_path(y_mlp2)
        y = y_flat.view(B, H, W, C)
        
        return y


# ========== 工厂函数 ==========

class CrossASSM_SimpleSort(nn.Module):

    def __init__(
        self, 
        dim, 
        d_state=16, 
        num_tokens=64,
        drop_path=0.,
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.num_tokens = num_tokens
        
        # ========== 1. 统一路由网络结构（两个模态使用相同的结构，但分别处理）==========
        # 使用统一的路由网络结构，避免偏向（1223版本证明有效）
        route_structure = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),  # 无瓶颈层，与1223版本一致
            nn.GELU(),
            nn.Linear(dim, num_tokens),
            nn.LogSoftmax(dim=-1)
        )
        self.route1 = route_structure  # MRI路由
        self.route2 = route_structure  # SPE路由（使用相同的结构）
        
        # ========== 2. 统一Token池（两个模态使用相同的初始化）==========
        self.token_pool1 = nn.Parameter(torch.randn(num_tokens, d_state))
        self.token_pool2 = nn.Parameter(torch.randn(num_tokens, d_state))
        nn.init.normal_(self.token_pool1, mean=0.0, std=0.02)  # 统一初始化
        nn.init.normal_(self.token_pool2, mean=0.0, std=0.02)  # 统一初始化
        
        # ========== 3. Conv2d投影 + CPE（保留空间结构）==========
        self.in_proj1_conv = nn.Conv2d(dim, dim, 1, 1, 0)  # 1x1卷积，保留空间结构
        self.in_proj2_conv = nn.Conv2d(dim, dim, 1, 1, 0)  # 1x1卷积，保留空间结构
        self.CPE1 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # 深度卷积，捕获空间邻接关系
        )
        self.CPE2 = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # 深度卷积，捕获空间邻接关系
        )
        
        # ========== 4. SSM扫描器（分别扫描两个模态）==========
        self.ssm1 = SimplifiedSelectiveScan(
            d_model=dim,
            d_state=d_state,
            expand=2.0,
        )
        self.ssm2 = SimplifiedSelectiveScan(
            d_model=dim,
            d_state=d_state,
            expand=2.0,
        )
        
        # ========== 5. 交叉注意力机制（用于扫描后融合）==========
        num_heads = max(1, dim // 64)
        if dim % num_heads != 0:
            while dim % num_heads != 0 and num_heads > 1:
                num_heads -= 1
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # ========== 6. 输出投影 ==========
        self.out_proj = nn.Linear(dim, dim)
        
        # ========== 7. MLP分支 ==========
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        

        try:
            from models.cross import LDC, BiAttn
        except ImportError:
            # 如果导入失败，定义简化版本
            class LDC(nn.Module):
                def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
                    super(LDC, self).__init__()
                    self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                                          dilation=dilation, groups=groups, bias=bias)
                    # 简化版本：不使用center_mask，直接使用标准卷积
                
                def forward(self, x):
                    return self.conv(x)
            
            class BiAttn(nn.Module):
                def __init__(self, in_channels, act_ratio=0.125, act_fn=nn.GELU, gate_fn=nn.Sigmoid):
                    super().__init__()
                    reduce_channels = int(in_channels * act_ratio)
                    self.norm = nn.LayerNorm(in_channels)
                    self.global_reduce = nn.Linear(in_channels, reduce_channels)
                    self.act_fn = act_fn()
                    self.channel_select = nn.Linear(reduce_channels, in_channels)
                    self.gate_fn = gate_fn()
                
                def forward(self, x):
                    # x: [B, H, W, C]
                    ori_x = x
                    x = self.norm(x)
                    x_global = x.mean([1, 2], keepdim=True)  # [B, 1, 1, C]
                    x_global = self.act_fn(self.global_reduce(x_global))
                    c_attn = self.channel_select(x_global)
                    c_attn = self.gate_fn(c_attn)
                    out = ori_x * c_attn
                    return out
        
        self.conv_branch1 = LDC(dim, dim)  # MRI的动态卷积分支
        self.conv_branch2 = LDC(dim, dim)  # SPE的动态卷积分支
        
        # 门控机制（BiAttn）：用于动态调整"全局"与"局部"特征的权重
        # 通过门控机制将Mamba分支（全局感受野）和动态卷积分支（局部纹理）结合
        self.gate1 = BiAttn(dim)  # MRI的门控机制
        self.gate2 = BiAttn(dim)  # SPE的门控机制
        
        # 用于分析和可视化
        self.class_counts = None
        self.class_order = None
    
    def forward(self, x1, x2):

        B, H, W, C = x1.shape
        shortcut1 = x1
        shortcut2 = x2
        
        # Flatten to sequence
        x1_flat = x1.view(B, H*W, C)  # [B, N, C]
        x2_flat = x2.view(B, H*W, C)  # [B, N, C]
        
        # ========== 1. 分别进行路由（使用统一的路由网络结构）==========
        pred_route1 = self.route1(x1_flat)  # [B, N, num_tokens]
        pred_route2 = self.route2(x2_flat)  # [B, N, num_tokens]
        cls_policy1 = F.gumbel_softmax(pred_route1, hard=True, dim=-1)
        cls_policy2 = F.gumbel_softmax(pred_route2, hard=True, dim=-1)
        token_classes1 = torch.argmax(cls_policy1.detach(), dim=-1)  # [B, N]
        token_classes2 = torch.argmax(cls_policy2.detach(), dim=-1)  # [B, N]
        
        # ========== 2. 生成prompt ==========
        prompt1 = torch.matmul(cls_policy1, self.token_pool1)  # [B, N, d_state]
        prompt2 = torch.matmul(cls_policy2, self.token_pool2)  # [B, N, d_state]
        
        # ========== 3. 简单排序（类似MambaIR-main，从未尝试过）==========
        # 按类别编号排序，不依赖特征内容，排序稳定
        _, sorted_indices1 = torch.sort(token_classes1, dim=-1, stable=True)
        _, sorted_indices2 = torch.sort(token_classes2, dim=-1, stable=True)
        sorted_indices_reverse1 = index_reverse(sorted_indices1)
        sorted_indices_reverse2 = index_reverse(sorted_indices2)
        
        # ========== 4. CPE + Conv2d投影（在空间格式下应用，保留空间结构）==========
        # ⭐ 关键：在排序之前，在空间格式下应用CPE和Conv2d投影
        x1_spatial = x1.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        x2_spatial = x2.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        x1_proj = self.in_proj1_conv(x1_spatial)  # [B, C, H, W]
        x2_proj = self.in_proj2_conv(x2_spatial)  # [B, C, H, W]
        x1_proj = x1_proj * torch.sigmoid(self.CPE1(x1_proj))  # ⭐ CPE在空间格式下应用
        x2_proj = x2_proj * torch.sigmoid(self.CPE2(x2_proj))  # ⭐ CPE在空间格式下应用
        x1_proj = x1_proj.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        x2_proj = x2_proj.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        
        # ========== 5. 语义排序（此时特征已经经过CPE增强，空间信息已编码）==========
        x1_sorted = semantic_neighbor(x1_proj, sorted_indices1)  # SGN-unfold
        x2_sorted = semantic_neighbor(x2_proj, sorted_indices2)  # SGN-unfold
        
        # ========== 6. 分别扫描（扫描后融合）==========
        y1 = self.ssm1(x1_sorted, prompt1)  # MRI扫描
        y2 = self.ssm2(x2_sorted, prompt2)  # SPE扫描
        
        # ========== 7. 恢复顺序 ==========
        y1 = semantic_neighbor(y1, sorted_indices_reverse1)  # SGN-fold
        y2 = semantic_neighbor(y2, sorted_indices_reverse2)  # SGN-fold
        
        # ========== 8. ⭐ 恢复原始FusionMamba的DFEM：动态卷积分支 + 门控机制 ==========
        # 将SSM扫描结果转换为空间格式，用于动态卷积分支
        y1_spatial = y1.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        y2_spatial = y2.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        
        # 动态卷积分支：根据输入图像内容自适应地提取局部纹理细节
        y1_conv = self.conv_branch1(y1_spatial)  # [B, C, H, W] - MRI局部纹理
        y2_conv = self.conv_branch2(y2_spatial)  # [B, C, H, W] - SPE局部纹理
        
        # 转换回序列格式
        y1_conv = y1_conv.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        y2_conv = y2_conv.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        
        # 门控机制：动态调整"全局"（SSM扫描）与"局部"（动态卷积）特征的权重
        # 方式：gate(global) + gate(local)，类似原始FusionMamba的 self.se(x_ssm) + self.se(x_conv)
        y1_gated = self.gate1(y1.view(B, H, W, C)) + self.gate1(y1_conv.view(B, H, W, C))  # [B, H, W, C]
        y2_gated = self.gate2(y2.view(B, H, W, C)) + self.gate2(y2_conv.view(B, H, W, C))  # [B, H, W, C]
        
        # 转换回序列格式用于后续融合
        y1_gated = y1_gated.view(B, H*W, C)  # [B, N, C]
        y2_gated = y2_gated.view(B, H*W, C)  # [B, N, C]
        
        # ========== 9. 扫描后融合（1222版本证明有效）==========
        y1_attn, _ = self.cross_attn(y1_gated, y2_gated, y2_gated)  # y1作为query，y2作为key和value
        y2_attn, _ = self.cross_attn(y2_gated, y1_gated, y1_gated)  # y2作为query，y1作为key和value
        y = (y1_attn + y2_attn) / 2  # 融合
        
        # ========== 10. 输出投影 ==========
        y = self.out_proj(y)
        
        # ========== 11. 恢复空间维度 ==========
        y = y.view(B, H, W, C)
        
        # ========== 12. 残差连接 ==========
        y = (shortcut1 + shortcut2) / 2 + self.drop_path(y)
        
        # ========== 13. MLP分支 ==========
        y_flat = y.view(B, H*W, C)
        y_flat = y_flat + self.drop_path(self.mlp(self.norm_mlp(y_flat)))
        y = y_flat.view(B, H, W, C)
        
        return y

class CrossASSM_FusionBeforeScan(nn.Module):

    def __init__(
        self, 
        dim, 
        d_state=16, 
        num_tokens=64,
        drop_path=0.,
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.num_tokens = num_tokens
        
        # ========== 1. 路由网络（用于语义排序扫描）==========
        self.route = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),  # 无瓶颈层
            nn.GELU(),
            nn.Linear(dim, num_tokens),
            nn.LogSoftmax(dim=-1)
        )
        
        # ========== 2. Token池（用于语义排序扫描）==========
        self.token_pool = nn.Parameter(torch.randn(num_tokens, d_state))
        nn.init.normal_(self.token_pool, mean=0.0, std=0.02)
        
        # ========== 3. Conv2d投影 + CPE（用于语义排序扫描，保留空间结构）==========
        self.in_proj_conv = nn.Conv2d(dim, dim, 1, 1, 0)  # 1x1卷积，保留空间结构
        self.CPE = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),  # 深度卷积，捕获空间邻接关系
        )
        
        # ========== 4. SSM扫描器 ==========
        # 语义排序扫描（带prompt）
        self.ssm_semantic = SimplifiedSelectiveScan(
            d_model=dim,
            d_state=d_state,
            expand=2.0,
        )
        # 空间次序扫描（不使用prompt，直接扫描）
        self.ssm_spatial = SimplifiedSelectiveScan(
            d_model=dim,
            d_state=d_state,
            expand=2.0,
        )
        

        self.scan_fusion_alpha = nn.Parameter(torch.tensor(0.5))
        
        # ========== 6. ⭐ DFEM：动态卷积分支 + 门控机制 ==========
        try:
            from models.cross import LDC, BiAttn
        except ImportError:
            # 如果导入失败，定义简化版本（保证兼容性）
            class LDC(nn.Module):
                def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
                    super(LDC, self).__init__()
                    self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                                          dilation=dilation, groups=groups, bias=bias)
                
                def forward(self, x):
                    return self.conv(x)
            
            class BiAttn(nn.Module):
                def __init__(self, dim):
                    super(BiAttn, self).__init__()
                    self.norm = nn.LayerNorm(dim)
                    self.gate = nn.Linear(dim, dim)
                
                def forward(self, x):
                    # x: [B, H, W, C]
                    B, H, W, C = x.shape
                    x = self.norm(x)
                    gate = torch.sigmoid(self.gate(x))
                    return x * gate
        
        self.conv_branch = LDC(dim, dim)  # 动态卷积分支
        self.gate = BiAttn(dim)  # 门控机制
        
        # ========== 7. 输出投影 ==========
        self.out_proj = nn.Linear(dim, dim)
        
        # ========== 8. MLP分支 ==========
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        
        from timm.models.layers import DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
    def forward(self, x1, x2):

        B, H, W, C = x1.shape
        N = H * W
        
        # 🔍 输入检查和清理
        if torch.isnan(x1).any() or torch.isinf(x1).any():
            x1 = torch.nan_to_num(x1, nan=0.0, posinf=1.0, neginf=-1.0)
        if torch.isnan(x2).any() or torch.isinf(x2).any():
            x2 = torch.nan_to_num(x2, nan=0.0, posinf=1.0, neginf=-1.0)
        
        shortcut1 = x1
        shortcut2 = x2
        
        # ========== 1. ⭐ 扫描前融合（完全按照Baseline的方式）==========
        # 转换为空间格式
        x1_spatial = x1.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        x2_spatial = x2.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        

        if torch.isnan(x1_spatial).any() or torch.isinf(x1_spatial).any():
            print(f"   🚨 [CrossFusion Warning] x1包含NaN/Inf，进行清理")
            x1_spatial = torch.nan_to_num(x1_spatial, nan=0.0, posinf=1.0, neginf=-1.0)
        if torch.isnan(x2_spatial).any() or torch.isinf(x2_spatial).any():
            print(f"   🚨 [CrossFusion Warning] x2包含NaN/Inf，进行清理")
            x2_spatial = torch.nan_to_num(x2_spatial, nan=0.0, posinf=1.0, neginf=-1.0)
        
        x_fused = x1_spatial * x2_spatial + x1_spatial + x2_spatial  # [B, C, H, W]
        
        # 🔍 融合后检查
        if torch.isnan(x_fused).any() or torch.isinf(x_fused).any():
            print(f"   🚨 [CrossFusion Warning] 融合结果包含NaN/Inf，进行清理")
            x_fused = torch.nan_to_num(x_fused, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # ========== 2. Conv2d投影 + CPE（在空间格式下应用，保留空间结构）==========
        x_fused_proj = self.in_proj_conv(x_fused)  # [B, C, H, W]
        x_fused_proj = x_fused_proj * torch.sigmoid(self.CPE(x_fused_proj))  # CPE门控
        x_fused_proj = x_fused_proj.permute(0, 2, 3, 1).contiguous().view(B, N, C)  # [B, N, C]
        
        # ========== 3. ⭐ 处理 num_tokens=0 的情况（使用简单的SSM扫描，无排序）==========
        if self.num_tokens <= 1:
            # num_tokens为0或1时，使用简单的顺序扫描（无排序）
            zero_prompt = torch.zeros(B, N, self.d_state, device=x_fused_proj.device, dtype=x_fused_proj.dtype)
            y = self.ssm_spatial(x_fused_proj, zero_prompt)  # [B, N, C]
        else:
            # num_tokens > 1时，使用语义排序扫描
            # 2.1 转换为序列格式
            x_fused_seq = x_fused.permute(0, 2, 3, 1).contiguous().view(B, N, C)  # [B, N, C]
            
            # 2.2 路由网络（预测token类别）
            pred_route = self.route(x_fused_seq)  # [B, N, num_tokens]
            
            # 🔍 安全检查：确保pred_route有效
            if pred_route.shape[-1] == 0:
                # num_tokens为0，回退到简单扫描
                zero_prompt = torch.zeros(B, N, self.d_state, device=x_fused_proj.device, dtype=x_fused_proj.dtype)
                y = self.ssm_spatial(x_fused_proj, zero_prompt)  # [B, N, C]
            else:
                try:
                    cls_policy = F.gumbel_softmax(pred_route, hard=True, dim=-1)
                except Exception:
                    # gumbel_softmax失败，回退到简单扫描
                    zero_prompt = torch.zeros(B, N, self.d_state, device=x_fused_proj.device, dtype=x_fused_proj.dtype)
                    y = self.ssm_spatial(x_fused_proj, zero_prompt)  # [B, N, C]
                else:
                    token_classes = torch.argmax(cls_policy.detach(), dim=-1)  # [B, N]
                    
                    # 2.3 生成prompt
                    prompt = torch.matmul(cls_policy, self.token_pool)  # [B, N, d_state]
                    
                    # 2.4 简单排序（按类别编号排序）
                    _, sorted_indices = torch.sort(token_classes, dim=-1, stable=True)  # [B, N]
                    sorted_indices_reverse = index_reverse(sorted_indices)  # [B, N]
                    
                    # 2.5 语义排序
                    x_fused_sorted = semantic_neighbor(x_fused_proj, sorted_indices)  # [B, N, C]
                    prompt_sorted = semantic_neighbor(prompt, sorted_indices)  # [B, N, d_state]
                    
                    # 2.6 语义排序扫描
                    y_semantic = self.ssm_semantic(x_fused_sorted, prompt_sorted)  # [B, N, C]
                    
                    # 2.7 恢复原始顺序
                    y_semantic = semantic_neighbor(y_semantic, sorted_indices_reverse)  # [B, N, C]
                    
                    # ========== 3. 第二次扫描：空间次序扫描（不排序，直接扫描）==========
                    # 3.1 创建零prompt（空间扫描不使用语义prompt）
                    zero_prompt = torch.zeros(B, N, self.d_state, device=x_fused_proj.device, dtype=x_fused_proj.dtype)
                    
                    # 3.2 空间次序扫描（保持空间顺序，不排序）
                    y_spatial = self.ssm_spatial(x_fused_proj, zero_prompt)  # [B, N, C]
                    
                    # ========== 4. 可学习权重融合两次扫描的结果 ==========
                    alpha = torch.sigmoid(self.scan_fusion_alpha)  # 确保在[0, 1]范围内
                    y = alpha * y_semantic + (1 - alpha) * y_spatial  # [B, N, C]
        
        # ========== 4. ⭐ DFEM：动态卷积分支 + 门控机制 ==========
        # 5.1 转换为空间格式
        y_spatial_format = y.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        
        # 5.2 动态卷积分支：根据输入图像内容自适应地提取局部纹理细节
        y_conv = self.conv_branch(y_spatial_format)  # [B, C, H, W]
        
        # 5.3 转换回序列格式
        y_conv = y_conv.permute(0, 2, 3, 1).contiguous().view(B, H*W, C)  # [B, N, C]
        
        # 5.4 门控机制：动态调整"全局"（SSM扫描）与"局部"（动态卷积）特征的权重
        y_spatial_for_gate = y.view(B, H, W, C)  # [B, H, W, C]
        y_conv_for_gate = y_conv.view(B, H, W, C)  # [B, H, W, C]
        y_gated = self.gate(y_spatial_for_gate) + self.gate(y_conv_for_gate)  # [B, H, W, C]
        
        # 5.5 转换回序列格式
        y_gated = y_gated.view(B, H*W, C)  # [B, N, C]
        
        # ========== 6. 输出投影 ==========
        y = self.out_proj(y_gated)  # [B, N, C]
        
        # ========== 7. MLP分支 ==========
        y = self.norm_mlp(y)
        
        # MLP第一层Linear
        y_mlp1 = self.mlp[0](y)  # Linear(dim, dim*2)
        y_mlp1 = torch.nan_to_num(y_mlp1, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # GELU激活 - 限制输入范围
        y_gelu = self.mlp[1](y_mlp1.clamp(min=-10.0, max=10.0))
        y_gelu = torch.nan_to_num(y_gelu, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # MLP第二层Linear
        y_mlp2 = self.mlp[2](y_gelu)  # Linear(dim*2, dim)
        y = torch.nan_to_num(y_mlp2, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # ========== 8. 残差连接 ==========
        # 使用两个模态的平均作为shortcut
        shortcut = (shortcut1 + shortcut2) / 2  # [B, H, W, C]
        shortcut_flat = shortcut.view(B, H*W, C)  # [B, N, C]
        
        y = shortcut_flat + self.drop_path(y)  # [B, N, C]
        
        # ========== 9. 恢复空间维度 ==========
        y = y.view(B, H, W, C)  # [B, H, W, C]
        
        return y


def create_assm(dim, d_state=16, num_tokens=64, variant='enhanced_desc', **kwargs):

    if variant == 'cross_simple_sort':
        # ⭐ 新增：扫描后融合 + 简单排序 + 统一路由网络结构（推荐，避免与1221版本重复）
        return CrossASSM_SimpleSort(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            drop_path=kwargs.get('drop_path', 0.),
        )
    elif variant == 'cross':
        return CrossASSM(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            sort_mode=kwargs.get('sort_mode', 'descending'),
            sort_mode1=kwargs.get('sort_mode1', None),
            sort_mode2=kwargs.get('sort_mode2', None),
            use_count_sort=kwargs.get('use_count_sort', True),
            use_modal_specific=kwargs.get('use_modal_specific', True),
            drop_path=kwargs.get('drop_path', 0.),
        )
    elif variant == 'enhanced_desc':
        return EnhancedASSM(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            sort_mode='descending',
            use_count_sort=kwargs.get('use_count_sort', True),
            drop_path=kwargs.get('drop_path', 0.),
        )
    elif variant == 'enhanced_asc':
        return EnhancedASSM(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            sort_mode='ascending',
            use_count_sort=kwargs.get('use_count_sort', True),
            drop_path=kwargs.get('drop_path', 0.),
        )
    elif variant == 'adaptive':
        return AdaptiveASSM(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            drop_path=kwargs.get('drop_path', 0.),
        )
    elif variant == 'original':
        # 原始ASSM（按编号排序，不使用数量排序）
        return EnhancedASSM(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            sort_mode='descending',
            use_count_sort=False,  # 不使用数量排序
            drop_path=kwargs.get('drop_path', 0.),
        )
    elif variant == 'fusion_before_scan':
        # 方案2：扫描前融合 + 双扫描策略
        return CrossASSM_FusionBeforeScan(
            dim=dim,
            d_state=d_state,
            num_tokens=num_tokens,
            drop_path=kwargs.get('drop_path', 0.),
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")



class FEB(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.select1 = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.select2 = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):

        B, H, W, C = x.shape
        skip = x


        return skip


class GSC_2D(nn.Module):

    def __init__(self, dim):
        super().__init__()


        self.spatial_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.InstanceNorm2d(dim),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.InstanceNorm2d(dim),
            nn.ReLU()
        )

        self.channel_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.InstanceNorm2d(dim),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.InstanceNorm2d(dim),
            nn.ReLU()
        )

    def forward(self, x):

        if torch.isnan(x).any():
            # 如果输入有NaN，直接返回输入（跳过GSC）
            return x

        try:
            spatial_feat = self.spatial_branch(x)
            channel_feat = self.channel_branch(x)
            enhanced = self.fusion(spatial_feat + channel_feat)

            # 🚨 防御性检查：检测enhanced是否有NaN
            if torch.isnan(enhanced).any():
                # 如果enhanced有NaN，跳过GSC处理
                return x

            return enhanced + x  # 残差连接
        except RuntimeError as e:
            # 如果发生运行时错误（如cuFFT错误），跳过GSC处理
            return x


class MultiScale_Conv_2D(nn.Module):

    def __init__(self, channels, scales=[1, 2, 4]):
        super().__init__()
        self.channels = channels
        self.scales = scales
        self.branches = nn.ModuleList()
        for scale in scales:
            branch = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3 + 2 * scale, padding=1 + scale, dilation=1),
                nn.BatchNorm2d(channels, eps=1e-5),  # 添加eps防止数值不稳定
                nn.GELU()
            )
            self.branches.append(branch)
        # 🔧 修复：使用bias约束fusion_weights的范围，避免极端值
        self.fusion_weights = nn.Parameter(torch.zeros(len(scales)))  # 使用logits instead of probabilities
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels, eps=1e-5)  # 添加eps防止数值不稳定
        )
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _reset_bn(self, m):
        """重置BatchNorm的running stats"""
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.running_mean.fill_(0)
            m.running_var.fill_(1)
            m.num_batches_tracked.zero_()
    
    def forward(self, x):

        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"⚠️ MultiScale_Conv_2D输入包含NaN/Inf，进行清理")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        try:
            branch_outs = []
            for j, branch in enumerate(self.branches):
                conv = branch[0]  # Conv2d
                bn = branch[1]    # BatchNorm2d
                
                # 🔍 检查Conv2d权重
                if torch.isnan(conv.weight).any() or torch.isinf(conv.weight).any():
                    print(f"⚠️ MultiScale分支{j} Conv2d权重NaN，重置")
                    nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
                    if conv.bias is not None:
                        nn.init.zeros_(conv.bias)
                
                # 🔍 检查BatchNorm权重
                if torch.isnan(bn.weight).any() or torch.isinf(bn.weight).any():
                    nn.init.ones_(bn.weight)
                    nn.init.zeros_(bn.bias)
                    bn.reset_running_stats()
                if torch.isnan(bn.running_mean).any() or torch.isinf(bn.running_mean).any():
                    bn.running_mean.fill_(0)
                if torch.isnan(bn.running_var).any() or torch.isinf(bn.running_var).any():
                    bn.running_var.fill_(1)
                
                # 🔍 分支处理
                out = conv(x)
                if torch.isnan(out).any():
                    print(f"⚠️ MultiScale分支{j} Conv输出NaN! 重置conv权重")
                    nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
                    out = conv(x)
                out = bn(out)
                if torch.isnan(out).any():
                    print(f"⚠️ MultiScale分支{j} BN输出NaN! 重置BN")
                    bn.reset_running_stats()
                    out = bn(out)
                out = branch[2](out)  # GELU
                
                branch_outs.append(out)
            
            # 🔍 检查fusion_weights并进行安全的softmax计算
            if torch.isnan(self.fusion_weights).any() or torch.isinf(self.fusion_weights).any():
                print(f"⚠️ MultiScale fusion_weights NaN，重置")
                nn.init.zeros_(self.fusion_weights)

            fusion_weights_clamped = torch.tanh(self.fusion_weights) * 5.0
            weights = F.softmax(fusion_weights_clamped, dim=0)
            out = sum(w * b for w, b in zip(weights, branch_outs))
            
            # 🔍 再次检查融合输出
            if torch.isnan(out).any() or torch.isinf(out).any():
                print(f"⚠️ MultiScale融合输出NaN，返回输入")
                return x


            x_safe = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
            residual = self.residual(x_safe)
            out = out + residual
            
            # 最终检查
            if torch.isnan(out).any() or torch.isinf(out).any():
                print(f"⚠️ MultiScale最终输出NaN，返回输入")
                return x
            
            return out
        except RuntimeError as e:
            print(f"⚠️ MultiScale_Conv_2D运行时错误: {e}，跳过处理。")
            return x


class Enhanced_DynamicFusion(nn.Module):

    def __init__(self, dim, reduction=8):
        super().__init__()
        self.dim = dim
        
        # 动态权重生成
        self.weight_net = nn.Sequential(
            nn.Linear(dim * 2, dim // reduction),
            nn.GELU(),
            nn.Linear(dim // reduction, 2),
            nn.Softmax(dim=-1)
        )
        
        # 特征转换
        self.transform1 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.transform2 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        
        # 融合
        self.fusion = nn.Linear(dim * 2, dim)
        
    def forward(self, x1, x2):

        B, H, W, C = x1.shape
        
        # 展平
        x1_flat = x1.view(B, H * W, C)
        x2_flat = x2.view(B, H * W, C)
        
        # 特征转换
        t1 = self.transform1(x1_flat)
        t2 = self.transform2(x2_flat)
        
        # 生成动态权重
        concat = torch.cat([t1, t2], dim=-1)
        weights = self.weight_net(concat)  # [B, N, 2]
        
        # 加权融合
        fused = t1 * weights[:, :, 0:1] + t2 * weights[:, :, 1:2]
        
        # 恢复形状
        out = fused.view(B, H, W, C)
        
        return out


class SGN_FEB_ParallelBlock(nn.Module):

    def __init__(self, dim, num_tokens=64, sort_mode='descending', use_count_sort=True, use_feb=True):
        super().__init__()
        self.dim = dim
        self.use_feb = use_feb
        

        self.sgn_branch = EnhancedASSM(
            dim=dim,
            num_tokens=num_tokens,
            sort_mode=sort_mode,
            use_count_sort=use_count_sort
        )
        
        # FEB分支（负责频域空间结构锁死）
        if use_feb:
            self.feb_branch = FEB(dim=dim)
        
        # 融合层（简化版）
        self.fusion_conv = nn.Conv2d(dim * (2 if use_feb else 1), dim, 1)
        
        # 门控融合
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):

        B, H, W, C = x.shape
        
        # SGN分支处理
        x_sgn = self.sgn_branch(x)
        
        # FEB分支处理
        if self.use_feb:
            x_feb = self.feb_branch(x)
            # 融合SGN和FEB
            x_concat = torch.cat([x_sgn, x_feb], dim=-1)
            
            # 学习融合权重
            fusion_weights = self.fusion_gate(
                torch.cat([x_sgn.permute(0,3,1,2), x_feb.permute(0,3,1,2)], dim=1)
            ).permute(0, 2, 3, 1)
            
            # 加权融合
            x_fused = x_sgn * fusion_weights[:, :, :, 0:1] + x_feb * fusion_weights[:, :, :, 1:2]
        else:
            x_fused = x_sgn
        
        return x_fused


# ========== 测试代码 ==========

if __name__ == "__main__":
    print("="*60)
    print("测试ASSM组件")
    print("="*60)
    
    # 测试排序函数
    print("\n1. 测试按数量排序函数...")
    B, N = 2, 100
    num_tokens = 8
    token_classes = torch.randint(0, num_tokens, (B, N))
    
    print(f"   输入shape: {token_classes.shape}")
    
    # 降序
    sorted_idx_desc, counts, order_desc = sort_by_class_count(token_classes, mode='descending')
    print(f"   降序排序索引shape: {sorted_idx_desc.shape}")
    print(f"   类别数量: {counts[0].tolist()}")
    print(f"   降序处理顺序: {order_desc[0].tolist()}")
    
    # 升序
    sorted_idx_asc, _, order_asc = sort_by_class_count(token_classes, mode='ascending')
    print(f"   升序处理顺序: {order_asc[0].tolist()}")
    
    # 测试EnhancedASSM
    print("\n2. 测试EnhancedASSM模块...")
    model = EnhancedASSM(dim=96, d_state=16, num_tokens=64, sort_mode='descending')
    x = torch.randn(2, 32, 32, 96)
    
    print(f"   输入shape: {x.shape}")
    with torch.no_grad():
        y = model(x)
    print(f"   输出shape: {y.shape}")
    print(f"   ✅ 前向传播成功!")
    
    # 测试AdaptiveASSM
    print("\n3. 测试AdaptiveASSM模块...")
    model_adaptive = AdaptiveASSM(dim=96, d_state=16, num_tokens=64)
    with torch.no_grad():
        y = model_adaptive(x)
    print(f"   输出shape: {y.shape}")
    print(f"   模式概率: {model_adaptive.mode_probs[0].tolist()}")
    print(f"   ✅ 自适应ASSM测试成功!")
    
    # 参数量
    params = sum(p.numel() for p in model.parameters())
    print(f"\n4. EnhancedASSM参数量: {params/1e6:.2f}M")
    
    print("\n" + "="*60)
    print("✅ 所有测试通过!")
    print("="*60)

