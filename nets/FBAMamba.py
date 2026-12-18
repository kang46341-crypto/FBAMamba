import time
import math
import copy
from functools import partial
from typing import Optional, Callable

import timm
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.layers import DropPath, trunc_normal_
DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

from nets.scan_torch import scan_torch


class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchMerging2D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape
        SHAPE_FIX = [-1, -1]
        if (W % 2 != 0) or (H % 2 != 0):
            print(f"Warning, x.shape {x.shape} is not match even ===========", flush=True)
            SHAPE_FIX[0] = H // 2
            SHAPE_FIX[1] = W // 2

        x0 = x[:, 0::2, 0::2, :]  
        x1 = x[:, 1::2, 0::2, :]  
        x2 = x[:, 0::2, 1::2, :]  
        x3 = x[:, 1::2, 1::2, :]  

        if SHAPE_FIX[0] > 0:
            x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]

        x = torch.cat([x0, x1, x2, x3], -1)  
        x = x.view(B, H//2, W//2, 4 * C)  
        x = self.norm(x)
        x = self.reduction(x)
        return x

    
class PatchExpand(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        if dim_scale == 2:
            self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
            self.adjust_channels = nn.Conv2d(dim // 4, dim // dim_scale, kernel_size=1, stride=1, padding=0, bias=False)
        else:
            self.pixel_shuffle = nn.Identity()
            self.adjust_channels = nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        x = rearrange(x, 'b h w c -> b c h w')
        if self.dim_scale == 2:
            x = self.pixel_shuffle(x)
            x = self.adjust_channels(x)
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.norm(x)
        return x
    
class FinalPatchExpand_X4(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16*dim, bias=False)
        self.output_dim = dim 
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        x = self.expand(x)
        B, H, W, C = x.shape
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale, c=C//(self.dim_scale**2))
        x= self.norm(x)
        return x
    

class DW_bn_relu(nn.Module):
    r""" DWConv Block for KANLayer """
    def __init__(self, dim=768):
        super(DW_bn_relu, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.bn = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = x.flatten(2).transpose(1, 2)

        return x

class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (
                    torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (x.size(0), self.in_features, self.grid_size + self.spline_order)
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(0, 1)  
        B = y.transpose(0, 1)  
        solution = torch.linalg.lstsq(A, B).solution  
        result = solution.permute(2, 0, 1)  

        assert result.size() == (self.out_features, self.in_features, self.grid_size + self.spline_order)
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1) if self.enable_standalone_scale_spline else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        return base_output + spline_output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  
        splines = splines.permute(1, 0, 2)  
        orig_coeff = self.scaled_spline_weight  
        orig_coeff = orig_coeff.permute(1, 2, 0)  
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  
        unreduced_spline_output = unreduced_spline_output.permute(1, 0, 2)  

        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device)
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(self.grid_size + 1, dtype=torch.float32, device=x.device).unsqueeze(1)
            * uniform_step + x_sorted[0] - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1] - uniform_step * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:] + uniform_step * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )

class KANLayer(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=torch.nn.SiLU, drop=0., no_kan=False):
        super().__init__()
        self.hidden_features = hidden_features
        self.out_features = out_features
        
        # 为了让脚本完整运行，补充初始化
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv_1 = DW_bn_relu(hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dwconv_2 = DW_bn_relu(out_features)
        
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        B, N, C = x.shape

        x1 = self.fc1(x.reshape(B * N, C))
        x1 = x1.reshape(B, N, self.hidden_features).contiguous()
        x1 = self.dwconv_1(x1, H, W)

        x1 = self.fc2(x1.reshape(B * N, self.hidden_features))
        x1 = x1.reshape(B, N, self.out_features).contiguous()
        x1 = self.dwconv_2(x1, H, W)

        x = self.drop(x + x1)
        return x

class KANBlock(nn.Module):
    def __init__(self, dim, drop=0., drop_path=0., act_layer=nn.SiLU, norm_layer=nn.LayerNorm, no_kan=False):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm = norm_layer(dim)
        self.layer = KANLayer(in_features=dim, hidden_features=dim//8, out_features=dim, act_layer=act_layer, drop=drop, no_kan=no_kan)

    def forward(self, x, H, W):
        # 兼容处理输入。如果来自WKESS，输入为(B, N, C)
        B, N, C = x.shape
        xr = self.norm(x)
        xr = self.layer(xr, H, W)
        xr = x + self.drop_path(xr)
        return xr
    
class SS2D(nn.Module):
    def __init__(
        self, d_model, d_state=16, d_conv=3, expand=0.5, dt_rank="auto",
        dt_min=0.001, dt_max=0.1, dt_init="random", dt_scale=1.0,
        dt_init_floor=1e-4, dropout=0., conv_bias=True, bias=False,
        device=None, dtype=None, **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner, out_channels=self.d_inner, groups=self.d_inner,
            bias=conv_bias, kernel_size=d_conv, padding=(d_conv - 1) // 2, **factory_kwargs,
        )
        
        self.channel_attention = ChannelAttentionModule(self.d_inner)
        self.spatial_attention = SpatialAttentionModule()
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0)) 
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0)) 
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0)) 
        del self.dt_projs
        
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True) 
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True) 

        self.forward_core = self.forward_core_windows

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A) 
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  
        D._no_weight_decay = True
        return D

    def forward_core_windows(self, x: torch.Tensor, layer=1):
        return self.forward_corev0(x)

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = scan_torch
        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) 

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L) 
        dts = dts.contiguous().float().view(B, -1, L) 
        Bs = Bs.float().view(B, K, -1, L) 
        Cs = Cs.float().view(B, K, -1, L) 
        
        Ds = self.Ds.float().view(-1) 
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  
        dt_projs_bias = self.dt_projs_bias.float().view(-1) 

        out_y = self.selective_scan(
            xs, dts, 
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y).to(x.dtype)

        return y
    
    def forward(self, x: torch.Tensor, layer=1, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1) 

        z = z.permute(0, 3, 1, 2)
        z = self.channel_attention(z) * z
        z = self.spatial_attention(z) * z
        z = z.permute(0, 2, 3, 1).contiguous()

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x)) 

        y = self.forward_core(x, layer)
        y = y * F.silu(z)

        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out



class WEFM(nn.Module):
    """
    基于 KANWave-Mamba 论文公式 (7) 和 (8) 实现
    """
    def __init__(self, dim):
        super().__init__()
        # 论文中：4个小波子带在 Batch 维度拼接后，通过 1x1 卷积融合，通道数保持不变
        self.conv_fusion = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        # 模块输入为 (B, H, W, C)，转换为 PyTorch 常用的 (B, C, H, W) 进行空间操作
        x = x.permute(0, 3, 1, 2)
        B, C, H, W = x.shape
        
        # --- 1. 离散小波变换 (DWT) - Haar 小波 (依据论文公式 7) ---
        # 提取四个方向的像素
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        
        # 计算四个频带
        LL = (x00 + x01 + x10 + x11) / 4.0  # 低频结构
        HL = (x00 - x01 + x10 - x11) / 4.0  # 水平高频
        LH = (x00 + x01 - x10 - x11) / 4.0  # 垂直高频
        HH = (x00 - x01 - x10 + x11) / 4.0  # 对角线高频
        
        # --- 2. 频带融合 ---
        # 论文描述：在 batch 维度拼接成 [4B, C, H/2, W/2]
        x_dwt = torch.cat([LL, HL, LH, HH], dim=0) 
        
        # 1x1 卷积提取联合特征
        x_fused = self.conv_fusion(x_dwt)
        
        # --- 3. 逆小波变换 (IWT) - 恢复分辨率 ---
        # 将融合后的特征在 Batch 维度重新拆分回四个频带
        LL_f, HL_f, LH_f, HH_f = torch.chunk(x_fused, 4, dim=0)
        
        # Haar 逆变换计算
        out_00 = LL_f + HL_f + LH_f + HH_f
        out_01 = LL_f - HL_f + LH_f - HH_f
        out_10 = LL_f + HL_f - LH_f - HH_f
        out_11 = LL_f - HL_f - LH_f + HH_f
        
        # 重新交织特征，恢复到原始的 H 和 W
        out = torch.empty(B, C, H, W, dtype=x.dtype, device=x.device)
        out[:, :, 0::2, 0::2] = out_00
        out[:, :, 0::2, 1::2] = out_01
        out[:, :, 1::2, 0::2] = out_10
        out[:, :, 1::2, 1::2] = out_11
        
        # 恢复成 (B, H, W, C) 输出给后续的 SiLU 和 DWConv 处理
        out = out.permute(0, 2, 3, 1)
        
        return out

# 方案一：引入频带注意力机制 (Sub-band Attention)
# 创新点：原版 WEFM 对 LL（低频结构）、HL/LH/HH（高频边缘）四个频带使用共享权重的1×1卷积进行同等处理。
# 但实际上，对于苹果叶片病斑，某些包含特定方向边缘的频带（比如水平或垂直高频）可能更重要。
# 我们可以引入一个可学习的频带权重，让模型自适应地增强关键的高频纹理。
class WEFM_BandAttention(nn.Module):
    """
    微创新 1：带有频带注意力机制的小波增强特征融合
    """
    def __init__(self, dim):
        super().__init__()
        self.conv_fusion = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        # 为 4 个频带 (LL, HL, LH, HH) 初始化可学习的权重参数
        self.band_weights = nn.Parameter(torch.ones(4, 1, 1, 1))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        B, C, H, W = x.shape
        
        # 1. Haar 小波分解
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        
        LL = (x00 + x01 + x10 + x11) / 4.0
        HL = (x00 - x01 + x10 - x11) / 4.0
        LH = (x00 + x01 - x10 - x11) / 4.0
        HH = (x00 - x01 - x10 + x11) / 4.0
        
        # 创新点：堆叠频带并乘以可学习的注意力权重
        bands = torch.stack([LL, HL, LH, HH], dim=0) # [4, B, C, H/2, W/2]
        # 通过 Softmax 归一化权重，让模型决定哪个频带更重要
        attn_weights = F.softmax(self.band_weights, dim=0) 
        bands = bands * attn_weights
        
        # 恢复成 batch 维度拼接的形式
        x_dwt = torch.cat([bands[0], bands[1], bands[2], bands[3]], dim=0)
        
        # 2. 1x1 卷积融合
        x_fused = self.conv_fusion(x_dwt)
        
        # 3. 逆小波变换 (IWT)
        LL_f, HL_f, LH_f, HH_f = torch.chunk(x_fused, 4, dim=0)
        
        out_00 = LL_f + HL_f + LH_f + HH_f
        out_01 = LL_f - HL_f + LH_f - HH_f
        out_10 = LL_f + HL_f - LH_f - HH_f
        out_11 = LL_f - HL_f - LH_f + HH_f
        
        out = torch.empty(B, C, H, W, dtype=x.dtype, device=x.device)
        out[:, :, 0::2, 0::2] = out_00
        out[:, :, 0::2, 1::2] = out_01
        out[:, :, 1::2, 0::2] = out_10
        out[:, :, 1::2, 1::2] = out_11
        
        return out.permute(0, 2, 3, 1)
    
# 方案二：小波域空间上下文增强 (Wavelet-Domain DWConv)
# 创新点：吸收您之前提供的 HWFE 模块的优点，但在不破坏梯度且极其轻量的前提下实现。
# 原版 WEFM 的融合仅在通道维度发生（1×1卷积）。
# 如果在小波域（分辨率降低了一半，计算量很小）加入一个3×3的深度可分离卷积（DWConv），
# 模型就能在频域中捕获局部的空间上下文，这对捕捉病斑的微小边界特征非常有帮助。
class WEFM_SpatialContext(nn.Module):
    """
    微创新 2：在小波域中引入深度可分离卷积捕捉局部上下文
    """
    def __init__(self, dim):
        super().__init__()
        self.conv_fusion = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        # 创新点：轻量级的 3x3 深度可分离卷积，用于小波域空间信息交互
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        B, C, H, W = x.shape
        
        x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        
        LL = (x00 + x01 + x10 + x11) / 4.0
        HL = (x00 - x01 + x10 - x11) / 4.0
        LH = (x00 + x01 - x10 - x11) / 4.0
        HH = (x00 - x01 - x10 + x11) / 4.0
        
        x_dwt = torch.cat([LL, HL, LH, HH], dim=0) 
        
        # 创新点：融合 + 局部空间交互 + 激活
        x_fused = self.conv_fusion(x_dwt)
        x_fused = self.act(x_fused)
        x_fused = x_fused + self.dwconv(x_fused) # 残差连接避免梯度消失
        
        LL_f, HL_f, LH_f, HH_f = torch.chunk(x_fused, 4, dim=0)
        
        out_00 = LL_f + HL_f + LH_f + HH_f
        out_01 = LL_f - HL_f + LH_f - HH_f
        out_10 = LL_f + HL_f - LH_f - HH_f
        out_11 = LL_f - HL_f - LH_f + HH_f
        
        out = torch.empty(B, C, H, W, dtype=x.dtype, device=x.device)
        out[:, :, 0::2, 0::2] = out_00
        out[:, :, 0::2, 1::2] = out_01
        out[:, :, 1::2, 0::2] = out_10
        out[:, :, 1::2, 1::2] = out_11
        
        return out.permute(0, 2, 3, 1)
    
# 方案三：通道级跨频带融合 (Channel-wise Sub-band Fusion)
# 创新点：原版 WEFM 采用 Batch 维度拼接（即把 4 个频带当成 4 张单独的图送进同一个卷积），
# 这意味着所有频带共享同样的1×1卷积权重，它们之间没有发生真正的“跨频带特征交互”。
# 我们可以将 4 个频带在 Channel 维度拼接，将通道数扩大为4C，然后通过组卷积（Group Convolution）降维回C。
# 这样各个通道的低频和高频信息就能直接交织在一起。
class WEFM_ChannelFusion(nn.Module):
    """
    微创新 3：通道级跨频带特征交互融合
    """
    def __init__(self, dim):
        super().__init__()
        # 创新点：接收 4*dim 的通道输入，通过 1x1 卷积压缩回 dim
        # 这样低频和高频信息在通道维度真正发生了化学反应
        self.cross_band_fusion = nn.Conv2d(dim * 4, dim * 4, kernel_size=1, groups=dim, bias=False)
        self.reduce_conv = nn.Conv2d(dim * 4, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        B, C, H, W = x.shape
        
        x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        
        LL = (x00 + x01 + x10 + x11) / 4.0
        HL = (x00 - x01 + x10 - x11) / 4.0
        LH = (x00 + x01 - x10 - x11) / 4.0
        HH = (x00 - x01 - x10 + x11) / 4.0
        
        # 创新点：在 Channel 维度拼接
        x_concat = torch.cat([LL, HL, LH, HH], dim=1) # [B, 4C, H/2, W/2]
        
        # 跨频带交互与降维
        x_interact = self.cross_band_fusion(x_concat)
        
        # 为了进行逆小波变换，将其按 Batch 维度重新拆解为 4 份 [B, C, H/2, W/2]
        LL_f, HL_f, LH_f, HH_f = torch.chunk(x_interact, 4, dim=1)
        
        # 独立经过融合后再做逆变换
        out_00 = LL_f + HL_f + LH_f + HH_f
        out_01 = LL_f - HL_f + LH_f - HH_f
        out_10 = LL_f + HL_f - LH_f - HH_f
        out_11 = LL_f - HL_f - LH_f + HH_f
        
        out = torch.empty(B, C, H, W, dtype=x.dtype, device=x.device)
        out[:, :, 0::2, 0::2] = out_00
        out[:, :, 0::2, 1::2] = out_01
        out[:, :, 1::2, 0::2] = out_10
        out[:, :, 1::2, 1::2] = out_11
        
        # 最后通过 1x1 卷积将特征融合并降维回 C
        out = self.reduce_conv(torch.cat([out]*4, dim=1)) # 伪恢复后降维，或可灵活调整
        
        return out.permute(0, 2, 3, 1)
# =====================================================================
# 修改: 使用 WKESS 替代原有的 VSSBlock 架构
# =====================================================================
class Mamba_EN_DE(nn.Module):
    """
    Wavelet-Guided KAN-Enhanced State Space Module (WKESS)
    完全替换之前的 VSSBlock。采用双分支并行融合设计：
    f_bar = VSSM(LN(x)) + DWConv(SiLU(WEFM(LN(x)))) + x
    f_out = KFF(LN(f_bar)) + f_bar
    此处的 KFF 模块直接由 KANBlock 替代。
    """
    def __init__(
        self, hidden_dim: int = 0, drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0, d_state: int = 16, layer: int = 1, **kwargs
    ):
        super().__init__()
        # 论文公式 (1): 所有分支进入前共享一个 LayerNorm
        self.ln_1 = norm_layer(hidden_dim)
        
        # --- 分支一: VSSM 长距离依赖建模 (复用现有的 SS2D) ---
        self.vssm = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, expand=1.0, **kwargs)
        
        # --- 分支二: WEFM -> SiLU -> 3x3 DWConv 获取细粒度特征 ---
        self.wefm = WEFM_ChannelFusion(dim=hidden_dim)
        self.act = nn.SiLU()
        self.dwconv = nn.Conv2d(
            in_channels=hidden_dim, 
            out_channels=hidden_dim, 
            kernel_size=3, 
            padding=1, 
            groups=hidden_dim, 
            bias=False
        )
        
        self.drop_path = DropPath(drop_path)
        self.layer = layer
        
        # --- KAN-Enhanced Feature Fusion (KFF) 模块 ---
        # 使用 KANBlock 代替。KANBlock 内部自带 LayerNorm 和跳跃连接。
        self.kff = KANBlock(dim=hidden_dim, drop_path=drop_path, norm_layer=norm_layer)

    def forward(self, x: torch.Tensor):
        B, H, W, C = x.shape
        
        # 1. 共享的 Layer Normalization
        x_norm = self.ln_1(x)
        
        # 2. VSSM 路径处理
        vssm_out = self.vssm(x_norm, self.layer)
        
        # 3. WEFM 路径处理
        wefm_out = self.wefm(x_norm)
        wefm_out = self.act(wefm_out)
        
        wefm_out = wefm_out.permute(0, 3, 1, 2) # DWConv 需要通道在第二维
        wefm_out = self.dwconv(wefm_out)
        wefm_out = wefm_out.permute(0, 2, 3, 1) # 恢复形状
        
        # 4. 双分支融合与原始输入的整体残差 (Residual)
        f_bar = x + self.drop_path(vssm_out + wefm_out)
        
        # 5. 特征经过 KFF 模块 (KANBlock)
        # 将 f_bar 从 (B, H, W, C) 重塑为 KANLayer 需要的 (B, N, C)
        f_bar_flat = f_bar.reshape(B, H * W, C)
        
        out = self.kff(f_bar_flat, H, W)
        
        # 恢复最终的图像分辨率形状
        out = out.reshape(B, H, W, C)
        
        return out


class ChannelAttentionModule(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(ChannelAttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)
class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)
#botteleneck
class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, mid, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(mid, channels, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, _, _ = x.shape
        s = F.adaptive_avg_pool2d(x, 1).view(B, C)  # (B, C)                                                                                                                                                                     # 微信公众号:AI缝合术
        s = self.fc1(s)
        s = self.act(s)
        s = self.fc2(s)
        s = self.sig(s).view(B, C, 1, 1)
        return x * s
class K_ScaleAwareModule(nn.Module):
    """
    创新模块：KAN-guided Scale-Aware Module
    原版使用 1x1 卷积生成多尺度权重，这里替换为强大的 KANLinear 进行非线性权重生成。
    """
    def __init__(self, channels, se_reduction=16, dilation_rates=(1, 3, 5)):
        super().__init__()
        # 多尺度空洞卷积分支
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation_rates[0], dilation=dilation_rates[0])
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation_rates[1], dilation=dilation_rates[1])
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=dilation_rates[2], dilation=dilation_rates[2])

        # 通道注意力
        self.se = SEBlock(channels * 3, reduction=se_reduction)

        # ====== 创新核心：KAN 权重生成器 ======
        # 为了极大地节省显存并避免 KAN 在高维过拟合，先用 1x1 卷积将 3C 降维到 C/4
        mid_channels = max(16, channels // 4)
        self.weight_reduce = nn.Conv2d(channels * 3, mid_channels, kernel_size=1, bias=False)
        self.weight_act = nn.GELU()
        
        # 引入 KANLinear，将降维后的特征映射为 3 个尺度的权重
        self.kan_weight_generator = KANLinear(
            in_features=mid_channels, 
            out_features=3,  # 对应 3 个膨胀卷积分支
            grid_size=5, 
            spline_order=3
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 提取多尺度特征
        d1 = F.relu(self.conv1(x))
        d3 = F.relu(self.conv2(x))
        d5 = F.relu(self.conv3(x))

        # 2. 拼接并经过通道注意力
        cat = torch.cat([d1, d3, d5], dim=1)  # (B, 3C, H, W)
        cat = self.se(cat)

        # 3. KAN 非线性多尺度权重计算
        # 降维：(B, 3C, H, W) -> (B, mid_channels, H, W)
        reduced_cat = self.weight_act(self.weight_reduce(cat))
        
        # 形状变换以适配 KANLinear: (B, C, H, W) -> (B*H*W, C)
        flat_cat = reduced_cat.permute(0, 2, 3, 1).reshape(-1, reduced_cat.size(1))
        
        # KAN 前向传播：计算出基于 B-样条的复杂权重
        kan_weights = self.kan_weight_generator(flat_cat) # (B*H*W, 3)
        
        # 恢复空间形状，并在通道维度进行 Softmax 归一化
        kan_weights = kan_weights.reshape(B, H, W, 3).permute(0, 3, 1, 2) # (B, 3, H, W)
        attn_weights = F.softmax(kan_weights, dim=1)

        # 4. 根据 KAN 分配的权重融合多尺度特征
        w1, w3, w5 = attn_weights[:, 0:1, :, :], attn_weights[:, 1:2, :, :], attn_weights[:, 2:3, :, :]
        fused = d1 * w1 + d3 * w3 + d5 * w5

        return fused
class K_SCPP(nn.Module):
    """
    升级版 K-SCPP：引入 CAM 和 SAM 增强全局感知和空间聚焦
    """
    def __init__(self, in_channels, out_channels, se_reduction=16, dilation_rates=(1, 3, 5)):
        super().__init__()
        # 1. KAN 驱动的多尺度特征分支 (保持不变)
        self.scale_aware = K_ScaleAwareModule(in_channels, se_reduction, dilation_rates)
        
        # 2. 局部上下文分支 (保持不变)
        self.local_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # 3. 🌟 升级的全局分支：使用 ChannelAttentionModule 替代原有的 GAP+Linear
        self.global_cam = ChannelAttentionModule(in_channels, reduction=se_reduction)
        
        # 4. 融合卷积层
        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 5. 🌟 融合后的终极提纯：使用 SpatialAttentionModule
        self.final_sam = SpatialAttentionModule(kernel_size=7)

    def forward(self, x):
        # --- 分支一：非线性多尺度分支 ---
        scale_fused = self.scale_aware(x)
        
        # --- 分支二：局部分支 ---
        local_feat = self.local_conv(x)
        
        # --- 分支三：全局分支 (引入 CAM) ---
        # CAM 会输出 (B, C, 1, 1) 的通道权重图
        cam_weights = self.global_cam(x)
        # 将全局通道权重乘回输入特征，形成自带全局感知的特征图 (B, C, H, W)
        # 这比原来暴力的 expand(-1, -1, H, W) 更优雅、更具有信息量
        global_feat = x * cam_weights

        # --- 拼接与融合 ---
        # 将三者在通道维度拼接 (B, 3C, H, W)
        cat_feat = torch.cat([scale_fused, local_feat, global_feat], dim=1)
        # 通过 1x1 卷积降维并融合到输出通道 (B, out_channels, H, W)
        out = self.out_conv(cat_feat)
        
        # --- 🌟 末端空间聚焦 (引入 SAM) ---
        # SAM 输出 (B, 1, H, W) 的空间权重，指导网络“哪里是病斑”
        sam_weights = self.final_sam(out)
        out = out * sam_weights
        
        return out
class K_SCPP_Bottleneck(nn.Module):
    """
    包装器：专门为您的 U-Net 架构定制，无缝接入 (B, H, W, C) 张量格式
    """
    def __init__(self, channels, se_reduction=16, dilation_rates=(1, 3, 5)):
        super().__init__()
        self.k_scpp_core = K_SCPP(
            in_channels=channels, 
            out_channels=channels, 
            se_reduction=se_reduction, 
            dilation_rates=dilation_rates
        )

    def forward(self, x):
        # 将通道调整为 PyTorch 2D 卷积习惯的格式: (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2).contiguous()
        
        out = self.k_scpp_core(x)
        
        # 恢复您的架构格式: (B, C, H, W) -> (B, H, W, C)
        out = out.permute(0, 2, 3, 1).contiguous()
        
        return out
    
# skip_connection
def num_trainable_params(model):
    nums = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return nums
class GlobalExtraction(nn.Module):
  def __init__(self,dim = None):
    super().__init__()
    self.avgpool = self.globalavgchannelpool
    self.maxpool = self.globalmaxchannelpool
    self.proj = nn.Sequential(
        nn.Conv2d(2, 1, 1,1),
        nn.BatchNorm2d(1)
    )
  def globalavgchannelpool(self, x):
    x = x.mean(1, keepdim = True)
    return x

  def globalmaxchannelpool(self, x):
    x = x.max(dim = 1, keepdim=True)[0]
    return x

  def forward(self, x):
    x_ = x.clone()
    x = self.avgpool(x)
    x2 = self.maxpool(x_)

    cat = torch.cat((x,x2), dim = 1)

    proj = self.proj(cat)
    return proj
class ContextExtraction(nn.Module):
  def __init__(self, dim, reduction = None):
    super().__init__()
    self.reduction = 1 if reduction == None else 2

    self.dconv = self.DepthWiseConv2dx2(dim)
    self.proj = self.Proj(dim)

  def DepthWiseConv2dx2(self, dim):
    dconv = nn.Sequential(
        nn.Conv2d(in_channels = dim,
              out_channels = dim,
              kernel_size = 3,
              padding = 1,
              groups = dim),
        nn.BatchNorm2d(num_features = dim),
        nn.ReLU(inplace = True),
        nn.Conv2d(in_channels = dim,
              out_channels = dim,
              kernel_size = 3,
              padding = 2,
              dilation = 2),
        nn.BatchNorm2d(num_features = dim),
        nn.ReLU(inplace = True)
    )
    return dconv

  def Proj(self, dim):
    proj = nn.Sequential(
        nn.Conv2d(in_channels = dim,
              out_channels = dim //self.reduction,
              kernel_size = 1
              ),
        nn.BatchNorm2d(num_features = dim//self.reduction)
    )
    return proj
  def forward(self,x):
    x = self.dconv(x)
    x = self.proj(x)
    return x
class MultiscaleFusion(nn.Module):
  def __init__(self, dim):
    super().__init__()
    self.local= ContextExtraction(dim)
    self.global_ = GlobalExtraction()
    self.bn = nn.BatchNorm2d(num_features=dim)

  def forward(self, x, g,):
    x = self.local(x)
    g = self.global_(g)

    fuse = self.bn(x + g)
    return fuse
class MultiScaleGatedAttn(nn.Module):
    # Version 1
  def __init__(self, dim):
    super().__init__()
    self.multi = MultiscaleFusion(dim)
    self.selection = nn.Conv2d(dim, 2,1)
    self.proj = nn.Conv2d(dim, dim,1)
    self.bn = nn.BatchNorm2d(dim)
    self.bn_2 = nn.BatchNorm2d(dim)
    self.conv_block = nn.Sequential(
        nn.Conv2d(in_channels=dim, out_channels=dim,
                  kernel_size=1, stride=1))

  def forward(self,x,g):
    x_ = x.clone()
    g_ = g.clone()

    #stacked = torch.stack((x_, g_), dim = 1) # B, 2, C, H, W

    multi = self.multi(x, g) # B, C, H, W

    ### Option 2 ###
    multi = self.selection(multi) # B, num_path, H, W

    attention_weights = F.softmax(multi, dim=1)  # Shape: [B, 2, H, W]
    #attention_weights = torch.sigmoid(multi)
    A, B = attention_weights.split(1, dim=1)  # Each will have shape [B, 1, H, W]

    x_att = A.expand_as(x_) * x_  # Using expand_as to match the channel dimensions
    g_att = B.expand_as(g_) * g_

    x_att = x_att + x_
    g_att = g_att + g_
    ## Bidirectional Interaction

    x_sig = torch.sigmoid(x_att)
    g_att_2 = x_sig * g_att


    g_sig = torch.sigmoid(g_att)
    x_att_2 = g_sig * x_att

    interaction = x_att_2 * g_att_2

    projected = torch.sigmoid(self.bn(self.proj(interaction)))

    weighted = projected * x_

    y = self.conv_block(weighted)

    #y = self.bn_2(weighted + y)
    y = self.bn_2(y)
    return y

class MASAG_Wrapper(nn.Module):
    """
    1. 纯净版 MASAG 包装器：仅负责维度的转换，并调用原版 MASAG 进行特征提纯
    """
    def __init__(self, dim):
        super().__init__()
        self.masag = MultiScaleGatedAttn(dim=dim)

    def forward(self, x_skip, g_dec):
        # 转换为 (B, C, H, W)
        x_skip_pt = x_skip.permute(0, 3, 1, 2).contiguous()
        g_dec_pt = g_dec.permute(0, 3, 1, 2).contiguous()
        
        # 经过原版 MASAG 提纯
        refined_skip_pt = self.masag(x=x_skip_pt, g=g_dec_pt)
        
        # 转回 (B, H, W, C) 并输出
        return refined_skip_pt.permute(0, 2, 3, 1).contiguous()
class WaveletFusionBlock(nn.Module):
    """
    2. 独立的频域解耦融合模块：专门负责将 MASAG的输出(高频) 和 Decoder的输出(低频) 进行无缝融合
    """
    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x_high, g_low):
        # 转换为 (B, C, H, W)
        x_high_pt = x_high.permute(0, 3, 1, 2).contiguous()
        g_low_pt = g_low.permute(0, 3, 1, 2).contiguous()

        # 提取高频细节 (来自 MASAG 提纯后的 Encoder 特征)
        x00, x01 = x_high_pt[:, :, 0::2, 0::2], x_high_pt[:, :, 0::2, 1::2]
        x10, x11 = x_high_pt[:, :, 1::2, 0::2], x_high_pt[:, :, 1::2, 1::2]
        HL_x = (x00 - x01 + x10 - x11) / 4.0
        LH_x = (x00 + x01 - x10 - x11) / 4.0
        HH_x = (x00 - x01 - x10 + x11) / 4.0

        # 提取低频语义 (来自 底层 Decoder 的特征)
        g00, g01 = g_low_pt[:, :, 0::2, 0::2], g_low_pt[:, :, 0::2, 1::2]
        g10, g11 = g_low_pt[:, :, 1::2, 0::2], g_low_pt[:, :, 1::2, 1::2]
        LL_g = (g00 + g01 + g10 + g11) / 4.0

        # 逆小波变换 (IWT)：合成全新的融合特征
        out_00 = LL_g + HL_x + LH_x + HH_x
        out_01 = LL_g - HL_x + LH_x - HH_x
        out_10 = LL_g + HL_x - LH_x - HH_x
        out_11 = LL_g - HL_x - LH_x + HH_x
        
        B, C, H, W = x_high_pt.shape
        wave_fused = torch.empty((B, C, H, W), device=x_high.device, dtype=x_high.dtype)
        wave_fused[:, :, 0::2, 0::2] = out_00
        wave_fused[:, :, 0::2, 1::2] = out_01
        wave_fused[:, :, 1::2, 0::2] = out_10
        wave_fused[:, :, 1::2, 1::2] = out_11

        # 1x1 卷积平滑重组边界
        out_pt = self.reduction(wave_fused)
        
        # 转回 (B, H, W, C) 并归一化
        out = out_pt.permute(0, 2, 3, 1).contiguous()
        return self.norm(out)
# skip_connection



# down_up
class VSSLayer_down(nn.Module):
    """ 
    编码器层 (Encoder Layer)
    功能: 堆叠多个 Mamba_EN_DE 块进行特征提取，并在最后使用 PatchMerging2D 进行下采样。
    """
    def __init__(
        self, 
        dim, 
        depth, 
        attn_drop=0.,
        drop_path=0., 
        norm_layer=nn.LayerNorm, 
        downsample=None, 
        use_checkpoint=False, 
        d_state=16,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        # 1. 堆叠深度为 depth 的 Mamba_EN_DE 块
        self.blocks = nn.ModuleList([
            Mamba_EN_DE(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                **kwargs
            )
            for i in range(depth)])

        # 2. 下采样层：如果传入了 downsample (即 PatchMerging2D)，则实例化它
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        # 依次通过所有的 Mamba_EN_DE 核心块
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        # 🚀 核心修复：在此处记录下采样【前】的高清特征
        skip_x = x 
        
        # 完成特征提取后，进行空间下采样
        if self.downsample is not None:
            x = self.downsample(x)

        # 🚀 核心修复：必须同时返回当前特征 x 和 跳跃特征 skip_x
        return x, skip_x
class VSSLayer_up(nn.Module):
    """ 
    解码器层 (Decoder Layer)
    功能: 堆叠多个 Mamba_EN_DE 块进行特征重建与融合，并在最后使用 PatchExpand 进行上采样。
    """
    def __init__(
        self, 
        dim, 
        depth, 
        attn_drop=0.,
        drop_path=0., 
        norm_layer=nn.LayerNorm, 
        upsample=None, 
        use_checkpoint=False, 
        d_state=16,
        layer=1,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        # 1. 堆叠深度为 depth 的 Mamba_EN_DE 块
        self.blocks = nn.ModuleList([
            Mamba_EN_DE(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                layer=layer, # 传入层级信息，有助于部分多尺度模块判断当前深度
                **kwargs
            )
            for i in range(depth)])

        # 2. 上采样层：如果传入了 upsample，则实例化 PatchExpand
        if upsample is not None:
            self.upsample = PatchExpand(dim=dim, dim_scale=2, norm_layer=norm_layer)
        else:
            self.upsample = None

    def forward(self, x):
        # 依次通过所有的 Mamba_EN_DE 核心块
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        # 完成特征处理后，进行空间上采样以恢复分辨率
        if self.upsample is not None:
            x = self.upsample(x)

        return x
    


class KANWaveMamba_UNet(nn.Module):
    def __init__(self, num_classes=3, in_chans=3, embed_dim=64, depths=[2, 2, 2, 2]):
        """
        参数:
            num_classes: 分割类别数 (3: 背景, 健康叶片, 病斑)
            in_chans: 输入图片通道数 (RGB=3)
            embed_dim: 初始特征通道数，这里以 128 为例
            depths: 编码器/解码器每一层堆叠的 Mamba_EN_DE 块的数量
        """
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        norm_layer = nn.LayerNorm
        
        # ---------------------------------------------------
        # [阶段 0] 输入嵌入 (Patch Embedding)
        # 尺寸: 3 x 512 x 512 -> 256 x 256 x 64
        # ---------------------------------------------------
        self.patch_embed = PatchEmbed2D(patch_size=2, in_chans=in_chans, embed_dim=embed_dim)

        # ---------------------------------------------------
        # [阶段 1] 编码器 (Encoder) - 4层
        # ---------------------------------------------------
        self.encoder_layers = nn.ModuleList()
        # 层1: 256 x 256 x 64 -> 下采样 -> 128x128x128
        self.encoder_layers.append(VSSLayer_down(dim=embed_dim, depth=depths[0], downsample=PatchMerging2D))
        # 层2: 128x128x128 -> 下采样 -> 64x64x256
        self.encoder_layers.append(VSSLayer_down(dim=embed_dim*2, depth=depths[1], downsample=PatchMerging2D))
        # 层3: 64x64x256 -> 下采样 -> 32x32x512
        self.encoder_layers.append(VSSLayer_down(dim=embed_dim*4, depth=depths[2], downsample=PatchMerging2D))
        # 层4 能够进行下采样: 32x32x512 -> 16x16x1024
        self.encoder_layers.append(VSSLayer_down(dim=embed_dim*8, depth=depths[3], downsample=PatchMerging2D))

        # ---------------------------------------------------
        # [阶段 2] 瓶颈层 (Bottleneck)
        # 尺寸: 16x16x8C -> 16x16x8C
        # ---------------------------------------------------
        self.bottleneck = K_SCPP_Bottleneck(channels=embed_dim*16)

        # ---------------------------------------------------
        # [预留阶段] 跳跃连接融合模块 (MASAG / MultiScaleGatedAttn)
        # 工程师批注: 这里为您将模块封装好并实例化，但暂未接入数据流
        # ---------------------------------------------------
        # 1. MASAG 提纯模块
        self.masag_blocks = nn.ModuleList([
            MASAG_Wrapper(dim=embed_dim * 8),  # 针对 32x32x512
            MASAG_Wrapper(dim=embed_dim * 4),  # 针对 64x64x256
            MASAG_Wrapper(dim=embed_dim * 2),  # 针对 128x128x128
        ])
        
        # 2. 小波解耦融合模块 (放置在每个上一层解码器的底下)
        self.wavelet_fusions = nn.ModuleList([
            WaveletFusionBlock(dim=embed_dim * 8),  # 融合给 Decoder 3
            WaveletFusionBlock(dim=embed_dim * 4),  # 融合给 Decoder 2
            WaveletFusionBlock(dim=embed_dim * 2),  # 融合给 Decoder 1
        ])

        # ---------------------------------------------------
        # [阶段 3] 解码器 (Decoder) - 4层
        # 尺寸: 逐步从 16x16 恢复到 128x128
        # ---------------------------------------------------
        self.decoder_layers = nn.ModuleList()
        # 层4_up: 16x16x1024 -> 上采样 -> 32x32x512
        self.decoder_layers.append(VSSLayer_up(dim=embed_dim*16, depth=depths[3], upsample=True, layer=4))
        # 层3_up: 32x32x512 -> 上采样 -> 64x64x256
        self.decoder_layers.append(VSSLayer_up(dim=embed_dim*8, depth=depths[2], upsample=True, layer=3))
        # 层2_up: 64x64x256 -> 上采样 -> 128x128x128
        self.decoder_layers.append(VSSLayer_up(dim=embed_dim*4, depth=depths[1], upsample=True, layer=2))
        # 层1_up: 128x128x128 -> 上采样 -> 256x256x64 (原版是不上采样的，现在需要上采样到 256)
        self.decoder_layers.append(VSSLayer_up(dim=embed_dim*2, depth=depths[0], upsample=True, layer=1))
        # ---------------------------------------------------
        # [阶段 4] 最终分辨率还原与分割头 (Final Expansion & Head)
        # ---------------------------------------------------
        # 128x128xC -> 放大4倍 -> 512x512xC
        self.final_up = PatchExpand(dim=embed_dim, dim_scale=2, norm_layer=norm_layer)
        # 512x512xC -> 512x512x3 (3个分类类别)
        self.head = nn.Conv2d(in_channels=embed_dim//2, out_channels=num_classes, kernel_size=1)
        self.apply(self._init_weights)

   
    def _init_weights(self, m: nn.Module):
        """
        out_proj.weight which is previously initilized in VSSBlock, would be cleared in nn.Linear
        no fc.weight found in the any of the model parameters
        no nn.Embedding found in the any of the model parameters
        so the thing is, VSSBlock initialization is useless
        
        Conv2D is not intialized !!!
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # 0. 图像切块
        x = self.patch_embed(x) 

        # --- 1. 编码阶段 ---
        x, skip_1 = self.encoder_layers[0](x) # skip_1: 256x256x64,  x: 128x128x128
        x, skip_2 = self.encoder_layers[1](x) # skip_2: 128x128x128, x: 64x64x256
        x, skip_3 = self.encoder_layers[2](x) # skip_3: 64x64x256,   x: 32x32x512
        x, skip_4 = self.encoder_layers[3](x) # skip_4: 32x32x512,   x: 16x16x1024

        # --- 2. 瓶颈阶段 ---
        x = self.bottleneck(x) # -> 16x16x1024

        # ==========================================================
        # --- 3. 解码阶段 与 独立解耦跳跃连接 ---
        # ==========================================================
        
        # 【最底层 Decoder 4】 (仅负责上采样，无额外融合)
        dec4_out = self.decoder_layers[0](x) # -> 32x32x512
        
        # === 第 1 组跳跃连接 ===
        # 步骤 A: MASAG 提纯 skip_4
        masag_out_1 = self.masag_blocks[0](x_skip=skip_4, g_dec=dec4_out)
        # 步骤 B: 在进入下一层之前，利用小波无缝融合 MASAG输出 与 dec4输出
        fused_1 = self.wavelet_fusions[0](x_high=masag_out_1, g_low=dec4_out)

        # ----------------------------------------------------------
        # 【Decoder 3】
        dec3_out = self.decoder_layers[1](fused_1) # -> 64x64x256
        
        # === 第 2 组跳跃连接 ===
        masag_out_2 = self.masag_blocks[1](x_skip=skip_3, g_dec=dec3_out)
        fused_2 = self.wavelet_fusions[1](x_high=masag_out_2, g_low=dec3_out)

        # ----------------------------------------------------------
        # 【Decoder 2】
        dec2_out = self.decoder_layers[2](fused_2) # -> 128x128x128
        
        # === 第 3 组跳跃连接 ===
        masag_out_3 = self.masag_blocks[2](x_skip=skip_2, g_dec=dec2_out)
        fused_3 = self.wavelet_fusions[2](x_high=masag_out_3, g_low=dec2_out)

        # ----------------------------------------------------------
        # 【最浅层 Decoder 1】
        # 直接接收最终的融合结果，完成最后的特征提取
        x = self.decoder_layers[3](fused_3)

        # ==========================================================

        # --- 4. 最终分辨率还原与输出 ---
        x = self.final_up(x) # 放大 -> 512x512
        x = x.permute(0, 3, 1, 2).contiguous()
        out = self.head(x) 

        return out
