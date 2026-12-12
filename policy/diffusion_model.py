"""
DDPM/DDIM 扩散模型实现 - 用于生成动作
修复版：正确处理 prediction_type="sample" 的 DDIM 采样
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class SinusoidalPosEmb(nn.Module):
    """
    正弦位置编码，用于时间步嵌入
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ConditionalDDPM(nn.Module):
    """
    条件扩散模型：基于观察特征生成动作序列

    架构：1D U-Net with conditioning
    """

    def __init__(
        self,
        action_dim: int,  # 动作维度
        obs_dim: int,  # 观察特征维度
        hidden_dim: int = 256,
        num_layers: int = 4,  # U-Net层数
        num_diffusion_steps: int = 100,  # 训练时的扩散步数
        dropout: float = 0.1,
    ):
        super().__init__()

        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.num_diffusion_steps = num_diffusion_steps

        # 时间步编码
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.Mish(),  # DP3使用Mish激活
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        # 观察条件编码
        self.obs_cond_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 输入投影
        self.input_proj = nn.Linear(action_dim, hidden_dim)

        # U-Net 编码器（下采样路径）
        self.encoder_layers = nn.ModuleList()
        self.encoder_norms = nn.ModuleList()
        self.encoder_dims = []  # 记录每层的输出维度
        current_dim = hidden_dim

        for i in range(num_layers):
            # 每层维度翻倍，直到最后一层
            out_dim = current_dim * 2 if i < num_layers - 1 else current_dim
            self.encoder_layers.append(
                nn.Conv1d(current_dim, out_dim, kernel_size=3, padding=1)
            )
            self.encoder_norms.append(nn.GroupNorm(8, out_dim))
            self.encoder_dims.append(out_dim)
            current_dim = out_dim

        # U-Net 中间层
        mid_dim = current_dim
        self.mid_conv1 = nn.Conv1d(mid_dim, mid_dim, kernel_size=3, padding=1)
        self.mid_norm1 = nn.GroupNorm(8, mid_dim)
        self.mid_conv2 = nn.Conv1d(mid_dim, mid_dim, kernel_size=3, padding=1)
        self.mid_norm2 = nn.GroupNorm(8, mid_dim)

        # U-Net 解码器（上采样路径）
        self.decoder_layers = nn.ModuleList()
        self.decoder_norms = nn.ModuleList()

        for i in range(num_layers - 1, -1, -1):
            # 输入 = 上一步输出 + 跳跃连接
            in_dim = self.encoder_dims[i] * 2  # 当前层输出 + 跳跃连接
            out_dim = self.encoder_dims[i - 1] if i > 0 else hidden_dim
            self.decoder_layers.append(
                nn.Conv1d(in_dim, out_dim, kernel_size=3, padding=1)
            )
            self.decoder_norms.append(nn.GroupNorm(8, out_dim))

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Mish(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Mish(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

        # 初始化
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv1d):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, noisy_action, timesteps, obs_cond):
        """
        Args:
            noisy_action: (B, T, action_dim) 加噪的动作序列
            timesteps: (B,) 扩散时间步
            obs_cond: (B, obs_dim) 观察条件特征

        Returns:
            noise_pred: (B, T, action_dim) 预测的噪声（或动作，取决于prediction_type）
        """
        B, T, _ = noisy_action.shape

        # 时间嵌入
        t_emb = self.time_embed(timesteps)  # (B, hidden_dim)

        # 观察条件嵌入
        obs_emb = self.obs_cond_encoder(obs_cond)  # (B, hidden_dim)

        # 合并条件
        cond = t_emb + obs_emb  # (B, hidden_dim)

        # 输入投影并添加条件
        x = self.input_proj(noisy_action)  # (B, T, hidden_dim)
        x = x + cond.unsqueeze(1)  # 广播到时间维度

        # 转置为 (B, C, T) 用于Conv1d
        x = x.transpose(1, 2)  # (B, hidden_dim, T)

        # 编码器路径（保存跳跃连接）
        skips = []
        for conv, norm in zip(self.encoder_layers, self.encoder_norms):
            x = norm(torch.relu(conv(x)))
            skips.append(x)

        # 中间层
        x = self.mid_norm1(torch.relu(self.mid_conv1(x)))
        x = self.mid_norm2(torch.relu(self.mid_conv2(x)))

        # 解码器路径（使用跳跃连接）
        for i, (conv, norm) in enumerate(zip(self.decoder_layers, self.decoder_norms)):
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)  # 在通道维度拼接
            x = norm(torch.relu(conv(x)))

        # 转置回 (B, T, C)
        x = x.transpose(1, 2)  # (B, T, hidden_dim)

        # 输出投影
        output = self.output_proj(x)  # (B, T, action_dim)

        return output


class DDPMScheduler:
    """
    DDPM 噪声调度器
    支持训练（加噪）和推理（去噪）
    """

    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "squaredcos_cap_v2",
        prediction_type: str = "sample",  # "sample"或"epsilon"
        clip_sample: bool = True,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        self.clip_sample = clip_sample

        # 计算beta序列
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "squaredcos_cap_v2":
            # 余弦调度，DP3使用
            self.betas = self._cosine_beta_schedule(num_train_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0]), self.alphas_cumprod[:-1]]
        )

        # 计算扩散过程需要的系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # 计算去噪系数
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        # DDIM相关
        self.alphas_cumprod_sqrt = torch.sqrt(self.alphas_cumprod)
        self.one_minus_alphas_cumprod_sqrt = torch.sqrt(1.0 - self.alphas_cumprod)

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """
        余弦beta调度，来自Improved Denoising Diffusion Probabilistic Models
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def add_noise(self, original_samples, noise, timesteps):
        """
        前向扩散：给原始样本加噪
        """
        # 修改点：确保 timesteps 在 CPU 上索引
        timesteps_cpu = timesteps.to("cpu")

        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps_cpu].to(
            original_samples.device
        )
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[
            timesteps_cpu
        ].to(original_samples.device)

        # 广播到正确的形状
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        noisy_samples = (
            sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        )
        return noisy_samples

    def set_timesteps(self, num_inference_steps):
        """Include the initial noise level and follow the actual inference grid."""
        if not 1 <= num_inference_steps <= self.num_train_timesteps:
            raise ValueError("inference steps outside training horizon")
        timesteps = (
            torch.linspace(self.num_train_timesteps - 1, 0, num_inference_steps)
            .round()
            .long()
        )
        grid = timesteps.tolist()
        self.previous = dict(zip(grid, grid[1:] + [-1]))
        return timesteps

    def step(self, model_output, timestep, sample, eta=0.0):
        """DDIM update to the next selected timestep, or clean data on the final step."""
        t = int(timestep)
        if not 0 <= t < self.num_train_timesteps or not 0 <= eta <= 1:
            raise ValueError("invalid timestep or eta")
        prev = self.previous[t] if hasattr(self, "previous") else t - 1
        current = self.alphas_cumprod[t].to(sample)
        target = (
            self.alphas_cumprod[prev].to(sample)
            if prev >= 0
            else sample.new_tensor(1.0)
        )
        if self.prediction_type == "epsilon":
            clean = (sample - (1 - current).sqrt() * model_output) / current.sqrt()
        elif self.prediction_type == "sample":
            clean = model_output
        else:
            raise ValueError("invalid prediction type")
        if self.clip_sample:
            clean = clean.clamp(-1, 1)
        if prev < 0:
            return clean
        noise = (sample - current.sqrt() * clean) / (1 - current).sqrt()
        variance = eta**2 * (1 - target) / (1 - current) * (1 - current / target)
        direction = (1 - target - variance).clamp_min(0).sqrt()
        result = target.sqrt() * clean + direction * noise
        if eta:
            result = result + variance.clamp_min(0).sqrt() * torch.randn_like(sample)
        return result
