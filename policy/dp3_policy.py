"""
DP3 策略 - Color + Depth(PointCloud) 版本
PointNet and ResNet features condition a temporal diffusion policy.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
import numpy as np

from policy.pointnet_encoder import ColorDepthPointNetMultiFrameEncoder
from policy.diffusion_model import ConditionalDDPM, DDPMScheduler


class DP3ColorDepthPolicy(nn.Module):
    """
    Color-Depth Diffusion Policy
    输入：历史 Color 图像 + 点云 + 机械臂状态 -> 输出：未来动作序列
    """

    def __init__(
        self,
        action_dim: int = 6,
        state_dim: int = 6,
        num_points: int = 2048,
        point_cloud_dim: int = 3,
        image_size: tuple = (240, 320),  # (H, W)
        n_obs_steps: int = 6,
        action_horizon: int = 16,
        single_frame_dim: int = 256,
        diffusion_hidden_dim: int = 256,
        num_diffusion_steps: int = 100,
        num_inference_steps: int = 10,
        beta_schedule: str = "squaredcos_cap_v2",
        prediction_type: str = "sample",
        clip_sample: bool = True,
        dropout: float = 0.1,
        resnet_pretrained: bool = False,
        temporal_fusion: str = "concat",
    ):
        super().__init__()

        self.action_dim = action_dim
        self.state_dim = state_dim
        self.n_obs_steps = n_obs_steps
        self.action_horizon = action_horizon
        self.num_inference_steps = num_inference_steps
        self.prediction_type = prediction_type
        self.image_size = image_size

        # 观察编码器（多帧 Color + 点云 + 状态）
        self.obs_encoder = ColorDepthPointNetMultiFrameEncoder(
            n_obs_steps=n_obs_steps,
            point_cloud_dim=point_cloud_dim,
            state_dim=state_dim,
            num_points=num_points,
            single_frame_dim=single_frame_dim,
            temporal_fusion=temporal_fusion,
            final_dim=diffusion_hidden_dim,
            resnet_pretrained=resnet_pretrained,
        )

        # 统一使用 final_dim 作为 diffusion 输入维度
        # 因为 obs_encoder 的输出经过 temporal_mlp 后已经是 final_dim (256)
        # 无论 concat 还是 attention 模式，输出都是 [B, final_dim]
        diffusion_input_dim = diffusion_hidden_dim  # 直接等于 256
        self.diffusion_input_dim = diffusion_input_dim

        # Conditional DDPM
        self.diffusion_model = ConditionalDDPM(
            action_dim=action_dim,
            obs_dim=diffusion_input_dim,
            hidden_dim=diffusion_hidden_dim,
            num_layers=4,
            num_diffusion_steps=num_diffusion_steps,
            dropout=dropout,
        )

        # 噪声调度器
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_diffusion_steps,
            beta_schedule=beta_schedule,
            prediction_type=prediction_type,
            clip_sample=clip_sample,
        )

        # 动作归一化参数
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))
        self.register_buffer("action_min", torch.zeros(action_dim))
        self.register_buffer("action_max", torch.ones(action_dim))

        self.temporal_fusion = temporal_fusion

    def set_action_stats(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        min_val: Optional[np.ndarray] = None,
        max_val: Optional[np.ndarray] = None,
    ):
        self.action_mean.copy_(torch.from_numpy(mean).float())
        self.action_std.copy_(torch.from_numpy(std).float())
        if min_val is not None:
            self.action_min.copy_(torch.from_numpy(min_val).float())
        if max_val is not None:
            self.action_max.copy_(torch.from_numpy(max_val).float())

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        action = (action - self.action_mean) / (self.action_std + 1e-8)
        return torch.clamp(action, -1, 1)

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        action = torch.clamp(action, -1, 1)
        return action * self.action_std + self.action_mean

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        point_clouds = batch["point_cloud"]
        color = batch["color"]
        agent_positions = batch["agent_pos"]
        actions = batch["action"]
        B = point_clouds.shape[0]

        # 编码观察（Color + 点云 + 状态）
        obs_cond = self.obs_encoder(point_clouds, color, agent_positions)

        # 归一化动作
        actions_norm = self.normalize_action(actions)

        # 随机采样时间步
        timesteps = torch.randint(
            0, self.noise_scheduler.num_train_timesteps, (B,), device=actions.device
        ).long()

        # 加噪
        noise = torch.randn_like(actions_norm)
        noisy_actions = self.noise_scheduler.add_noise(actions_norm, noise, timesteps)

        # 模型预测
        model_output = self.diffusion_model(noisy_actions, timesteps, obs_cond)

        # 计算损失
        if self.prediction_type == "epsilon":
            loss = torch.nn.functional.mse_loss(model_output, noise)
        else:  # "sample"
            loss = torch.nn.functional.mse_loss(model_output, actions_norm)

        return loss

    @torch.no_grad()
    def predict_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        point_clouds = batch["point_cloud"]
        color = batch["color"]
        agent_positions = batch["agent_pos"]
        B = point_clouds.shape[0]
        device = point_clouds.device

        # 编码观察
        obs_cond = self.obs_encoder(point_clouds, color, agent_positions)

        actions = torch.randn(B, self.action_horizon, self.action_dim, device=device)

        timesteps = self.noise_scheduler.set_timesteps(self.num_inference_steps)
        for t in timesteps:
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            model_output = self.diffusion_model(actions, t_batch, obs_cond)
            actions = self.noise_scheduler.step(model_output, t, actions, eta=0.0)

            # 🔧 添加：每步去噪后裁剪，保持范围
            if self.noise_scheduler.clip_sample:
                actions = torch.clamp(actions, -1, 1)

        return self.denormalize_action(actions)

    def forward(self, batch: Dict[str, torch.Tensor], mode: str = "train"):
        if mode == "train":
            return self.compute_loss(batch)
        else:
            return self.predict_action(batch)
