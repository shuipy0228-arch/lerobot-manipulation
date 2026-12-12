"""Small CPU-only forward pass with synthetic RGB-D and proprioception."""

import numpy as np
import torch
from geometry import depth_to_pointcloud_vectorized, farthest_point_sample
from policy.dp3_policy import DP3ColorDepthPolicy


def example():
    torch.manual_seed(7)
    np.random.seed(7)
    intrinsics = np.array([[64.0, 0, 32], [0, 64.0, 32], [0, 0, 1.0]])
    depth = np.linspace(0.25, 0.65, 64 * 64).reshape(64, 64)
    cloud = depth_to_pointcloud_vectorized(depth, intrinsics)
    points = torch.tensor(farthest_point_sample(cloud, 64), dtype=torch.float32)
    batch = {
        "point_cloud": points.repeat(2, 2, 1, 1),
        "color": torch.rand(2, 2, 3, 64, 64),
        "agent_pos": torch.rand(2, 2, 6),
        "action": torch.rand(2, 16, 6) * 2 - 1,
    }
    policy = DP3ColorDepthPolicy(
        n_obs_steps=2,
        num_points=64,
        image_size=(64, 64),
        num_inference_steps=4,
        resnet_pretrained=False,
    )
    return policy, batch


if __name__ == "__main__":
    torch.set_num_threads(2)
    policy, batch = example()
    loss = policy.compute_loss(batch)
    loss.backward()
    policy.eval()
    actions = policy.predict_action(batch)
    print(f"Synthetic loss {loss.item():.4f} | action shape {tuple(actions.shape)}")
