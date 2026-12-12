import pytest
import numpy as np
import torch
from demo import example
from geometry import (
    depth_to_pointcloud_vectorized,
    farthest_point_sample,
    hand_eye_calibration,
)
from policy.diffusion_model import DDPMScheduler


def test_projection():
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    points = depth_to_pointcloud_vectorized(
        np.array([[0.0, 2.0, np.nan]]), np.eye(3), transform
    )
    np.testing.assert_allclose(points, [[3, 2, 5]])


def test_invalid_data():
    with pytest.raises(ValueError):
        farthest_point_sample(np.empty((0, 3)), 4)
    with pytest.raises(ValueError):
        hand_eye_calibration([np.eye(4)] * 3, [])


def test_calibration():
    import cv2

    def pose(rotation, offset):
        mat = np.eye(4)
        mat[:3, :3] = cv2.Rodrigues(np.asarray(rotation, float))[0]
        mat[:3, 3] = offset
        return mat

    camera = pose([0.03, -0.12, 0.1], [0.03, 0.05, 0.02])
    target = pose([0.3, 0, 0.1], [0.4, 0.1, 0.6])
    poses = [
        pose([0.25 * np.sin(i), 0.3 * np.cos(i), i * 0.08], [0.04 * i, 0.1, 0.2])
        for i in range(8)
    ]
    observations = [np.linalg.inv(p @ camera) @ target for p in poses]
    np.testing.assert_allclose(
        hand_eye_calibration(poses, observations, "Park"), camera, atol=1e-6
    )


def test_strided_ddim():
    sched = DDPMScheduler(num_train_timesteps=20, prediction_type="sample")
    grid = sched.set_timesteps(4)
    clean, noise = torch.tensor([0.25]), torch.tensor([0.7])

    def noisy(t):
        a = sched.alphas_cumprod[t]
        return a.sqrt() * clean + (1 - a).sqrt() * noise

    for current, nxt in zip(grid, grid[1:]):
        torch.testing.assert_close(
            sched.step(clean, current, noisy(current)), noisy(nxt)
        )
    torch.testing.assert_close(sched.step(clean, grid[-1], noisy(grid[-1])), clean)
    with pytest.raises(ValueError):
        sched.set_timesteps(21)


def test_policy_forward_backward():
    torch.set_num_threads(2)
    policy, batch = example()
    loss = policy.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters()
    )
    policy.eval()
    actions = policy.predict_action(batch)
    assert actions.shape == (2, 16, 6)
    assert torch.isfinite(actions).all()
