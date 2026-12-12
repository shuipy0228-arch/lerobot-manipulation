"""
相机标定和坐标转换工具
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def load_camera_parameters(
    intrinsics_path: str, extrinsics_path: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载相机内参和外参

    Returns:
        K: (3, 3) 内参矩阵
        T_cam_world: (4, 4) 外参矩阵（相机到世界坐标系）
    """
    K = np.load(intrinsics_path)
    T_cam_world = np.load(extrinsics_path)
    return K, T_cam_world


def depth_to_pointcloud_vectorized(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: Optional[np.ndarray] = None,
    workspace_bounds: Optional[dict] = None,
) -> np.ndarray:
    """
    向量化深度图转点云

    Args:
        depth: (H, W) 深度图，单位米
        intrinsics: (3, 3) 相机内参
        extrinsics: (4, 4) 可选，相机到世界坐标系变换
        workspace_bounds: 可选，工作空间裁剪

    Returns:
        points: (N, 3) 点云
    """
    H, W = depth.shape

    # 创建像素网格
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    # 反投影
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # 构建点云 (相机坐标系)
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    # 移除无效点
    valid_mask = (points[:, 2] > 0.01) & np.isfinite(points[:, 2])
    points = points[valid_mask]

    # 转换到世界坐标系
    if extrinsics is not None:
        # 齐次坐标
        points_homo = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        points_world = (extrinsics @ points_homo.T).T[:, :3]
        points = points_world

    # 工作空间裁剪
    if workspace_bounds is not None:
        mask = (
            (points[:, 0] > workspace_bounds["x"][0])
            & (points[:, 0] < workspace_bounds["x"][1])
            & (points[:, 1] > workspace_bounds["y"][0])
            & (points[:, 1] < workspace_bounds["y"][1])
            & (points[:, 2] > workspace_bounds["z"][0])
            & (points[:, 2] < workspace_bounds["z"][1])
        )
        points = points[mask]

    return points


def farthest_point_sample(points: np.ndarray, num_samples: int) -> np.ndarray:
    """
    FPS采样（NumPy实现）
    """
    N = len(points)
    if N == 0 or num_samples <= 0:
        raise ValueError("sampling requires points and a positive count")
    if N == num_samples:
        return points.copy()
    if N < num_samples:
        # 重复采样填充
        indices = np.random.choice(N, num_samples, replace=True)
        return points[indices]

    sampled = np.zeros(num_samples, dtype=int)
    distances = np.ones(N) * 1e10

    # 随机选择第一个点
    sampled[0] = np.random.randint(N)

    for i in range(1, num_samples):
        dist = np.sum((points - points[sampled[i - 1]]) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        sampled[i] = np.argmax(distances)

    return points[sampled]


def hand_eye_calibration(
    robot_poses: list,  # 机器人末端位姿列表 (4,4)
    camera_poses: list,  # 相机标定板位姿列表 (4,4)
    method: str = "Tsai-Lenz",
) -> np.ndarray:
    """
    手眼标定：计算相机到机器人末端（或基座）的变换

    Args:
        robot_poses: 机器人末端在基座坐标系下的位姿
        camera_poses: 标定板在相机坐标系下的位姿

    Returns:
        T_cam_ee: 相机到机器人末端的变换
    """
    # 使用OpenCV的手眼标定
    if len(robot_poses) != len(camera_poses) or len(robot_poses) < 3:
        raise ValueError("provide at least three paired poses")
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []

    for robot_pose, camera_pose in zip(robot_poses, camera_poses):
        # 机器人末端到基座
        R_gripper2base.append(robot_pose[:3, :3])
        t_gripper2base.append(robot_pose[:3, 3])

        # 标定板到相机
        R_target2cam.append(camera_pose[:3, :3])
        t_target2cam.append(camera_pose[:3, 3])

    # 转换为数组
    R_gripper2base = np.array(R_gripper2base)
    t_gripper2base = np.array(t_gripper2base)
    R_target2cam = np.array(R_target2cam)
    t_target2cam = np.array(t_target2cam)

    # 执行手眼标定
    if method == "Tsai-Lenz":
        cv_method = cv2.CALIB_HAND_EYE_TSAI
    elif method == "Park":
        cv_method = cv2.CALIB_HAND_EYE_PARK
    else:
        raise ValueError("unknown calibration method")

    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, method=cv_method
    )

    T_cam_ee = np.eye(4)
    T_cam_ee[:3, :3] = R_cam2gripper
    T_cam_ee[:3, 3] = t_cam2gripper.flatten()

    return T_cam_ee


def create_camera_extrinsics(
    T_cam_ee: np.ndarray,  # 相机到末端
    T_ee_base: np.ndarray,  # 末端到基座（当前位姿）
) -> np.ndarray:
    """
    创建相机到世界（基座）坐标系的变换
    """
    T_cam_base = T_ee_base @ T_cam_ee
    return T_cam_base
