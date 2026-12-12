# LeRobot Manipulation

面向机械臂模仿学习的 RGB-D 几何处理与 DP3 策略模块。在 CPU 上用合成观测完成一次前向、反向和采样。

```text
Depth → Point cloud → PointNet ┐
RGB   → ResNet                 ├→ Temporal fusion → DDIM → Actions
State → MLP                    ┘
```

## 快速开始

推荐使用 Python 3.11 和独立虚拟环境。在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python demo.py
python -m pytest -q
```

默认使用随机初始化，无需相机、机械臂或预训练权重。示例使用两帧观测、每帧 64 个点，输出动作张量形状为 `(2, 16, 6)`，依次为批量、预测步数和动作维度。

## 模块

| 文件 | 用途 |
| --- | --- |
| [geometry.py](geometry.py) | 米制深度反投影、坐标变换、最远点采样和手眼标定 |
| [pointnet_encoder.py](policy/pointnet_encoder.py) | 编码三维点、彩色图像与关节状态，融合多帧条件 |
| [diffusion_model.py](policy/diffusion_model.py) | 条件去噪网络与按推理时间步更新的 DDIM 采样器 |
| [dp3_policy.py](policy/dp3_policy.py) | 动作归一化、训练损失与动作序列采样 |

## 数据约定

`point_cloud`、`color` 和 `agent_pos` 共享批次和时间轴。使用 LeRobot 数据时，调用方需按示范和帧序号对齐三者。手眼标定函数默认使用眼在手上的变换约定，固定相机需要先转换位姿约定。

仓库不含真机记录、设备参数、训练权重或控制器。示例只验证数据流和梯度，生成的动作不能下发到硬件。
