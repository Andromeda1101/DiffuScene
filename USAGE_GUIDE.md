# DiffuScene

室内场景生成系统，基于扩散模型（Diffusion Models）实现可控的3D卧室、餐厅、客厅布局生成。

## 项目概述

### 核心功能

| 功能 | 说明 |
|-----|------|
| **基础生成** | 无条件生成随机室内场景（3-8件家具） |
| **精确数量控制** | 生成指定数量的家具场景（如精确2件、5件、10件） |
| **密度条件控制** | 通过空间利用率和家具密度参数控制场景特性 |
| **纹理与可视化** | 支持有/无纹理的PLY输出和PNG渲染 |
| **多房间类型** | 支持卧室、餐厅、客厅等多种房间类型 |

### 数据结构

- **3D模型库**：3D-FUTURE数据集（21种家具类型）
- **场景数据**：3D-FRONT数据集（真实室内场景）
- **预训练权重**：Bedrooms/Diningrooms/Livingrooms 的扩散模型

---

## 环境配置

### 1. 创建 Conda 环境

```bash
# 使用 environment.yaml
conda env create -f environment.yaml
conda activate diffuscene
```

### 2. 手动安装（可选）

```bash
# 基础依赖
pip install torch torchvision
pip install numpy scipy

# 3D相关
pip install trimesh open3d pyvista
pip install simple-3dviz

# 其他
pip install pyyaml opencv-python pillow
pip install wandb  # 用于训练日志（可选）
```

### 3. 验证安装

```bash
cd /home/ubuntu/myvdb/DiffuScene
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import open3d; print('Open3D: OK')"
```

---

## 快速开始

### 基础生成（无条件）

生成5个随机卧室场景：

```bash
cd /home/ubuntu/myvdb/DiffuScene

python scripts/generate_diffusion.py \
  config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  outputs/my_bedrooms \
  3d_front_processed/threed_future_model_bedroom.pkl \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --n_sequences 5 \
  --save_mesh \
  --render_top2down \
  --path_to_3d_future_models_dir dataset/3D-FUTURE-model
```

**输出**：
- `outputs/my_bedrooms/*.ply` - 3D网格文件
- `outputs/my_bedrooms/*_top2down.png` - 俯视图

### 精确数量生成⭐ （推荐）

生成**精确**2件或5件家具的场景：

```bash
# 生成2件家具的2个场景
python scripts/generate_exact_count.py \
  config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  outputs/bedroom_2items \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --target_count 2

# 生成5件家具的2个场景
python scripts/generate_exact_count.py \
  config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  outputs/bedroom_5items \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --target_count 5
```

**特点**：
- ✅ 精确的家具数量（无偏差）
- ✅ 单次生成（无需重复采样）
- ✅ 按置信度保留高质量物体

---

## 训练模型

### 数据集下载

项目提供了预处理好的数据和预训练模型（见仓库 `README.md` 中的 Google Drive 链接）。下面给出常用下载流程示例，支持直接在无头服务器上下载并解压。

1) 使用浏览器或 `gdown` 下载（推荐）

```bash
# 安装 gdown（如果尚未安装）
pip install gdown

# 预处理的 3D-FRONT（示例 id，请参照 README 中的真实链接）
gdown --id 1UNSFN0kULyOzUErDPVvkKYbmfzA-4MsG -O 3d_front_processed_preprocessed.zip

# 预处理的 3D-FUTURE（示例 id）
gdown --id 16fz81Eh6B6pbZNGTMbe0FdfNwIuQicE1 -O threed_future_preprocessed.zip

# 预训练模型合集（示例 id）
gdown --id 1pk9AzGcBz_kRfmRzvFNDW5byk4MwbXEm -O pretrained_models.zip
```

2) 解压并放置到仓库期望的位置

```bash
# 将预处理数据解压到仓库目录
unzip 3d_front_processed_preprocessed.zip -d /home/ubuntu/myvdb/DiffuScene/3d_front_processed/
unzip threed_future_preprocessed.zip -d /home/ubuntu/myvdb/DiffuScene/3d_front_processed/

# 将预训练模型解压到 pretrained_diffusion/
unzip pretrained_models.zip -d /home/ubuntu/myvdb/DiffuScene/pretrained_diffusion/
```

3) 如果无法使用 `gdown`，可用浏览器手动下载：
- 打开仓库根目录的 `README.md` 中的 Google Drive 链接
- 下载后把文件放到上述目标目录并解压

4) 预处理与自定义打包

如果你想从原始数据自行预处理，请参考仓库根目录的 `README.md` 中的 `pickle_threed_future_dataset.py`、`preprocess_data.py` 等脚本，示例如下：

```bash
# 将 3D-FRONT 和 3D-FUTURE 原始数据按说明预处理并生成 pickles
# PATH_TO_FRONTS /path/to/3D-FRONT
# PATH_TO_FUTURE /path/to/3D-FUTURE
python scripts/pickle_threed_future_dataset.py /output/path $PATH_TO_FRONTS $PATH_TO_FUTURE /path/to/model_info.json --dataset_filtering threed_front_bedroom --annotation_file config/bedroom_threed_front_splits.csv
```

添加完毕：请确保 `3d_front_processed/` 与 `dataset/3D-FUTURE-model/` 的目录结构与 `config/*.yaml` 中设置的路径一致。

```
├── bedrooms_objfeats_32_64/
│   ├── dataset_stats.txt
│   └── [场景特征文件]
└── threed_future_model_bedroom.pkl
```

### 训练配置

编辑 `config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml`：

```yaml
data:
    dataset_directory: "3d_front_processed/bedrooms_objfeats_32_64"
    annotation_file: "config/bedroom_threed_front_splits.csv"

network:
    type: "diffusion_scene_layout_ddpm"
    net_type: "unet1d"
    point_dim: 62
    latent_dim: 0
    instance_condition: true
    instance_emb_dim: 128

training:
    batch_size: 32
    learning_rate: 0.0001
    num_epochs: 1000
    save_frequency: 1000
```

### 运行训练

```bash
cd scripts

# 训练卧室模型
python train_diffusion.py \
  ../config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  ../outputs/my_training \
  --experiment_tag my_bedrooms_model \
  --with_wandb_logger  # 可选：使用 Weights & Biases 日志

# 训练会保存到：
# outputs/my_training/my_bedrooms_model/
#   ├── model_00001000  (每1000步保存)
#   ├── model_00002000
#   └── ...
```

**训练参数**：
- 数据集：162个卧室场景
- 模型大小：~100M参数
- 训练时间：GPU (NVIDIA A100) 约 24-48 小时
- 收敛指标：MSE损失 < 0.01

---

## 生成场景

### 方法对比

| 方法 | 优点 | 缺点 | 用途 |
|-----|-----|-----|------|
| **基础生成** | 快速、多样性好 | 家具数量随机(3-8) | 通用场景 |
| **精确数量** | 精确控制、质量高 | 限制在模型生成范围内 | 密度测试、定量评估 |
| **密度条件** | 细粒度控制 | 需要训练专用模型 | 参数化设计 |

### 1️⃣ 基础生成

```bash
python scripts/generate_diffusion.py \
  config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  outputs/random_bedrooms \
  3d_front_processed/threed_future_model_bedroom.pkl \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --n_sequences 10 \
  --save_mesh \
  --no_texture
```

### 2️⃣ 精确数量生成（✨ 推荐用法）

```bash
python scripts/generate_exact_count.py \
  config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  outputs/exact_bedroom \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 5 \
  --target_count 3  # 精确3件
```

**支持的数量范围**：
- 最小：1-2件（可能低质量）
- 推荐：2-10件
- 最大：12件（模型最大能生成12个物体槽位）

### 3️⃣ 密度条件生成

使用 `generate_density_cond.py`（基于拒绝采样）：

```bash
python scripts/generate_density_cond.py \
  config/uncond/diffusion_bedrooms_density_cond.yaml \
  outputs/density_bedroom \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 5 \
  --num_furniture 0.5 \
  --space_utilization 0.3 \
  --render
```

**参数**：
- `num_furniture`：[0.0-1.0] 家具数量归一化（0=稀疏，1=密集）
- `space_utilization`：[0.0-1.0] 空间利用率（0=稀疏分布，1=紧凑）

---

## 高级用法

### 批量生成不同数量

```bash
#!/bin/bash
for count in 2 3 4 5 6 7 8; do
  python scripts/generate_exact_count.py \
    config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    outputs/density_sweep/count_${count} \
    --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
    --num_scenes 5 \
    --target_count $count
done
```

### 自定义配置

创建新配置文件 `config/uncond/my_config.yaml`：

```yaml
data:
    dataset_type: "cached_threedfront"
    encoding_type: "cached_diffusion_cosin_angle_objfeatsnorm_lat32_wocm"
    dataset_directory: "3d_front_processed/bedrooms_objfeats_32_64"
    annotation_file: "config/bedroom_threed_front_splits.csv"
    filter_fn: "threed_front_bedroom"
    room_layout_size: "64,64"

network:
    type: "diffusion_scene_layout_ddpm"
    net_type: "unet1d"
    point_dim: 62
    latent_dim: 0
    room_mask_condition: false
    sample_num_points: 12
    
    # 物体属性维度
    objectness_dim: 0
    class_dim: 22
    angle_dim: 2
    objfeat_dim: 32
    
    # 条件编码
    learnable_embedding: true
    instance_condition: true
    instance_emb_dim: 128
    
    diffusion_kwargs:
        schedule_type: 'linear'
        beta_start: 0.0001
        beta_end: 0.02
        time_num: 1000
        loss_type: 'mse'
        model_mean_type: 'v'
        model_var_type: 'fixedsmall'
```

### 修改生成参数

在脚本中添加自定义选项：

```python
# 修改 generate_exact_count.py
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--clip_denoised", action="store_true")

# 在生成时使用
bbox_params = network.generate_layout(
    room_mask=room_mask,
    num_points=config["network"]["sample_num_points"],
    point_dim=config["network"]["point_dim"],
    device=device,
    clip_denoised=args.clip_denoised,
    batch_seeds=torch.arange(args.seed, args.seed + 1),
)
```

---

## 输出格式

### PLY 文件

```
outputs/scene_001_count5.ply
```

格式：三角网格 (Polygon File Format)
- 顶点：包含位置和颜色信息
- 面片：三角形连接关系
- 可用工具：Meshlab、Blender、CloudCompare

### PNG 渲染

```
outputs/scene_001_top2down.png
```

- 俯视图（Top-down view）
- 分辨率：256×256 像素
- 颜色编码：不同家具不同颜色

### 文件命名规则

| 脚本 | 文件名格式 |
|-----|---------|
| `generate_exact_count.py` | `scene_XXX_countN.ply` |
| `generate_density_cond.py` | `scene_XXX_nf0.XX_su0.XX.ply` |
| `generate_diffusion.py` | `seq_XXXXX_[suffix].ply` |

### 其他输出

```
outputs/
├── scene_001_count5.ply         # 3D网格
├── scene_001_count5.png         # 可视化（如启用）
└── scene_001_count5_info.json   # 物体信息（可选）
```

---

## 常见问题

### Q1: 为什么生成的场景家具数量不准确？

**A**: 使用 `generate_exact_count.py` 而不是 `generate_density_cond.py`。前者通过后处理直接裁剪到目标数量，保证精确性。

### Q2: 如何生成少于2件家具的场景？

**A**: 目前模型倾向于生成3-8件家具（训练数据特性）。可以：
1. 使用 `--target_count 1` 通过裁剪生成（但质量可能较差）
2. 从多次生成中手选最稀疏的结果

### Q3: 生成速度太慢怎么办？

**A**:
- 使用 CUDA GPU（NVIDIA GPU 推荐）
- 减少 `--num_scenes`
- 使用 `--no_texture` 跳过纹理处理

### Q4: 如何使用自己训练的模型权重？

**A**:
```bash
python scripts/generate_exact_count.py \
  config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
  outputs/my_results \
  --weight_file outputs/my_training/my_bedrooms_model/model_50000
```

### Q5: 能否在 CPU 上运行？

**A**: 可以，但会很慢（1-2小时/场景）。修改脚本：
```python
device = torch.device("cpu")
```

---

## 项目结构

```
DiffuScene/
├── scripts/                          # 核心脚本
│   ├── train_diffusion.py            # 训练脚本
│   ├── generate_diffusion.py         # 基础生成
│   ├── generate_exact_count.py       # 精确数量生成 ⭐
│   ├── generate_density_cond.py      # 密度条件生成
│   └── utils.py                      # 工具函数
│
├── config/
│   └── uncond/                       # 无条件生成配置
│       ├── diffusion_bedrooms_instancond_lat32_v.yaml
│       ├── diffusion_diningrooms_instancond_lat32_v.yaml
│       └── diffusion_livingrooms_instancond_lat32_v.yaml
│
├── scene_synthesis/                  # 核心库
│   ├── networks/                     # 扩散模型
│   ├── datasets/                     # 数据加载
│   └── utils/                        # 工具
│
├── pretrained_diffusion/             # 预训练权重
│   ├── bedrooms_uncond/model_30000
│   ├── diningrooms_uncond/model_82000
│   └── livingrooms_uncond/model_96000
│
├── 3d_front_processed/               # 场景和模型数据
├── dataset/3D-FUTURE-model/          # 3D模型库
│
└── outputs/                          # 生成结果
    ├── exact_count_2/
    ├── exact_count_5/
    └── ...
```

---

## 引用

如使用此代码，请引用原始DiffuScene论文：

```
@inproceedings{diffuscene2024,
  title={DiffuScene: Scene Generation with Diffusion Models},
  author={...},
  booktitle={...},
  year={2024}
}
```

---

## 许可证

Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)

---

## 联系方式

- 问题反馈：请查看 `CHECKLIST.md` 和 `遇到的问题与更改的东西.md`
- 其他指南：`NEW_FEATURE_README.md`、`PROGRESSIVE_VIDEO_GUIDE.md`、`TEXT_INPUT_GUIDE.md`
