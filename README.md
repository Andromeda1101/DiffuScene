# DiffuScene

室内场景生成系统，基于扩散模型实现可控的3D卧室、餐厅、客厅布局生成。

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
cd DiffuScene
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import open3d; print('Open3D: OK')"
```

---

## 训练模型

### 数据集与预训练模型下载

项目提供了预处理好的数据和预训练模型（Google Drive）。可直接使用下列链接或用 `gdown` 在无头服务器上下载：

- 预处理数据和模型（Drive folder）： https://drive.google.com/drive/folders/1EhvyNCAWWto6vMt0vXWMKBoSdYR_9pC2?usp=sharing
- DiffuScene 预训练模型（file id: `1pk9AzGcBz_kRfmRzvFNDW5byk4MwbXEm`）： https://drive.google.com/file/d/1pk9AzGcBz_kRfmRzvFNDW5byk4MwbXEm/view?usp=sharing
- Shape Autoencoder（file id: `1xuFa_Hh6BOZqfaAnlG-W_9mA1gilU6nI`）： https://drive.google.com/file/d/1xuFa_Hh6BOZqfaAnlG-W_9mA1gilU6nI/view?usp=sharing
- 无条件生成结果示例（file id: `1EJ2VPZvbuKeR-ob1SsiwEC7cAEFDug3i`）： https://drive.google.com/file/d/1EJ2VPZvbuKeR-ob1SsiwEC7cAEFDug3i/view?usp=sharing
- 预处理的 3D-FRONT（file id: `1UNSFN0kULyOzUErDPVvkKYbmfzA-4MsG`）： https://drive.google.com/file/d/1UNSFN0kULyOzUErDPVvkKYbmfzA-4MsG/view?usp=sharing
- 预处理的 3D-FUTURE（file id: `16fz81Eh6B6pbZNGTMbe0FdfNwIuQicE1`）： https://drive.google.com/file/d/16fz81Eh6B6pbZNGTMbe0FdfNwIuQicE1/view?usp=sharing

示例（使用 `gdown`）：

```bash
# 安装 gdown（如果尚未安装）
pip install gdown

# 下载并保存为 zip
gdown --id 1UNSFN0kULyOzUErDPVvkKYbmfzA-4MsG -O 3d_front_processed_preprocessed.zip
gdown --id 16fz81Eh6B6pbZNGTMbe0FdfNwIuQicE1 -O threed_future_preprocessed.zip
gdown --id 1pk9AzGcBz_kRfmRzvFNDW5byk4MwbXEm -O pretrained_models.zip
```

解压并放置到仓库期望的位置：

```bash
unzip 3d_front_processed_preprocessed.zip -d 3d_front_processed/
unzip threed_future_preprocessed.zip -d 3d_front_processed/
unzip pretrained_models.zip -d pretrained_diffusion/
```

如果你需要从原始数据自行预处理，请参考仓库中的 `pickle_threed_future_dataset.py`、`pickle_threed_future_pointcloud.py`、`preprocess_data.py` 等脚本（scripts/ 目录），示例：

```bash
python scripts/pickle_threed_future_dataset.py /output/path $PATH_TO_FRONTS $PATH_TO_FUTURE /path/to/model_info.json --dataset_filtering threed_front_bedroom --annotation_file config/bedroom_threed_front_splits.csv
```

请确保 `3d_front_processed/` 与 `dataset/3D-FUTURE-model/` 的目录结构与 `config/*.yaml` 中设置的路径一致。

---

## 快速开始

### 基础生成

生成5个随机卧室场景：

```bash
cd DiffuScene

python scripts/generate_diffusion.py \
    config/uncond/diffusion_bedrooms_instancond_lat32_v.yaml \
    outputs/my_bedrooms \
    3d_front_processed/threed_future_model_bedroom.pkl \
    --weight_file pretrained_diffusion/bedrooms_uncond/{your_model_file} \
    --n_sequences 5 \
    --save_mesh \
    --render_top2down \
    --path_to_3d_future_models_dir dataset/3D-FUTURE-model
```

**输出**：
- `outputs/my_bedrooms/*.ply` - 3D网格文件
- `outputs/my_bedrooms/*_top2down.png` - 俯视图

### 精确数量生成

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