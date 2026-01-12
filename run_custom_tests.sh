#!/bin/bash
source /home/ubuntu/myvdb/miniconda3/etc/profile.d/conda.sh
conda activate diffuscene

# Create a temporary config file with corrected paths for running from project root
sed 's|\.\./config|config|g' config/uncond/diffusion_bedrooms_density_cond.yaml > config/uncond/temp_test_config.yaml
sed -i 's|\.\./3d_front_processed|3d_front_processed|g' config/uncond/temp_test_config.yaml

# 2 furniture items (approx 0.0625) with low utilization
echo "Generating: 2 furniture, 0.06 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count2_util006 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.0625 \
  --space_utilization 0.06 \
  --no_texture

# 2 furniture items (approx 0.0625) with medium utilization
echo "Generating: 2 furniture, 0.15 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count2_util015 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.0625 \
  --space_utilization 0.15 \
  --no_texture

# 5 furniture items (approx 0.156) with medium utilization
echo "Generating: 5 furniture, 0.15 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count5_util015 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.15625 \
  --space_utilization 0.15 \
  --no_texture

# 5 furniture items (approx 0.156) with high utilization
echo "Generating: 5 furniture, 0.25 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count5_util025 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.15625 \
  --space_utilization 0.25 \
  --no_texture

# Clean up
rm config/uncond/temp_test_config.yaml
