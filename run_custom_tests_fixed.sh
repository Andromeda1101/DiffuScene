#!/bin/bash
source /home/ubuntu/myvdb/miniconda3/etc/profile.d/conda.sh
conda activate diffuscene

# Create a temporary config file with corrected paths
sed 's|\.\./config|config|g' config/uncond/diffusion_bedrooms_density_cond.yaml > config/uncond/temp_test_config.yaml
sed -i 's|\.\./3d_front_processed|3d_front_processed|g' config/uncond/temp_test_config.yaml

# Robust replacements using regex
sed -i 's/density_condition:.*true/density_condition: false/g' config/uncond/temp_test_config.yaml
# Enable 128 dim instance embedding
sed -i 's/instance_emb_dim:.*128/instance_emb_dim: 128/g' config/uncond/temp_test_config.yaml
# Disable room mask condition
sed -i 's/room_mask_condition:.*true/room_mask_condition: false/g' config/uncond/temp_test_config.yaml
# Set network input dim to 128 (instance only)
sed -i 's/instanclass_dim:.*224/instanclass_dim: 128/g' config/uncond/temp_test_config.yaml

# Verify the changes
echo "--- Verifying Config Changes ---"
grep "density_condition" config/uncond/temp_test_config.yaml
grep "instance_emb_dim" config/uncond/temp_test_config.yaml
grep "room_mask_condition" config/uncond/temp_test_config.yaml
grep "instanclass_dim" config/uncond/temp_test_config.yaml
echo "------------------------------"

echo "Running with density_condition=false, room_mask=false (Matching model_30000) + Rejection Sampling..."

# 2 furniture items
echo "Generating: 2 furniture, 0.06 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count2_util006 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.0625 \
  --space_utilization 0.06 \
  --no_texture

# 2 furniture items
echo "Generating: 2 furniture, 0.15 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count2_util015 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.0625 \
  --space_utilization 0.15 \
  --no_texture

# 5 furniture items
echo "Generating: 5 furniture, 0.15 utilization"
python scripts/generate_density_cond.py \
  config/uncond/temp_test_config.yaml \
  outputs/gen_count5_util015 \
  --weight_file pretrained_diffusion/bedrooms_uncond/model_30000 \
  --num_scenes 2 \
  --num_furniture 0.15625 \
  --space_utilization 0.15 \
  --no_texture

# 5 furniture items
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
