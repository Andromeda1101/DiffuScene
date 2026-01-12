#!/bin/bash
cd /home/ubuntu/myvdb/DiffuScene/scripts

CONFIG="../config/uncond/diffusion_bedrooms_with_relationship_loss.yaml"
OUTPUT_DIR="../outputs/my_training"
EXP_TAG="diffusion_bedrooms_with_relationship_loss"

echo "Starting training..."
echo "Config: $CONFIG"
echo "Output: $OUTPUT_DIR"
echo "Tag: $EXP_TAG"
echo ""

xvfb-run -a /home/ubuntu/myvdb/miniconda3/envs/diffuscene/bin/python train_diffusion.py \
    "$CONFIG" "$OUTPUT_DIR" \
    --experiment_tag "$EXP_TAG" \
    2>&1 | tee "$OUTPUT_DIR/training.log"

echo ""
echo "Training finished. Check visualizations in: $OUTPUT_DIR/$EXP_TAG/visualizations/"
