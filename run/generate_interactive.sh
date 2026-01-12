#!/bin/bash

# Interactive Scene Generation Script
# This script launches the interactive command-line mode for continuous text input

# Exit on error
set -e

echo "========================================"
echo "Interactive Scene Generation"
echo "========================================"

# Configuration paths (adjust these to your setup)
CONFIG_FILE="../config/text/diffusion_bedrooms_instancond_lat32_v_bert.yaml"
OUTPUT_DIR="../output/interactive_generations"
MODEL_PATH="../pretrained_diffusion/bedrooms_bert/model_32000"
FUTURE_MODELS=../dataset/3D-FUTURE-model
THREED_FUTURE='../3d_front_processed/threed_future_model_bedroom.pkl'

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

echo "Starting interactive mode..."
echo "Press Ctrl+C to force exit at any time"
echo ""

# Run the NEW interactive script
cd ./scripts
xvfb-run -a python generate_interactive_text.py \
    "$CONFIG_FILE" \
    "$OUTPUT_DIR" \
    "$THREED_FUTURE" \
    --path_to_3d_future_models_dir ../dataset/3D-FUTURE-model \
    --weight_file "$MODEL_PATH" \
    --n_sequences 3 \
    --render_top2down \
    --save_mesh \
    --clip_denoised \
    --no_texture \
    --without_floor

echo ""
echo "Interactive session ended."
echo "Thank you for using the scene generator!"
