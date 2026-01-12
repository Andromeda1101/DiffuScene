#!/bin/bash
# Please update the path to your own environment in config.yaml and following arguments befrore running the script
cd ./scripts

exp_dir="../outputs/my_training"

#### bedrooms
config="../config/uncond/diffusion_bedrooms_with_relationship_loss.yaml"
exp_name="diffusion_bedrooms_with_relationship_loss"
xvfb-run -a /home/ubuntu/myvdb/miniconda3/envs/diffuscene/bin/python train_diffusion.py $config $exp_dir --experiment_tag $exp_name  --with_wandb_logger

#### diningrooms
# config="../config/uncond/diffusion_diningrooms_instancond_lat32_v.yaml"
# exp_name="diffusion_diningrooms_instancond_lat32_v"
# python train_diffusion.py $config $exp_dir --experiment_tag $exp_name  --with_wandb_logger

#### livingrooms
# config="../config/uncond/diffusion_livingrooms_instancond_lat32_v.yaml"
# exp_name="diffusion_livingrooms_instancond_lat32_v"
# python train_diffusion.py $config $exp_dir --experiment_tag $exp_name  --with_wandb_logger