#!/bin/bash

scene_no=$(printf "%03d" $2)
echo "scene_no: $scene_no"
data_dir="/home/shanicky/code/drivestudio/data/waymo/processed/$scene_no"

# Get the current date and time in the desired format
DATE=$(date +"%Y_%m_%d_%H_%M_%S")
project=recon
output_root="./work_dirs/dynamic/$scene_no"_"$project"_"$DATE"

# 获取子目录的basename
model_name=$(basename "$data_dir")

# 使用basename来修改model_path
model_path="$output_root"

OPTIONAL_ARGS=()


for arg in "${@:3}"; do
    if [[ "$arg" == "--use_perception_metric" || "$arg" == "--use_obj_loss" ]]; then
        OPTIONAL_ARGS+=("$arg")
        if [[ "$arg" == "--use_perception_metric" ]]; then
            model_path="${model_path}_perception"
        else
            model_path="${model_path}_obj"
        fi
    fi
done

# 执行相同的命令，只修改-s和--model_path参数
CUDA_VISIBLE_DEVICES=$1 python train.py \
    --source_path "$data_dir" \
    --model_path "$model_path" \
    --end_time 49 \
    --load_dense_depth \
    --load_sky_mask \
    --load_intrinsic \
    --no_ds \
    --no_dr \
    --no_fine_hexplane_features \
    "${OPTIONAL_ARGS[@]}"