export ACCELERATE_DISABLE_DEEPSPEED=1
export ACCELERATE_USE_DEEPSPEED=false

# scripts
INFER_SCRIPT=evaluation/videolisa/inference_egomask.py
EVAL_SCRIPT=evaluation/eval_egomask.py
# model
# /root/.cache/huggingface/hub/models--ZechenBai--VideoLISA-3.8B/snapshots/b4c58b4a23dc87185fccdf4e859f702e504404a7
# arguments
dataset_type=$1
model_path=$2

export VIDEO_LISA_ROOT="/root/project/VideoLISA" # [PATH_TO_VIDEOLISA]

exp_name=$(basename ${model_path})

SUBSET_NUM=4
NUM_FRMS_SPARSE=32
NUM_FRMS_DENSE=4
VID_TOWER=openai/clip-vit-large-patch14-336
vis_save_path=/root/autodl-tmp/mot17/outputs/EgoMask-VideoLISA-${exp_name}

common_args="--version ${model_path} \
    --vision_tower ${VID_TOWER} \
    --num_frames_dense ${NUM_FRMS_DENSE} \
    --num_frames_sparse ${NUM_FRMS_SPARSE} \
    --subset_num ${SUBSET_NUM} \
    --dataset_type ${dataset_type} \
    --vis_save_path ${vis_save_path}"



CUDA_VISIBLE_DEVICES=0 python ${INFER_SCRIPT} ${common_args} --subset_idx 0 &
CUDA_VISIBLE_DEVICES=1 python ${INFER_SCRIPT} ${common_args} --subset_idx 1 &
CUDA_VISIBLE_DEVICES=2 python ${INFER_SCRIPT} ${common_args} --subset_idx 2 &
CUDA_VISIBLE_DEVICES=3 python ${INFER_SCRIPT} ${common_args} --subset_idx 3 &
#CUDA_VISIBLE_DEVICES=4 python ${INFER_SCRIPT} ${common_args} --subset_idx 4 &
#CUDA_VISIBLE_DEVICES=5 python ${INFER_SCRIPT} ${common_args} --subset_idx 5 &
#CUDA_VISIBLE_DEVICES=6 python ${INFER_SCRIPT} ${common_args} --subset_idx 6 &
#CUDA_VISIBLE_DEVICES=7 python ${INFER_SCRIPT} ${common_args} --subset_idx 7
wait
#python ${EVAL_SCRIPT} --dataset_type ${dataset_type} --pred_path ${vis_save_path}