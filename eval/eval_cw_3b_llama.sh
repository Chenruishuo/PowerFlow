#!/bin/bash

# 激活 conda 环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate lm_eval

# 解析命令行参数
# 用法: ./eval_cw.sh [temperature] [max_gen_toks] [tasks] [models] [stage] [n_sampling] [overwrite] [vs_type]
# 默认值: temperature=1.0, max_gen_toks=1024
#         tasks=joke,story,poem
#         models=Base,Instruct,GRPO,EMPO,PowerFlow
#         stage=1,2
#         n_sampling=30
#         overwrite=False (不覆盖已有结果)
#         vs_type=None (正常采样), std (VS-Standard), cot (VS-CoT), multi (VS-Multi)
# bash eval_cw.sh 1.0 1024 "joke,story,poem" "Instruct,HighTemp,PowerFlow" "1,2" 30 False std

TEMPERATURE=${1:-0.8}
MAX_GEN_TOKS=${2:-1024}
DATA_NAME=${3:-joke,story,poem}
MODELS=${4:-Base,Instruct,HighTemp,PowerFlow}
STAGE=${5:-1,2}
N_SAMPLING=${6:-30}  # Number of responses per prompt for diversity metrics
OVERWRITE=${7:-False}  # Whether to overwrite existing results (True/False)
VS_TYPE=${8:-None}  # VS sampling method: None, std, cot, multi

# 根据 vs_type 设置后缀和 max_tokens_per_call
if [ "$VS_TYPE" = "None" ] || [ -z "$VS_TYPE" ]; then
    VS_SUFFIX=""
    USE_VS=false
    ACTUAL_MAX_GEN_TOKS=$MAX_GEN_TOKS
    VS_TYPE_ARG=""  # 不传递 --vs_type 参数，让 Python 使用默认值 None
elif [ "$VS_TYPE" = "std" ]; then
    VS_SUFFIX="-VS-std"
    USE_VS=true
    # 使用VS时，max_tokens_per_call自动变为3倍，但output_dir标注不变
    ACTUAL_MAX_GEN_TOKS=$((MAX_GEN_TOKS * 3))
    VS_TYPE_ARG="--vs_type ${VS_TYPE}"
elif [ "$VS_TYPE" = "cot" ]; then
    VS_SUFFIX="-VS-cot"
    USE_VS=true
    # 使用VS时，max_tokens_per_call自动变为3倍，但output_dir标注不变
    ACTUAL_MAX_GEN_TOKS=$((MAX_GEN_TOKS * 3))
    VS_TYPE_ARG="--vs_type ${VS_TYPE}"
elif [ "$VS_TYPE" = "multi" ]; then
    VS_SUFFIX="-VS-multi"
    USE_VS=true
    # 使用VS-Multi时，max_tokens_per_call自动变为3倍，但output_dir标注不变
    ACTUAL_MAX_GEN_TOKS=$((MAX_GEN_TOKS * 3))
    VS_TYPE_ARG="--vs_type ${VS_TYPE}"
else
    echo "错误: 无效的 vs_type: $VS_TYPE. 必须是 None, std, cot, 或 multi"
    exit 1
fi

# API 配置
# API_URL="http://10.210.22.11:30500/v1/chat/completions"
# API_KEY=""
API_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
API_KEY=""
JUDGE_MODEL="qwen-plus" # Judge model for joke_quality, creative_writing_v3
EMBED_MODEL="BAAI/bge-small-en-v1.5" # Embedding model for diversity

# 检查模型是否在MODELS列表中
check_model() {
    local model=$1
    echo ",${MODELS}," | grep -q ",${model},"
}

echo "使用参数: temperature=$TEMPERATURE, max_gen_toks=$MAX_GEN_TOKS, n_sampling=$N_SAMPLING"
echo "将评估的任务: $DATA_NAME"
echo "将评估的模型: $MODELS"
echo "覆盖已有结果: $OVERWRITE"
if [ "$USE_VS" = true ]; then
    echo "使用 VS 采样: vs_type=$VS_TYPE"
    echo "实际 max_tokens_per_call: $ACTUAL_MAX_GEN_TOKS (原值的3倍，但output_dir标注保持为 $MAX_GEN_TOKS)"
else
    echo "使用正常采样模式"
fi

# Base
if check_model "Base"; then
    echo "评估模型: Base${VS_SUFFIX}"
    for task in $(echo "$DATA_NAME" | tr ',' ' '); do
        echo "评估任务: $task"
        python3 -u cw_eval.py \
            --data_name ${task} \
            --model_name_or_path meta-llama/Llama-3.2-3B \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}_cw-n${N_SAMPLING}/Llama-3.2-3B/Base${VS_SUFFIX} \
            --split train \
            --num_test_sample -1 \
            --max_tokens_per_call ${ACTUAL_MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            ${VS_TYPE_ARG} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --is_base_model \
            --device 0 \
            --metrics "diversity,ngram,joke_quality,creative_writing_v3" \
            --api_url "${API_URL}" \
            --api_key "${API_KEY}" \
            --judge_model "${JUDGE_MODEL}" \
            --embed_model "${EMBED_MODEL}" \
            --stage "${STAGE}" \
            --overwrite "${OVERWRITE}"
    done
fi

# Instruct
if check_model "Instruct"; then
    echo "评估模型: Instruct${VS_SUFFIX}"
    for task in $(echo "$DATA_NAME" | tr ',' ' '); do
        echo "评估任务: $task"
        python3 -u cw_eval.py \
            --data_name ${task} \
            --model_name_or_path meta-llama/Llama-3.2-3B-Instruct \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}_cw-n${N_SAMPLING}/Llama-3.2-3B-Instruct/Base${VS_SUFFIX} \
            --split train \
            --num_test_sample -1 \
            --max_tokens_per_call ${ACTUAL_MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            ${VS_TYPE_ARG} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --apply_chat_template \
            --device 0 \
            --metrics "diversity,ngram,joke_quality,creative_writing_v3" \
            --api_url "${API_URL}" \
            --api_key "${API_KEY}" \
            --judge_model "${JUDGE_MODEL}" \
            --embed_model "${EMBED_MODEL}" \
            --stage "${STAGE}" \
            --overwrite "${OVERWRITE}"
    done
fi

# HighTemp
if check_model "HighTemp"; then
    echo "评估模型: HighTemp${VS_SUFFIX}"
    for task in $(echo "$DATA_NAME" | tr ',' ' '); do
        echo "评估任务: $task"
        python3 -u cw_eval.py \
            --data_name ${task} \
            --model_name_or_path meta-llama/Llama-3.2-3B-Instruct \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}_cw-n${N_SAMPLING}/Llama-3.2-3B-Instruct/HighTemp${VS_SUFFIX} \
            --split train \
            --num_test_sample -1 \
            --max_tokens_per_call ${ACTUAL_MAX_GEN_TOKS} \
            --seed 0 \
            --temperature 1.0 \
            --n_sampling ${N_SAMPLING} \
            ${VS_TYPE_ARG} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --apply_chat_template \
            --device 0 \
            --metrics "diversity,ngram,joke_quality,creative_writing_v3" \
            --api_url "${API_URL}" \
            --api_key "${API_KEY}" \
            --judge_model "${JUDGE_MODEL}" \
            --embed_model "${EMBED_MODEL}" \
            --stage "${STAGE}" \
            --overwrite "${OVERWRITE}"
    done
fi

# PowerFlow
if check_model "PowerFlow"; then
    echo "评估模型: PowerFlow${VS_SUFFIX}"
    for task in $(echo "$DATA_NAME" | tr ',' ' '); do
        echo "评估任务: $task"
        python3 -u cw_eval.py \
            --data_name ${task} \
            --model_name_or_path /cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/PowerFlow0.5-Llama-3.2-3B-Instruct-CW500-lr1e-7/global_step_60_clean \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}_cw-n${N_SAMPLING}/Llama-3.2-3B-Instruct/PowerFlow0.5-lr1e-7-60${VS_SUFFIX} \
            --split train \
            --num_test_sample -1 \
            --max_tokens_per_call ${ACTUAL_MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            ${VS_TYPE_ARG} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --apply_chat_template \
            --device 0 \
            --metrics "diversity,ngram,joke_quality,creative_writing_v3" \
            --api_url "${API_URL}" \
            --api_key "${API_KEY}" \
            --judge_model "${JUDGE_MODEL}" \
            --embed_model "${EMBED_MODEL}" \
            --stage "${STAGE}" \
            --overwrite "${OVERWRITE}"
    done
fi

echo "所有评估完成！"

