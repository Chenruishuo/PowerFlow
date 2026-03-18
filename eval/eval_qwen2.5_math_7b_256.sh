#!/bin/bash

# 激活 conda 环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate lm_eval

# 解析命令行参数
# 用法: ./eval_math.sh [temperature] [max_gen_toks] [tasks] [models]
# 默认值: temperature=0.7, max_gen_toks=2048
#         tasks=gsm8k_mine_cot,minerva_math500_mine_cot,aime_mine_cot,aime24_mine_cot,aime25_mine_cot,amc23_mine_cot,olympiad_mine_cot
#         models=Base,Instruct,GRPO,EMPO,PowerFlow

TEMPERATURE=${1:-1.0}
MAX_GEN_TOKS=${2:-3072}
DATA_NAME=${3:-math500,olympiadbench,aime24,aime25,amc23,gpqa_diamond}
MODELS=${4:-Base,GRPO,GRPO_math,Instruct,LowTemp,EMPO,OneShot,TTRL,PowerFlow}

# 如果temperature为0，自动设置n_sampling为1
if [ "$(awk "BEGIN {print ($TEMPERATURE == 0)}")" = "1" ]; then
    N_SAMPLING=1
else
    N_SAMPLING=256
fi

# 检查模型是否在MODELS列表中
check_model() {
    local model=$1
    # 将MODELS转换为逗号分隔的列表，检查是否包含该模型
    echo ",${MODELS}," | grep -q ",${model},"
}

echo "使用参数: temperature=$TEMPERATURE, max_gen_toks=$MAX_GEN_TOKS, n_sampling=$N_SAMPLING"
echo "将评估的模型: $MODELS"

# 检查是否包含gpqa，如果包含则单独处理
HAS_GPQA=false
if echo "$DATA_NAME" | grep -q "gpqa_diamond"; then
    HAS_GPQA=true
    # 从DATA_NAME中移除gpqa，用于其他任务
    DATA_NAME_OTHER=$(echo "$DATA_NAME" | sed 's/gpqa_diamond//g' | sed 's/,,/,/g' | sed 's/^,//' | sed 's/,$//')
    echo "检测到gpqa任务，将单独使用 qwen25-math-cot-gpqa prompt类型处理"
    echo "其他任务将使用: $DATA_NAME_OTHER"
else
    DATA_NAME_OTHER="$DATA_NAME"
fi

# Base
if check_model "Base"; then
    echo "评估模型: Base"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/Base \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/Base \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# EMPO
if check_model "EMPO"; then
    echo "评估模型: EMPO"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path qingyangzhang/EMPO-Qwen2.5-Math-7B \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/EMPO \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path qingyangzhang/EMPO-Qwen2.5-Math-7B \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/EMPO \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# PowerFlow
if check_model "PowerFlow"; then
    echo "评估模型: PowerFlow"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path /cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/PowerFlow4_boxed-Qwen2.5-Math-7B-NM20K-lr1e-6/global_step_640_clean \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/PowerFlow4_boxed-640 \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path /cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/PowerFlow4_boxed-Qwen2.5-Math-7B-NM20K-lr1e-6/global_step_640_clean \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/PowerFlow4_boxed-640 \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi 
# GRPO
if check_model "GRPO"; then
    echo "评估模型: GRPO"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path ScaleML-RLHF/Qwen2.5-Math-7B-grpo-plusplus-numina_math_15_all-n4-step140 \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/GRPO \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path ScaleML-RLHF/Qwen2.5-Math-7B-grpo-plusplus-numina_math_15_all-n4-step140 \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/GRPO \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# GRPO_math
if check_model "GRPO_math"; then
    echo "评估模型: GRPO_math"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path yuta0x89/Qwen2.5-Math-7B-GRPO \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/GRPO_math \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path yuta0x89/Qwen2.5-Math-7B-GRPO \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/GRPO_math \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# TTRL
if check_model "TTRL"; then
    echo "评估模型: TTRL"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path yujunzhou/MATH-TTT-Qwen2.5-Math-7B-TTRL \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/TTRL \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path yujunzhou/MATH-TTT-Qwen2.5-Math-7B-TTRL \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/TTRL \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# GRPO_ref
if check_model "GRPO_ref"; then
    echo "评估模型: GRPO_ref"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path /cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/GRPO_REF-Qwen2.5-Math-7B-NM20K-lr3e-6/global_step_80_clean \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/GRPO_ref \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path /cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/GRPO_REF-Qwen2.5-Math-7B-NM20K-lr3e-6/global_step_80_clean \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/GRPO_ref \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# OneShot
if check_model "OneShot"; then
    echo "评估模型: OneShot"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path zgao3186/qwen25math7b-one-shot-em \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/OneShot \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path zgao3186/qwen25math7b-one-shot-em \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/OneShot \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# Instruct
if check_model "Instruct"; then
    echo "评估模型: Instruct"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B-Instruct \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/Instruct \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B-Instruct \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/Instruct \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# LowTemp
if check_model "LowTemp"; then
    echo "评估模型: LowTemp (temperature=四分之一)"
    LOW_TEMP=$(awk "BEGIN {printf \"%.4f\", $TEMPERATURE/4}")
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/LowTemp \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${LOW_TEMP} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/LowTemp \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${LOW_TEMP} \
            --n_sampling ${N_SAMPLING} \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi
# PowerSamp
if check_model "PowerSamp"; then
    echo "评估模型: PowerSamp"
    # 如果包含gpqa，先单独运行gpqa任务
    if [ "$HAS_GPQA" = true ]; then
        python3 -u math_eval_samp.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B \
            --data_name gpqa_diamond \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/PowerSamp \
            --split test \
            --prompt_type qwen25-math-cot-gpqa \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling 1 \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
    # 运行其他任务
    if [ -n "$DATA_NAME_OTHER" ]; then
        python3 -u math_eval_samp.py \
            --model_name_or_path Qwen/Qwen2.5-Math-7B \
            --data_name ${DATA_NAME_OTHER} \
            --output_dir ./results/temp=${TEMPERATURE}-max_gen_toks=${MAX_GEN_TOKS}-zeroshot-n256/Qwen2.5-Math-7B/PowerSamp \
            --split test \
            --prompt_type qwen25-math-cot \
            --num_test_sample -1 \
            --max_tokens_per_call ${MAX_GEN_TOKS} \
            --seed 0 \
            --temperature ${TEMPERATURE} \
            --n_sampling 1 \
            --top_p 1 \
            --start 0 \
            --end -1 \
            --use_vllm \
            --save_outputs \
            --device 0
    fi
fi