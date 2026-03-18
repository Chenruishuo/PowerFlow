#!/usr/bin/env bash
set -xeuo pipefail

# Parse command line arguments
DEVICE=${1:--1}
BETA_COEF=${2:-0.5} 
LR=${3:-1e-7}
INIT_REF_LOG_PROB=${4:-0.76} 
BASE_MODEL=${5:-Qwen2.5-7B-Instruct}  # Qwen2.5-7B-Instruct

project_name='PowerFlow'

# Algorithm settings
adv_estimator=grpo_ref

# PowerFlow hyperparameters
beta_coef=${BETA_COEF}  # β coefficient for reward scaling in powerflow loss
init_ref_log_prob=${INIT_REF_LOG_PROB}  # Initial reference log probability for ProjZModule offset calculation
learning_rate=${LR}  # Learning rate

# Generate exp_name with beta_coef and learning rate
# Use beta_coef as-is (remove trailing zeros for cleaner format)
beta_str=$(printf "%g" "${beta_coef}")
# Format learning rate for exp_name (e.g., 1e-6 -> lr1e-6, 3e-6 -> lr3e-6)
lr_str=$(echo "${learning_rate}" | sed 's/[eE]/e/g')
exp_name="PowerFlow${beta_str}-${BASE_MODEL}-CW500-lr${lr_str}"
# KL settings (ref policy needed for PowerFlow, but KL penalty disabled)
use_kl_in_reward=False  # Enable ref policy for ref_log_prob (needed for PowerFlow loss)
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.0

# Clip parameters
clip_ratio_low=0.2
clip_ratio_high=0.28

# Sequence lengths 
max_prompt_length=$((1024 * 1))
max_response_length=$((1024 * 3))

# Overlong buffer for very long responses
enable_overlong_buffer=False
overlong_buffer_len=1024
overlong_penalty_factor=0.0

# Batch sizes
train_prompt_bsz=128
gen_prompt_bsz=${train_prompt_bsz}
n_resp_per_prompt=16
train_prompt_mini_bsz=16

# Checkpoint saving frequency (-1 to disable periodic saves)
save_freq=20
test_freq=20

# Ray
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"/cephfs/chenruishuo/verl/verl/trainer/runtime_env.yaml"}
NNODES=${NNODES:-1}

# Paths
MODEL_PATH=${MODEL_PATH:-"Qwen/${BASE_MODEL}"}
CKPTS_DIR=${CKPTS_DIR:-"${WORKING_DIR}/checkpoints/${project_name}/${exp_name}"}
ROLLOUT_DATA_DIR=${ROLLOUT_DATA_DIR:-"${WORKING_DIR}/outputs/rollout_data/${project_name}/${exp_name}"}
TRAIN_FILE=${TRAIN_FILE:-"${WORKING_DIR}/datasets/creative_writing.parquet"}
story="${WORKING_DIR}/datasets/story.parquet"
joke="${WORKING_DIR}/datasets/joke.parquet"
poem="${WORKING_DIR}/datasets/poem.parquet"
TEST_FILES="['${joke}']"

# Custom reward function for joke evaluation
CUSTOM_REWARD_FN_PATH="${WORKING_DIR}/powerflow/reward_score_cw/custom_compute_score.py"
CUSTOM_REWARD_FN_NAME="custom_compute_score"

# Sampling
temperature=0.7
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_temperature=0.8

# Performance Related Parameter
n_gpus=4
sp_size=1
use_dynamic_bsz=True
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 8))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 20))
offload=False
gen_tp=1  # Changed from 4 to 1 to avoid GPU allocation conflicts in Ray


python3 -m powerflow.main_powerflow_cw \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILES}" \
    data.prompt_key=prompt \
    data.truncation='left' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.train_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.norm_adv_by_std_in_grpo=False \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=${learning_rate} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.warmup_style='constant' \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.beta_coef=${beta_coef} \
    actor_rollout_ref.actor.use_boxed_reward=False \
    actor_rollout_ref.actor.init_ref_log_prob=${init_ref_log_prob} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    reward_model.reward_manager=custom_dapo_cw \
    custom_reward_function.path="${CUSTOM_REWARD_FN_PATH}" \
    custom_reward_function.name="${CUSTOM_REWARD_FN_NAME}" \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=${n_gpus} \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=True \
    trainer.test_freq=${test_freq} \
    trainer.save_freq=${save_freq} \
    trainer.total_epochs=70 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=auto \
    +trainer.eval_api_url="${JOKE_JUDGE_API_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}" \
    +trainer.eval_api_key="${JOKE_JUDGE_API_KEY:-}" \
    +trainer.eval_judge_model="${JOKE_JUDGE_MODEL:-qwen-plus}" \
    +trainer.eval_embed_model="${EVAL_EMBED_MODEL:-BAAI/bge-small-en-v1.5}" \
    +trainer.eval_metrics=[diversity,ngram,joke_quality,creative_writing_v3]
wait
sleep 600s # 10 minutes
python -u /cephfs/chenruishuo/exit.py --device ${DEVICE}
