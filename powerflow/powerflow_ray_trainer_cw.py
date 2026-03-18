# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PowerFlow Ray Trainer that extends RayPPOTrainer with PowerFlow-specific components.
"""

import json
import os
import time
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint
from typing import Optional
from threading import Thread
from concurrent.futures import ThreadPoolExecutor, Future

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, apply_kl_penalty, compute_advantage, compute_response_mask


class RayPowerFlowTrainerCW(RayPPOTrainer):
    """
    PowerFlow trainer that uses the PowerFlow advantage estimator.
    The main difference is in the advantage estimation which is registered
    as 'powerflow' in powerflow_adv_estimator.py
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Store for async API evaluation results
        self._async_eval_future: Optional[Future] = None
        self._async_eval_results: dict = {}  # Store last completed API results as placeholder
        self._async_eval_step: int = -1
        self._async_eval_data_name: str = "creative_writing"  # Store data_name for logging
        self.logger = None  # Will be initialized in fit()
    
    def _validate(self):
        """
        Override validation to use verbalized-sampling evaluators (aligned with cw_eval.py).
        Computes diversity, ngram, joke_quality, and creative_writing_v3 metrics.
        
        Metric selection logic:
        - joke task: uses joke_quality (skips creative_writing_v3)
        - story/poem tasks: uses creative_writing_v3 (skips joke_quality)
        - creative_writing (mixed): uses both joke_quality and creative_writing_v3
        - All tasks: use diversity and ngram (GPU metrics)
        """
        import uuid
        import sys
        import time
        from collections import defaultdict
        
        print(f"\n{'='*80}")
        print(f"[Validation] 开始验证 (Step {self.global_steps})")
        print(f"{'='*80}")
        
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []
        sample_prompts = []  # Store prompts for evaluation
        data_source_lst = []

        # Count total batches for progress bar
        try:
            total_batches = len(self.val_dataloader)
        except (TypeError, AttributeError):
            total_batches = None
        
        print(f"[Validation] 步骤 1/4: 生成验证响应")
        if total_batches:
            print(f"[Validation] 处理 {total_batches} 个批次...")
        else:
            print(f"[Validation] 处理批次 (数量未知)...")
        
        batch_start_time = time.time()
        val_dataloader_iter = tqdm(self.val_dataloader, desc="生成响应", total=total_batches) if total_batches else self.val_dataloader
        for batch_idx, test_data in enumerate(val_dataloader_iter):
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            n_sampling = self.config.actor_rollout_ref.rollout.val_kwargs.n
            test_batch = test_batch.repeat(
                repeat_times=n_sampling, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # Extract prompts from extra_info or use decoded input texts as fallback
            batch_size = len(test_batch)
            for i in range(batch_size):
                item = test_batch[i]
                extra_info = item.non_tensor_batch.get("extra_info", {})
                if isinstance(extra_info, dict):
                    prompt = extra_info.get("prompt") or extra_info.get("original_prompt") or extra_info.get("input")
                    if prompt:
                        sample_prompts.append(prompt)
                        continue
                # Fallback: use decoded input text (may contain system prompt, but evaluators can handle it)
                sample_prompts.append(input_texts[i])

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            
            gen_start_time = time.time()
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)
            gen_duration = time.time() - gen_start_time
            if batch_idx == 0:
                print(f"[Validation] 批次 {batch_idx + 1}: 生成完成 ({gen_duration:.2f}s)")

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Skip reward computation here - we'll do unified evaluation later using cw_eval.py
            # This avoids duplicate API calls and ensures all metrics are computed together
            # Use placeholder scores for now, will be replaced by evaluation results later
            batch_size = len(test_output_gen_batch)
            placeholder_scores = [0.0] * batch_size
            sample_scores.extend(placeholder_scores)
            reward_extra_infos_dict["reward"].extend(placeholder_scores)
            
            # Store data_source for later use
            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * batch_size))

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

        batch_duration = time.time() - batch_start_time
        print(f"[Validation] ✓ 步骤 1/4 完成: 生成了 {len(sample_outputs)} 个响应 (总耗时: {batch_duration:.2f}s)")
        
        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        print(f"[Validation] 步骤 2/4: 组织数据用于评估")
        
        # Group responses by uid (same uid = same prompt)
        uid_to_responses = defaultdict(list)
        uid_to_prompts = {}
        uid_to_data_source = {}
        for uid, output, prompt, data_source in zip(sample_uids, sample_outputs, sample_prompts, data_sources):
            uid_to_responses[uid].append(output)
            uid_to_prompts[uid] = prompt  # Store prompt for each uid (all responses share the same prompt)
            uid_to_data_source[uid] = data_source

        # Prepare data for verbalized-sampling evaluators
        # Get unique prompts and their corresponding responses
        eval_prompts = []
        eval_responses = []
        for uid in sorted(uid_to_responses.keys()):
            prompt = uid_to_prompts[uid]
            responses = uid_to_responses[uid]
            for resp in responses:
                eval_prompts.append(prompt)
                eval_responses.append(resp)
        
        print(f"[Validation] ✓ 步骤 2/4 完成: 准备了 {len(eval_prompts)} 个 prompt-response 对")

        # Get evaluation configuration from config or environment
        # Default values aligned with eval_cw.sh
        api_url = self.config.trainer.get("eval_api_url", os.getenv("JOKE_JUDGE_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
        api_key = self.config.trainer.get("eval_api_key", os.getenv("JOKE_JUDGE_API_KEY", ""))
        judge_model = self.config.trainer.get("eval_judge_model", os.getenv("JOKE_JUDGE_MODEL", "qwen-plus"))
        embed_model = self.config.trainer.get("eval_embed_model", os.getenv("EVAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
        eval_metrics = self.config.trainer.get("eval_metrics", "diversity,ngram,joke_quality,creative_writing_v3")
        # Support both list and string formats, and thoroughly clean up brackets/quotes
        if isinstance(eval_metrics, list):
            metrics_list = [str(m).strip(" []'\"") for m in eval_metrics]
        else:
            # If it's a string like "[a,b,c]", strip brackets first
            eval_metrics_str = str(eval_metrics).strip(" []'\"")
            metrics_list = eval_metrics_str.split(",")
            metrics_list = [m.strip(" []'\"") for m in metrics_list if m.strip()]
        
        # Filter out empty strings
        metrics_list = [m for m in metrics_list if m]
        # Get n_sampling from config (used for parallel API calls)
        n_sampling = self.config.actor_rollout_ref.rollout.val_kwargs.n
        
        # Determine data_name from data sources
        data_name = "creative_writing"  # Default
        if len(data_sources) > 0:
            unique_sources = set(data_sources)
            if "joke" in unique_sources:
                data_name = "joke"
            elif "story" in unique_sources:
                data_name = "story"
            elif "poem" in unique_sources:
                data_name = "poem"

        # Evaluate using cw_eval.py's evaluation functions
        print(f"[Validation] 步骤 3/4: 使用 cw_eval.py 的评估函数")
        eval_results = {}
        try:
            # Add eval path to sys.path
            eval_path = "/cephfs/chenruishuo/PowerFlow/eval"
            if eval_path not in sys.path:
                sys.path.insert(0, eval_path)
            
            # Import the evaluation functions from cw_eval.py
            from cw_eval import evaluate_gpu_metrics, evaluate_api_metrics
            
            print(f"[Validation] ✓ 已导入 cw_eval 评估函数")
            
            # Separate GPU metrics and API metrics
            gpu_metrics = [m for m in metrics_list if m in ["diversity", "ngram"]]
            api_metrics = [m for m in metrics_list if m in ["joke_quality", "creative_writing_v3"]]
            
            # Step 1: Evaluate GPU metrics synchronously (requires GPU)
            if gpu_metrics:
                print(f"[Validation] 步骤 4a/4: 计算 GPU 指标 (同步): {', '.join(gpu_metrics)}")
                gpu_start_time = time.time()
                gpu_results = evaluate_gpu_metrics(
                    prompts=eval_prompts,
                    responses=eval_responses,
                    metrics=gpu_metrics,
                    data_name=data_name,
                    embed_model=embed_model,
                    n_sampling=n_sampling,
                )
                gpu_duration = time.time() - gpu_start_time
                eval_results.update(gpu_results)
                print(f"[Validation] ✓ GPU 指标计算完成 (耗时: {gpu_duration:.2f}s)")
                for metric_name, metric_result in gpu_results.items():
                    if "error" not in metric_result:
                        if isinstance(metric_result, dict):
                            summary_result = {k: v for k, v in metric_result.items() if not isinstance(v, (list, np.ndarray)) or len(v) <= 10}
                            if len(summary_result) < len(metric_result):
                                summary_result["..."] = "truncated"
                            print(f"[Validation]   {metric_name}: {summary_result}")
                        else:
                            print(f"[Validation]   {metric_name}: {metric_result}")
            
            # Step 2: Check if previous async API evaluation is complete
            if self._async_eval_future is not None:
                if self._async_eval_future.done():
                    try:
                        prev_api_results = self._async_eval_future.result()
                        prev_step = self._async_eval_step
                        print(f"[Validation] ✓ 获取到步骤 {prev_step} 的异步 API 评估结果")
                        eval_results.update(prev_api_results)
                        # Store as placeholder for future use
                        self._async_eval_results = prev_api_results.copy()
                        for metric_name, metric_result in prev_api_results.items():
                            if "error" not in metric_result:
                                if isinstance(metric_result, dict):
                                    summary_result = {k: v for k, v in metric_result.items() if not isinstance(v, (list, np.ndarray)) or len(v) <= 10}
                                    if len(summary_result) < len(metric_result):
                                        summary_result["..."] = "truncated"
                                    print(f"[Validation]   {metric_name} (来自步骤 {prev_step}): {summary_result}")
                        self._async_eval_future = None
                    except Exception as e:
                        print(f"[Validation] ✗ 获取异步 API 评估结果失败: {e}")
                        self._async_eval_future = None
                else:
                    # Task not completed yet, use placeholder results from last completed evaluation
                    if self._async_eval_results:
                        print(f"[Validation] ⏳ 步骤 {self._async_eval_step} 的异步 API 评估仍在进行中")
                        print(f"[Validation]   使用上次完成的 API 评估结果作为占位结果")
                        eval_results.update(self._async_eval_results)
                        for metric_name, metric_result in self._async_eval_results.items():
                            if "error" not in metric_result:
                                if isinstance(metric_result, dict):
                                    summary_result = {k: v for k, v in metric_result.items() if not isinstance(v, (list, np.ndarray)) or len(v) <= 10}
                                    if len(summary_result) < len(metric_result):
                                        summary_result["..."] = "truncated"
                                    print(f"[Validation]   {metric_name} (占位结果): {summary_result}")
                    else:
                        print(f"[Validation] ⏳ 步骤 {self._async_eval_step} 的异步 API 评估仍在进行中")
                        print(f"[Validation]   暂无可用的占位结果，本次 API 指标将缺失")
            
            # Step 3: Start async API evaluation for current step (if needed)
            if api_metrics:
                print(f"[Validation] 步骤 4b/4: 启动异步 API 指标计算 (后台执行): {', '.join(api_metrics)}")
                print(f"[Validation]   训练将继续进行，API 评估在后台执行")
                
                # Capture current step and data for async execution
                current_step = self.global_steps
                async_prompts = eval_prompts.copy()
                async_responses = eval_responses.copy()
                
                def async_api_eval():
                    """异步执行 API 评估的函数"""
                    try:
                        api_start_time = time.time()
                        api_results = evaluate_api_metrics(
                            prompts=async_prompts,
                            responses=async_responses,
                            metrics=api_metrics,
                            data_name=data_name,
                            api_url=api_url,
                            api_key=api_key,
                            judge_model=judge_model,
                            max_workers=500,  # Aligned with cw_eval.py
                        )
                        api_duration = time.time() - api_start_time
                        print(f"\n[Validation] ✓ 异步 API 指标计算完成 (步骤 {current_step}, 耗时: {api_duration:.2f}s)")
                        for metric_name, metric_result in api_results.items():
                            if "error" not in metric_result:
                                if isinstance(metric_result, dict):
                                    summary_result = {k: v for k, v in metric_result.items() if not isinstance(v, (list, np.ndarray)) or len(v) <= 10}
                                    if len(summary_result) < len(metric_result):
                                        summary_result["..."] = "truncated"
                                    print(f"[Validation]   {metric_name}: {summary_result}")
                        return api_results
                    except Exception as e:
                        print(f"[Validation] ✗ 异步 API 评估失败: {e}")
                        import traceback
                        traceback.print_exc()
                        return {}
                
                # Submit async task
                executor = ThreadPoolExecutor(max_workers=1)
                self._async_eval_future = executor.submit(async_api_eval)
                self._async_eval_step = current_step
                self._async_eval_data_name = data_name
                print(f"[Validation] ✓ 已提交异步 API 评估任务 (步骤 {current_step})")
                # Note: executor will be cleaned up when future completes or is garbage collected

        except Exception as e:
            print(f"[Validation] ✗ 评估过程失败: {e}")
            import traceback
            traceback.print_exc()

        print(f"[Validation] 处理验证指标...")
        
        # Process validation metrics (existing logic)
        # Note: sample_scores are placeholders, but reward_extra_infos_dict may have been populated
        # by the evaluation results if we extract them
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        # Add verbalized-sampling evaluation results to metric_dict
        # 我们在这里只添加 GPU 指标，API 指标由异步处理器上传
        for metric_name, metric_results in eval_results.items():
            if "error" in metric_results:
                continue
            
            # 如果是 GPU 指标，按原样记录
            if metric_name in ["diversity", "ngram"]:
                # Flatten nested dictionaries and add to metric_dict
                def flatten_dict(d, prefix=""):
                    items = []
                    for k, v in d.items():
                        new_key = f"{prefix}/{k}" if prefix else k
                        if isinstance(v, dict):
                            items.extend(flatten_dict(v, new_key))
                        else:
                            if isinstance(v, (int, float, bool, np.number, np.floating, np.integer)):
                                try:
                                    val = float(v) if not isinstance(v, bool) else v
                                    items.append((new_key, val))
                                except (ValueError, TypeError):
                                    pass
                    return items
                
                for key, value in flatten_dict(metric_results, f"val-aux/{data_name}/{metric_name}"):
                    metric_dict[key] = value
            # API 指标在这里不加入 metric_dict（已经在 fit 循环中异步上传了）
            # 这样做是为了避免 WandB 在同一步骤重复记录导致数据混乱
        
        # 【新增】为同步指标也添加 eval_step，确保所有验证指标都可以在同一坐标轴下对齐
        metric_dict[f"val-aux/{data_name}/eval_step"] = self.global_steps


        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        print(f"\n[Validation] ✓ 验证完成!")
        print(f"[Validation] 共计算了 {len(metric_dict)} 个指标")
        print(f"{'='*80}\n")
        
        return metric_dict
    
    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        logger = self.logger

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            # Only print first 20 keys and ensure values are concise
            metric_keys = list(val_metrics.keys())
            print(f"Initial validation metrics summary ({len(metric_keys)} total):")
            for k in metric_keys[:20]:
                val = val_metrics[k]
                if isinstance(val, (list, np.ndarray)) and len(val) > 5:
                    print(f"  {k}: {val[:5]}... (total {len(val)})")
                else:
                    print(f"  {k}: {val}")
            if len(metric_keys) > 20:
                print(f"  ... and {len(metric_keys) - 20} more metrics")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        print(f"[Training] Starting training loop: {self.config.trainer.total_epochs} epochs, {self.total_training_steps} total steps")
        
        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            print(f"[Training] Starting epoch {epoch + 1}/{self.config.trainer.total_epochs}")
            for batch_dict in self.train_dataloader:
                print(f"[Step {self.global_steps}] Starting training step...")
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )

                is_last_step = self.global_steps >= self.total_training_steps
                step_start_time = time.time()
                with marked_timer("step", timing_raw):
                    # generate a batch
                    gen_start = time.time()
                    print(f"[Step {self.global_steps}] ▶ Generating sequences...")
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)
                    gen_duration = time.time() - gen_start
                    print(f"[Step {self.global_steps}] ✓ Sequence generation completed ({gen_duration:.1f}s)")

                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    batch.batch["token_level_scores"]=torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
                    batch.batch["token_level_rewards"]=torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
                    batch.batch["advantages"]=torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
                    batch.batch["returns"]=torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
                    
                    # Skip reward computation during training as requested
                    # Initialize boxed_reward with zeros as a placeholder (same shape as response_mask to avoid broadcasting issues)
                    batch.batch["boxed_reward"] = torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
                    
                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_rollout_correction

                        apply_rollout_correction(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        logprob_start = time.time()
                        print(f"[Step {self.global_steps}] ▶ Computing log probabilities...")
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                            entropy_agg = agg_loss(
                                loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode
                            )
                            old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))
                        logprob_duration = time.time() - logprob_start
                        print(f"[Step {self.global_steps}] ✓ Log probabilities completed ({logprob_duration:.1f}s)")

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        # compute reference log_prob
                        ref_start = time.time()
                        print(f"[Step {self.global_steps}] ▶ Computing reference policy log probabilities...")
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)
                        ref_duration = time.time() - ref_start
                        print(f"[Step {self.global_steps}] ✓ Reference policy log probabilities completed ({ref_duration:.1f}s)")

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        actor_start = time.time()
                        print(f"[Step {self.global_steps}] ▶ Updating actor policy...")
                        with marked_timer("update_actor", timing_raw, color="red"):
                            rollout_config = self.config.actor_rollout_ref.rollout
                            batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
                            # TODO: Make "temperature" single source of truth from generation.
                            batch.meta_info["temperature"] = rollout_config.temperature
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)
                        actor_duration = time.time() - actor_start
                        print(f"[Step {self.global_steps}] ✓ Actor policy update completed ({actor_duration:.1f}s)")

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, {}, timing_raw, rollout_data_dir)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    print(f"[Step {self.global_steps}] Running validation...")
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)
                    print(f"[Step {self.global_steps}] Validation completed")

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    print(f"[Step {self.global_steps}] Saving checkpoint...")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()
                    print(f"[Step {self.global_steps}] Checkpoint saved")

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # Format step duration for display
                if steps_duration >= 60:
                    minutes = int(steps_duration // 60)
                    seconds = steps_duration % 60
                    duration_str = f"{minutes}m {seconds:.1f}s"
                else:
                    duration_str = f"{steps_duration:.1f}s"

                # 【核心改进】实时检查异步 API 评估任务是否完成
                if self._async_eval_future is not None and self._async_eval_future.done():
                    try:
                        async_api_results = self._async_eval_future.result()
                        async_step = self._async_eval_step
                        async_data_name = self._async_eval_data_name
                        
                        if async_api_results:
                            print(f"\n[Step {self.global_steps}] ✓ 检测到异步 API 评估完成 (来自步骤 {async_step})，正在记录...")
                            
                            # 转换为指标格式
                            async_metrics = {}
                            
                            def flatten_dict(d, prefix=""):
                                items = []
                                for k, v in d.items():
                                    new_key = f"{prefix}/{k}" if prefix else k
                                    if isinstance(v, dict):
                                        items.extend(flatten_dict(v, new_key))
                                    else:
                                        if isinstance(v, (int, float, bool, np.number, np.floating, np.integer)):
                                            try:
                                                val = float(v) if not isinstance(v, bool) else v
                                                items.append((new_key, val))
                                            except (ValueError, TypeError):
                                                pass
                                return items
                            
                            for metric_name, metric_results in async_api_results.items():
                                if "error" not in metric_results:
                                    # 恢复使用原本的 val-aux 前缀
                                    prefix = f"val-aux/{async_data_name}/{metric_name}"
                                    for key, value in flatten_dict(metric_results, prefix):
                                        async_metrics[key] = value
                            
                            # 【新增】记录该指标真正对应的步数，方便在 WandB 中作为自定义横轴
                            async_metrics[f"val-aux/{async_data_name}/eval_step"] = async_step
                            
                            # 记录到当前全局步骤，确保 WandB 立即更新曲线，使用原本的指标名称
                            if self.logger:
                                self.logger.log(data=async_metrics, step=self.global_steps)
                                print(f"[Step {self.global_steps}] ✓ 异步指标已上传至 WandB (评估对象: Step {async_step})")
                            
                            # 更新占位结果，以便下次验证使用最新的真实数据
                            self._async_eval_results = async_api_results.copy()
                        
                        # 标记任务已处理
                        self._async_eval_future = None
                    except Exception as e:
                        print(f"[Step {self.global_steps}] ✗ 处理异步 API 结果失败: {e}")
                        self._async_eval_future = None

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                total_step_duration = time.time() - step_start_time
                print(f"[Step {self.global_steps}] ═══ Step completed in {duration_str} ═══ Progress: {self.global_steps}/{self.total_training_steps}")
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    
                    # Wait for any pending async API evaluation to complete
                    if self._async_eval_future is not None:
                        print(f"\n[Training] 等待异步 API 评估任务完成...")
                        try:
                            final_api_results = self._async_eval_future.result(timeout=3600)  # Wait up to 1 hour
                            print(f"[Training] ✓ 异步 API 评估任务已完成")
                            if final_api_results:
                                print(f"[Training] 最终 API 评估结果:")
                                for metric_name, metric_result in final_api_results.items():
                                    if "error" not in metric_result:
                                        print(f"  {metric_name}: {metric_result}")
                        except Exception as e:
                            print(f"[Training] ✗ 等待异步 API 评估超时或失败: {e}")
                        self._async_eval_future = None
                    
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
