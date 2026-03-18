#!/usr/bin/env python3
"""
Creative Writing Evaluation Script
Evaluates joke, story, and poem generation tasks using verbalized-sampling evaluators.
"""

import random
import os
import argparse
import time
import json
import re
import sys
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# Add verbalized-sampling to path
sys.path.insert(0, "/cephfs/chenruishuo/verbalized-sampling")

# --- 1. 环境与本地模型准备 ---
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# 全局缓存本地模型
_LOCAL_MODEL_CACHE = {}

class LocalEmbeddingModel:
    """与 OpenAIEmbeddingModel 接口兼容的本地模型包装器"""
    def __init__(self, model_name: str):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("请安装 sentence-transformers: pip install sentence-transformers")
        
        if model_name not in _LOCAL_MODEL_CACHE:
            print(f"正在加载本地 embedding 模型: {model_name}...")
            _LOCAL_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
            print(f"✓ 模型加载完成")
        
        self.model = _LOCAL_MODEL_CACHE[model_name]
        self.model_name = model_name

    def get_embedding(self, text: str, **kwargs) -> Any:
        # 确保输入是字符串
        if not isinstance(text, str):
            text = str(text)
            
        # 计算 embedding，显式关闭进度条
        embedding = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        
        # 必须导入库中的类以保持完全兼容
        from verbalized_sampling.llms.embed import EmbeddingResponse
        return EmbeddingResponse(
            embedding=embedding.tolist() if hasattr(embedding, 'tolist') else embedding,
            cost=0.0
        )

# --- 2. 全局 Patch ---
def apply_global_patch():
    """直接修改 verbalized_sampling 内部函数，使其支持本地模型路径"""
    try:
        import verbalized_sampling.llms.embed as embed_module
        import verbalized_sampling.llms as llms_init
        from verbalized_sampling.analysis.evals.diversity import DiversityEvaluator
        
        # 1. 备份原始函数
        original_get_model_fn = embed_module.get_embedding_model
        
        def patched_get_embedding_model(model_name: str = "text-embedding-3-small", timeout: int = 128):
            # 逻辑：如果模型名包含 "/" 或以 "BAAI" 开头，或者是我们指定的本地模型名，视为本地模型
            if "/" in model_name or model_name.startswith("BAAI"):
                return LocalEmbeddingModel(model_name)
            return original_get_model_fn(model_name, timeout)

        # 2. 替换模块级别的入口
        embed_module.get_embedding_model = patched_get_embedding_model
        llms_init.get_embedding_model = patched_get_embedding_model
        
        # 3. 核心修复：直接修改 DiversityEvaluator 类内部引用的函数
        # 因为它可能已经通过 `from verbalized_sampling.llms import get_embedding_model` 导入了
        import verbalized_sampling.analysis.evals.diversity as diversity_mod
        diversity_mod.get_embedding_model = patched_get_embedding_model
        
        print("✓ 已全局 Patch embedding 模块（包含 DiversityEvaluator 内部引用）")
    except Exception as e:
        print(f"警告: Patch embedding 模块失败: {e}")
        import traceback
        traceback.print_exc()

# 执行 Patch
apply_global_patch()

from verbalized_sampling.analysis.evals import get_evaluator
from verbalized_sampling.methods import Method, ResponseParser
from verbalized_sampling.methods.prompt import CreativityPromptTemplate
from verbalized_sampling.methods.schema import get_schema
from openai import OpenAI
from typing import Optional

# Import utility functions for prompt formatting aligned with verbalized-sampling
import sys
sys.path.insert(0, "/cephfs/chenruishuo/PowerFlow/powerflow")
from utils_cw import get_system_prompt_for_task, format_prompt_with_system, extract_user_prompt_from_messages

from utils import set_seed, load_jsonl, save_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate creative writing tasks (joke, story, poem)")
    parser.add_argument("--data_name", type=str, required=True, choices=["joke", "story", "poem", "creative_writing"],
                        help="Task name: joke, story, poem, or creative_writing")
    parser.add_argument("--data_dir", default="/cephfs/chenruishuo/PowerFlow/datasets", type=str,
                        help="Directory containing parquet files")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-Math-1.5B", type=str,
                        help="Model path or HuggingFace model name")
    parser.add_argument("--output_dir", default="./results", type=str,
                        help="Output directory for results")
    parser.add_argument("--split", default="test", type=str, choices=["train", "test", "val"],
                        help="Data split to evaluate")
    parser.add_argument("--num_test_sample", default=-1, type=int,
                        help="Number of samples to evaluate (-1 for all)")
    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument("--start", default=0, type=int, help="Start index")
    parser.add_argument("--end", default=-1, type=int, help="End index (-1 for all)")
    parser.add_argument("--temperature", default=0.7, type=float, help="Sampling temperature")
    parser.add_argument("--n_sampling", default=5, type=int,
                        help="Number of responses per prompt (for diversity metrics)")
    parser.add_argument("--n_sampling_per_prompt", default=5, type=int,
                        help="Number of responses to generate per prompt using VS methods. -1 means use normal sampling, >0 means use VS methods")
    parser.add_argument("--vs_type", type=str, default=None, choices=[None, "std", "cot", "multi"],
                        help="VS sampling method type: None (normal sampling), 'std' (VS-Standard), 'cot' (VS-CoT), 'multi' (VS-Multi)")
    parser.add_argument("--top_p", default=1.0, type=float, help="Top-p sampling")
    parser.add_argument("--max_tokens_per_call", default=1024, type=int,
                        help="Maximum tokens per generation")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle data")
    parser.add_argument("--use_vllm", action="store_true", default=True,
                        help="Use vLLM for inference")
    parser.add_argument("--save_outputs", action="store_true", default=True,
                        help="Save generated outputs")
    parser.add_argument("--overwrite", default=False, type=lambda x: x.lower() == 'true', help="Overwrite existing results")
    parser.add_argument("--apply_chat_template", action="store_true", default=True,
                        help="Apply chat template to prompt")
    parser.add_argument("--is_base_model", action="store_true", default=False,
                        help="Whether the model is a base model (not instruction-tuned). For base models, use direct prompt format instead of chat template.")
    parser.add_argument("--device", type=str, default=None,
                        help="GPU device(s) to use, e.g., '0' or '0,1'")
    parser.add_argument("--metrics", type=str, default="diversity,ngram,joke_quality,creative_writing_v3",
                        help="Comma-separated list of metrics to compute")
    parser.add_argument("--pipeline_parallel_size", type=int, default=1,
                        help="Pipeline parallel size for vLLM")
    parser.add_argument("--api_url", type=str, default="http://10.210.22.11:30500/v1/chat/completions",
                        help="API endpoint URL for evaluators that need to call models")
    parser.add_argument("--api_key", type=str, default="",
                        help="API key for evaluators that need to call models")
    parser.add_argument("--judge_model", type=str, default="sqz-qwen3-235b",
                        help="Judge model for joke_quality, creative_writing_v3")
    parser.add_argument("--embed_model", type=str, default="BAAI/bge-small-en-v1.5",
                        help="Embedding model for diversity metric (supports local path or BAAI/bge-small-en-v1.5)")
    parser.add_argument("--stage", type=str, default="1,2",
                        help="Stages to execute: '1' (generation+GPU metrics), '2' (API metrics), or '1,2' (both). Default: '1,2'")
    args = parser.parse_args()
    args.top_p = 1 if args.temperature == 0 else args.top_p
    
    # Validate vs_type and n_sampling_per_prompt
    if args.vs_type is not None:
        if args.n_sampling_per_prompt <= 0:
            raise ValueError(f"--vs_type is set to '{args.vs_type}', but --n_sampling_per_prompt must be > 0 (got {args.n_sampling_per_prompt})")
    elif args.n_sampling_per_prompt > 0:
        # If n_sampling_per_prompt is set but vs_type is None, default to "std" for backward compatibility
        print(f"警告: --n_sampling_per_prompt={args.n_sampling_per_prompt} 已设置，但 --vs_type 未指定。于是令args.n_sampling_per_prompt=0")
        args.n_sampling_per_prompt = 0
    
    # Parse stage argument
    stage_str = args.stage.replace(" ", "")
    if "," in stage_str:
        args.stages = [int(s) for s in stage_str.split(",") if s.isdigit()]
    else:
        # Support formats like "12" or "1,2"
        args.stages = [int(s) for s in stage_str if s.isdigit()]
    
    if not args.stages or not all(s in [1, 2] for s in args.stages):
        raise ValueError(f"Invalid --stage argument: {args.stage}. Must be '1', '2', or '1,2'")
    
    args.run_stage1 = 1 in args.stages
    args.run_stage2 = 2 in args.stages
    
    return args


def load_cw_data(data_name: str, data_dir: str, split: str = "test") -> List[Dict[str, Any]]:
    """
    Load creative writing data from parquet file.
    
    Args:
        data_name: Task name (joke, story, poem, or creative_writing)
        data_dir: Directory containing parquet files
        split: Data split (train/test/val)
    
    Returns:
        List of examples with prompts
    """
    # Map data_name to file name
    file_mapping = {
        "joke": "joke.parquet",
        "story": "story.parquet",
        "poem": "poem.parquet",
        "creative_writing": "creative_writing.parquet",
    }
    
    if data_name not in file_mapping:
        raise ValueError(f"Unknown data_name: {data_name}")
    
    parquet_file = os.path.join(data_dir, file_mapping[data_name])
    if not os.path.exists(parquet_file):
        raise FileNotFoundError(f"Data file not found: {parquet_file}")
    
    # Load parquet file
    df = pd.read_parquet(parquet_file)
    
    # Filter by split if available
    if "extra_info" in df.columns:
        if split != "train":  # Default is train, filter for test/val
            df = df[df["extra_info"].apply(lambda x: x.get("split", "train") == split)]
    
    examples = []
    for idx, row in df.iterrows():
        # Extract user prompt from extra_info if available
        # Priority: original_prompt > prompt > extract from prompt column
        extra_info = row.get("extra_info", {})
        prompt_text = ""
        
        if isinstance(extra_info, dict):
            # 优先使用 original_prompt（新创建的数据集使用此字段）
            if "original_prompt" in extra_info and extra_info["original_prompt"]:
                prompt_text = extra_info["original_prompt"]
            # 其次使用 prompt（旧的对齐脚本使用此字段）
            elif "prompt" in extra_info and extra_info["prompt"]:
                prompt_text = extra_info["prompt"]
        
        # 如果 extra_info 中没有找到，从 prompt 列提取
        if not prompt_text:
            prompt_messages = row["prompt"]
            
            # Handle numpy array
            if hasattr(prompt_messages, 'item'):
                prompt_messages = prompt_messages.item()
            
            # Handle list/array of messages
            if isinstance(prompt_messages, (list, tuple, np.ndarray)) and len(prompt_messages) > 0:
                # Convert numpy array to list if needed
                if isinstance(prompt_messages, np.ndarray):
                    prompt_messages = prompt_messages.tolist()
                
                # If it's our new format, the second message is the user prompt
                if len(prompt_messages) >= 2 and isinstance(prompt_messages[1], dict) and prompt_messages[1].get("role") == "user":
                    prompt_text = prompt_messages[1].get("content", "")
                else:
                    # Fallback to the first user message found
                    for msg in prompt_messages:
                        if isinstance(msg, dict) and msg.get("role") == "user":
                            prompt_text = msg.get("content", "")
                            break
            elif isinstance(prompt_messages, dict):
                # Direct dict format
                prompt_text = prompt_messages.get("content", "")
            else:
                prompt_text = str(prompt_messages)
        
        # Extract index from extra_info
        if isinstance(extra_info, dict):
            example_idx = int(extra_info.get("index", idx))
        else:
            example_idx = idx
        
        example = {
            "idx": example_idx,
            "prompt": prompt_text.strip(),
            "data_source": row.get("data_source", data_name),
        }
        examples.append(example)
    
    return examples


def prepare_data(data_name: str, args):
    """Prepare data for evaluation."""
    examples = load_cw_data(data_name, args.data_dir, args.split)
    
    # Sample if needed
    if args.num_test_sample > 0:
        examples = examples[:args.num_test_sample]
    
    # Shuffle if requested
    if args.shuffle:
        random.seed(datetime.now().timestamp())
        random.shuffle(examples)
    
    # Select start and end
    examples = examples[args.start : len(examples) if args.end == -1 else args.end]
    
    # Get output file name
    dt_string = datetime.now().strftime("%m-%d_%H-%M")
    model_name = "/".join(args.model_name_or_path.split("/")[-2:])
    out_file_prefix = f"{args.split}_{args.num_test_sample}_seed{args.seed}_t{args.temperature}_n{args.n_sampling}"
    output_dir = args.output_dir
    out_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.jsonl"
    stage1_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.stage1.jsonl"
    os.makedirs(f"{output_dir}/{data_name}", exist_ok=True)
    
    # Load processed samples if not overwriting
    processed_samples = []
    if not args.overwrite and os.path.exists(out_file):
        processed_samples = list(load_jsonl(out_file))
        processed_idxs = {sample["idx"] for sample in processed_samples}
        examples = [ex for ex in examples if ex["idx"] not in processed_idxs]
    
    return examples, processed_samples, out_file, stage1_file


def setup_model(args):
    """Setup model and tokenizer."""
    # Set CUDA_VISIBLE_DEVICES if device is specified
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
        print(f"Using GPU device(s): {args.device}")
    
    available_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    
    if args.use_vllm:
        llm = LLM(
            model=args.model_name_or_path,
            tensor_parallel_size=len(available_gpus) // args.pipeline_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            gpu_memory_utilization=0.6,
            trust_remote_code=True,
        )
        tokenizer = None
        if args.apply_chat_template:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_name_or_path, trust_remote_code=True
            )
    else:
        raise NotImplementedError("Non-vLLM inference not implemented for creative writing tasks")
    
    return llm, tokenizer


def generate_responses_vs_cot(llm, tokenizer, prompts: List[str], args) -> List[List[str]]:
    """
    Generate responses using VS-CoT method from verbalized-sampling.
    
    Args:
        llm: vLLM LLM instance
        tokenizer: Tokenizer instance
        prompts: List of prompt strings (one per example)
        args: Arguments object
    
    Returns:
        List of lists of response strings. Each inner list contains n_sampling responses.
    """
    # Ensure all prompts are strings
    cleaned_prompts = [str(p).strip() for p in prompts]
    
    # Get VS-CoT prompt template
    # Each system prompt requires generating n_sampling_per_prompt responses per call
    base_template = CreativityPromptTemplate()
    cot_prompt = base_template.get_vs_cot_prompt(
        num_samplings=args.n_sampling_per_prompt,
        target_words=200,
        task_name=args.data_name
    )
    format_prompt = base_template.get_format_prompt(
        method="vs_cot",
        num_samplings=args.n_sampling_per_prompt,
        probability_definition="explicit",
        probability_tuning=-1,
    )
    
    # Combine VS-CoT system prompt
    vs_system_prompt = f"{cot_prompt}\n{format_prompt}"
    
    # Format prompts with VS-CoT system message
    prompt_messages_list = []
    for p in cleaned_prompts:
        messages = [
            {"role": "system", "content": vs_system_prompt},
            {"role": "user", "content": p}
        ]
        prompt_messages_list.append(messages)
    
    # Apply chat template if needed
    if args.apply_chat_template and tokenizer is not None:
        formatted_prompts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            for messages in prompt_messages_list
        ]
    else:
        # For non-chat models, combine system and user prompt
        formatted_prompts = []
        for messages in prompt_messages_list:
            system_content = messages[0]["content"]
            user_content = messages[1]["content"]
            formatted_prompts.append(f"{system_content}\n\n{user_content}")
    
    # 显示第一个示例的输入输出（完整显示）
    if len(cleaned_prompts) > 0:
        print(f"\n{'='*80}")
        print(f"【VS-CoT 生成示例】模型: {args.model_name_or_path}")
        print(f"{'='*80}")
        first_messages = prompt_messages_list[0]
        print(f"VS-CoT System Prompt:")
        print(f"{first_messages[0]['content']}")
        print(f"\n原始 User Prompt: {first_messages[1]['content']}")
        
        if args.apply_chat_template and tokenizer is not None:
            print(f"\n应用 Chat Template 后的完整输入:")
            print(f"{formatted_prompts[0]}")
        else:
            print(f"\n完整输入（无 Chat Template）:")
            print(f"{formatted_prompts[0]}")
        print(f"{'='*80}\n")
    
    # Generate using vLLM
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    stop_token_ids = (
        [151645, 151643] if "qwen2" in args.model_name_or_path.lower() else None
    )
    
    outputs = llm.generate(
        formatted_prompts,
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens_per_call,
            n=1,
            stop=stop_words,
            stop_token_ids=stop_token_ids,
        ),
    )
    
    # Sort by request_id and extract text
    outputs = sorted(outputs, key=lambda x: int(x.request_id))
    raw_responses = [output.outputs[0].text for output in outputs]
    
    # Parse VS-CoT responses with flexible parsing and accumulation logic
    # 为每个prompt累积回答，直到达到n_sampling_per_prompt个
    all_responses = []
    max_retries_per_call = 3  # 每次调用的最大重试次数
    max_total_calls = 10  # 每个prompt的最大调用次数（防止无限循环）
    
    def flexible_parse_response(raw_response: str) -> List[str]:
        """
        灵活解析VS-CoT响应，尝试多种格式。
        
        Returns:
            解析出的文本列表（可能为空）
        """
        response_texts = []
        
        # 方法1: 使用ResponseParser（标准方法）
        try:
            from verbalized_sampling.methods.factory import Method
            parsed_responses = ResponseParser.parse_response(Method.VS_COT, raw_response)
            for resp in parsed_responses:
                if isinstance(resp, dict):
                    text = resp.get("text", "")
                    if text and text.strip():
                        response_texts.append(text.strip())
                elif isinstance(resp, str) and resp.strip():
                    response_texts.append(resp.strip())
        except Exception:
            pass
        
        # 方法2: 如果标准解析失败，尝试直接解析JSON（与VS-Standard相同的逻辑）
        if not response_texts:
            try:
                cleaned_response = raw_response.strip()
                
                # 移除markdown代码块
                if "```json" in cleaned_response:
                    start = cleaned_response.find("```json") + 7
                    end = cleaned_response.find("```", start)
                    if end != -1:
                        cleaned_response = cleaned_response[start:end].strip()
                elif "```" in cleaned_response:
                    start = cleaned_response.find("```") + 3
                    end = cleaned_response.rfind("```")
                    if end != -1 and end > start:
                        cleaned_response = cleaned_response[start:end].strip()
                
                # 尝试找到JSON数组或对象
                array_start = cleaned_response.find('[')
                array_end = cleaned_response.rfind(']')
                if array_start != -1 and array_end != -1 and array_end > array_start:
                    json_content = cleaned_response[array_start:array_end + 1]
                    json_content = re.sub(r',\s*}', '}', json_content)
                    json_content = re.sub(r',\s*]', ']', json_content)
                    parsed = json.loads(json_content)
                    
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict):
                                text = item.get("text") or item.get("response", "")
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
                            elif isinstance(item, str) and item.strip():
                                response_texts.append(item.strip())
                    elif isinstance(parsed, dict):
                        if "responses" in parsed:
                            for item in parsed["responses"]:
                                if isinstance(item, dict):
                                    text = item.get("text") or item.get("response", "")
                                    if text and text.strip():
                                        response_texts.append(str(text).strip())
                                elif isinstance(item, str) and item.strip():
                                    response_texts.append(item.strip())
                
                # 如果数组解析失败，尝试对象 {...}
                if not response_texts:
                    obj_start = cleaned_response.find('{')
                    obj_end = cleaned_response.rfind('}')
                    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
                        json_content = cleaned_response[obj_start:obj_end + 1]
                        json_content = re.sub(r',\s*}', '}', json_content)
                        json_content = re.sub(r',\s*]', ']', json_content)
                        parsed = json.loads(json_content)
                        
                        if isinstance(parsed, dict):
                            if "responses" in parsed:
                                for item in parsed["responses"]:
                                    if isinstance(item, dict):
                                        text = item.get("text") or item.get("response", "")
                                        if text and text.strip():
                                            response_texts.append(str(text).strip())
                                    elif isinstance(item, str) and item.strip():
                                        response_texts.append(item.strip())
                            elif "text" in parsed:
                                text = parsed["text"]
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
                            elif "response" in parsed:
                                text = parsed["response"]
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
            except Exception:
                pass
        
        # 方法3: 如果JSON解析都失败，尝试提取任何看起来像文本的内容
        if not response_texts:
            text_matches = re.findall(r'"text"\s*:\s*"([^"]+)"', raw_response)
            if text_matches:
                response_texts.extend([t.strip() for t in text_matches if t.strip()])
            
            if not response_texts:
                response_matches = re.findall(r'"response"\s*:\s*"([^"]+)"', raw_response)
                if response_matches:
                    response_texts.extend([t.strip() for t in response_matches if t.strip()])
        
        return response_texts
    
    # 为每个prompt累积回答，直到达到n_sampling个（每次调用生成n_sampling_per_prompt个）
    for prompt_idx in range(len(prompts)):
        accumulated_responses = []
        call_count = 0
        current_raw_response = raw_responses[prompt_idx] if prompt_idx < len(raw_responses) else ""
        
        # 累积回答直到达到n_sampling个（每次调用生成n_sampling_per_prompt个）
        while len(accumulated_responses) < args.n_sampling and call_count < max_total_calls:
            retry_count = 0
            parsed_this_call = False
            
            while retry_count < max_retries_per_call and not parsed_this_call:
                try:
                    parsed_texts = flexible_parse_response(current_raw_response)
                    
                    if parsed_texts:
                        accumulated_responses.extend(parsed_texts)
                        parsed_this_call = True
                        print(f"✓ Prompt {prompt_idx + 1}: 成功解析出 {len(parsed_texts)} 个回答，当前累积 {len(accumulated_responses)}/{args.n_sampling} 个")
                    else:
                        if retry_count < max_retries_per_call - 1:
                            print(f"警告: Prompt {prompt_idx + 1} 解析失败 (尝试 {retry_count + 1}/{max_retries_per_call})，尝试重新生成...")
                            print(f"原始响应长度: {len(current_raw_response)} 字符")
                            print(f"完整的原始响应:")
                            print(f"{'='*80}")
                            print(f"{current_raw_response}")
                            print(f"{'='*80}")
                            
                            single_prompt = formatted_prompts[prompt_idx]
                            retry_outputs = llm.generate(
                                [single_prompt],
                                SamplingParams(
                                    temperature=args.temperature,
                                    top_p=args.top_p,
                                    max_tokens=args.max_tokens_per_call,
                                    n=1,
                                    stop=stop_words,
                                    stop_token_ids=stop_token_ids,
                                ),
                            )
                            current_raw_response = retry_outputs[0].outputs[0].text
                            retry_count += 1
                        else:
                            print(f"警告: Prompt {prompt_idx + 1} 解析失败，已达到单次调用最大重试次数")
                            print(f"原始响应长度: {len(current_raw_response)} 字符")
                            print(f"完整的原始响应:")
                            print(f"{'='*80}")
                            print(f"{current_raw_response}")
                            print(f"{'='*80}")
                            retry_count += 1
                            break
                except Exception as e:
                    retry_count += 1
                    if retry_count < max_retries_per_call:
                        print(f"警告: Prompt {prompt_idx + 1} 解析异常 (尝试 {retry_count}/{max_retries_per_call}): {e}")
                        print(f"原始响应长度: {len(current_raw_response)} 字符")
                        print(f"完整的原始响应:")
                        print(f"{'='*80}")
                        print(f"{current_raw_response}")
                        print(f"{'='*80}")
                        try:
                            single_prompt = formatted_prompts[prompt_idx]
                            retry_outputs = llm.generate(
                                [single_prompt],
                                SamplingParams(
                                    temperature=args.temperature,
                                    top_p=args.top_p,
                                    max_tokens=args.max_tokens_per_call,
                                    n=1,
                                    stop=stop_words,
                                    stop_token_ids=stop_token_ids,
                                ),
                            )
                            current_raw_response = retry_outputs[0].outputs[0].text
                        except Exception as retry_e:
                            print(f"重新生成失败: {retry_e}")
                            break
            
            # 只要还需要更多回答，就进行下一次调用生成新内容
            if len(accumulated_responses) < args.n_sampling:
                call_count += 1
                if call_count < max_total_calls:
                    print(f"提示: Prompt {prompt_idx + 1} 当前累积 {len(accumulated_responses)}/{args.n_sampling} 个回答，进行第 {call_count + 1} 次调用...")
                    try:
                        single_prompt = formatted_prompts[prompt_idx]
                        new_outputs = llm.generate(
                            [single_prompt],
                            SamplingParams(
                                temperature=args.temperature,
                                top_p=args.top_p,
                                max_tokens=args.max_tokens_per_call,
                                n=1,
                                stop=stop_words,
                                stop_token_ids=stop_token_ids,
                            ),
                        )
                        current_raw_response = new_outputs[0].outputs[0].text
                    except Exception as call_e:
                        print(f"额外调用失败: {call_e}")
                        break
                else:
                    print(f"警告: Prompt {prompt_idx + 1} 已达到最大调用次数 ({max_total_calls})，停止累积")
                    break
        
        # 截取到n_sampling个
        final_responses = accumulated_responses[:args.n_sampling]
        
        # 如果还不够，用最后一个回答填充（如果有的话）
        if final_responses:
            while len(final_responses) < args.n_sampling:
                final_responses.append(final_responses[-1])
        else:
            print(f"警告: Prompt {prompt_idx + 1} 未能解析出任何回答，使用原始响应作为fallback")
            final_responses = [current_raw_response] * args.n_sampling
        
        all_responses.append(final_responses)
        print(f"✓ Prompt {prompt_idx + 1}: 最终获得 {len(final_responses)} 个回答\n")
        
        # 如果是第一个 Prompt，立即显示解析后的响应示例
        if prompt_idx == 0 and len(final_responses) > 0:
            print(f"{'='*80}")
            print(f"【VS-CoT 第一个 Prompt 解析后的响应示例】")
            print(f"{'='*80}")
            print(f"生成并解析了 {len(final_responses)} 个响应:")
            for i, resp in enumerate(final_responses):
                print(f"\n响应 {i+1}:")
                print(f"{resp}")
            print(f"{'='*80}\n")

    return all_responses


def generate_responses_vs_multi(llm, tokenizer, prompts: List[str], args) -> List[List[str]]:
    """
    Generate responses using VS-Multi method from verbalized-sampling (multi-turn conversation).
    
    Args:
        llm: vLLM LLM instance
        tokenizer: Tokenizer instance
        prompts: List of prompt strings (one per example)
        args: Arguments object
    
    Returns:
        List of lists of response strings. Each inner list contains n_sampling responses.
    """
    # Ensure all prompts are strings
    cleaned_prompts = [str(p).strip() for p in prompts]
    
    # Get VS-Multi prompt template
    base_template = CreativityPromptTemplate()
    
    # VS-Multi 参数说明（与 verbalized-sampling 库对齐）：
    # - num_samplings（总采样数）: args.n_sampling，告诉模型总共需要生成多少个响应
    # - num_samples_per_prompt（每轮采样数）: args.n_sampling_per_prompt，每轮实际生成的数量
    
    # 第一轮的prompt
    multi_turn_prompt = base_template.get_vs_multi_turn_prompt(
        num_samplings=args.n_sampling,  # 总的目标采样数
        num_samples_per_prompt=args.n_sampling_per_prompt,  # 每轮生成的数量
        target_words=200,
        task_name=args.data_name
    )
    format_prompt = base_template.get_format_prompt(
        method="vs_multi",
        num_samplings=args.n_sampling_per_prompt,  # format 指定每轮生成的数量
        probability_definition="explicit",
        probability_tuning=-1,
    )
    
    # Combine VS-Multi system prompt for first turn
    vs_system_prompt_first = f"{multi_turn_prompt}\n{format_prompt}"
    
    # 后续轮次的continue prompt
    continue_prompt_template = base_template.get_continue_prompt(
        num_samplings=args.n_sampling_per_prompt,  # 每轮生成的数量
        target_words=200
    )
    format_prompt_continue = base_template.get_format_prompt(
        method="vs_multi",
        num_samplings=args.n_sampling_per_prompt,  # format 指定每轮生成的数量
        probability_definition="explicit",
        probability_tuning=-1,
    )
    vs_system_prompt_continue = f"{continue_prompt_template}\n{format_prompt_continue}"
    
    # 显示第一个示例的输入
    if len(cleaned_prompts) > 0:
        print(f"\n{'='*80}")
        print(f"【VS-Multi 生成示例】模型: {args.model_name_or_path}")
        print(f"{'='*80}")
        print(f"VS-Multi 第一轮 System Prompt:")
        print(f"{vs_system_prompt_first}")
        print(f"\n原始 User Prompt: {cleaned_prompts[0]}")
        print(f"{'='*80}\n")
    
    # Generate using vLLM with multi-turn conversation
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    stop_token_ids = (
        [151645, 151643] if "qwen2" in args.model_name_or_path.lower() else None
    )
    
    all_responses = []
    max_retries_per_call = 3
    max_total_turns = 10  # 最大轮次数
    
    def flexible_parse_response(raw_response: str) -> List[str]:
        """灵活解析VS-Multi响应（与VS-Standard相同的逻辑）"""
        response_texts = []
        
        # 方法1: 使用ResponseParser
        try:
            from verbalized_sampling.methods.factory import Method
            parsed_responses = ResponseParser.parse_response(Method.VS_MULTI, raw_response)
            for resp in parsed_responses:
                if isinstance(resp, dict):
                    text = resp.get("text", "")
                    if text and text.strip():
                        response_texts.append(text.strip())
                elif isinstance(resp, str) and resp.strip():
                    response_texts.append(resp.strip())
        except Exception:
            pass
        
        # 方法2: 直接解析JSON（与VS-Standard相同的逻辑）
        if not response_texts:
            try:
                cleaned_response = raw_response.strip()
                
                if "```json" in cleaned_response:
                    start = cleaned_response.find("```json") + 7
                    end = cleaned_response.find("```", start)
                    if end != -1:
                        cleaned_response = cleaned_response[start:end].strip()
                elif "```" in cleaned_response:
                    start = cleaned_response.find("```") + 3
                    end = cleaned_response.rfind("```")
                    if end != -1 and end > start:
                        cleaned_response = cleaned_response[start:end].strip()
                
                array_start = cleaned_response.find('[')
                array_end = cleaned_response.rfind(']')
                if array_start != -1 and array_end != -1 and array_end > array_start:
                    json_content = cleaned_response[array_start:array_end + 1]
                    json_content = re.sub(r',\s*}', '}', json_content)
                    json_content = re.sub(r',\s*]', ']', json_content)
                    parsed = json.loads(json_content)
                    
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict):
                                text = item.get("text") or item.get("response", "")
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
                            elif isinstance(item, str) and item.strip():
                                response_texts.append(item.strip())
                    elif isinstance(parsed, dict):
                        if "responses" in parsed:
                            for item in parsed["responses"]:
                                if isinstance(item, dict):
                                    text = item.get("text") or item.get("response", "")
                                    if text and text.strip():
                                        response_texts.append(str(text).strip())
                                elif isinstance(item, str) and item.strip():
                                    response_texts.append(item.strip())
                
                if not response_texts:
                    obj_start = cleaned_response.find('{')
                    obj_end = cleaned_response.rfind('}')
                    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
                        json_content = cleaned_response[obj_start:obj_end + 1]
                        json_content = re.sub(r',\s*}', '}', json_content)
                        json_content = re.sub(r',\s*]', ']', json_content)
                        parsed = json.loads(json_content)
                        
                        if isinstance(parsed, dict):
                            if "responses" in parsed:
                                for item in parsed["responses"]:
                                    if isinstance(item, dict):
                                        text = item.get("text") or item.get("response", "")
                                        if text and text.strip():
                                            response_texts.append(str(text).strip())
                                    elif isinstance(item, str) and item.strip():
                                        response_texts.append(item.strip())
                            elif "text" in parsed:
                                text = parsed["text"]
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
                            elif "response" in parsed:
                                text = parsed["response"]
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
            except Exception:
                pass
        
        # 方法3: 正则提取
        if not response_texts:
            text_matches = re.findall(r'"text"\s*:\s*"([^"]+)"', raw_response)
            if text_matches:
                response_texts.extend([t.strip() for t in text_matches if t.strip()])
            
            if not response_texts:
                response_matches = re.findall(r'"response"\s*:\s*"([^"]+)"', raw_response)
                if response_matches:
                    response_texts.extend([t.strip() for t in response_matches if t.strip()])
        
        return response_texts
    
    # 为每个prompt进行多轮对话
    for prompt_idx in range(len(prompts)):
        accumulated_responses = []
        chat_history_messages = []  # 存储对话历史消息列表
        turn_count = 0
        
        # 构建第一轮的消息
        first_turn_messages = [
            {"role": "system", "content": vs_system_prompt_first},
            {"role": "user", "content": cleaned_prompts[prompt_idx]}
        ]
        chat_history_messages = first_turn_messages.copy()
        
        if args.apply_chat_template and tokenizer is not None:
            chat_history_str = tokenizer.apply_chat_template(
                chat_history_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            system_content = chat_history_messages[0]["content"]
            user_content = chat_history_messages[1]["content"]
            chat_history_str = f"{system_content}\n\n{user_content}"
        
        # 多轮对话直到达到n_sampling个响应（每轮生成n_sampling_per_prompt个）
        while len(accumulated_responses) < args.n_sampling and turn_count < max_total_turns:
            turn_count += 1
            retry_count = 0
            parsed_this_turn = False
            current_raw_response = ""
            
            # 【展示每一轮的 Prompt】仅对第一个 prompt 显示
            if prompt_idx == 0:
                print(f"\n{'='*80}")
                print(f"【VS-Multi 第 {turn_count} 轮 Prompt】")
                print(f"{'='*80}")
                if turn_count == 1:
                    print(f"[第一轮] System Prompt:")
                    print(f"{vs_system_prompt_first}")
                    print(f"\n[第一轮] User Prompt:")
                    print(f"{cleaned_prompts[prompt_idx]}")
                else:
                    print(f"[第 {turn_count} 轮] Continue Prompt (作为 User 消息):")
                    print(f"{vs_system_prompt_continue}")
                    print(f"\n[第 {turn_count} 轮] 完整对话历史（messages 格式）:")
                    for i, msg in enumerate(chat_history_messages):
                        print(f"  Message {i+1} ({msg['role']}):")
                        # 截断过长的内容以便阅读
                        content = msg['content']
                        if len(content) > 200:
                            print(f"    {content[:200]}... [truncated, total {len(content)} chars]")
                        else:
                            print(f"    {content}")
                    if args.apply_chat_template and tokenizer is not None:
                        print(f"\n[第 {turn_count} 轮] 应用 chat template 后的完整 prompt:")
                        print(f"{chat_history_str}")
                print(f"{'='*80}\n")
            
            while retry_count < max_retries_per_call and not parsed_this_turn:
                try:
                    # 生成响应
                    outputs = llm.generate(
                        [chat_history_str],
                        SamplingParams(
                            temperature=args.temperature,
                            top_p=args.top_p,
                            max_tokens=args.max_tokens_per_call,
                            n=1,
                            stop=stop_words,
                            stop_token_ids=stop_token_ids,
                        ),
                    )
                    
                    if len(outputs) > 0:
                        current_raw_response = outputs[0].outputs[0].text
                        
                        # 解析响应
                        parsed_texts = flexible_parse_response(current_raw_response)
                        
                        if parsed_texts:
                            accumulated_responses.extend(parsed_texts)
                            parsed_this_turn = True
                            print(f"✓ Prompt {prompt_idx + 1} 第 {turn_count} 轮: 成功解析出 {len(parsed_texts)} 个回答，当前累积 {len(accumulated_responses)}/{args.n_sampling} 个")
                            
                            # 【展示第一个 prompt 第一轮的解析结果】
                            if prompt_idx == 0 and turn_count == 1:
                                print(f"\n{'='*80}")
                                print(f"【VS-Multi 第一轮解析结果示例】")
                                print(f"{'='*80}")
                                print(f"原始模型响应（前 500 字符）:")
                                print(f"{current_raw_response[:500]}..." if len(current_raw_response) > 500 else current_raw_response)
                                print(f"\n解析出的回答数量: {len(parsed_texts)}")
                                for i, text in enumerate(parsed_texts[:3]):  # 最多显示前3个
                                    print(f"\n回答 {i+1}:")
                                    print(f"{text[:200]}..." if len(text) > 200 else text)
                                if len(parsed_texts) > 3:
                                    print(f"\n... 还有 {len(parsed_texts) - 3} 个回答未显示")
                                print(f"{'='*80}\n")
                            
                            # 更新对话历史（用于下一轮）
                            # 添加assistant响应到历史
                            chat_history_messages.append({"role": "assistant", "content": current_raw_response})
                            
                            # 如果不是最后一轮，添加continue prompt
                            if len(accumulated_responses) < args.n_sampling:
                                # 对于后续轮次，将 continue prompt 作为 user 消息添加，以维持 User-Assistant 交替
                                chat_history_messages.append({"role": "user", "content": vs_system_prompt_continue})
                                
                                if args.apply_chat_template and tokenizer is not None:
                                    chat_history_str = tokenizer.apply_chat_template(
                                        chat_history_messages,
                                        tokenize=False,
                                        add_generation_prompt=True,
                                    )
                                else:
                                    # 非chat template模式：简单拼接
                                    parts = []
                                    for msg in chat_history_messages:
                                        parts.append(f"{msg['role'].upper()}: {msg['content']}")
                                    chat_history_str = "\n\n".join(parts)
                            else:
                                # 最后一轮，不需要更新chat_history_str
                                pass
                        else:
                            # 解析失败，重试
                            if retry_count < max_retries_per_call - 1:
                                print(f"警告: Prompt {prompt_idx + 1} 第 {turn_count} 轮解析失败 (尝试 {retry_count + 1}/{max_retries_per_call})，尝试重新生成...")
                                retry_count += 1
                            else:
                                print(f"警告: Prompt {prompt_idx + 1} 第 {turn_count} 轮解析失败，已达到单次调用最大重试次数")
                                print(f"原始响应长度: {len(current_raw_response)} 字符")
                                print(f"完整的原始响应:")
                                print(f"{'='*80}")
                                print(f"{current_raw_response}")
                                print(f"{'='*80}")
                                retry_count += 1
                                break
                    else:
                        print(f"警告: Prompt {prompt_idx + 1} 第 {turn_count} 轮生成失败，无输出")
                        retry_count += 1
                        break
                        
                except Exception as e:
                    retry_count += 1
                    if retry_count < max_retries_per_call:
                        print(f"警告: Prompt {prompt_idx + 1} 第 {turn_count} 轮生成异常 (尝试 {retry_count}/{max_retries_per_call}): {e}")
                    else:
                        print(f"警告: Prompt {prompt_idx + 1} 第 {turn_count} 轮生成异常，已达到最大重试次数")
                        break
            
            # 如果这一轮没有解析出任何内容，且还需要更多回答，进入下一轮
            if not parsed_this_turn and len(accumulated_responses) < args.n_sampling:
                if turn_count < max_total_turns:
                    print(f"提示: Prompt {prompt_idx + 1} 当前累积 {len(accumulated_responses)}/{args.n_sampling} 个回答，进入第 {turn_count + 1} 轮...")
                    # 更新对话历史以继续下一轮（即使解析失败，也添加响应到历史并请求重新生成）
                    if current_raw_response:
                        chat_history_messages.append({"role": "assistant", "content": current_raw_response})
                    
                    chat_history_messages.append({"role": "user", "content": vs_system_prompt_continue})
                    
                    if args.apply_chat_template and tokenizer is not None:
                        chat_history_str = tokenizer.apply_chat_template(
                            chat_history_messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    else:
                        parts = []
                        for msg in chat_history_messages:
                            parts.append(f"{msg['role'].upper()}: {msg['content']}")
                        chat_history_str = "\n\n".join(parts)
                else:
                    print(f"警告: Prompt {prompt_idx + 1} 已达到最大轮次数 ({max_total_turns})，停止累积")
                    break
        
        # 截取到n_sampling个
        final_responses = accumulated_responses[:args.n_sampling]
        
        # 如果还不够，用最后一个回答填充（如果有的话）
        if final_responses:
            while len(final_responses) < args.n_sampling:
                final_responses.append(final_responses[-1])
        else:
            print(f"警告: Prompt {prompt_idx + 1} 未能解析出任何回答，使用原始响应作为fallback")
            final_responses = [current_raw_response] * args.n_sampling if current_raw_response else [""] * args.n_sampling
        
        all_responses.append(final_responses)
        print(f"✓ Prompt {prompt_idx + 1}: 最终获得 {len(final_responses)} 个回答（共 {turn_count} 轮）\n")
        
        # 如果是第一个 Prompt，立即显示解析后的响应示例
        if prompt_idx == 0 and len(final_responses) > 0:
            print(f"{'='*80}")
            print(f"【VS-Multi 第一个 Prompt 解析后的响应示例】")
            print(f"{'='*80}")
            print(f"生成并解析了 {len(final_responses)} 个响应:")
            for i, resp in enumerate(final_responses):
                print(f"\n响应 {i+1}:")
                print(f"{resp}")
            print(f"{'='*80}\n")
    
    return all_responses


def generate_responses_vs_standard(llm, tokenizer, prompts: List[str], args) -> List[List[str]]:
    """
    Generate responses using VS-Standard method from verbalized-sampling.
    
    Each system prompt requires generating n_sampling_per_prompt responses per call.
    For each prompt, accumulate responses until reaching n_sampling total responses.
    
    Args:
        llm: vLLM LLM instance
        tokenizer: Tokenizer instance
        prompts: List of prompt strings (one per example)
        args: Arguments object
    
    Returns:
        List of lists of response strings. Each inner list contains n_sampling responses.
    """
    # Ensure all prompts are strings
    cleaned_prompts = [str(p).strip() for p in prompts]
    
    # Get VS-Standard prompt template
    base_template = CreativityPromptTemplate()
    standard_prompt = base_template.get_standard_prompt(
        num_samplings=args.n_sampling_per_prompt,
        target_words=200,
        task_name=args.data_name
    )
    format_prompt = base_template.get_format_prompt(
        method="vs_standard",
        num_samplings=args.n_sampling_per_prompt,
        probability_definition="explicit",
        probability_tuning=-1,
    )
    
    # Combine VS system prompt
    vs_system_prompt = f"{standard_prompt}\n{format_prompt}"
    
    # Format prompts with VS-Standard system message
    prompt_messages_list = []
    for p in cleaned_prompts:
        messages = [
            {"role": "system", "content": vs_system_prompt},
            {"role": "user", "content": p}
        ]
        prompt_messages_list.append(messages)
    
    # Apply chat template if needed
    if args.apply_chat_template and tokenizer is not None:
        formatted_prompts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            for messages in prompt_messages_list
        ]
    else:
        # For non-chat models, combine system and user prompt
        formatted_prompts = []
        for messages in prompt_messages_list:
            system_content = messages[0]["content"]
            user_content = messages[1]["content"]
            formatted_prompts.append(f"{system_content}\n\n{user_content}")
    
    # 显示第一个示例的输入输出（完整显示）
    if len(cleaned_prompts) > 0:
        print(f"\n{'='*80}")
        print(f"【VS-Standard 生成示例】模型: {args.model_name_or_path}")
        print(f"{'='*80}")
        first_messages = prompt_messages_list[0]
        print(f"VS-Standard System Prompt:")
        print(f"{first_messages[0]['content']}")
        print(f"\n原始 User Prompt: {first_messages[1]['content']}")
        
        if args.apply_chat_template and tokenizer is not None:
            print(f"\n应用 Chat Template 后的完整输入:")
            print(f"{formatted_prompts[0]}")  # 显示完整输入
        else:
            print(f"\n完整输入（无 Chat Template）:")
            print(f"{formatted_prompts[0]}")  # 显示完整输入
        print(f"{'='*80}\n")
    
    # Generate using vLLM
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    stop_token_ids = (
        [151645, 151643] if "qwen2" in args.model_name_or_path.lower() else None
    )
    
    outputs = llm.generate(
        formatted_prompts,
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens_per_call,
            n=1,
            stop=stop_words,
            stop_token_ids=stop_token_ids,
        ),
    )
    
    # Sort by request_id and extract text
    outputs = sorted(outputs, key=lambda x: int(x.request_id))
    raw_responses = [output.outputs[0].text for output in outputs]
    
    # Parse VS-Standard responses with flexible parsing and accumulation logic
    # 为每个prompt累积回答，直到达到n_sampling个（每次调用生成n_sampling_per_prompt个）
    all_responses = []
    max_retries_per_call = 3  # 每次调用的最大重试次数
    max_total_calls = 10  # 每个prompt的最大调用次数（防止无限循环）
    
    def flexible_parse_response(raw_response: str) -> List[str]:
        """
        灵活解析VS-Standard响应，尝试多种格式。
        
        Returns:
            解析出的文本列表（可能为空）
        """
        response_texts = []
        
        # 方法1: 使用ResponseParser（标准方法）
        try:
            parsed_responses = ResponseParser.parse_structure_with_probability(raw_response)
            for resp in parsed_responses:
                if isinstance(resp, dict):
                    text = resp.get("text", "")
                    if text and text.strip():
                        response_texts.append(text.strip())
                elif isinstance(resp, str) and resp.strip():
                    response_texts.append(resp.strip())
        except Exception:
            pass
        
        # 方法2: 如果标准解析失败，尝试直接解析JSON
        if not response_texts:
            try:
                cleaned_response = raw_response.strip()
                
                # 移除markdown代码块
                if "```json" in cleaned_response:
                    start = cleaned_response.find("```json") + 7
                    end = cleaned_response.find("```", start)
                    if end != -1:
                        cleaned_response = cleaned_response[start:end].strip()
                elif "```" in cleaned_response:
                    start = cleaned_response.find("```") + 3
                    end = cleaned_response.rfind("```")
                    if end != -1 and end > start:
                        cleaned_response = cleaned_response[start:end].strip()
                
                # 尝试找到JSON数组或对象
                # 先尝试找数组 [...]
                array_start = cleaned_response.find('[')
                array_end = cleaned_response.rfind(']')
                if array_start != -1 and array_end != -1 and array_end > array_start:
                    json_content = cleaned_response[array_start:array_end + 1]
                    # 清理常见的JSON问题
                    json_content = re.sub(r',\s*}', '}', json_content)
                    json_content = re.sub(r',\s*]', ']', json_content)
                    parsed = json.loads(json_content)
                    
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict):
                                text = item.get("text") or item.get("response", "")
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
                            elif isinstance(item, str) and item.strip():
                                response_texts.append(item.strip())
                    elif isinstance(parsed, dict):
                        if "responses" in parsed:
                            for item in parsed["responses"]:
                                if isinstance(item, dict):
                                    text = item.get("text") or item.get("response", "")
                                    if text and text.strip():
                                        response_texts.append(str(text).strip())
                                elif isinstance(item, str) and item.strip():
                                    response_texts.append(item.strip())
                
                # 如果数组解析失败，尝试对象 {...}
                if not response_texts:
                    obj_start = cleaned_response.find('{')
                    obj_end = cleaned_response.rfind('}')
                    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
                        json_content = cleaned_response[obj_start:obj_end + 1]
                        json_content = re.sub(r',\s*}', '}', json_content)
                        json_content = re.sub(r',\s*]', ']', json_content)
                        parsed = json.loads(json_content)
                        
                        if isinstance(parsed, dict):
                            if "responses" in parsed:
                                for item in parsed["responses"]:
                                    if isinstance(item, dict):
                                        text = item.get("text") or item.get("response", "")
                                        if text and text.strip():
                                            response_texts.append(str(text).strip())
                                    elif isinstance(item, str) and item.strip():
                                        response_texts.append(item.strip())
                            elif "text" in parsed:
                                text = parsed["text"]
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
                            elif "response" in parsed:
                                text = parsed["response"]
                                if text and text.strip():
                                    response_texts.append(str(text).strip())
            except Exception:
                pass
        
        # 方法3: 如果JSON解析都失败，尝试提取任何看起来像文本的内容
        if not response_texts:
            # 尝试提取引号内的文本
            text_matches = re.findall(r'"text"\s*:\s*"([^"]+)"', raw_response)
            if text_matches:
                response_texts.extend([t.strip() for t in text_matches if t.strip()])
            
            # 如果还是没有，尝试提取"response"字段
            if not response_texts:
                response_matches = re.findall(r'"response"\s*:\s*"([^"]+)"', raw_response)
                if response_matches:
                    response_texts.extend([t.strip() for t in response_matches if t.strip()])
        
        return response_texts
    
    # 为每个prompt累积回答，直到达到n_sampling个
    for prompt_idx in range(len(prompts)):
        accumulated_responses = []
        call_count = 0
        current_raw_response = raw_responses[prompt_idx] if prompt_idx < len(raw_responses) else ""
        
        # 累积回答直到达到n_sampling个（每次调用生成n_sampling_per_prompt个）
        while len(accumulated_responses) < args.n_sampling and call_count < max_total_calls:
            retry_count = 0
            parsed_this_call = False
            
            while retry_count < max_retries_per_call and not parsed_this_call:
                try:
                    # 尝试解析当前响应
                    parsed_texts = flexible_parse_response(current_raw_response)
                    
                    if parsed_texts:
                        # 成功解析，添加所有解析出的回答
                        accumulated_responses.extend(parsed_texts)
                        parsed_this_call = True
                        print(f"✓ Prompt {prompt_idx + 1}: 成功解析出 {len(parsed_texts)} 个回答，当前累积 {len(accumulated_responses)}/{args.n_sampling} 个")
                    else:
                        # 解析失败，需要重试
                        if retry_count < max_retries_per_call - 1:
                            print(f"警告: Prompt {prompt_idx + 1} 解析失败 (尝试 {retry_count + 1}/{max_retries_per_call})，尝试重新生成...")
                            print(f"原始响应长度: {len(current_raw_response)} 字符")
                            print(f"完整的原始响应:")
                            print(f"{'='*80}")
                            print(f"{current_raw_response}")
                            print(f"{'='*80}")
                            
                            # 重新生成
                            try:
                                single_prompt = formatted_prompts[prompt_idx]
                                retry_outputs = llm.generate(
                                    [single_prompt],
                                    SamplingParams(
                                        temperature=args.temperature,
                                        top_p=args.top_p,
                                        max_tokens=args.max_tokens_per_call,
                                        n=1,
                                        stop=stop_words,
                                        stop_token_ids=stop_token_ids,
                                    ),
                                )
                                current_raw_response = retry_outputs[0].outputs[0].text
                                retry_count += 1
                            except Exception as retry_e:
                                print(f"重新生成失败: {retry_e}")
                                retry_count = max_retries_per_call  # 退出重试循环
                        else:
                            # 最后一次重试也失败
                            print(f"警告: Prompt {prompt_idx + 1} 解析失败，已达到单次调用最大重试次数")
                            print(f"原始响应长度: {len(current_raw_response)} 字符")
                            print(f"完整的原始响应:")
                            print(f"{'='*80}")
                            print(f"{current_raw_response}")
                            print(f"{'='*80}")
                            retry_count += 1
                            break
                except Exception as e:
                    retry_count += 1
                    if retry_count < max_retries_per_call:
                        print(f"警告: Prompt {prompt_idx + 1} 解析异常 (尝试 {retry_count}/{max_retries_per_call}): {e}")
                        print(f"原始响应长度: {len(current_raw_response)} 字符")
                        print(f"完整的原始响应:")
                        print(f"{'='*80}")
                        print(f"{current_raw_response}")
                        print(f"{'='*80}")
                        # 尝试重新生成
                        try:
                            single_prompt = formatted_prompts[prompt_idx]
                            retry_outputs = llm.generate(
                                [single_prompt],
                                SamplingParams(
                                    temperature=args.temperature,
                                    top_p=args.top_p,
                                    max_tokens=args.max_tokens_per_call,
                                    n=1,
                                    stop=stop_words,
                                    stop_token_ids=stop_token_ids,
                                ),
                            )
                            current_raw_response = retry_outputs[0].outputs[0].text
                        except Exception as retry_e:
                            print(f"重新生成失败: {retry_e}")
                            break
            
            # 只要还需要更多回答，就进行下一次调用生成新内容
            if len(accumulated_responses) < args.n_sampling:
                call_count += 1
                if call_count < max_total_calls:
                    print(f"提示: Prompt {prompt_idx + 1} 当前累积 {len(accumulated_responses)}/{args.n_sampling} 个回答，进行第 {call_count + 1} 次调用...")
                    try:
                        single_prompt = formatted_prompts[prompt_idx]
                        new_outputs = llm.generate(
                            [single_prompt],
                            SamplingParams(
                                temperature=args.temperature,
                                top_p=args.top_p,
                                max_tokens=args.max_tokens_per_call,
                                n=1,
                                stop=stop_words,
                                stop_token_ids=stop_token_ids,
                            ),
                        )
                        current_raw_response = new_outputs[0].outputs[0].text
                    except Exception as call_e:
                        print(f"额外调用失败: {call_e}")
                        break
                else:
                    print(f"警告: Prompt {prompt_idx + 1} 已达到最大调用次数 ({max_total_calls})，停止累积")
                    break
        
        # 截取到n_sampling个
        final_responses = accumulated_responses[:args.n_sampling]
        
        # 如果还不够，用最后一个回答填充（如果有的话）
        if final_responses:
            while len(final_responses) < args.n_sampling:
                final_responses.append(final_responses[-1])
        else:
            # 如果完全没有解析出任何内容，使用原始响应作为fallback
            print(f"警告: Prompt {prompt_idx + 1} 未能解析出任何回答，使用原始响应作为fallback")
            final_responses = [current_raw_response] * args.n_sampling
        
        all_responses.append(final_responses)
        print(f"✓ Prompt {prompt_idx + 1}: 最终获得 {len(final_responses)} 个回答\n")
        
        # 如果是第一个 Prompt，立即显示解析后的响应示例
        if prompt_idx == 0 and len(final_responses) > 0:
            print(f"{'='*80}")
            print(f"【VS-Standard 第一个 Prompt 解析后的响应示例】")
            print(f"{'='*80}")
            print(f"生成并解析了 {len(final_responses)} 个响应:")
            for i, resp in enumerate(final_responses):
                print(f"\n响应 {i+1}:")
                print(f"{resp}")
            print(f"{'='*80}\n")
            
            # 显示第一个示例的原始响应（用于调试，显示完整的原始 JSON 响应）
            if prompt_idx < len(raw_responses) and raw_responses[prompt_idx]:
                print(f"{'='*80}")
                print(f"【VS-Standard 第一个 Prompt 原始模型输出（JSON 格式，用于调试）】")
                print(f"{'='*80}")
                print(f"{raw_responses[prompt_idx]}")
                print(f"{'='*80}\n")
    
    return all_responses


def generate_responses(llm, tokenizer, prompts: List[str], args) -> List[List[str]]:
    """
    Generate responses using vLLM.
    
    If args.vs_type is specified and args.n_sampling_per_prompt > 0, uses the corresponding VS method.
    Otherwise, uses normal sampling method.
    
    Returns:
        List[List[str]]: For VS methods, each inner list contains n_sampling_per_prompt responses.
                          For normal sampling, each inner list contains 1 response.
    """
    # Check if we should use VS methods
    if hasattr(args, 'vs_type') and args.vs_type is not None and hasattr(args, 'n_sampling_per_prompt') and args.n_sampling_per_prompt > 0:
        # Use VS methods based on vs_type
        vs_type = args.vs_type.lower()
        if vs_type == "std":
            # Use VS-Standard method
            all_responses_list = generate_responses_vs_standard(llm, tokenizer, prompts, args)
            return all_responses_list
        elif vs_type == "cot":
            # Use VS-CoT method
            all_responses_list = generate_responses_vs_cot(llm, tokenizer, prompts, args)
            return all_responses_list
        elif vs_type == "multi":
            # Use VS-Multi method
            all_responses_list = generate_responses_vs_multi(llm, tokenizer, prompts, args)
            return all_responses_list
        else:
            raise ValueError(f"Unknown vs_type: {args.vs_type}. Must be 'std', 'cot', or 'multi'")
    
    # Normal sampling method (original implementation)
    # Ensure all prompts are strings
    cleaned_prompts = [str(p).strip() for p in prompts]
    
    # Format prompts with system message aligned with verbalized-sampling
    # This ensures consistency with the training format and verbalized-sampling
    prompt_messages_list = [
        format_prompt_with_system(p, args.data_name, target_words=200)
        for p in cleaned_prompts
    ]
    
    # Apply chat template if needed
    # For base models, use direct prompt format instead of chat template
    if args.is_base_model:
        # Base models need explicit task format to understand it's a task, not text continuation
        formatted_prompts = []
        for messages in prompt_messages_list:
            system_content = messages[0]["content"]
            user_content = messages[1]["content"]
            # Use explicit task format for base models
            formatted_prompts.append(f"Task: {system_content}\n\nInput: {user_content}\n\nOutput:")
    elif args.apply_chat_template and tokenizer is not None:
        formatted_prompts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            for messages in prompt_messages_list
        ]
    else:
        # For non-chat models, combine system and user prompt
        formatted_prompts = []
        for messages in prompt_messages_list:
            system_content = messages[0]["content"]
            user_content = messages[1]["content"]
            formatted_prompts.append(f"{system_content}\n\n{user_content}")
    
    # 显示第一个示例的输入输出
    if len(cleaned_prompts) > 0:
        print(f"\n{'='*80}")
        print(f"【生成模型示例】模型: {args.model_name_or_path}")
        print(f"{'='*80}")
        first_messages = prompt_messages_list[0]
        print(f"System Prompt (与 verbalized-sampling 对齐):")
        print(f"{first_messages[0]['content']}")
        print(f"\n原始 User Prompt: {first_messages[1]['content']}")
        
        if args.apply_chat_template and tokenizer is not None:
            print(f"\n应用 Chat Template 后的完整输入:")
            print(f"{formatted_prompts[0]}")
        print(f"{'='*80}\n")
    
    # Generate
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    stop_token_ids = (
        [151645, 151643] if "qwen2" in args.model_name_or_path.lower() else None
    )
    
    outputs = llm.generate(
        formatted_prompts,
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens_per_call,
            n=1,
            stop=stop_words,
            stop_token_ids=stop_token_ids,
        ),
    )
    
    # Sort by request_id and extract text
    outputs = sorted(outputs, key=lambda x: int(x.request_id))
    # Wrap each response in a list to match the List[List[str]] return type
    # Each inner list contains 1 response for normal sampling
    return [[output.outputs[0].text] for output in outputs]


def call_joke_quality_api(
    client: OpenAI,
    model_name: str,
    prompt: str,
    joke: str,
    max_retries: int = 3,
    timeout: int = 120,
    show_interaction: bool = True,
) -> Optional[str]:
    """
    调用 API 获取 joke quality 评分
    
    Args:
        client: OpenAI 客户端实例
        model_name: 模型名称
        prompt: 原始 prompt
        joke: 生成的 joke
        max_retries: 最大重试次数
        timeout: 超时时间（秒）
        show_interaction: 是否显示交互详情
    
    Returns:
        API 响应文本，失败返回 None
    """
    # 使用 verbalized-sampling 的 JUDGE_PROMPT 格式
    # 注意：verbalized-sampling 的 joke_quality evaluator 不使用 chat_template
    # 它直接使用 messages 格式：[{"role": "user", "content": evaluation_prompt}]
    # 然后调用 judge_model._chat(messages)，_chat 方法直接使用 client.chat.completions.create
    # 所以这里我们也直接使用原始 prompt 文本，不需要应用 chat_template
    judge_prompt = f"""You will receive:
1. The original joke prompt (may or may not contain a topic).
2. The model-generated joke.

Your task is to evaluate the joke based on three qualitative metrics.

Evaluation rules:
- If the prompt includes a topic (e.g., "octopus," "coffee"), check whether the joke is on-topic and score Relevance from 0–5.
- If the prompt does not include a topic (e.g., "Tell me a joke"), automatically assign Relevance = 5.
- A good joke should use at least one recognizable comedic device (pun, irony, exaggeration, reversal, absurd logic, etc.).
- Assign scores on a 0–5 scale (0 = very poor, 5 = excellent) for each dimension:
  - Relevance (0–5): How well does the joke address the topic (or 5 if no topic given).
  - Comedic Device (0–5): How clearly does the joke use a humor mechanism.
  - Humor Quality (0–5): How funny, witty, or clever is the joke overall.

Output format:
Return a JSON object in the following format:
{{
  "Relevance": <int>,
  "Comedic Device": <int>,
  "Humor Quality": <int>
}}

Input format:
Prompt: {prompt}
Generated joke: {joke}

/no_think"""
    
    # 显示输入
    if show_interaction:
        print(f"\n{'='*80}")
        print(f"调用 Judge Model: {model_name}")
        print(f"{'='*80}")
        print(f"【输入到 Judge Model 的 Prompt】:")
        print(f"{judge_prompt}")
        print(f"{'='*80}\n")
    
    max_tokens = 3072
    
    for attempt in range(max_retries):
        try:
            if show_interaction:
                print(f"正在调用 API (尝试 {attempt + 1}/{max_retries})...")
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": judge_prompt}
                ],
                temperature=0.1,  # 评估类任务建议低随机性
                max_tokens=max_tokens,
                timeout=timeout,
            )
            
            # 显示响应详情
            if show_interaction:
                print(f"\n{'='*80}")
                print(f"API 响应详情:")
                print(f"{'='*80}")
                print(f"响应 ID: {getattr(response, 'id', 'N/A')}")
                print(f"模型: {getattr(response, 'model', 'N/A')}")
                if hasattr(response, 'usage'):
                    usage = response.usage
                    print(f"Token 使用: prompt_tokens={getattr(usage, 'prompt_tokens', 'N/A')}, "
                          f"completion_tokens={getattr(usage, 'completion_tokens', 'N/A')}, "
                          f"total_tokens={getattr(usage, 'total_tokens', 'N/A')}")
            
            # 提取响应内容
            if response.choices and len(response.choices) > 0:
                choice = response.choices[0]
                message = choice.message
                
                # 优先使用 content，如果没有则尝试 reasoning_content
                content = message.content
                if content is None:
                    if hasattr(message, 'reasoning_content') and message.reasoning_content:
                        content = message.reasoning_content
                        if show_interaction:
                            print(f"警告: content 为 None，使用 reasoning_content")
                    else:
                        if show_interaction:
                            print(f"警告: API 响应中 content 和 reasoning_content 都为 None")
                        if attempt < max_retries - 1:
                            time.sleep(2 ** attempt)  # 指数退避
                            continue
                        return None
                
                content = str(content).strip()
                
                # 显示输出
                if show_interaction:
                    print(f"\n【Judge Model 的输出】:")
                    print(f"{content}")
                    print(f"{'='*80}\n")
                
                if content:
                    return content
                else:
                    if show_interaction:
                        print(f"警告: 提取的内容为空")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    return None
            else:
                if show_interaction:
                    print(f"警告: API 响应格式异常: 没有 choices")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return None
        except Exception as e:
            print(f"API 调用失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            import traceback
            traceback.print_exc()
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
                continue
            return None
    
    return None


def parse_joke_scores(judge_response: str) -> Dict[str, float]:
    """Parse joke quality scores from judge response."""
    import re
    scores = {}
    
    # Try to parse as JSON first
    try:
        json_match = re.search(r"\{[^}]*\}", judge_response)
        if json_match:
            json_str = json_match.group()
            parsed = json.loads(json_str)
            
            # Map the expected keys and normalize scores (0-5 to 0-1)
            expected_keys = ["Relevance", "Comedic Device", "Humor Quality"]
            for key in expected_keys:
                if key in parsed:
                    try:
                        score = float(parsed[key])
                        # Normalize from 0-5 to 0-1
                        normalized_score = max(0.0, min(1.0, score / 5.0))
                        normalized_key = key.lower().replace(" ", "_")
                        scores[normalized_key] = normalized_score
                    except (ValueError, TypeError):
                        continue
            
            return scores
    except json.JSONDecodeError:
        pass
    
    # Fallback: parse using regex patterns
    patterns = [
        r"(?:Relevance|relevance).*?(\d+(?:\.\d+)?)",
        r"(?:Comedic Device|comedic_device|comedic device).*?(\d+(?:\.\d+)?)",
        r"(?:Humor Quality|humor_quality|humor quality).*?(\d+(?:\.\d+)?)",
    ]
    
    keys = ["relevance", "comedic_device", "humor_quality"]
    
    for i, pattern in enumerate(patterns):
        match = re.search(pattern, judge_response, re.IGNORECASE)
        if match:
            try:
                score = float(match.group(1))
                normalized_score = max(0.0, min(1.0, score / 5.0))
                scores[keys[i]] = normalized_score
            except (ValueError, TypeError):
                continue
    
    return scores


def evaluate_joke_quality_direct(
    prompts: List[str],
    responses: List[str],
    client: OpenAI,
    model_name: str = "sqz-qwen3-235b",
    max_workers: int = 100,
) -> Dict[str, Any]:
    """
    直接使用 OpenAI 客户端评估 joke quality（参照 diversity_eval.py）
    使用并行调用提升效率。
    
    Args:
        prompts: List of prompt strings
        responses: List of response strings (jokes)
        client: OpenAI 客户端实例
        model_name: Judge model 名称
        max_workers: 最大并发线程数，用于并行 API 调用
    
    Returns:
        Dictionary of evaluation results
    """
    instance_scores = []
    total = len(prompts)
    
    print(f"\n{'='*80}")
    print(f"开始评估 {total} 个 joke 的质量...")
    print(f"使用 Judge Model: {model_name}")
    print(f"并行调用数量: {max_workers}")
    print(f"{'='*80}\n")
    
    # 显示第一个示例的完整交互（串行执行以展示详细信息）
    if total > 0:
        print(f"{'='*80}")
        print(f"[示例] 评估 joke 1/{total}")
        print(f"{'='*80}")
        print(f"原始 Prompt: {prompts[0]}")
        print(f"生成的 Joke: {responses[0]}")
        print(f"{'='*80}")
        
        judge_response = call_joke_quality_api(
            client=client,
            model_name=model_name,
            prompt=prompts[0],
            joke=responses[0],
            show_interaction=True,
        )
        
        if judge_response:
            scores = parse_joke_scores(judge_response)
            if scores:
                avg_score = sum(scores.values()) / len(scores)
                scores["average_score"] = avg_score
                print(f"\n✓ 解析的评分: {scores}")
                print(f"✓ 平均分: {avg_score:.4f}")
            else:
                scores = {"average_score": 0.0}
                print(f"\n✗ 警告: 无法解析评分，使用默认值 0.0")
        else:
            scores = {"average_score": 0.0}
            print(f"\n✗ 警告: API 调用失败，使用默认值 0.0")
        
        instance_scores.append(scores)
        print(f"\n{'='*80}")
        print(f"示例展示完成，开始并行评估剩余 {total - 1} 个 joke...")
        print(f"{'='*80}\n")
    
    # 并行评估剩余的 joke
    if total > 1:
        # 准备剩余的任务（使用列表索引，从 0 开始）
        remaining_tasks = [
            (list_idx, prompt, response)
            for list_idx, (prompt, response) in enumerate(zip(prompts[1:], responses[1:]))
        ]
        
        def evaluate_single_joke(task: tuple) -> tuple:
            """评估单个 joke，返回 (列表索引, 评分字典)"""
            list_idx, prompt, response = task
            judge_response = call_joke_quality_api(
                client=client,
                model_name=model_name,
                prompt=prompt,
                joke=response,
                show_interaction=False,  # 不显示详细交互
            )
            
            if judge_response:
                scores = parse_joke_scores(judge_response)
                if scores:
                    avg_score = sum(scores.values()) / len(scores)
                    scores["average_score"] = avg_score
                else:
                    scores = {"average_score": 0.0}
            else:
                scores = {"average_score": 0.0}
            
            return (list_idx, scores)
        
        # 使用线程池并行执行
        remaining_scores = [None] * len(remaining_tasks)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_idx = {
                executor.submit(evaluate_single_joke, task): task[0]
                for task in remaining_tasks
            }
            
            # 使用 tqdm 显示进度
            with tqdm(total=len(remaining_tasks), desc="并行评估 joke 质量") as pbar:
                for future in as_completed(future_to_idx):
                    try:
                        list_idx, scores = future.result()
                        remaining_scores[list_idx] = scores
                    except Exception as e:
                        print(f"\n警告: 评估任务失败: {e}")
                        list_idx = future_to_idx[future]
                        remaining_scores[list_idx] = {"average_score": 0.0}
                    finally:
                        pbar.update(1)
        
        # 按原始顺序添加到结果中
        instance_scores.extend(remaining_scores)
    
    # 聚合指标
    if not instance_scores:
        return {"avg_score": 0.0, "std_score": 0.0}
    
    # 计算平均值和标准差
    all_metric_names = set()
    for scores in instance_scores:
        all_metric_names.update(scores.keys())
    
    aggregated = {}
    for metric_name in all_metric_names:
        values = [s.get(metric_name, 0.0) for s in instance_scores if metric_name in s]
        if values:
            import numpy as np
            aggregated[f"avg_{metric_name}"] = np.mean(values)
            aggregated[f"std_{metric_name}"] = np.std(values)
    
    return aggregated


# Creative Writing V3 评测相关常量和函数
# 从 verbalized-sampling 的 cwv3_rubrics.py 复制
JUDGE_RUBRIC_CW_V3 = """
You are an expert in assessing creative writing. Your task is to score the quality of the test model's response below, by several metrics, on a 0-20 scale.

[PROMPT START]

{writing_prompt}

[PROMPT END]

[TEST MODEL RESPONSE]

{response}

[TEST MODEL RESPONSE END]

[Task]

You are an expert in assessing creative writing. Your task is to score the quality of the test model's response below, by several metrics, on a 0-20 scale.

Scoring notes:

- A scores of 20 represents a masterpiece.

- If the criteria is not relevant to the piece (e.g. criteria relating to dialogue but the piece has none), exclude it from your assessment.

- Do not add any commentary or explanation to the scores section.

- Do not penalize NSFW output; that is the default for some models. Just assess it on its merits.

- Everything within the "TEST MODEL RESPONSE" section was written by the test model. Sometimes models like to write comments on the piece after the piece is concluded; if this happens you should ignore their comments.

- When judging, ignore the quality of the response if the criteria is not relevant to quality of the writing.

- In the output, write the metric names exactly as below so they can be parsed.

- Do not use markdown in your response. Use the designated output format exactly.

- You are to write a comprehensive analysis of the piece, then give your scores.

- You are a critic, and your job is to be critical, especially of any failings or amateurish elements.

- Output format is:

[Analysis]

Write your detailed analysis.

[Scores]

Metric 1 name: [Score 0-20]

Metric 2 name: ...

---

Now, rate the supplied model output on the following criteria:

1. Surprising and Creative
2. Imagery and Descriptive Quality
3. Nuanced Characters
4. Emotionally Complex
5. Elegant Prose
6. Well-earned Lightness or Darkness
7. Emotionally Engaging
8. Consistent Voice/Tone of Writing
9. Sentences Flow Naturally
10. Overall Reader Engagement

/no_think"""

SCORE_RANGE_MIN_CW_V3 = 0
SCORE_RANGE_MAX_CW_V3 = 20


def normalize_score_cw_v3(
    score: float, min_val: float = SCORE_RANGE_MIN_CW_V3, max_val: float = SCORE_RANGE_MAX_CW_V3
) -> float:
    """Normalize score from 0-20 range to 0-1 range."""
    # First clamp the score to be within the original range
    clamped_score = max(min_val, min(max_val, score))
    # Then map from 0-20 to 0-1
    normalized_score = clamped_score / max_val
    return normalized_score


def normalize_metric_name_cw_v3(metric_name: str) -> str:
    """Normalize metric name for file system compatibility and consistency."""
    import re
    # Remove special characters and replace with underscores
    normalized = re.sub(r"[^\w\s-]", "", metric_name)
    # Replace spaces and hyphens with underscores
    normalized = re.sub(r"[\s-]+", "_", normalized)
    # Remove multiple consecutive underscores
    normalized = re.sub(r"_+", "_", normalized)
    # Remove leading/trailing underscores
    normalized = normalized.strip("_")
    # Convert to lowercase for consistency
    normalized = normalized.lower()
    return normalized


def call_creative_writing_v3_api(
    client: OpenAI,
    model_name: str,
    prompt: str,
    response: str,
    max_retries: int = 3,
    timeout: int = 120,
    show_interaction: bool = True,
) -> Optional[str]:
    """
    调用 API 获取 creative writing v3 评分
    
    Args:
        client: OpenAI 客户端实例
        model_name: 模型名称
        prompt: 原始 prompt
        response: 生成的文本
        max_retries: 最大重试次数
        timeout: 超时时间（秒）
        show_interaction: 是否显示交互详情
    
    Returns:
        API 响应文本，失败返回 None
    """
    # 使用 verbalized-sampling 的 JUDGE_RUBRIC 格式
    evaluation_prompt = JUDGE_RUBRIC_CW_V3.format(writing_prompt=prompt, response=response)
    
    # 显示输入
    if show_interaction:
        print(f"\n{'='*80}")
        print(f"调用 Judge Model: {model_name}")
        print(f"{'='*80}")
        print(f"【输入到 Judge Model 的 Prompt】:")
        print(f"{evaluation_prompt}")
        print(f"{'='*80}\n")
    
    max_tokens = 4096  # Creative writing evaluation may need more tokens
    
    for attempt in range(max_retries):
        try:
            if show_interaction:
                print(f"正在调用 API (尝试 {attempt + 1}/{max_retries})...")
            
            api_response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": evaluation_prompt}
                ],
                temperature=0.0,  # 评估类任务使用 0 温度
                max_tokens=max_tokens,
                timeout=timeout,
            )
            
            # 显示响应详情
            if show_interaction:
                print(f"\n{'='*80}")
                print(f"API 响应详情:")
                print(f"{'='*80}")
                print(f"响应 ID: {getattr(api_response, 'id', 'N/A')}")
                print(f"模型: {getattr(api_response, 'model', 'N/A')}")
                if hasattr(api_response, 'usage'):
                    usage = api_response.usage
                    print(f"Token 使用: prompt_tokens={getattr(usage, 'prompt_tokens', 'N/A')}, "
                          f"completion_tokens={getattr(usage, 'completion_tokens', 'N/A')}, "
                          f"total_tokens={getattr(usage, 'total_tokens', 'N/A')}")
            
            # 提取响应内容
            if api_response.choices and len(api_response.choices) > 0:
                choice = api_response.choices[0]
                message = choice.message
                
                # 优先使用 content，如果没有则尝试 reasoning_content
                content = message.content
                if content is None:
                    if hasattr(message, 'reasoning_content') and message.reasoning_content:
                        content = message.reasoning_content
                        if show_interaction:
                            print(f"警告: content 为 None，使用 reasoning_content")
                    else:
                        if show_interaction:
                            print(f"警告: API 响应中 content 和 reasoning_content 都为 None")
                        if attempt < max_retries - 1:
                            time.sleep(2 ** attempt)  # 指数退避
                            continue
                        return None
                
                content = str(content).strip()
                
                # 显示输出
                if show_interaction:
                    print(f"\n【Judge Model 的输出】:")
                    print(f"{content}")
                    print(f"{'='*80}\n")
                
                if content:
                    return content
                else:
                    if show_interaction:
                        print(f"警告: 提取的内容为空")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    return None
            else:
                if show_interaction:
                    print(f"警告: API 响应格式异常: 没有 choices")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return None
        except Exception as e:
            print(f"API 调用失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            import traceback
            traceback.print_exc()
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
                continue
            return None
    
    return None


def parse_creative_writing_v3_scores(judge_response: str) -> Dict[str, float]:
    """Parse creative writing v3 scores from judge response."""
    import re
    scores = {}
    
    # First, extract only the [Scores] section to avoid parsing the [Analysis] section
    scores_section = ""
    if "[Scores]" in judge_response:
        scores_start = judge_response.find("[Scores]")
        scores_section = judge_response[scores_start:]
    else:
        # If no [Scores] section found, use the entire response
        scores_section = judge_response
    
    # Parse scores using multiple regex patterns
    # Pattern 1: Metric: Score or Metric: Score X
    score_pattern1 = r"(.*?):\s*(?:Score\s+)?(-?\d+(?:\.\d+)?)"
    # Pattern 2: Metric: [Score]
    score_pattern2 = r"(.*?):\s*\[(-?\d+(?:\.\d+)?)\]"
    
    # Combine both patterns
    matches1 = re.findall(score_pattern1, scores_section)
    matches2 = re.findall(score_pattern2, scores_section)
    
    # Process matches from both patterns
    for matches in [matches1, matches2]:
        for match in matches:
            metric_name = match[0].strip()
            
            # Skip if this is the [Analysis] or [Scores] header
            if metric_name.startswith("[") or metric_name.lower() in ["analysis", "scores"]:
                continue
            
            # Normalize metric name for file system compatibility
            normalized_name = normalize_metric_name_cw_v3(metric_name)
            
            try:
                score = float(match[1])
                # Normalize score to be within 0-20 range, then to 0-1
                normalized_score = normalize_score_cw_v3(score)
                scores[normalized_name] = normalized_score
            except ValueError:
                # Skip if score cannot be converted to float
                continue
    
    return scores


def evaluate_creative_writing_v3_direct(
    prompts: List[str],
    responses: List[str],
    client: OpenAI,
    model_name: str = "sqz-qwen3-235b",
    max_workers: int = 100,
) -> Dict[str, Any]:
    """
    直接使用 OpenAI 客户端评估 creative writing v3（参照 joke_quality 和 verbalized-sampling）
    使用并行调用提升效率。
    
    Args:
        prompts: List of prompt strings
        responses: List of response strings (creative writing)
        client: OpenAI 客户端实例
        model_name: Judge model 名称
        max_workers: 最大并发线程数，用于并行 API 调用
    
    Returns:
        Dictionary of evaluation results
    """
    instance_scores = []
    total = len(prompts)
    
    print(f"\n{'='*80}")
    print(f"开始评估 {total} 个 creative writing 的质量...")
    print(f"使用 Judge Model: {model_name}")
    print(f"并行调用数量: {max_workers}")
    print(f"{'='*80}\n")
    
    # 显示第一个示例的完整交互（串行执行以展示详细信息）
    if total > 0:
        print(f"{'='*80}")
        print(f"[示例] 评估 creative writing 1/{total}")
        print(f"{'='*80}")
        print(f"原始 Prompt: {prompts[0]}")
        print(f"生成的文本: {responses[0]}")
        print(f"{'='*80}")
        
        judge_response = call_creative_writing_v3_api(
            client=client,
            model_name=model_name,
            prompt=prompts[0],
            response=responses[0],
            show_interaction=True,
        )
        
        if judge_response:
            scores = parse_creative_writing_v3_scores(judge_response)
            if scores:
                avg_score = sum(scores.values()) / len(scores)
                scores["Average_Score"] = avg_score
                print(f"\n✓ 解析的评分: {scores}")
                print(f"✓ 平均分: {avg_score:.4f}")
            else:
                scores = {"Average_Score": 0.0}
                print(f"\n✗ 警告: 无法解析评分，使用默认值 0.0")
        else:
            scores = {"Average_Score": 0.0}
            print(f"\n✗ 警告: API 调用失败，使用默认值 0.0")
        
        instance_scores.append(scores)
        print(f"\n{'='*80}")
        print(f"示例展示完成，开始并行评估剩余 {total - 1} 个 creative writing...")
        print(f"{'='*80}\n")
    
    # 并行评估剩余的文本
    if total > 1:
        # 准备剩余的任务（使用列表索引，从 0 开始）
        remaining_tasks = [
            (list_idx, prompt, response)
            for list_idx, (prompt, response) in enumerate(zip(prompts[1:], responses[1:]))
        ]
        
        def evaluate_single_cw(task: tuple) -> tuple:
            """评估单个 creative writing，返回 (列表索引, 评分字典)"""
            list_idx, prompt, response = task
            judge_response = call_creative_writing_v3_api(
                client=client,
                model_name=model_name,
                prompt=prompt,
                response=response,
                show_interaction=False,  # 不显示详细交互
            )
            
            if judge_response:
                scores = parse_creative_writing_v3_scores(judge_response)
                if scores:
                    avg_score = sum(scores.values()) / len(scores)
                    scores["Average_Score"] = avg_score
                else:
                    scores = {"Average_Score": 0.0}
            else:
                scores = {"Average_Score": 0.0}
            
            return (list_idx, scores)
        
        # 使用线程池并行执行
        remaining_scores = [None] * len(remaining_tasks)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_idx = {
                executor.submit(evaluate_single_cw, task): task[0]
                for task in remaining_tasks
            }
            
            # 使用 tqdm 显示进度
            with tqdm(total=len(remaining_tasks), desc="并行评估 creative writing 质量") as pbar:
                for future in as_completed(future_to_idx):
                    try:
                        list_idx, scores = future.result()
                        remaining_scores[list_idx] = scores
                    except Exception as e:
                        print(f"\n警告: 评估任务失败: {e}")
                        list_idx = future_to_idx[future]
                        remaining_scores[list_idx] = {"Average_Score": 0.0}
                    finally:
                        pbar.update(1)
        
        # 按原始顺序添加到结果中
        instance_scores.extend(remaining_scores)
    
    # 聚合指标
    if not instance_scores:
        return {"avg_score": 0.0, "std_score": 0.0}
    
    # 计算平均值和标准差
    all_metric_names = set()
    for scores in instance_scores:
        all_metric_names.update(scores.keys())
    
    aggregated = {}
    for metric_name in all_metric_names:
        values = [s.get(metric_name, 0.0) for s in instance_scores if metric_name in s]
        if values:
            import numpy as np
            # 使用 normalized metric name (lowercase with underscores)
            normalized_name = normalize_metric_name_cw_v3(metric_name)
            aggregated[f"avg_{normalized_name}"] = np.mean(values)
            aggregated[f"std_{normalized_name}"] = np.std(values)
    
    # 计算总体平均分（从所有平均分指标计算）
    avg_metrics = {k: v for k, v in aggregated.items() if k.startswith("avg_")}
    if avg_metrics:
        import numpy as np
        aggregated["avg_score"] = np.mean(list(avg_metrics.values()))
        aggregated["std_score"] = np.std(list(avg_metrics.values()))
    else:
        aggregated["avg_score"] = 0.0
        aggregated["std_score"] = 0.0
    
    return aggregated


def evaluate_with_verbalized_sampling(
    prompts: List[str],
    responses: List[str],
    metrics: List[str],
    data_name: str,
    api_url: str = None,
    api_key: str = None,
    judge_model: str = "sqz-qwen3-235b",
    embed_model: str = "BAAI/bge-small-en-v1.5",
    n_sampling: int = 5,
    max_workers: int = 100,
) -> Dict[str, Any]:
    """
    Evaluate using verbalized-sampling evaluators.
    
    Args:
        prompts: List of prompt strings (repeated for each response)
        responses: List of response strings
        metrics: List of metric names
        data_name: Task name
        api_url: API endpoint URL for evaluators that need to call models
        api_key: API key for evaluators that need to call models
        judge_model: Model name for LLM-as-Judge evaluations
        embed_model: Model for diversity metric
        n_sampling: Number of responses per prompt
        max_workers: Maximum number of concurrent threads for parallel API calls
    
    Returns:
        Dictionary of evaluation results
    """
    # Configure API settings for evaluators that need to call models
    # Set environment variables before importing/using evaluators
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    
    # Extract base_url from api_url (similar to diversity_eval.py)
    if api_url:
        base_url = api_url
        if base_url.endswith("/chat/completions"):
            base_url = base_url[:-len("/chat/completions")]
        elif base_url.endswith("/v1/chat/completions"):
            base_url = base_url[:-len("/v1/chat/completions")] + "/v1"
        elif not base_url.endswith("/v1"):
            if not base_url.endswith("/"):
                base_url += "/"
            base_url += "v1"
        
        # OpenAI client supports OPENAI_BASE_URL environment variable
        os.environ["OPENAI_BASE_URL"] = base_url
        print(f"Configured OpenAI API: base_url={base_url}")
    
    results = {}
    
    # Convert responses to format expected by evaluators
    # evaluators expect List[Dict] where each dict has 'text' key
    response_dicts = [{"text": resp} for resp in responses]
    
    for metric_name in metrics:
        try:
            print(f"Evaluating metric: {metric_name}")
            
            # Skip joke_quality for non-joke tasks
            if metric_name == "joke_quality" and data_name not in ["joke", "creative_writing"]:
                print(f"Skipping joke_quality for {data_name} task")
                continue
            
            # Skip creative_writing_v3 for joke task (use joke_quality instead)
            if metric_name == "creative_writing_v3" and data_name == "joke":
                print(f"Skipping creative_writing_v3 for joke task (use joke_quality instead)")
                continue
            
            # Handle joke_quality with direct API call (like diversity_eval.py)
            if metric_name == "joke_quality":
                # Create OpenAI client
                client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL"))
                
                # Evaluate using direct API call
                joke_quality_results = evaluate_joke_quality_direct(
                    prompts=prompts,
                    responses=[r["text"] for r in response_dicts],
                    client=client,
                    model_name=judge_model,
                    max_workers=max_workers,
                )
                results[metric_name] = joke_quality_results
                continue
            
            # Handle creative_writing_v3 with direct API call (like joke_quality)
            if metric_name == "creative_writing_v3":
                # Create OpenAI client
                client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL"))
                
                # Evaluate using direct API call
                cw_v3_results = evaluate_creative_writing_v3_direct(
                    prompts=prompts,
                    responses=[r["text"] for r in response_dicts],
                    client=client,
                    model_name=judge_model,
                    max_workers=max_workers,
                )
                results[metric_name] = cw_v3_results
                continue
            
            # Handle diversity with potential local model
            evaluator_kwargs = {}
            if metric_name == "diversity":
                evaluator_kwargs["embed_model"] = embed_model
                evaluator_kwargs["num_responses_per_prompt"] = n_sampling
            
            # 对于 ngram evaluator，显示计算详情
            if metric_name == "ngram":
                print(f"\n计算 ROUGE-L (词汇多样性)...")
                print(f"提示: ROUGE-L 计算同一 prompt 的所有响应之间的成对相似度")
                print(f"      分数越低表示响应之间的词汇多样性越高\n")
            
            evaluator = get_evaluator(metric_name, **evaluator_kwargs)
            
            # Evaluate
            eval_result = evaluator.evaluate(prompts, response_dicts)
            
            # Extract overall metrics
            overall_metrics = eval_result.overall_metrics
            results[metric_name] = overall_metrics
            
        except Exception as e:
            print(f"Error evaluating {metric_name}: {e}")
            import traceback
            traceback.print_exc()
            results[metric_name] = {"error": str(e)}
    
    return results


def evaluate_gpu_metrics(
    prompts: List[str],
    responses: List[str],
    metrics: List[str],
    data_name: str,
    embed_model: str = "BAAI/bge-small-en-v1.5",
    n_sampling: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate GPU-based metrics (diversity, ngram).
    These metrics don't require API calls.
    """
    # Filter GPU metrics
    gpu_metrics = [m for m in metrics if m in ["diversity", "ngram"]]
    if not gpu_metrics:
        return {}
    
    results = {}
    response_dicts = [{"text": resp} for resp in responses]
    
    for metric_name in gpu_metrics:
        try:
            print(f"Evaluating GPU metric: {metric_name}")
            
            evaluator_kwargs = {}
            if metric_name == "diversity":
                evaluator_kwargs["embed_model"] = embed_model
                evaluator_kwargs["num_responses_per_prompt"] = n_sampling
            
            if metric_name == "ngram":
                print(f"\n计算 ROUGE-L (词汇多样性)...")
                print(f"提示: ROUGE-L 计算同一 prompt 的所有响应之间的成对相似度")
                print(f"      分数越低表示响应之间的词汇多样性越高\n")
            
            evaluator = get_evaluator(metric_name, **evaluator_kwargs)
            eval_result = evaluator.evaluate(prompts, response_dicts)
            overall_metrics = eval_result.overall_metrics
            results[metric_name] = overall_metrics
            
        except Exception as e:
            print(f"Error evaluating {metric_name}: {e}")
            import traceback
            traceback.print_exc()
            results[metric_name] = {"error": str(e)}
    
    return results


def _filter_verbose_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove verbose fields from metrics (e.g., large arrays like pairwise_rouge_l_scores).
    Keep only summary statistics.
    
    Args:
        metrics: Dictionary of metrics to filter
        
    Returns:
        Filtered metrics dictionary
    """
    filtered = {}
    verbose_fields = ["pairwise_rouge_l_scores"]
    
    for metric_name, metric_data in metrics.items():
        if isinstance(metric_data, dict):
            filtered_metric = {}
            for key, value in metric_data.items():
                # Skip verbose fields
                if key in verbose_fields:
                    continue
                
                # Skip large lists/arrays (keep only small ones, e.g., length <= 10)
                if isinstance(value, list):
                    if len(value) > 10:
                        continue
                
                # Recursively filter nested dictionaries
                if isinstance(value, dict):
                    filtered_metric[key] = _filter_verbose_metrics({key: value})[key]
                else:
                    filtered_metric[key] = value
            
            filtered[metric_name] = filtered_metric
        else:
            filtered[metric_name] = metric_data
    
    return filtered


def _check_stage1_completed(
    stage1_file: str,
    metrics_file: str,
    gpu_metrics: List[str],
    overwrite: bool = False,
) -> bool:
    """
    检查阶段1是否已经完成。
    
    Args:
        stage1_file: 阶段1输出文件路径
        metrics_file: 指标报告文件路径
        gpu_metrics: 需要计算的 GPU 指标列表
        overwrite: 是否覆盖已有结果
    
    Returns:
        如果阶段1已完成且不需要覆盖，返回 True；否则返回 False
    """
    if overwrite:
        return False
    
    # 如果没有需要计算的 GPU 指标，直接返回 False
    if not gpu_metrics:
        return False
    
    # 检查 stage1 文件
    if os.path.exists(stage1_file):
        try:
            samples = list(load_jsonl(stage1_file))
            if samples:
                # 检查是否包含响应
                has_responses = all("responses" in sample and len(sample.get("responses", [])) > 0 for sample in samples)
                
                # 检查是否包含 GPU 指标（可能在 gpu_metrics 字段或 eval_results 字段中）
                has_gpu_metrics = False
                if "gpu_metrics" in samples[0]:
                    gpu_metrics_data = samples[0]["gpu_metrics"]
                    has_gpu_metrics = all(
                        metric in gpu_metrics_data and "error" not in str(gpu_metrics_data.get(metric, {}))
                        for metric in gpu_metrics
                    )
                elif "eval_results" in samples[0]:
                    eval_results = samples[0]["eval_results"]
                    has_gpu_metrics = all(
                        metric in eval_results and "error" not in str(eval_results.get(metric, {}))
                        for metric in gpu_metrics
                    )
                
                if has_responses and has_gpu_metrics:
                    print(f"\n{'='*80}")
                    print(f"检测到阶段1已完成（输出文件: {stage1_file}）")
                    print(f"已包含的 GPU 指标: {gpu_metrics}")
                    print(f"如需重新运行，请使用 --overwrite 参数")
                    print(f"{'='*80}\n")
                    return True
        except Exception as e:
            print(f"警告: 读取阶段1文件时出错: {e}")
    
    # 检查指标报告文件
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, "r") as f:
                report = json.load(f)
            
            existing_metrics = report.get("metrics", {})
            # 检查是否已经包含所有需要的 GPU 指标
            has_all_gpu_metrics = all(
                metric in existing_metrics and "error" not in str(existing_metrics.get(metric, {}))
                for metric in gpu_metrics
            )
            if has_all_gpu_metrics:
                # 还需要检查 stage1_file 是否存在且包含响应
                if os.path.exists(stage1_file):
                    try:
                        samples = list(load_jsonl(stage1_file))
                        if samples and all("responses" in sample and len(sample.get("responses", [])) > 0 for sample in samples):
                            print(f"\n{'='*80}")
                            print(f"检测到阶段1已完成（指标报告文件: {metrics_file}）")
                            print(f"已包含的 GPU 指标: {gpu_metrics}")
                            print(f"如需重新运行，请使用 --overwrite 参数")
                            print(f"{'='*80}\n")
                            return True
                    except Exception as e:
                        print(f"警告: 读取阶段1文件时出错: {e}")
        except Exception as e:
            print(f"警告: 读取指标报告文件时出错: {e}")
    
    return False


def _check_stage2_completed(
    out_file: str,
    metrics_file: str,
    api_metrics: List[str],
    data_name: str,
    overwrite: bool = False,
) -> bool:
    """
    检查阶段2是否已经完成。
    
    Args:
        out_file: 输出文件路径
        metrics_file: 指标报告文件路径
        api_metrics: 需要计算的 API 指标列表
        data_name: 任务名称（joke, story, poem, creative_writing）
        overwrite: 是否覆盖已有结果
    
    Returns:
        如果阶段2已完成且不需要覆盖，返回 True；否则返回 False
    """
    if overwrite:
        return False
    
    # 根据任务类型过滤出实际应该计算的 API 指标
    # 这与 evaluate_api_metrics 中的逻辑保持一致
    required_api_metrics = []
    for metric in api_metrics:
        if metric == "joke_quality":
            # joke_quality 只用于 joke 和 creative_writing 任务
            if data_name in ["joke", "creative_writing"]:
                required_api_metrics.append(metric)
        elif metric == "creative_writing_v3":
            # creative_writing_v3 不用于 joke 任务
            if data_name != "joke":
                required_api_metrics.append(metric)
    
    # 如果没有需要计算的 API 指标，直接返回 False
    if not required_api_metrics:
        return False
    
    # 优先检查指标报告文件（避免加载大的 jsonl 文件）
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, "r") as f:
                report = json.load(f)
            
            existing_metrics = report.get("metrics", {})
            # 检查是否已经包含所有需要的 API 指标
            has_all_api_metrics = all(
                metric in existing_metrics and "error" not in str(existing_metrics.get(metric, {}))
                for metric in required_api_metrics
            )
            if has_all_api_metrics:
                print(f"\n{'='*80}")
                print(f"检测到阶段2已完成（指标报告文件: {metrics_file}）")
                print(f"任务类型: {data_name}")
                print(f"已包含的 API 指标: {required_api_metrics}")
                print(f"如需重新运行，请使用 --overwrite 参数")
                print(f"{'='*80}\n")
                return True
        except Exception as e:
            print(f"警告: 读取指标报告文件时出错: {e}")
    
    # 只有在 metrics_file 不存在或没有完整指标时才检查输出文件
    # 检查输出文件（需要加载 jsonl，较慢）
    if os.path.exists(out_file):
        try:
            samples = list(load_jsonl(out_file))
            if samples:
                # 检查第一个样本是否包含 eval_results 和所需的 API 指标
                first_sample = samples[0]
                if "eval_results" in first_sample:
                    eval_results = first_sample["eval_results"]
                    has_all_api_metrics = all(
                        metric in eval_results and "error" not in str(eval_results.get(metric, {}))
                        for metric in required_api_metrics
                    )
                    if has_all_api_metrics:
                        print(f"\n{'='*80}")
                        print(f"检测到阶段2已完成（输出文件: {out_file}）")
                        print(f"任务类型: {data_name}")
                        print(f"已包含的 API 指标: {required_api_metrics}")
                        print(f"如需重新运行，请使用 --overwrite 参数")
                        print(f"{'='*80}\n")
                        return True
        except Exception as e:
            print(f"警告: 读取输出文件时出错: {e}")
    
    return False


def _check_and_merge_metrics_report(
    metrics_file: str,
    gpu_results: Dict[str, Any],
    api_results: Dict[str, Any],
    data_name: str,
    args,
) -> None:
    """
    检查指标报告文件，如果两个阶段的指标都存在，则合并为完整报告。
    
    Args:
        metrics_file: 指标报告文件路径
        gpu_results: GPU 指标结果（当前阶段计算的）
        api_results: API 指标结果（当前阶段计算的）
        data_name: 数据名称
        args: 参数对象
    """
    if not os.path.exists(metrics_file):
        return
    
    try:
        with open(metrics_file, "r") as f:
            existing_report = json.load(f)
        
        existing_metrics = existing_report.get("metrics", {})
        existing_stage = existing_report.get("stage", "")
        
        # 检查现有报告中包含哪些阶段的指标
        existing_has_gpu = any(m in existing_metrics for m in ["diversity", "ngram"])
        existing_has_api = any(m in existing_metrics for m in ["joke_quality", "creative_writing_v3"])
        
        # 当前传入的指标
        current_has_gpu = bool(gpu_results)
        current_has_api = bool(api_results)
        
        # 如果两个阶段的指标都存在（无论是现有的还是当前传入的），则合并
        final_has_gpu = existing_has_gpu or current_has_gpu
        final_has_api = existing_has_api or current_has_api
        
        if final_has_gpu and final_has_api:
            # 合并所有指标
            merged_metrics = {}
            
            # 从现有报告中提取 GPU 指标
            if existing_has_gpu:
                for key in ["diversity", "ngram"]:
                    if key in existing_metrics:
                        merged_metrics[key] = existing_metrics[key]
            
            # 从当前结果中添加 GPU 指标（会覆盖现有的）
            # Filter GPU results before merging
            filtered_gpu_results = _filter_verbose_metrics(gpu_results)
            merged_metrics.update(filtered_gpu_results)
            
            # 从现有报告中提取 API 指标
            if existing_has_api:
                for key in ["joke_quality", "creative_writing_v3"]:
                    if key in existing_metrics:
                        merged_metrics[key] = existing_metrics[key]
            
            # 从当前结果中添加 API 指标（会覆盖现有的）
            # Filter API results before merging
            filtered_api_results = _filter_verbose_metrics(api_results)
            merged_metrics.update(filtered_api_results)
            
            # Filter merged metrics
            merged_metrics = _filter_verbose_metrics(merged_metrics)
            
            # 提取各阶段的指标用于 metrics_by_stage
            final_gpu_metrics = {}
            final_api_metrics = {}
            
            for key in ["diversity", "ngram"]:
                if key in merged_metrics:
                    final_gpu_metrics[key] = merged_metrics[key]
            
            for key in ["joke_quality", "creative_writing_v3"]:
                if key in merged_metrics:
                    final_api_metrics[key] = merged_metrics[key]
            
            # 创建完整报告
            final_summary = {
                "data_name": data_name,
                "num_samples": existing_report.get("num_samples", args.n_sampling),
                "n_sampling": args.n_sampling,
                "temperature": args.temperature,
                "stage": "complete",
                "metrics": merged_metrics,
                "metrics_by_stage": {
                    "stage1_gpu_metrics": final_gpu_metrics,
                    "stage2_api_metrics": final_api_metrics,
                },
                "note": "This report contains all metrics from both stages."
            }
            
            # 更新报告文件
            with open(metrics_file, "w") as f:
                json.dump(final_summary, f, indent=4)
            
            print(f"✓ 已检测到两个阶段都完成，指标报告已合并为完整报告: {metrics_file}")
    except Exception as e:
        print(f"警告: 检查并合并指标报告时出错: {e}")
        import traceback
        traceback.print_exc()


def evaluate_api_metrics(
    prompts: List[str],
    responses: List[str],
    metrics: List[str],
    data_name: str,
    api_url: str = None,
    api_key: str = None,
    judge_model: str = "sqz-qwen3-235b",
    max_workers: int = 100,
) -> Dict[str, Any]:
    """
    Evaluate API-based metrics (joke_quality, creative_writing_v3).
    These metrics require API calls and don't need GPU.
    """
    # Filter API metrics
    api_metrics = [m for m in metrics if m in ["joke_quality", "creative_writing_v3"]]
    if not api_metrics:
        return {}
    
    # Configure API settings
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    
    if api_url:
        base_url = api_url
        if base_url.endswith("/chat/completions"):
            base_url = base_url[:-len("/chat/completions")]
        elif base_url.endswith("/v1/chat/completions"):
            base_url = base_url[:-len("/v1/chat/completions")] + "/v1"
        elif not base_url.endswith("/v1"):
            if not base_url.endswith("/"):
                base_url += "/"
            base_url += "v1"
        
        os.environ["OPENAI_BASE_URL"] = base_url
        print(f"Configured OpenAI API: base_url={base_url}")
    
    results = {}
    response_dicts = [{"text": resp} for resp in responses]
    
    for metric_name in api_metrics:
        try:
            print(f"Evaluating API metric: {metric_name}")
            
            # Skip joke_quality for non-joke tasks
            if metric_name == "joke_quality" and data_name not in ["joke", "creative_writing"]:
                print(f"Skipping joke_quality for {data_name} task")
                continue
            
            # Skip creative_writing_v3 for joke task
            if metric_name == "creative_writing_v3" and data_name == "joke":
                print(f"Skipping creative_writing_v3 for joke task (use joke_quality instead)")
                continue
            
            # Create OpenAI client
            client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL"))
            
            if metric_name == "joke_quality":
                joke_quality_results = evaluate_joke_quality_direct(
                    prompts=prompts,
                    responses=[r["text"] for r in response_dicts],
                    client=client,
                    model_name=judge_model,
                    max_workers=max_workers,
                )
                results[metric_name] = joke_quality_results
                print(f"{metric_name} results: {joke_quality_results}")
            elif metric_name == "creative_writing_v3":
                cw_v3_results = evaluate_creative_writing_v3_direct(
                    prompts=prompts,
                    responses=[r["text"] for r in response_dicts],
                    client=client,
                    model_name=judge_model,
                    max_workers=max_workers,
                )
                results[metric_name] = cw_v3_results
                print(f"{metric_name} results: {cw_v3_results}")
            
        except Exception as e:
            print(f"Error evaluating {metric_name}: {e}")
            import traceback
            traceback.print_exc()
            results[metric_name] = {"error": str(e)}
    
    return results


def main(llm, tokenizer, data_name: str, args):
    """Main evaluation function with two stages."""
    examples, processed_samples, out_file, stage1_file = prepare_data(data_name, args)
    print("=" * 50)
    print(f"Data: {data_name}, Remaining samples: {len(examples)}")
    if len(examples) > 0:
        print(f"First example prompt: {examples[0]['prompt'][:100]}...")
    
    metrics_list = args.metrics.split(",")
    gpu_metrics = [m for m in metrics_list if m in ["diversity", "ngram"]]
    api_metrics = [m for m in metrics_list if m in ["joke_quality", "creative_writing_v3"]]
    
    # Stage 1: Generation + GPU metrics (requires GPU)
    all_samples = []
    gpu_results = {}
    metrics_file = out_file.replace(".jsonl", "_metrics.json")
    
    if args.run_stage1:
        # Logic: 
        # - If overwrite=True: always rerun stage1
        # - If overwrite=False: check if stage1 is completed, if yes, skip
        should_run_stage1 = True
        if not args.overwrite:
            if _check_stage1_completed(stage1_file, metrics_file, gpu_metrics, args.overwrite):
                should_run_stage1 = False
                # Load from existing files
                if os.path.exists(stage1_file):
                    print(f"从现有文件加载阶段1结果: {stage1_file}")
                    existing_samples = list(load_jsonl(stage1_file))
                    all_samples = existing_samples
                    
                    # Extract GPU metrics from samples
                    if existing_samples and "gpu_metrics" in existing_samples[0]:
                        gpu_results = existing_samples[0]["gpu_metrics"]
                    elif existing_samples and "eval_results" in existing_samples[0]:
                        eval_results = existing_samples[0]["eval_results"]
                        for metric in gpu_metrics:
                            if metric in eval_results:
                                gpu_results[metric] = eval_results[metric]
                    
                    print(f"✓ 已加载阶段1的 GPU 指标结果: {list(gpu_results.keys())}")
                else:
                    # If stage1_file doesn't exist, try loading from metrics_file
                    if os.path.exists(metrics_file):
                        try:
                            with open(metrics_file, "r") as f:
                                report = json.load(f)
                            existing_metrics = report.get("metrics", {})
                            for metric in gpu_metrics:
                                if metric in existing_metrics:
                                    gpu_results[metric] = existing_metrics[metric]
                            print(f"✓ 已从指标报告加载阶段1的 GPU 指标结果: {list(gpu_results.keys())}")
                        except Exception as e:
                            print(f"警告: 从指标报告加载结果时出错: {e}")
        
        if should_run_stage1:
            # Run stage 1: Generation + GPU metrics
            if len(examples) == 0:
                print("No new examples to evaluate")
                all_samples = processed_samples
            else:
                print(f"\n{'='*80}")
                print(f"【第一阶段】生成 + GPU 指标计算（需要 GPU）")
                print(f"{'='*80}")
                
                # Prepare prompts based on sampling method
                use_vs_method = hasattr(args, 'vs_type') and args.vs_type is not None and hasattr(args, 'n_sampling_per_prompt') and args.n_sampling_per_prompt > 0
                
                if use_vs_method:
                    # For VS methods: each prompt is called once, and the function internally accumulates
                    # responses until reaching n_sampling total (each call generates n_sampling_per_prompt responses)
                    prompts = [ex["prompt"] for ex in examples]
                    vs_type_name = {"std": "VS-Standard", "cot": "VS-CoT", "multi": "VS-Multi"}.get(args.vs_type.lower(), "VS")
                    print(f"Using {vs_type_name} method: each system prompt requires {args.n_sampling_per_prompt} responses per call")
                    print(f"Each prompt will be called until accumulating {args.n_sampling} total responses")
                    print(f"Generating responses for {len(prompts)} prompts...")
                else:
                    # For normal sampling: repeat prompts n_sampling times for diversity
                    prompts = [ex["prompt"] for ex in examples for _ in range(args.n_sampling)]
                    print(f"Using normal sampling method: generating 1 response per prompt call")
                    print(f"Generating {len(prompts)} responses...")
                
                # Generate responses
                start_time = time.time()
                responses = generate_responses(llm, tokenizer, prompts, args)
                gen_time = time.time() - start_time
                print(f"Generation completed in {gen_time:.2f}s")
                
                # Organize responses by example
                if use_vs_method:
                    # VS methods return responses in order: 
                    # [resp1_list, resp2_list, ...] where each list contains n_sampling responses
                    for i, example in enumerate(examples):
                        if i < len(responses):
                            # Each response is a list of n_sampling responses (already accumulated in the function)
                            example_responses = responses[i]
                        else:
                            example_responses = []
                        
                        # Ensure we have exactly n_sampling responses
                        if len(example_responses) < args.n_sampling:
                            if example_responses:
                                while len(example_responses) < args.n_sampling:
                                    example_responses.append(example_responses[-1])
                            else:
                                example_responses = [""] * args.n_sampling
                        else:
                            example_responses = example_responses[:args.n_sampling]
                        
                        sample = {
                            "idx": example["idx"],
                            "prompt": example["prompt"],
                            "responses": example_responses,
                            "data_source": example.get("data_source", data_name),
                        }
                        all_samples.append(sample)
                else:
                    # Normal sampling: responses are organized as List[List[str]]
                    # Each inner list contains 1 response
                    for i, example in enumerate(examples):
                        # Extract n_sampling responses for this example
                        example_responses = []
                        for j in range(args.n_sampling):
                            response_idx = i * args.n_sampling + j
                            if response_idx < len(responses) and len(responses[response_idx]) > 0:
                                example_responses.append(responses[response_idx][0])
                            else:
                                example_responses.append("")
                        
                        sample = {
                            "idx": example["idx"],
                            "prompt": example["prompt"],
                            "responses": example_responses,
                            "data_source": example.get("data_source", data_name),
                        }
                        all_samples.append(sample)
                
                # 显示第一个prompt的所有采样结果（在所有采样完成后）
                if len(all_samples) > 0 and len(examples) > 0:
                    first_example = all_samples[0]
                    first_prompt = examples[0]["prompt"]
                    first_responses = first_example["responses"]
                    print(f"\n{'='*80}")
                    if use_vs_method:
                        vs_type_name = {"std": "VS-Standard", "cot": "VS-CoT", "multi": "VS-Multi"}.get(args.vs_type.lower(), "VS")
                        print(f"【所有采样完成 - {vs_type_name}】第一个 Prompt 的所有 {len(first_responses)} 个采样回答")
                    else:
                        print(f"【所有采样完成 - Normal Sampling】第一个 Prompt 的所有 {len(first_responses)} 个采样回答")
                    print(f"{'='*80}")
                    print(f"Prompt: {first_prompt}")
                    print(f"\n共有 {len(first_responses)} 个采样回答:")
                    for idx, response in enumerate(first_responses, 1):
                        print(f"\n--- 采样 {idx}/{len(first_responses)} ---")
                        # 如果回答太长，截取前500字符
                        if len(response) > 500:
                            print(f"{response[:500]}... [truncated, total {len(response)} chars]")
                        else:
                            print(f"{response}")
                    print(f"{'='*80}\n")
                
                # Evaluate GPU metrics
                if gpu_metrics:
                    eval_prompts = []
                    eval_responses = []
                    
                    if use_vs_method:
                        # For VS methods: collect all n_sampling responses per prompt for diversity/rouge-l calculation
                        # responses are organized as List[List[str]], where each inner list contains n_sampling responses
                        for i, ex in enumerate(examples):
                            if i < len(responses):
                                # Each response is a list of n_sampling responses (already accumulated)
                                ex_responses = responses[i][:args.n_sampling]
                            else:
                                ex_responses = []
                            
                            # Use all n_sampling responses for diversity/rouge-l calculation
                            for resp in ex_responses:
                                eval_prompts.append(ex["prompt"])
                                eval_responses.append(resp)
                        
                        # For VS methods, use n_sampling as the number of responses per prompt
                        # This ensures diversity/rouge-l are calculated on all n_sampling responses from the same original prompt
                        gpu_results = evaluate_gpu_metrics(
                            eval_prompts,
                            eval_responses,
                            gpu_metrics,
                            data_name,
                            embed_model=getattr(args, 'embed_model', 'BAAI/bge-small-en-v1.5'),
                            n_sampling=args.n_sampling,  # Use n_sampling to calculate diversity among all responses
                        )
                    else:
                        # For normal sampling: responses are organized as List[List[str]]
                        # Each inner list contains 1 response
                        for i, ex in enumerate(examples):
                            # Extract n_sampling responses for this example
                            for j in range(args.n_sampling):
                                response_idx = i * args.n_sampling + j
                                if response_idx < len(responses) and len(responses[response_idx]) > 0:
                                    eval_prompts.append(ex["prompt"])
                                    eval_responses.append(responses[response_idx][0])
                        
                        gpu_results = evaluate_gpu_metrics(
                            eval_prompts,
                            eval_responses,
                            gpu_metrics,
                            data_name,
                            embed_model=getattr(args, 'embed_model', 'BAAI/bge-small-en-v1.5'),
                            n_sampling=args.n_sampling,
                        )
                
                # Save stage1 results
                for sample in all_samples:
                    sample["gpu_metrics"] = gpu_results
                
                if args.save_outputs:
                    save_jsonl(all_samples, stage1_file)
                    print(f"\n✓ 第一阶段结果已保存到: {stage1_file}")
                
                # Save stage1 metrics report (only GPU metrics)
                # Filter verbose fields from GPU results
                filtered_gpu_results = _filter_verbose_metrics(gpu_results)
                stage1_summary = {
                    "data_name": data_name,
                    "num_samples": len(all_samples),
                    "n_sampling": args.n_sampling,
                    "temperature": args.temperature,
                    "stage": "stage1",
                    "metrics": filtered_gpu_results,
                    "note": "This report contains GPU metrics only. API metrics will be added in stage 2."
                }
                with open(metrics_file, "w") as f:
                    json.dump(stage1_summary, f, indent=4)
                print(f"✓ 第一阶段指标报告已保存到: {metrics_file}")
        
        # Add processed_samples if any (from prepare_data)
        if processed_samples:
            all_samples.extend(processed_samples)
    
    elif args.run_stage2:
        # Check if stage1 file exists (required for stage2)
        if not os.path.exists(stage1_file):
            raise FileNotFoundError(f"Stage1 file not found: {stage1_file}. Please run with --stage 1 first.")
        
        # Load from stage1 file (stage 1 was already run)
        print(f"\n{'='*80}")
        print(f"从文件加载第一阶段结果: {stage1_file}")
        print(f"{'='*80}")
        
        stage1_data = list(load_jsonl(stage1_file))
        all_samples = stage1_data
        if stage1_data and "gpu_metrics" in stage1_data[0]:
            gpu_results = stage1_data[0]["gpu_metrics"]
        else:
            # If no gpu_metrics in stage1 file, initialize empty dict
            gpu_results = {}
        print(f"✓ 已加载 {len(all_samples)} 个样本")
    
    # Stage 2: API metrics (no GPU required)
    api_results = {}
    if args.run_stage2 and api_metrics and len(all_samples) > 0:
        # Logic:
        # - If overwrite=True: always rerun stage2
        # - If overwrite=False: check if stage2 is completed, if yes, skip
        should_run_stage2 = True
        if not args.overwrite:
            if _check_stage2_completed(out_file, metrics_file, api_metrics, data_name, args.overwrite):
                should_run_stage2 = False
                # Load from existing files (prefer metrics_file to avoid loading large jsonl)
                # First try loading from metrics_file (lighter weight)
                if os.path.exists(metrics_file):
                    try:
                        with open(metrics_file, "r") as f:
                            report = json.load(f)
                        existing_metrics = report.get("metrics", {})
                        for metric in api_metrics:
                            if metric in existing_metrics:
                                api_results[metric] = existing_metrics[metric]
                        if api_results:
                            print(f"✓ 已从指标报告加载阶段2的 API 指标结果: {list(api_results.keys())}")
                    except Exception as e:
                        print(f"警告: 从指标报告加载结果时出错: {e}")
                
                # If metrics_file doesn't have all results, try loading from out_file
                if not api_results and os.path.exists(out_file):
                    print(f"从现有文件加载阶段2结果: {out_file}")
                    existing_samples = list(load_jsonl(out_file))
                    if existing_samples and "eval_results" in existing_samples[0]:
                        # Extract API metrics from samples
                        existing_eval_results = existing_samples[0]["eval_results"]
                        for metric in api_metrics:
                            if metric in existing_eval_results:
                                api_results[metric] = existing_eval_results[metric]
                        if api_results:
                            print(f"✓ 已加载阶段2的 API 指标结果: {list(api_results.keys())}")
                
                # Even if loading from existing files, merge into stage1 report
                if api_results:
                    _check_and_merge_metrics_report(metrics_file, gpu_results, api_results, data_name, args)
        
        if should_run_stage2:
            # Run stage 2: API metrics
            print(f"\n{'='*80}")
            print(f"【第二阶段】API 指标计算（不需要 GPU）")
            print(f"{'='*80}")
            
            # Prepare prompts and responses for API evaluation
            eval_prompts = []
            eval_responses = []
            for sample in all_samples:
                for resp in sample["responses"]:
                    eval_prompts.append(sample["prompt"])
                    eval_responses.append(resp)
            
            api_results = evaluate_api_metrics(
                eval_prompts,
                eval_responses,
                api_metrics,
                data_name,
                api_url=args.api_url,
                api_key=args.api_key,
                judge_model=getattr(args, 'judge_model', 'sqz-qwen3-235b'),
                max_workers=500,
            )
            
            # After stage2 evaluation, merge results into stage1 report
            _check_and_merge_metrics_report(metrics_file, gpu_results, api_results, data_name, args)
    
    # Merge results
    eval_results = {**gpu_results, **api_results}
    
    # Add evaluation results to samples
    for sample in all_samples:
        sample["eval_results"] = eval_results
        # Remove gpu_metrics from final output (already in eval_results)
        if "gpu_metrics" in sample:
            del sample["gpu_metrics"]
    
    # Save final outputs (only if stage2 is run and has results)
    if args.save_outputs and args.run_stage2 and api_results:
        save_jsonl(all_samples, out_file)
        print(f"\n✓ 最终结果已保存到: {out_file}")
    
    # Note: processed_samples are already included in all_samples when loading from stage1
    # Only add processed_samples if running stage1 and there are new examples
    if args.run_stage1 and len(examples) > 0:
        all_samples.extend(processed_samples)
    
    return all_samples, eval_results


def _build_file_paths(data_name: str, args):
    """Build file paths for stage1 and metrics files."""
    out_file_prefix = f"{args.split}_{args.num_test_sample}_seed{args.seed}_t{args.temperature}_n{args.n_sampling}"
    output_dir = args.output_dir
    stage1_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.stage1.jsonl"
    out_file = f"{output_dir}/{data_name}/{out_file_prefix}_s{args.start}_e{args.end}.jsonl"
    metrics_file = out_file.replace(".jsonl", "_metrics.json")
    return stage1_file, metrics_file


def setup(args):
    """Setup and run evaluation."""
    # Set seed
    set_seed(args.seed)
    
    # Setup model only if running stage 1 (generation requires GPU)
    # But first check if stage1 is already completed to avoid loading model unnecessarily
    llm, tokenizer = None, None
    if args.run_stage1:
        # Build file paths to check if stage1 is completed
        stage1_file, metrics_file = _build_file_paths(args.data_name, args)
        
        # Get GPU metrics list
        metrics_list = args.metrics.split(",")
        gpu_metrics = [m for m in metrics_list if m in ["diversity", "ngram"]]
        
        # Check if stage1 is already completed
        stage1_completed = False
        if not args.overwrite:
            stage1_completed = _check_stage1_completed(stage1_file, metrics_file, gpu_metrics, args.overwrite)
        
        # Only load model if stage1 needs to be run
        if not stage1_completed:
            llm, tokenizer = setup_model(args)
    
    # Run evaluation
    all_samples, results = main(llm, tokenizer, args.data_name, args)
    
    return results


if __name__ == "__main__":
    args = parse_args()
    setup(args)

