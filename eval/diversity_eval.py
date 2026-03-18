"""
多样性评估脚本

读取模型在相应任务下的输出文件，使用 API 评估每个问题的解决方案多样性。
"""
import json
import os
import argparse
import time
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from utils import load_jsonl


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="评估模型输出的多样性")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="模型路径（用于确定输出文件路径）",
    )
    parser.add_argument(
        "--data_name",
        type=str,
        required=True,
        help="数据集名称，多个用逗号分隔",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="输出目录",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="数据集分割",
    )
    parser.add_argument(
        "--prompt_type",
        type=str,
        default="qwen25-math-cot",
        help="提示类型",
    )
    parser.add_argument(
        "--num_test_sample",
        type=int,
        default=-1,
        help="测试样本数量，-1 表示全部",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="随机种子",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="温度参数",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="起始索引",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=-1,
        help="结束索引，-1 表示到最后",
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default="http://10.210.22.11:30500/v1/chat/completions",
        help="API 端点 URL",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="",
        help="API 密钥",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="sqz-gpt-oss-120b",
        help="API 使用的模型名称",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="API 调用失败时的最大重试次数",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="API 调用超时时间（秒）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批处理大小（目前仅支持 1）",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=50,
        help="最大并发线程数，用于并行 API 调用",
    )
    return parser.parse_args()


def format_responses(responses: List[str]) -> str:
    """
    格式化响应列表为字符串

    Args:
        responses: 响应列表

    Returns:
        格式化后的字符串
    """
    formatted = []
    for i, response in enumerate(responses, 1):
        formatted.append(f"Solution {i}:\n{response}")
    return "\n\n".join(formatted)


def create_diversity_prompt(problem: str, responses: List[str]) -> str:
    """
    创建多样性评估提示

    Args:
        problem: 问题文本
        responses: 响应列表（16 个解决方案）

    Returns:
        完整的提示文本
    """
    formatted_responses = format_responses(responses)
    prompt_template = """System: You are evaluating the DIVERSITY of solution approaches for a mathematics competition problem. Focus on detecting even SUBTLE differences in methodology that indicate different problem-solving strategies.
PROBLEM:
{problem}
16 SOLUTION ATTEMPTS:
{formatted_responses}
EVALUATION CRITERIA - Rate diversity from 1 to 5:
Score 1 - Minimal Diversity:
• 14+ responses use essentially identical approaches
• Same mathematical setup, same variable choices, same solution path
• Only trivial differences (arithmetic, notation, wording)
• Indicates very low exploration/diversity in the generation process
Score 2 - Low Diversity:
• 11-13 responses use the same main approach
• 1-2 alternative approaches appear but are rare
• Minor variations within the dominant method (different substitutions, orderings)
• Some exploration but heavily biased toward one strategy
Score 3 - Moderate Diversity:
• 7-10 responses use the most common approach
• 2-3 distinct alternative approaches present
• Noticeable variation in problem setup or mathematical techniques
• Balanced mix showing reasonable exploration
Score 4 - High Diversity:
• 4-6 responses use the most common approach
• 3-4 distinct solution strategies well-represented
• Multiple mathematical techniques and problem framings
• Strong evidence of diverse exploration strategies
Score 5 - Maximum Diversity:
• No single approach dominates (≤3 responses use same method)
• 4+ distinctly different solution strategies
• Wide variety of mathematical techniques and creative approaches
• Excellent exploration and generation diversity
IMPORTANT: Focusing on the DIVERSITY of the attempted approaches. Return ONLY a number from 1 to 5. """
    prompt = prompt_template.format(problem=problem, formatted_responses=formatted_responses)
    return prompt


def call_api(
    client: OpenAI,
    model_name: str,
    prompt: str,
    max_retries: int = 3,
    timeout: int = 120,
) -> Optional[str]:
    """
    调用 API 获取多样性评分

    Args:
        client: OpenAI 客户端实例
        model_name: 模型名称
        prompt: 提示文本
        max_retries: 最大重试次数
        timeout: 超时时间（秒）

    Returns:
        评分结果（1-5 的数字），失败返回 None
    """
    max_tokens = 3072  # 设置为 3072
    
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,  # 评估类任务建议低随机性
                max_tokens=max_tokens,
                timeout=timeout,
            )
            
            # 提取评分
            if response.choices and len(response.choices) > 0:
                choice = response.choices[0]
                message = choice.message
                
                # 检查 finish_reason
                finish_reason = getattr(choice, 'finish_reason', None)
                if finish_reason == 'length':
                    print(f"警告: 响应被截断 (finish_reason='length')，但 max_tokens 已经是 {max_tokens}")
                
                # 优先使用 content，如果没有则尝试 reasoning_content
                content = message.content
                if content is None:
                    # 检查是否有 reasoning_content（某些模型使用这个字段）
                    if hasattr(message, 'reasoning_content') and message.reasoning_content:
                        content = message.reasoning_content
                    else:
                        if attempt < max_retries - 1:
                            time.sleep(2 ** attempt)  # 指数退避
                            continue
                        return None
                
                content = str(content).strip()
                
                # 如果内容为空，重试
                if not content:
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    return None
                
                # 尝试提取数字
                import re
                numbers = re.findall(r'\d+', content)
                if numbers:
                    score = int(numbers[0])
                    if 1 <= score <= 5:
                        return str(score)
                    else:
                        # 评分不在范围内，返回原始内容
                        return content
                else:
                    # 无法提取数字，返回原始内容
                    return content
            else:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                    continue
                return None
        except Exception as e:
            # 只在最后一次尝试失败时打印错误
            if attempt == max_retries - 1:
                print(f"API 调用失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
                continue
            return None

    return None


def evaluate_single_sample(
    task: Tuple[int, Dict[str, Any], OpenAI, str, int, int]
) -> Tuple[int, Dict[str, Any]]:
    """
    评估单个样本的多样性（用于并行处理）

    Args:
        task: 包含 (list_idx, sample, client, model_name, max_retries, timeout) 的元组

    Returns:
        (list_idx, result_dict) 元组
    """
    list_idx, sample, client, model_name, max_retries, timeout = task
    
    idx = sample.get("idx", -1)
    question = sample.get("question", "")
    code = sample.get("code", [])

    # 确保有 16 个响应
    if len(code) != 16:
        # 如果响应数量不足，用空字符串填充
        code = code + [""] * (16 - len(code))
    elif len(code) > 16:
        # 如果响应数量过多，只取前 16 个
        code = code[:16]

    # 创建提示
    prompt = create_diversity_prompt(question, code)

    # 调用 API
    diversity_score = call_api(client, model_name, prompt, max_retries, timeout)

    # 构建结果
    result = {
        "idx": idx,
        "question": question,
        "diversity_score": diversity_score,
        "num_responses": len(code),
    }
    
    return (list_idx, result)


def evaluate_diversity(
    samples: List[Dict[str, Any]],
    client: OpenAI,
    model_name: str,
    max_retries: int = 3,
    timeout: int = 120,
    max_workers: int = 100,
) -> List[Dict[str, Any]]:
    """
    评估样本的多样性（使用并行处理）

    Args:
        samples: 样本列表
        client: OpenAI 客户端实例
        model_name: 模型名称
        max_retries: 最大重试次数
        timeout: 超时时间
        max_workers: 最大并发线程数，用于并行 API 调用

    Returns:
        包含多样性评分的样本列表
    """
    total = len(samples)
    
    print(f"\n{'='*80}")
    print(f"开始评估 {total} 个样本的多样性...")
    print(f"使用 API 模型: {model_name}")
    print(f"并行调用数量: {max_workers}")
    print(f"{'='*80}\n")
    
    # 准备任务列表
    tasks = [
        (i, sample, client, model_name, max_retries, timeout)
        for i, sample in enumerate(samples)
    ]
    
    # 使用线程池并行执行
    results = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(evaluate_single_sample, task): task[0]
            for task in tasks
        }
        
        # 使用 tqdm 显示进度
        with tqdm(total=len(tasks), desc="并行评估多样性") as pbar:
            for future in as_completed(future_to_idx):
                try:
                    list_idx, result = future.result()
                    results[list_idx] = result
                except Exception as e:
                    # 只在出现错误时打印，避免过多输出
                    list_idx = future_to_idx[future]
                    # 获取原始样本信息
                    original_sample = tasks[list_idx][1]
                    results[list_idx] = {
                        "idx": original_sample.get("idx", -1),
                        "question": original_sample.get("question", ""),
                        "diversity_score": None,
                        "num_responses": len(original_sample.get("code", [])),
                    }
                finally:
                    pbar.update(1)
    
    return results


def calculate_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    计算统计信息

    Args:
        results: 结果列表

    Returns:
        统计信息字典
    """
    scores = []
    for result in results:
        score = result.get("diversity_score")
        if score is not None:
            try:
                # 尝试提取数字
                import re
                numbers = re.findall(r'\d+', str(score))
                if numbers:
                    scores.append(int(numbers[0]))
            except (ValueError, TypeError):
                pass

    if not scores:
        return {
            "total_samples": len(results),
            "valid_scores": 0,
            "average_score": None,
            "score_distribution": {},
        }

    score_distribution = {}
    for score in range(1, 6):
        score_distribution[score] = scores.count(score)

    return {
        "total_samples": len(results),
        "valid_scores": len(scores),
        "average_score": sum(scores) / len(scores) if scores else None,
        "score_distribution": score_distribution,
        "min_score": min(scores) if scores else None,
        "max_score": max(scores) if scores else None,
    }


def find_input_file(
    output_dir: str,
    data_name: str,
    split: str,
    prompt_type: str,
    num_test_sample: int,
    seed: int,
    temperature: float,
    start: int,
    end: int,
) -> Optional[str]:
    """
    查找输入文件，自动检测 prompt_type

    Args:
        output_dir: 输出目录
        data_name: 数据集名称
        split: 数据集分割
        prompt_type: 提示类型（可能被覆盖）
        num_test_sample: 测试样本数量
        seed: 随机种子
        temperature: 温度参数
        start: 起始索引
        end: 结束索引

    Returns:
        输入文件路径，如果不存在返回 None
    """
    # 对于 gpqa_diamond，尝试使用 qwen25-math-cot-gpqa
    prompt_types = [prompt_type]
    if data_name == "gpqa_diamond":
        prompt_types.insert(0, "qwen25-math-cot-gpqa")

    for pt in prompt_types:
        out_file_prefix = (
            f"{split}_{pt}_{num_test_sample}_seed{seed}_t{temperature}"
        )
        input_file = (
            f"{output_dir}/{data_name}/{out_file_prefix}_s{start}_e{end}.jsonl"
        )
        if os.path.exists(input_file):
            return input_file

    # 如果都不存在，返回默认路径
    out_file_prefix = (
        f"{split}_{prompt_type}_{num_test_sample}_seed{seed}_t{temperature}"
    )
    return f"{output_dir}/{data_name}/{out_file_prefix}_s{start}_e{end}.jsonl"


def main() -> None:
    """主函数"""
    args = parse_args()

    # 从 api_url 中提取 base_url（去掉 /chat/completions 部分）
    base_url = args.api_url
    if base_url.endswith("/chat/completions"):
        base_url = base_url[:-len("/chat/completions")]
    elif base_url.endswith("/v1/chat/completions"):
        base_url = base_url[:-len("/v1/chat/completions")] + "/v1"
    elif not base_url.endswith("/v1"):
        # 如果 URL 不包含 /v1，确保添加
        if not base_url.endswith("/"):
            base_url += "/"
        base_url += "v1"

    # 初始化 OpenAI 客户端
    client = OpenAI(
        api_key=args.api_key,
        base_url=base_url,
    )
    print(f"初始化 OpenAI 客户端，base_url: {base_url}")

    # 确定输入文件路径
    data_list = args.data_name.split(",")
    results_summary = []

    for data_name in data_list:
        data_name = data_name.strip()
        print(f"\n{'='*50}")
        print(f"处理数据集: {data_name}")
        print(f"{'='*50}")

        # 查找输入文件（自动检测 prompt_type）
        input_file = find_input_file(
            args.output_dir,
            data_name,
            args.split,
            args.prompt_type,
            args.num_test_sample,
            args.seed,
            args.temperature,
            args.start,
            args.end,
        )

        # 检查文件是否存在
        if not os.path.exists(input_file):
            print(f"警告: 输入文件不存在: {input_file}")
            print("跳过该数据集")
            continue

        # 加载样本
        print(f"加载文件: {input_file}")
        samples = list(load_jsonl(input_file))
        print(f"加载了 {len(samples)} 个样本")

        if len(samples) == 0:
            print("没有样本需要处理，跳过")
            continue

        # 评估多样性
        diversity_results = evaluate_diversity(
            samples,
            client,
            args.model_name,
            args.max_retries,
            args.timeout,
            args.max_workers,
        )

        # 计算统计信息
        statistics = calculate_statistics(diversity_results)

        # 保存结果
        output_dir = f"{args.output_dir}/{data_name}"
        os.makedirs(output_dir, exist_ok=True)

        # 保存每个问题的评分结果
        result_file = input_file.replace(".jsonl", "_diversity.jsonl")
        with open(result_file, "w", encoding="utf-8") as f:
            for result in diversity_results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"保存结果到: {result_file}")

        # 保存统计文件
        stats_file = input_file.replace(".jsonl", "_diversity_stats.json")
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(statistics, f, indent=4, ensure_ascii=False)
        print(f"保存统计信息到: {stats_file}")

        # 打印统计信息
        print(f"\n统计信息:")
        print(f"  总样本数: {statistics['total_samples']}")
        print(f"  有效评分数: {statistics['valid_scores']}")
        if statistics["average_score"] is not None:
            print(f"  平均多样性评分: {statistics['average_score']:.2f}")
            print(f"  最低评分: {statistics['min_score']}")
            print(f"  最高评分: {statistics['max_score']}")
            print(f"  评分分布:")
            for score in range(1, 6):
                count = statistics["score_distribution"].get(score, 0)
                percentage = (
                    count / statistics["valid_scores"] * 100
                    if statistics["valid_scores"] > 0
                    else 0
                )
                print(f"    评分 {score}: {count} ({percentage:.1f}%)")

        results_summary.append(
            {
                "data_name": data_name,
                "statistics": statistics,
            }
        )

    # 打印总体摘要
    if len(results_summary) > 1:
        print(f"\n{'='*50}")
        print("总体摘要")
        print(f"{'='*50}")
        for summary in results_summary:
            data_name = summary["data_name"]
            stats = summary["statistics"]
            if stats["average_score"] is not None:
                print(
                    f"{data_name}: 平均多样性评分 = {stats['average_score']:.2f} "
                    f"(有效样本: {stats['valid_scores']}/{stats['total_samples']})"
                )


if __name__ == "__main__":
    main()

