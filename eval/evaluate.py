import argparse
import numpy as np
from tqdm import tqdm
from pebble import ProcessPool
from concurrent.futures import TimeoutError

from grader import *

from parser import *
from utils import load_jsonl
from python_executor import PythonExecutor


def evaluate(data_name, prompt_type, samples: list=None, file_path: str=None, max_num_samples=None, execute=False):
    assert samples or file_path, "samples or file_path must be provided"
    if not samples:
        samples = list(load_jsonl(file_path))
    if 'idx' in samples[0]:
        samples = {sample['idx']: sample for sample in samples}.values()
        samples = sorted(samples, key=lambda x: x['idx']) 
    else:
        samples = [dict(idx=idx, **sample) for idx, sample in enumerate(samples)]

    if max_num_samples:
        print(f"max_num_samples: {max_num_samples} / {len(samples)}")
        samples = samples[:max_num_samples]
    
    # parse gt
    for sample in samples:
        sample['gt_cot'], sample['gt'] = parse_ground_truth(sample, data_name)
    params = [(idx, pred, sample['gt']) for idx, sample in enumerate(samples) for pred in sample['pred']]

    scores = []
    timeout_cnt = 0 

    with ProcessPool(max_workers=1) as pool:
        future = pool.map(math_equal_process, params, timeout=3)
        iterator = future.result()
        with tqdm(total=len(samples), desc="Evaluate") as progress_bar:
            while True:
                try:
                    result = next(iterator)
                    scores.append(result)
                except StopIteration:
                    break
                except TimeoutError as error:
                    print(error)
                    scores.append(False)
                    timeout_cnt += 1
                except Exception as error:
                    print(error.traceback)
                    exit()
                progress_bar.update(1) 

    idx = 0
    score_mat = []
    for sample in samples:
        sample['score'] = scores[idx: idx+len(sample['pred'])]
        assert len(sample['score']) == len(sample['pred'])
        score_mat.append(sample['score'])
        idx += len(sample['pred'])

    max_len = max([len(s) for s in score_mat]) if score_mat else 0

    for i, s in enumerate(score_mat):
        if len(s) < max_len:
            score_mat[i] = s + [s[-1]] * (max_len - len(s)) # pad

    # output mean of each column of scores
    col_means= np.array(score_mat).mean(axis=0)
    mean_score = list(np.round(col_means * 100, decimals=1))

    # Calculate three metrics for n_sampling
    n_sampling = max_len if max_len > 0 else 1
    
    # 1. avg@n_sampling: average accuracy across all answers
    avg_at_n = np.round(np.mean(scores) * 100, decimals=1) if scores else 0.0
    
    # 2. pass@n_sampling: at least one answer is correct
    pass_at_n = np.round(np.mean([any(s) for s in score_mat]) * 100, decimals=1) if score_mat else 0.0
    
    # 3. maj@n_sampling: majority voting accuracy
    maj_at_n = 0.0
    if score_mat:
        maj_correct = 0
        for i, sample in enumerate(samples):
            preds = sample['pred']
            sample_scores = sample['score']
            
            # Count occurrences of each answer
            answer_counts = {}
            answer_correctness = {}
            for pred, score in zip(preds, sample_scores):
                # Normalize prediction for comparison (convert to string)
                pred_str = str(pred).strip()
                if pred_str not in answer_counts:
                    answer_counts[pred_str] = 0
                    answer_correctness[pred_str] = score
                answer_counts[pred_str] += 1
            
            # Find majority answer (if tie, prefer correct one)
            if answer_counts:
                max_count = max(answer_counts.values())
                majority_answers = [ans for ans, count in answer_counts.items() if count == max_count]
                
                # If multiple answers have same count, prefer correct one
                maj_is_correct = False
                for ans in majority_answers:
                    if answer_correctness[ans]:
                        maj_is_correct = True
                        break
                
                # If no correct answer in majority, use first one
                if not maj_is_correct and majority_answers:
                    maj_is_correct = answer_correctness[majority_answers[0]]
                
                if maj_is_correct:
                    maj_correct += 1
        
        maj_at_n = np.round((maj_correct / len(samples)) * 100, decimals=1) if samples else 0.0

    result_json = {
        "num_samples": len(samples),
        "num_scores": len(scores),
        "timeout_samples": timeout_cnt,
        "empty_samples": len([s for s in samples if not s['pred'][-1]]),
        "acc": mean_score[0] if mean_score else 0.0,
        f"avg@{n_sampling}": avg_at_n,
        f"maj@{n_sampling}": maj_at_n,
        f"pass@{n_sampling}": pass_at_n
    }

    # each type score
    if "type" in samples[0]:
        type_scores = {}
        for sample in samples:
            if sample['type'] not in type_scores:
                type_scores[sample['type']] = []
            type_scores[sample['type']].append(sample['score'][-1])
        type_scores = {k: np.round(np.array(v).mean() * 100, decimals=1) for k, v in type_scores.items()}
        type_scores = {k: v for k, v in sorted(type_scores.items(), key=lambda item: item[0])}
        result_json['type_acc'] = type_scores

    print(result_json)
    return samples, result_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="math")
    parser.add_argument("--prompt_type", type=str, default="tool-integrated")
    parser.add_argument("--file_path", type=str, default=None, required=True)
    parser.add_argument("--max_num_samples", type=int, default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    evaluate(data_name=args.data_name, prompt_type=args.prompt_type, file_path=args.file_path,
             max_num_samples=args.max_num_samples, execute=args.execute)
