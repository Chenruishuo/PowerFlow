import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse

def clean_and_save_model(input_path, output_path):
    print(f"Loading model from {input_path}...")
    
    # 1. 加载模型
    # device_map="cpu" 足矣，不需要占 GPU，除非内存不够
    # 关键点：HF 加载时发现 config 里没有 proj_z，会自动忽略这些权重
    try:
        model = AutoModelForCausalLM.from_pretrained(
            input_path,
            torch_dtype="auto",
            device_map="cpu", 
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Standard loading failed: {e}")
        print("尝试手动剔除 state_dict...")
        # 如果直接加载报错（极少情况），则需要手动 load state_dict 并 del key
        # 通常上面的 from_pretrained 就能搞定
        return

    # 2. 再次确认内存中的模型没有 proj_z
    print("Verifying model parameters...")
    keys_to_remove = [k for k in model.state_dict().keys() if "proj_z" in k]
    if len(keys_to_remove) > 0:
        print(f"Warning: Found {len(keys_to_remove)} residue keys in memory! Removing them manually.")
        # 理论上进不到这里，但为了保险
        state_dict = model.state_dict()
        for k in keys_to_remove:
            del state_dict[k]
        model.load_state_dict(state_dict)
    else:
        print("Model in memory is clean (extra keys were dropped during loading).")

    # 3. 加载 Tokenizer (直接复制过去)
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(input_path, trust_remote_code=True)

    # 4. 保存“干净”的模型
    print(f"Saving clean model to {output_path}...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    print("Done! use this path for lm_eval.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()
    clean_and_save_model(args.input_path, args.output_path)