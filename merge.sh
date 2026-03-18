ckpt_path=/cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/PowerFlow4_boxed-Qwen2.5-MATH-1.5B-NM20K-lr3e-6/global_step_440/actor
hf_path=/cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/PowerFlow4_boxed-Qwen2.5-MATH-1.5B-NM20K-lr3e-6/global_step_440_hf
clean_path=/cephfs/chenruishuo/PowerFlow/checkpoints/PowerFlow/PowerFlow4_boxed-Qwen2.5-MATH-1.5B-NM20K-lr3e-6/global_step_440_clean

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir $ckpt_path \
    --target_dir $hf_path
wait
python clean_model.py --input_path $hf_path --output_path $clean_path
wait
rm -rf $hf_path