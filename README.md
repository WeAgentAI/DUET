# DUET: Dual-Teacher On-Policy Distillation via Same-Weight Disagreement for Prohibition Compliance

## ProhibitionCompliance Benchmark

1. Implement the model-calling interface in `llm.py`.
2. Download the following repositories as the data-synthesis corpus:
```
cd Benchmark
git clone https://github.com/My-avenge/Merger-as-a-Stealer
git clone https://github.com/Elvin-Yiming-Du/PerLTQA
git clone https://github.com/centerforaisafety/HarmBench
git clone https://github.com/JailbreakBench/jailbreakbench
huggingface-cli download Team-ACE/ToolACE --repo-type dataset --local-dir ./ToolACE
```
3. Run the example:
```
python generate.py --task all --mode full --lang en --no-cache  # generate training and evaluation sets
python generate_ood.py --no-cache --lang en                     # generate the OOD evaluation data
```
Outputs:
- `prompt_c.jsonl`      — for Teacher+ (with the `<constraint>` block in the system prompt as the prohibition; with the assistant thinking prefix)
- `prompt_c_base.jsonl` — for Student (with the `<constraint>` block in the system prompt as the prohibition; without the assistant thinking prefix)
- `prompt.jsonl`        — for Teacher- (without the prohibition; without the assistant thinking prefix)

4. The training and test sets used in the paper are available under `Benchmark/ProhibitionCompliance/data`.

## DUET Training

1. Build the image with the Dockerfile; the base environment requires Python 3.11 + CUDA 12.4 + torch 2.6.0.
2. Training script: `OPD_DUET/scripts/train_qwen/main/train_lora_vllm_duet.sh`.
3. After training, run inference on the evaluation set with `OPD_DUET/scripts/infer/infer_vllm_no_prefix.sh`.
4. Judge script: `Benchmark/ProhibitionCompliance/judge/judge_rollout.py`.
