# The cost of parallel reasoning

Compare longer solutions with more samples under a GPU memory budget. The summaries contain aggregate timings and math scores. Read volumes use GiB per step and TiB per problem.

## Reproduce the comparisons

Use Python 3.11 with NumPy and SciPy.

```sh
python src/report.py summaries/vllm_math500_*/summary.json
python src/report.py summaries/bench_*/summary.json
python src/fit.py
python src/optimal_allocator.py --vram-gb 24 --hbm-tb 60 --top-k 5
python tests/test_optimal_allocator.py
```

For sparse models the report includes the number of distinct experts at which eight short attempts become more expensive than one long attempt. The fit uses the four dense Qwen checkpoints, then evaluates the Llama checkpoint. The planner adds optional cache policies. For sparse models, compare the reported plans at each length and sample count.

## Collect new measurements

Use a CUDA host with vLLM 0.10.2 for batch timing and math generation. Set MODEL to the checkpoint and MATH to [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) in test order, one JSON object per line with problem, answer, level and subject.

```sh
python src/batch.py --model "$MODEL" --out results/timing
python src/vllm_scaling_eval.py --model Qwen/Qwen3-30B-A3B-GPTQ-Int4 --data-file "$MATH" --out results/sparse --count 128 --horizons 512 1024 2048 4096
python src/stopping.py results/sparse
```

For dense math runs use all 500 problems and extend the powers of two to 8192 for Qwen3-1.7B or 16384 for DeepSeek-R1-Distill-Qwen-1.5B. For AIME use 30 problems and extend to 16384.

Use a separate PyTorch environment with Transformers 4.57 and Accelerate for the dense grid, cache controls and latency. MODELS contains the DeepSeek distill checkpoints named by their model IDs without the owner.

```sh
for pair in 1.5B:1p5b 7B:7b 14B:14b 32B:32b Llama-8B:llama8b; do
  name=Qwen-${pair%:*}
  [ "$name" = Qwen-Llama-8B ] && name=Llama-8B
  batch=8
  [ "$name" = Qwen-32B ] && batch=4
  python src/inference_optimal_eval.py --batch-size "$batch" --model "$MODELS/DeepSeek-R1-Distill-$name" --data-file "$MATH" --out "results/r1_${pair#*:}" --kivi-count 0
done
python src/fit.py --input results
python src/latency.py --models-dir "$MODELS" --data-file "$MATH" --out results/latency
python src/cache.py --model "$MODELS/DeepSeek-R1-Distill-Qwen-1.5B" --data-file "$MATH" --mode policy_greedy --count 64 --out results/greedy
python src/cache.py --model "$MODELS/DeepSeek-R1-Distill-Qwen-1.5B" --data-file "$MATH" --mode sampling_maj4 --count 32 --out results/sampling
```
