# KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG

NeurIPS 2026. [[arXiv:2611.36349]](https://arxiv.org/abs/2611.36349)

This repository contains the CacheFlex framework and the KVFocus selector,
implemented as a patch on top of [SGLang](https://github.com/sgl-project/sglang) v0.5.5.post3,
together with the per-request evaluation pipeline used in the paper.
Benchmark runners, LLM-as-judge scripts, and the aggregated paper tables
will be released incrementally in upcoming updates.

## Repository layout

- `sglang-main/` — the full SGLang tree (Apache-2.0, see `sglang-main/LICENSE`).
  CacheFlex/KVFocus modifications are annotated with `HACK(Shizhuo)` markers
  (36 files under `sglang-main/python/sglang/srt/`).
- `llm_benchmarks/` — evaluation entry script, configuration, and dataset
  adapters for the seven datasets used in the paper.
- `setup_datasets.sh`, `paths.sh` — dataset download and path configuration.

## Quick start

```bash
# Python >= 3.10, torch 2.9.1+cu128, tested on RTX 5090
pip install -e sglang-main/python
pip install datasets==2.20.0 jieba fuzzywuzzy rouge

source paths.sh   # point the CACHEFLEX_* env vars at your local model/data paths

SGLANG_ENABLE_CACHEFLEX=true SGLANG_DISABLE_CUDA_GRAPH=true \
CLEAR_CACHE_EACH_SAMPLE=true SGLANG_MEM_FRACTION=0.7 PYTHONPATH=. \
python -u llm_benchmarks/evals_zhuo/llm_inference_vllm_aligned_sys_prefix.py \
    --dataset hotpotqa \
    --model <path-or-hf-id-of-Mistral-7B-Instruct-v0.2> \
    --model-type mistral \
    --method naive \
    --warmup-with-query \
    -k 2 \
    --nccl-port 29100 \
    --no-resume \
    --result-path results_smoke
```

This exercises the engine and the evaluation pipeline end to end; it is not a
reproduction of the paper's full benchmark tables.

## Data preparation

```bash
bash setup_datasets.sh                                        # LongBench + MultiHop-RAG
python llm_benchmarks/data_sets/PaulGrahamEssays/download.py  # needle haystack corpus (copyrighted, not redistributed)
```

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{zhang2026kvfocus,
  title     = {KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG},
  author    = {Zhang, Shizhuo and Kan, Nuowen and Li, Chenglin and Zhang, Ruixiao and Zhao, Yifan and He, Yuanpeng and Zhang, Huixin and He, Fan and Xu, Hang and Zhang, Hao and Dai, Wenrui and Zou, Junni and Xiong, Hongkai},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## About this repository

Thank you for your interest in our work. The original implementation behind
the paper was developed during an industry internship and cannot be released
due to company policy. To support open and reproducible research, the authors
have independently re-implemented the paper's methods in this repository on
top of SGLang. The implementation follows the formulations in the paper and
has been validated against the paper's evaluation settings; benchmark results
published in this repository are produced with this code.

For convenience, you may compare (diff) this repository against the upstream
[SGLang v0.5.5.post3](https://github.com/sgl-project/sglang/tree/v0.5.5.post3)
tag to quickly identify the modifications we introduced.

## License

Apache-2.0 (see [LICENSE](LICENSE)). `sglang-main/` additionally carries the
upstream SGLang license (Apache-2.0, Copyright SGLang Team). Dataset adapters
expect data downloaded from the official dataset sources; the datasets
themselves are not redistributed here.
