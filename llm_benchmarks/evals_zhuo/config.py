import os
import json as _json
import argparse
import logging
from dataclasses import dataclass, field
from transformers import AutoConfig

logger = logging.getLogger(__name__)

# --- Constants: Supported Configurations ---
SUPPORTED_DATASETS = [
    # RAG-QA-4 suite
    '2wikimqa', 'musique', 'hotpotqa', 'multihoprag',
    # Summarization
    'samsum', 'multi_news',
    # NIAH
    'needle',
]

SUPPORTED_MODELS = [
    'mistralai/Mistral-7B-Instruct-v0.2',
    'meta-llama/Meta-Llama-3.1-8B-Instruct',
    '01-ai/Yi-Coder-9B-Chat'
]

SUPPORTED_APPROACHES = [
    # Baselines
    'fr', 'naive',
    # CacheBlend: M score global top-k at fixed rate
    'cacheblend-20', 'cacheblend-15', 'cacheblend-10', 'cacheblend-5', 'cacheblend-1',
    # EPIC: head-K recomputation
    'epic-64', 'epic-32', 'epic-16', 'epic-8', 'epic-4', 'epic-2', "epic-1",
    # External-mask replay (oracle/diagnostic; via --approach external-<r>-L<n> or --method external)
    'external-20', 'external-15', 'external-10', 'external-5', 'external-1',
    # Legacy ProphetKV-flavored external-mask replay names (deprecated alias of external-<r>;
    # kept for back-compat of existing prophetkv-* result files).
    'prophetkv-20', 'prophetkv-15', 'prophetkv-10', 'prophetkv-5', 'prophetkv-1',
    # KVFocus-Static: M×U top-k at fixed rate (via --method kvfocus --solver topk)
    'kvfocus-20', 'kvfocus-15', 'kvfocus-10', 'kvfocus-5', 'kvfocus-1',
    # KVFocus-S explicit variant (kvfocus-<r> == kvfocus-s-<r> alias):
    #   kvfocus-s-<r>[-L<chk>]
    'kvfocus-s-15',
]


def _build_approach_from_method(args) -> str:
    """Build approach string from --method style CLI args for result file naming."""
    m = args.method

    if m == "fr":
        return "fr"
    if m == "naive":
        return "naive"

    if m == "epic":
        if args.epic_k is not None:
            return f"epic-k{args.epic_k}"
        elif args.epic_rate is not None:
            return f"epic-{int(args.epic_rate * 100)}"
        else:
            return f"epic-{int(args.recomp_ratio * 100)}"

    if m == "cacheblend":
        r = int(args.recomp_ratio * 100)
        return f"cacheblend-{r}"

    if m == "external":
        r = int(args.recomp_ratio * 100)
        return f"external-{r}"

    if m == "kvfocus":
        # If solver=topk with target_rate or no lam → fixed ratio mode
        if args.solver == "topk" and args.lam is None:
            r = args.target_rate if args.target_rate > 0 else args.recomp_ratio
            # Use 0.1% precision naming to avoid collisions for sub-percentile τ values
            # e.g., τ=0.080 → "kf-80", τ=0.085 → "kf-85", τ=0.123 → "kf-123"
            r_permille = round(r * 1000)
            base = f"kf-{r_permille}"
            # Append scorer mode suffix for ablation variants (default "mxu" = no suffix)
            scorer_mode = os.environ.get("SGLANG_KVFOCUS_SCORER_MODE", "mxu")
            if scorer_mode != "mxu":
                return f"{base}_sm-{scorer_mode}"
            return base
        # Auto mode: build descriptive string
        parts = ["kvfocus-adaptive", args.solver]
        if args.scaling != "linear":
            parts.append(f"scaling{args.scaling}")
        parts.append(f"beta{args.beta}")
        parts.append(f"eta{args.eta}")
        if args.gamma != 2.0:
            parts.append(f"gamma{args.gamma}")
        parts.append(f"rho{args.rho}")
        if args.lam is not None:
            parts.append(f"lam{args.lam}")
        if args.max_rate != 0.50:
            parts.append(f"mr{round(args.max_rate * 1000)}")
        if args.b0 > 0:
            parts.append(f"b0{args.b0}")
            if args.b0_mode != "topk":
                parts.append(args.b0_mode)
        if args.target_rate > 0:
            parts.append(f"tr{round(args.target_rate * 1000)}")
        if args.pass_mode != "reuse_full":
            parts.append(f"pm{args.pass_mode}")
        return "-".join(parts)

    return m


def check_existing_result(result_path: str, dataset: str, approach: str,
                          resume: bool = True) -> bool:
    """
    检查输出JSON是否已完成，决定是否跳过。
    利用 data.json 获取期望样本数。

    Returns: True = 跳过, False = 执行

    逻辑:
    - resume=False → 返回 False (重跑)
    - 输出文件不存在 → 返回 False
    - data.json 不存在 → 返回 False (无法判断)
    - 结果样本数 == data.json样本数 → 返回 True (跳过)
    - 结果样本数 < data.json样本数 → 删除不完整文件, 返回 False (重跑)
    """
    if not resume:
        return False

    output_json = os.path.join(result_path, f"{dataset}_{approach}.json")
    if not os.path.exists(output_json):
        return False

    data_json = os.path.join(result_path, "data.json")
    if not os.path.exists(data_json):
        return False

    try:
        ds_data = _json.load(open(data_json, encoding="utf-8"))
        if isinstance(ds_data, dict):
            expected = len(next(iter(ds_data.values())))
        else:
            expected = len(ds_data)

        result_data = _json.load(open(output_json, encoding="utf-8"))
        actual = len(result_data)

        if actual >= expected:
            logger.info(f"[Resume] {dataset}_{approach} complete ({actual}/{expected} samples), skipping.")
            return True
        else:
            logger.warning(f"[Resume] {dataset}_{approach} incomplete ({actual}/{expected} samples), deleting and re-running.")
            os.remove(output_json)
            return False
    except Exception as e:
        logger.warning(f"[Resume] Failed to check {output_json}: {e}, not skipping.")
        return False

@dataclass
class EvalConfigs:
    """
    Configuration class for the evaluation pipeline.
    """
    dataset: str
    model: str
    approach: str = ""
    model_type: str = "mistral"  # "mistral" or "qwen": determines chat template and encoding
    tot_num_data: int = 100000 # Default dataset size if limit is not set
    limit: int = -1         # New parameter: If > 0, overrides tot_num_data for quick testing
    seed: int = 42
    result_path: str = "results"
    sink_prompt: str = None
    nccl_port: int | None = None
    dump: bool = False
    warmup_with_query: bool = True  # 是否在 warmup 时包含 query (vLLM 默认 True)
    resume: bool = True  # True=跳过已完成的approach, False=覆盖重跑

    # KVFocus/CacheFlex new CLI parameters (used when --method is specified instead of --approach)
    method: str = ""            # {kvfocus, cacheblend, naive, epic, fr, external}
    solver: str = "residual_budget"  # {residual_budget, coverage, threshold, topk}
    scaling: str = "linear"     # {linear, log, none}
    beta: float = 1.0
    eta: float = 0.5
    gamma: float = 2.0
    rho: float = 0.05
    lam: float | None = None
    max_rate: float = 0.50
    n_ref: int = 11
    b0: int = 0
    b0_mode: str = "topk"       # {topk, prefix}
    num_probes: int = 5
    top_k_peak: int = 3
    target_rate: float = 0.0
    pass_mode: str = "reuse_full"  # {reuse_full, warmup_full, 3pass}
    recomp_ratio: float = 0.15
    check_layer: int = 1
    epic_k: int | None = None
    epic_rate: float | None = None
    num_distractors: int = 0  # Number of distractor articles (0=disabled, -1=same as evidence count)
    mhr_no_abstain: bool = False  # multihoprag: drop 'Insufficient Information' escape clause from sys prompt
    cacheflex_kv_mode: str = "paged"  # {paged, contiguous} KV access mode for post-check layers
    use_contiguous_old_kv: bool = False  # [Contiguous] Use old_kv to skip complementary_copy
    prefix_hash: str | None = None  # [Contiguous] Hash of the prefix for old_kv lookup

    # Hidden fields for internal use
    model_config: AutoConfig = field(init=False)

    @classmethod
    def from_cli_args(cls) -> "EvalConfigs":
        parser = argparse.ArgumentParser(description="EPIC Evaluation Engine")

        parser.add_argument("--dataset", type=str, required=True, choices=SUPPORTED_DATASETS,
                            help="Name of the dataset to evaluate.")
        parser.add_argument("--model", type=str, required=True,
                            help="HuggingFace model ID or local path.")
        parser.add_argument("--model-type", type=str, default="mistral",
                            choices=["mistral", "qwen", "llama"],  # HACK(Shizhuo) [Llama-template]
                            help="Model chat template type. Default: mistral")
        parser.add_argument("--approach", type=str, default="",
                            help="Attention/KV cache strategy (legacy format, e.g. kvfocus-5, kvfocus-adaptive-residual_budget-rho0.05-e0.5).")
        parser.add_argument("-k", "--limit", type=int, default=-1,
                            help="Only load the first K samples for quick testing. Overrides default tot_num_data.")
        parser.add_argument("--sink-prompt", type=str, default=None,
                            help="Optional system prompt to prepend during KV generation (sliced off later).")
        parser.add_argument("--nccl-port", type=int, default=None,
                            help="Optional NCCL/Torch distributed port to avoid collisions when running in parallel.")
        parser.add_argument("--result-path", type=str, default="results",
                            help="Base directory for results. Default: results")
        parser.add_argument("--dump", action="store_true")
        parser.add_argument("--warmup-with-query", action=argparse.BooleanOptionalAction, default=True,
                            help="Whether to include query in warmup. Default: True. Use --no-warmup-with-query to disable.")
        parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                            help="Skip completed approaches (check output JSON vs data.json). Use --no-resume to overwrite. Default: True")

        # New unified CLI parameters (alternative to --approach)
        parser.add_argument("--method", type=str, default="",
                            choices=["kvfocus", "cacheblend", "naive", "epic", "fr", "external"],
                            help="KV cache strategy (new unified interface).")
        parser.add_argument("--solver", type=str, default="residual_budget",
                            choices=["residual_budget", "coverage", "threshold", "topk"],
                            help="Token selection solver for kvfocus-adaptive. Default: residual_budget")
        parser.add_argument("--scaling", type=str, default="linear",
                            choices=["linear", "log", "none"],
                            help="g_N scaling mode. Default: linear")
        parser.add_argument("--beta", type=float, default=1.0,
                            help="D_probe weight. Default: 1.0")
        parser.add_argument("--eta", type=float, default=0.5,
                            help="D_peak weight. Default: 0.5")
        parser.add_argument("--gamma", type=float, default=2.0,
                            help="Saturation exponent. Default: 2.0")
        parser.add_argument("--rho", type=float, default=0.05,
                            help="Residual harm budget (residual_budget solver). Default: 0.05")
        parser.add_argument("--lam", type=float, default=None,
                            help="Cost threshold λ (coverage/threshold solver). Default: None")
        parser.add_argument("--max-rate", type=float, default=0.50,
                            help="Safety cap on recompute rate. Default: 0.50")
        parser.add_argument("--n-ref", type=int, default=11,
                            help="g_N reference segment count. Default: 11")
        parser.add_argument("--b0", type=int, default=0,
                            help="Floor tokens per segment. Default: 0")
        parser.add_argument("--b0-mode", type=str, default="topk",
                            choices=["topk", "prefix"],
                            help="Floor token selection mode. Default: topk")
        parser.add_argument("--num-probes", type=int, default=5,
                            help="Probe tokens per segment. Default: 5")
        parser.add_argument("--top-k-peak", type=int, default=3,
                            help="Top-K for D_peak. Default: 3")
        parser.add_argument("--target-rate", type=float, default=0.0,
                            help="Exact target recompute rate (topk solver). 0=use max_rate. Default: 0.0")
        parser.add_argument("--pass-mode", type=str, default="reuse_full",
                            choices=["reuse_full", "warmup_full", "3pass"],
                            help="Two-pass attention mode. Default: reuse_full")
        parser.add_argument("--recomp-ratio", type=float, default=0.15,
                            help="Fixed recompute ratio (for kvfocus-<r>/cacheblend/epic matched-rate). Default: 0.15")
        parser.add_argument("--check-layer", type=int, default=1,
                            help="Check layer index. Default: 1")
        parser.add_argument("--epic-k", type=int, default=None,
                            help="EPIC fixed-K: per-segment head tokens to recompute. Default: None")
        parser.add_argument("--epic-rate", type=float, default=None,
                            help="EPIC matched-rate: target rate to derive K. Default: None")
        parser.add_argument("--num-distractors", type=int, default=0,
                            help="Add N distractor articles to multihoprag context (-1=same as evidence count, 0=disabled). Default: 0")
        parser.add_argument("--mhr-no-abstain", action="store_true", default=False,
                            help="multihoprag: remove the 'Insufficient Information' escape clause from the system prompt "
                                 "(the answerable-only subset never has that as a correct answer). Default: off (original prompt)")
        parser.add_argument("--cacheflex-kv-mode", type=str, default="paged",
                            choices=["paged", "contiguous"],
                            help="KV access mode for CacheFlex post-check layers. "
                                 "'paged' uses page table lookup (default). "
                                 "'contiguous' gathers KV once, eliminating page table overhead. Default: paged")
        parser.add_argument("--use-contiguous-old-kv", action="store_true", default=False,
                            help="[Contiguous] Use old_kv to skip complementary_copy. Default: False")
        parser.add_argument("--prefix-hash", type=str, default=None,
                            help="[Contiguous] Hash of the prefix for old_kv lookup. Default: None")

        args = parser.parse_args()

        # Validate: --approach or --method must be specified
        if not args.approach and not args.method:
            parser.error("Either --approach or --method must be specified.")
        if args.approach and args.method:
            parser.error("--approach and --method are mutually exclusive. Use one or the other.")

        # If --method is specified, auto-generate approach string for result file naming
        if args.method and not args.approach:
            args.approach = _build_approach_from_method(args)

        return cls(**vars(args))

    def __post_init__(self):
        self._verify_args()
        # Setup result directory: results/<dataset>/<model_name>/
        dataset_dir = self.dataset
        self.result_path = os.path.join(self.result_path, dataset_dir, self.model.split("/")[-1])
        os.makedirs(self.result_path, exist_ok=True)
        
        # Load Model Config
        try:
            self.model_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
        except Exception as e:
            logger.warning(f"Could not load AutoConfig for {self.model}: {e}")

    def _verify_args(self):
        # Allow local paths or supported HF models
        is_supported = self.model in SUPPORTED_MODELS
        is_dir = os.path.isdir(self.model)
        if not (is_supported or is_dir):
            logger.warning(f"Model '{self.model}' is not in the standard supported list.")