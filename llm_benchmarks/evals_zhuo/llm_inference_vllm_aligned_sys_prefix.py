import os
import time
import json
import hashlib
import logging
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer
from tqdm.contrib import tenumerate

from sglang import Engine

from llm_benchmarks.data_sets.data_set import Data_set
from llm_benchmarks.evals_zhuo.utils import str2class, set_seed
from llm_benchmarks.evals_zhuo.config import EvalConfigs


# ---------------- Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark_ours_sglang_sys_prefix")


def _clean_previous_run_files(result_path: str) -> None:
    """Delete data.json from previous run, keep summary_results.txt."""
    data_json = os.path.join(result_path, "data.json")
    if os.path.exists(data_json):
        try:
            os.remove(data_json)
            logger.info(f"Removed previous data file: {data_json}")
        except Exception as e:
            logger.warning(f"Failed to remove {data_json}: {e}")


def _clear_engine_cache_strict(engine: Engine, reason: str = "") -> None:
    """
    Best-effort 清理 SGLang Engine 的缓存（优先 radix/KV 相关）。
    会打印到底调用了哪个清理接口，方便确认"真的清了"。
    """
    logger.warning(f"[CACHE] clearing engine cache... reason={reason}")

    for fn_name in ["flush_cache", "clear_cache", "reset_cache", "clear_kv_cache"]:
        fn = getattr(engine, fn_name, None)
        if callable(fn):
            try:
                fn()
                logger.warning(f"[CACHE] cleared via engine.{fn_name}()")
                return
            except Exception as e:
                logger.warning(f"[CACHE] engine.{fn_name}() failed: {e}")

    logger.warning("[CACHE] no known cache-clear API found on this Engine build.")


def _encode_segments_vllm_aligned(
    tokenizer: AutoTokenizer,
    system: str,
    mods: List[str],
    free_form: str,
) -> Tuple[List[List[int]], List[int]]:
    """
    Build token ids EXACTLY like vLLM version:

    Returns:
      seg_ids: [sys_ids, doc1_ids, doc2_ids, ..., query_ids]  # Each has BOS
      full_input_ids: flattened list of all tokens (preserving all BOS tokens)
                      with an extra newline token appended for suffix computation
    """
    # vLLM style: each segment encoded independently with default tokenizer behavior
    sys_ids = tokenizer.encode(system)  # Default behavior, typically adds BOS
    doc_ids_list = [tokenizer.encode(m) for m in mods]  # Each doc encoded independently
    query_ids = tokenizer.encode(free_form)  # Query also encoded with default behavior

    # vLLM: token_ids = [system_token_ids] + mod_token_ids + [free_form_token_ids]
    seg_ids = [sys_ids] + doc_ids_list + [query_ids]  # ✅ Include query!

    # vLLM: input_ids = flatten, keeping ALL tokens (including all BOS tokens)
    full_input_ids = []
    for segment_ids in seg_ids:
        full_input_ids.extend(segment_ids)

    # HACK(Shizhuo): Append an Answer suffix to ensure at least one token in suffix
    # This guarantees that even with naive method (compute_range=(0,0)),
    # there will be at least one token to compute
    answer_suffix_token = tokenizer.encode("\nAnswer:\n", add_special_tokens=False)
    full_input_ids.extend(answer_suffix_token)

    return seg_ids, full_input_ids


def _detect_qwen_no_think_suffix(tokenizer: AutoTokenizer) -> Tuple[List[int], int]:
    """
    Detect suffix token ids and length for Qwen models with thinking disabled.

    Suffix = <|im_end|>\\n + generation_prompt (with no-think markers)
    Qwen2.5: 2 + 3 = 5 tokens  (<|im_end|>\\n<|im_start|>assistant\\n)
    Qwen3:   2 + 7 = 9 tokens  (<|im_end|>\\n<|im_start|>assistant\\nऄ\\n\\nឦ\\n\\n)

    Qwen3 requires no-think markers (ाथं/_restore) to prevent the model from
    generating a thinking block before the answer. Without these markers,
    Qwen3 outputs <|think|>...reasoning...<|/think|> before the answer,
    which pollutes F1 scoring.

    Returns:
      (suffix_ids, suffix_len) — suffix token ids and their count
    """
    end_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)

    # Use apply_chat_template to get the correct generation prompt tokens.
    # enable_thinking=False ensures Qwen3 includes no-think markers.
    test_msgs = [{"role": "user", "content": "x"}]
    ids_with = tokenizer.apply_chat_template(
        test_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    ids_without = tokenizer.apply_chat_template(
        test_msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False
    )
    gen_prompt_ids = ids_with[len(ids_without):]

    suffix_ids = end_ids + gen_prompt_ids
    suffix_len = len(suffix_ids)
    logger.info(
        f"[Qwen] Detected no-think suffix: len={suffix_len} "
        f"(end={len(end_ids)} + gen_prompt={len(gen_prompt_ids)}), "
        f"ids={suffix_ids}"
    )
    return suffix_ids, suffix_len


def _encode_segments_qwen(
    tokenizer: AutoTokenizer,
    dataset_sys_prompt: str,
    mods: List[str],
    free_form: str,
) -> Tuple[List[List[int]], List[int], List[List[int]], List[int], int]:
    """
    Build token ids for Qwen models using ChatML template.

    Segment split:
      seg[0]: <|im_start|>system\\n{default_sys}<|im_end|>\\n
      seg[1]: <|im_start|>user\\n{dataset_sys_prompt}{doc1}
      seg[2]: {doc2}
      ...
      seg[-1]: {query} + suffix (no-think for Qwen3)

    Suffix = <|im_end|>\\n + generation_prompt (with no-think markers for Qwen3):
      Qwen2.5: 5 tokens  (<|im_end|>\\n<|im_start|>assistant\\n)
      Qwen3:   9 tokens  (above + अ\\n\\nॢ\\n\\n to disable thinking)

    Returns:
      seg_ids, full_input_ids, plain_doc_ids_list, plain_query_ids, suffix_len
    """
    default_sys = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

    # 1. Encode each segment independently, then concatenate into full_ids.
    sys_user_prefix = f"<|im_start|>system\n{default_sys}<|im_end|>\n<|im_start|>user\n{dataset_sys_prompt}"

    seg0_ids = tokenizer.encode(sys_user_prefix, add_special_tokens=False)
    doc_ids_list = [tokenizer.encode(m, add_special_tokens=False) for m in mods]
    query_ids = tokenizer.encode(free_form, add_special_tokens=False)

    # Detect suffix with no-think markers using apply_chat_template
    suffix_ids, suffix_len = _detect_qwen_no_think_suffix(tokenizer)

    # 2. Build seg_ids
    seg_ids = [seg0_ids] + doc_ids_list + [query_ids + suffix_ids]

    # 3. Build full_ids by concatenation (boundary-precise)
    full_ids = list(seg0_ids)
    for doc_ids in doc_ids_list:
        full_ids.extend(doc_ids)
    full_ids.extend(query_ids)
    full_ids.extend(suffix_ids)

    # 4. plain_doc_ids_list = same as doc_ids_list (docs have no ChatML wrapper)
    plain_doc_ids_list = doc_ids_list
    plain_query_ids = query_ids

    assert len(seg_ids) == len(mods) + 2, \
        f"Expected {len(mods) + 2} segments, got {len(seg_ids)}"

    logger.info(
        f"[Qwen] Encoded segments: prefix={len(seg_ids[0])}, "
        f"docs={[len(s) for s in seg_ids[1:-1]]}, query+suffix={len(seg_ids[-1])}, "
        f"full={len(full_ids)}, suffix_len={suffix_len}"
    )

    return seg_ids, full_ids, plain_doc_ids_list, plain_query_ids, suffix_len


# HACK(Shizhuo) [Llama-template]: =======================================================
# Llama-3.1-Instruct 需要其官方 chat template（否则不跟随指令 → F1 地板）。镜像
# _encode_segments_qwen 的分段口径，换成 Llama header 标记。生成 suffix =
# <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n。BOS=<|begin_of_text|>。
def _encode_segments_llama(
    tokenizer: AutoTokenizer,
    dataset_sys_prompt: str,
    mods: List[str],
    free_form: str,
) -> Tuple[List[List[int]], List[int], List[List[int]], List[int], int]:
    """Llama-3.1 chat-template 分段（seg0=sys+user header+dataset_sys；docs；query+assistant suffix）。"""
    default_sys = "You are a helpful assistant."
    sys_user_prefix = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{default_sys}"
        f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{dataset_sys_prompt}"
    )
    seg0_ids = tokenizer.encode(sys_user_prefix, add_special_tokens=False)
    doc_ids_list = [tokenizer.encode(m, add_special_tokens=False) for m in mods]
    query_ids = tokenizer.encode(free_form, add_special_tokens=False)
    suffix_ids = tokenizer.encode(
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False
    )
    suffix_len = len(suffix_ids)
    seg_ids = [seg0_ids] + doc_ids_list + [query_ids + suffix_ids]
    full_ids = list(seg0_ids)
    for d in doc_ids_list:
        full_ids.extend(d)
    full_ids.extend(query_ids)
    full_ids.extend(suffix_ids)
    logger.info(
        f"[Llama] Encoded segments: prefix={len(seg_ids[0])}, "
        f"docs={[len(s) for s in seg_ids[1:-1]]}, query+suffix={len(seg_ids[-1])}, "
        f"full={len(full_ids)}, suffix_len={suffix_len}"
    )
    return seg_ids, full_ids, doc_ids_list, query_ids, suffix_len
# HACK(Shizhuo) [Llama-template] end ===================================================


def _parse_approach(approach: str) -> Dict[str, Any]:
    """
    Map vLLM-side approach naming to sglang-side method config.

    Supports both new unified CLI and legacy approach strings (with deprecation warning).
    New format: kvfocus-adaptive-<solver>-<params> (e.g. kvfocus-adaptive-residual_budget-rho0.05-e0.5)
    Legacy v7 param format (e.g. kvfocus-adaptive-v7-rho0.05-e0.5) still works but emits a warning.
    """
    if approach == "fr":
        return {"mode": "fr", "method": None}

    if approach == "naive":
        return {"mode": "multiseg", "method": "naive"}

    if approach.startswith("epic-"):
        k_str = approach.split("-")[-1]
        if k_str.startswith("k"):
            # Fixed-K: epic-k2, epic-k4, epic-k8, epic-k16, epic-k32
            k = int(k_str[1:])
            return {"mode": "multiseg", "method": "epic", "epic_k": k}
        else:
            # Matched-rate: epic-1, epic-5, epic-10, epic-15 (K computed at runtime)
            rate = int(k_str) / 100.0
            return {"mode": "multiseg", "method": "epic", "epic_rate": rate}

    if approach.startswith("cacheblend-"):
        parts = approach.split("-")

        try:
            r = int(parts[1]) / 100.0
        except (IndexError, ValueError):
            raise ValueError(f"Invalid cacheblend format: {approach}. Expected cacheblend-<int>...")

        check_layer = 1  # Default value
        for p in parts[2:]:
            if p.startswith("L"):
                try:
                    check_layer = int(p[1:])
                except ValueError:
                    pass

        return {"mode": "multiseg", "method": "cacheblend", "recomp_ratio": r, "check_layer": check_layer}

    if approach.startswith("cacheflex-"):
        r = int(approach.split("-")[-1]) / 100.0
        return {"mode": "multiseg", "method": "cacheflex", "recomp_ratio": r}

    # HACK(Shizhuo) [ProphetKV-Probe]: prophetkv-probe[-D<deep>][-L<chk>]
    #   = ProphetKV Stage-I full-layer reused-K probe. docs walk naive KV (reuse ALL doc KV,
    #     compute nothing → zero context recompute), query=full. The radix `_prophetkv_probe_step`
    #     gathers the reused K at every layer × the **real user query Q** → U → dump (faithful to
    #     ProphetKV arXiv 2602.02579 §4.2-4.3: online attention of the real query, NOT any
    #     offline prior; see radix "FAITHFUL real query").
    #   -D<deep> is accepted for backward compatibility with existing result-directory names;
    #     the probe gathers per-layer and does not consume this value.
    #   MUST return before the deprecated 'prophetkv-' external alias (below), otherwise the
    #     approach string is misparsed as an external replay.
    if approach.startswith("prophetkv-probe"):
        parts = approach.split("-")  # ["prophetkv","probe"(,"D27"(,"L1")]]
        check_layer = 1
        deep_layer = None
        for p in parts[2:]:
            if p.startswith("D"):
                try:
                    deep_layer = int(p[1:])
                except ValueError:
                    pass
            elif p.startswith("L"):
                try:
                    check_layer = int(p[1:])
                except ValueError:
                    pass
        return {
            "mode": "multiseg", "method": "prophetkv_probe", "check_layer": check_layer,
            "kvfocus_variant": "prophetkv-probe",
            "deep_layer": deep_layer,
            "num_probes": 5,
        }

    # HACK(Shizhuo) [External-mask]: external-mask replay path (NOT ProphetKV the method).
    # Canonical prefix = 'external-'. Legacy 'prophetkv-' kept as a DEPRECATED alias
    # (历史命名 = external; 'prophetkv-' 名字现保留给真 ProphetKV probe 方法)。
    #   external-15      → check_layer=0 (== legacy layer-0 pre-slice, 退化向 naive!)
    #   external-15-L14  → compute-all 到 layer 14 再按外部 mask 稀疏化 (check_layer 扫描实验)
    # 外部 mask 经 EXTERNAL_MASK_DIR 注入。
    if approach.startswith("external-") or approach.startswith("prophetkv-"):
        if approach.startswith("prophetkv-"):
            warnings.warn(
                f"approach prefix 'prophetkv-' is DEPRECATED for the external-mask replay path; "
                f"rename to 'external-{approach.split('-', 1)[1]}'. The 'prophetkv-' name is reserved "
                f"for the dedicated ProphetKV probe method.",
                stacklevel=2,
            )
        parts = approach.split("-")
        # r 允许小数: external-0.5-L1 = 0.5% 重算率。整数输入行为逐字不变 (float("15")/100 == 0.15)。
        r = float(parts[1]) / 100.0
        check_layer = 0
        for p in parts[2:]:
            if p.startswith("L"):
                try:
                    check_layer = int(p[1:])
                except ValueError:
                    pass
        if check_layer == 0:
            warnings.warn(
                f"external approach '{approach}' resolved check_layer=0 (legacy layer-0 pre-slice), "
                f"which degrades toward naive — use '-L<n>' with n>=1 (e.g. external-15-L1).",
                stacklevel=2,
            )
        return {"mode": "multiseg", "method": "external", "recomp_ratio": r, "check_layer": check_layer}

    if approach.startswith("kf-"):
        # KF-fixed permille format: kf-80 → τ=0.080, kf-150 → τ=0.150
        r_permille = int(approach.split("-")[-1])
        r = r_permille / 1000.0
        return {
            "mode": "multiseg", "method": "kvfocus",
            "recomp_ratio": r, "check_layer": 1,
            "solver": "topk", "scaling": "none", "beta": 0.0, "eta": 0.0,
            "target_rate": r, "max_rate": 0.50, "rho": 0.05, "gamma": 2.0,
            "n_ref": 11, "num_probes": 5, "top_k_peak": 3, "pass_mode": "warmup_full",
        }

    # HACK(Shizhuo) [KVFocus] pure-config approach (paper-clean naming):
    #   r<rate>-S[-L<chk>] -> shallow (KVFocus-S). Method label = dir prefix; this = pure config.
    # =========================================================================
    import re as _re
    _rm = _re.match(r"^r(\d+)-S(?:-L(\d+))?$", approach)
    if _rm:
        r = int(_rm.group(1)) / 100.0
        check_layer = int(_rm.group(2)) if _rm.group(2) else 1
        return {
            "mode": "multiseg", "method": "kvfocus", "recomp_ratio": r, "check_layer": check_layer,
            "kvfocus_variant": "s",
            "solver": "topk", "scaling": "none", "beta": 0.0, "eta": 0.0,
            "target_rate": r, "max_rate": 0.50, "rho": 0.05, "gamma": 2.0,
            "n_ref": 11, "num_probes": 5, "top_k_peak": 3, "pass_mode": "warmup_full",
        }
    # =========================================================================

    # HACK(Shizhuo) [KVFocus] legacy approach alias (kept so existing dirs/scripts still parse)
    # =========================================================================
    # KVFocus-S explicit variant. MUST precede the generic `kvfocus-` branch
    # (kvfocus-s-15 also startswith "kvfocus-").
    #   kvfocus-s-<r>[-L<chk>] -> shallow (= legacy kvfocus-<r>, online q@check_layer)
    if approach.startswith("kvfocus-s-"):
        parts = approach.split("-")
        try:
            r = int(parts[2]) / 100.0
        except (IndexError, ValueError):
            raise ValueError(
                f"Invalid kvfocus-s format: {approach}. "
                f"Expected kvfocus-s-<int>[-L<chk>]")
        check_layer = 1
        for p in parts[3:]:
            if p.startswith("L"):
                try:
                    check_layer = int(p[1:])
                except ValueError:
                    pass
        return {
            "mode": "multiseg", "method": "kvfocus", "recomp_ratio": r, "check_layer": check_layer,
            "kvfocus_variant": "s",
            "solver": "topk", "scaling": "none", "beta": 0.0, "eta": 0.0,
            "target_rate": r, "max_rate": 0.50, "rho": 0.05, "gamma": 2.0,
            "n_ref": 11, "num_probes": 5, "top_k_peak": 3, "pass_mode": "warmup_full",
        }
    # =========================================================================

    if approach.startswith("kvfocus-"):
        parts = approach.split("-")
        if parts[1] == "adaptive":
            # KVFocus-Adaptive: adaptive threshold over normalized M×U scores
            check_layer = 1
            # New defaults
            solver = "residual_budget"
            scaling = "linear"
            beta = 1.0
            eta = 0.5
            gamma = 2.0
            rho = 0.05
            lam = 0.01  # default lambda (for coverage/threshold)
            max_rate = 0.50
            n_ref = 11
            b0 = 0
            b0_mode = "topk"
            top_k_peak = 3
            target_rate = 0.0
            pass_mode = "reuse_full"
            num_probes = 5

            _used_legacy = False

            i = 2
            while i < len(parts):
                p = parts[i]
                if p.startswith("L"):
                    try:
                        check_layer = int(p[1:])
                    except ValueError:
                        pass
                # New unified parameter names
                elif p in ("residual_budget", "coverage", "threshold", "topk"):
                    solver = p
                elif p in ("linear", "log", "none"):
                    scaling = p
                elif p.startswith("beta"):
                    try:
                        beta = float(p[4:])
                    except ValueError:
                        pass
                elif p.startswith("eta"):
                    try:
                        eta = float(p[3:])
                    except ValueError:
                        pass
                elif p.startswith("gamma"):
                    try:
                        gamma = float(p[5:])
                    except ValueError:
                        pass
                elif p.startswith("rho"):
                    try:
                        rho = float(p[3:])
                    except ValueError:
                        pass
                elif p.startswith("lam"):
                    try:
                        lam = float(p[3:])
                    except ValueError:
                        pass
                elif p.startswith("mr"):
                    try:
                        max_rate = int(p[2:]) / 1000.0
                    except ValueError:
                        pass
                elif p.startswith("nr"):
                    try:
                        n_ref = int(p[2:])
                    except ValueError:
                        pass
                elif p.startswith("b") and not p.startswith("bt") and not p.startswith("b0"):
                    try:
                        b0 = int(p[1:])
                    except ValueError:
                        pass
                elif p.startswith("b0"):
                    if p == "b0prefix":
                        b0_mode = "prefix"
                    else:
                        try:
                            b0 = int(p[2:])
                        except ValueError:
                            pass
                elif p.startswith("kp"):
                    try:
                        num_probes = int(p[2:])
                    except ValueError:
                        pass
                elif p.startswith("kpK"):
                    try:
                        top_k_peak = int(p[3:])
                    except ValueError:
                        pass
                elif p.startswith("tr"):
                    try:
                        target_rate = int(p[2:]) / 1000.0
                    except ValueError:
                        pass
                elif p.startswith("pm"):
                    pass_mode = p[2:]  # "reuse_full" or "warmup_full" or "3pass"
                # Legacy parameter names (backward compat)
                elif p == "v3":
                    _used_legacy = True
                    solver = "threshold"
                    scaling = "log"
                    beta = 0.0
                    eta = 0.0
                elif p == "v5":
                    _used_legacy = True
                    solver = "threshold"
                    beta = 1.0
                elif p == "v6":
                    _used_legacy = True
                    solver = "coverage"
                    beta = 1.0
                elif p == "v7":
                    _used_legacy = True
                    solver = "residual_budget"
                    beta = 1.0
                elif p.startswith("a") and not p.startswith("auto"):
                    _used_legacy = True
                    try:
                        beta = float(p[1:])  # legacy: alpha → beta
                    except ValueError:
                        pass
                elif p.startswith("e"):
                    try:
                        eta = float(p[1:])
                    except ValueError:
                        pass
                elif p.startswith("bt"):
                    _used_legacy = True
                    # bt (auto_beta) is DEPRECATED — the auto_beta mode was removed
                    import warnings
                    warnings.warn(f"Legacy 'bt' flag in approach '{approach}' is deprecated (auto_beta removed)", stacklevel=2)
                elif p.startswith("g"):
                    try:
                        gamma = float(p[1:])
                    except ValueError:
                        pass
                elif p == "pf":
                    b0_mode = "prefix"
                i += 1

            if _used_legacy:
                import warnings
                warnings.warn(
                    f"Legacy approach format '{approach}' is deprecated. "
                    f"Use new format: kvfocus-adaptive-{solver}-scaling{scaling}-beta{beta}-eta{eta}-rho{rho}",
                    stacklevel=2,
                )

            return {
                "mode": "multiseg", "method": "kvfocus",
                "recomp_ratio": 1.0,
                "check_layer": check_layer,
                "solver": solver,
                "scaling": scaling,
                "beta": beta,
                "eta": eta,
                "gamma": gamma,
                "rho": rho,
                "lam": lam,
                "max_rate": max_rate,
                "n_ref": n_ref,
                "b0": b0,
                "b0_mode": b0_mode,
                "num_probes": num_probes,
                "top_k_peak": top_k_peak,
                "target_rate": target_rate,
                "pass_mode": pass_mode,
            }
        # Fixed ratio mode: kvfocus-1, kvfocus-5, kvfocus-15
        try:
            r = int(parts[1]) / 100.0
        except (IndexError, ValueError):
            raise ValueError(f"Invalid kvfocus format: {approach}. Expected kvfocus-<int>...")
        check_layer = 1
        for p in parts[2:]:
            if p.startswith("L"):
                try:
                    check_layer = int(p[1:])
                except ValueError:
                    pass
        return {
            "mode": "multiseg", "method": "kvfocus", "recomp_ratio": r, "check_layer": check_layer,
            "kvfocus_variant": "s",  # HACK(Shizhuo) [KVFocus]: legacy kvfocus-<r> == kvfocus-s-<r>
            "solver": "topk", "scaling": "none", "beta": 0.0, "eta": 0.0,
            "target_rate": r, "max_rate": 0.50, "rho": 0.05, "gamma": 2.0,
            "n_ref": 11, "num_probes": 5, "top_k_peak": 3, "pass_mode": "warmup_full",
        }

    raise ValueError(f"Unknown approach: {approach}")


def _build_sources_config_sys_prefix(
    seg_ids: List[List[int]],  # [sys_ids, doc1_ids, doc2_ids, ..., query_ids]
    method_cfg: Dict[str, Any],
    sys_token_len: int,  # sys_ids 的长度（包含 BOS）
    warmup_with_query: bool = True,  # If True, query is included as a source
    suffix_len: int = 6,  # Number of suffix tokens at end of seg_ids[-1] that must always recompute
    # HACK(Shizhuo) [Scenario-Chunking] Scenario-2: every K-th doc forced to method="full".
    # 0 = disabled (default, byte-identical to original). Counts the CURRENT (post-rechunk) doc order.
    interleave_full: int = 0,
    # HACK(Shizhuo) [Scenario-Perturb]: warm (perturbed) doc ids for source RadixKey lookup
    # only — sys/query stay on seg_ids; warm_seg_ids None → byte-identical token_ids.
    warm_seg_ids: Optional[List[List[int]]] = None,
    # HACK(Shizhuo) [Scenario-Perturb]: set of seg indices (1-based, matching the doc loop
    # `i`) of injected distractor segments → forced to method="full". Empty → no override.
    force_full_idx: Optional[set] = None,
) -> List[Dict[str, Any]]:
    """
    Build CacheFlex Sources list for sys_prefix version.

    Key difference from vllm_aligned:
      - Each doc was warmed up with sys prefix: [sys + doc]
      - But only the doc portion (including its BOS) should be reused
      - sink_token_len = sys_token_len (skip sys part when copying)

    This ensures:
      - Doc sees sys context during warmup
      - Final KV cache matches vllm_aligned's doc KV (starts with BOS)

    When warmup_with_query=True:
      - Query is included as the last source (method=naive)
      - Query source token_ids excludes suffix (suffix always recomputes)

    Unified rule: seg_ids[-1] always includes suffix tokens. Query source token_ids
    must trim suffix_len tokens from the end so suffix is never copied (always recomputed).
    """
    sources = []

    # --- Source 1: System Prompt ---
    # sys 复用 warmup sys KV (naive)。
    _sys_method = "naive"
    sources.append({
        "token_ids": seg_ids[0],  # [<s>, sys...]
        "method": _sys_method,
        "sink_token_len": 0,
        "cached_offset": 0,
        "logical_offset": 0,  # Must start from 0
    })

    # --- Source 2...N: Documents ---
    # seg_ids = [sys, doc1, doc2, ..., query]
    # Each doc was warmed up as: [sys + doc]
    # token_ids for source = sys + doc (for KV lookup)
    # sink_token_len = sys_token_len (skip sys part when copying KV)

    # EPIC matched-rate: K = round(rate * total_cached / num_chunks), 每 chunk 重算前 K。
    # HACK(Shizhuo) [epic-chunk-uniform]: query 也当一个复用 chunk(进 budget + 前 K), 与 cacheblend
    # 口径统一(query 不特殊 full)。total/num_chunks 都含 query(= seg_ids[1:], docs + query)。
    epic_k_override = None
    if "epic_rate" in method_cfg:
        rate = method_cfg["epic_rate"]
        num_chunks = len(seg_ids) - 1  # exclude sys only → docs + query 都算 chunk
        total_cached_tokens = sum(len(seg_ids[i]) for i in range(1, len(seg_ids)))  # docs + query
        if num_chunks > 0 and total_cached_tokens > 0:
            epic_k_override = max(1, round(rate * total_cached_tokens / num_chunks))

    for i in range(1, len(seg_ids) - 1):
        # HACK(Shizhuo) [Scenario-Perturb] ============================================
        # Cache-perturbation: when a warm (perturbed) list is supplied, the source's
        # RadixKey token_ids point at the PERTURBED doc so the cache lookup hits the
        # perturbed KV. Everything else (length / offset / method / prompt) stays on
        # the original seg_ids — only the lookup key diverges (allowed: scheduler's
        # RadixKey is lookup-only, forward uses the prompt's origin_input_ids). Per-seg
        # equal-length is asserted. warm_seg_ids None → original seg_ids[0]+seg_ids[i].
        if warm_seg_ids is not None:
            assert len(warm_seg_ids[i]) == len(seg_ids[i]), (
                "[Scenario-Perturb] warm/doc length mismatch at seg "
                f"{i}: {len(warm_seg_ids[i])} vs {len(seg_ids[i])}"
            )
            _src_token_ids = warm_seg_ids[0] + warm_seg_ids[i]
        else:
            _src_token_ids = seg_ids[0] + seg_ids[i]
        # HACK(Shizhuo) [Scenario-Perturb] end =========================================
        entry = {
            "token_ids": _src_token_ids,  # sys + doc (both have BOS)
            "method": method_cfg.get("method", "naive"),
            "sink_token_len": sys_token_len,  # Skip sys part (including its BOS)
            "cached_offset": 0,
        }
        # HACK(Shizhuo) [Scenario-Chunking] ============================================
        # Scenario-2: every K-th doc is forced to method="full" (full recompute, no
        # KV reuse). Doc 1-based index within docs == seg index i (loop starts at 1),
        # so `i % interleave_full == 0` selects the K-th, 2K-th, ... doc. Applied on
        # the FINAL seg list (after any fixed-chunk rechunk) so it counts new chunks.
        # interleave_full<=0 → never triggers (default, byte-identical to original).
        # Per spec we only override `method`; all other fields stay (sglang ignores
        # kvfocus/cacheblend fields on a full-method entry) and NO budget formula
        # (e.g. epic_k_override above) is touched.
        if interleave_full and interleave_full > 0 and (i % interleave_full == 0):
            entry["method"] = "full"
        # HACK(Shizhuo) [Scenario-Chunking] end =======================================
        # HACK(Shizhuo) [Scenario-Perturb] ============================================
        # Distractor segments (injected between docs) are forced to method="full"
        # (full recompute, no KV reuse). force_full_idx carries their seg indices.
        # Placed in the SAME override block as interleave_full; the two never combine
        # (mutual exclusion is enforced at flag-read time). force_full_idx None/empty
        # → never triggers (default, byte-identical to original).
        if force_full_idx and i in force_full_idx:
            entry["method"] = "full"
        # HACK(Shizhuo) [Scenario-Perturb] end =========================================
        if epic_k_override is not None:
            entry["epic_k"] = epic_k_override
        elif "epic_k" in method_cfg:
            entry["epic_k"] = int(method_cfg["epic_k"])
        if "recomp_ratio" in method_cfg:
            entry["recomp_ratio"] = float(method_cfg["recomp_ratio"])
        if "check_layer" in method_cfg:
            entry["check_layer"] = int(method_cfg["check_layer"])
        if "solver" in method_cfg:
            entry["solver"] = method_cfg["solver"]
        if "scaling" in method_cfg:
            entry["scaling"] = method_cfg["scaling"]
        if "beta" in method_cfg:
            entry["beta"] = float(method_cfg["beta"])
        if "eta" in method_cfg:
            entry["eta"] = float(method_cfg["eta"])
        if "gamma" in method_cfg:
            entry["gamma"] = float(method_cfg["gamma"])
        if "rho" in method_cfg:
            entry["rho"] = float(method_cfg["rho"])
        if "lam" in method_cfg and method_cfg["lam"] is not None:
            entry["lam"] = float(method_cfg["lam"])
        if "max_rate" in method_cfg:
            entry["max_rate"] = float(method_cfg["max_rate"])
        if "n_ref" in method_cfg:
            entry["n_ref"] = int(method_cfg["n_ref"])
        if "b0" in method_cfg:
            entry["b0"] = int(method_cfg["b0"])
        if "b0_mode" in method_cfg:
            entry["b0_mode"] = method_cfg["b0_mode"]
        if "num_probes" in method_cfg:
            entry["num_probes"] = int(method_cfg["num_probes"])
        if "top_k_peak" in method_cfg:
            entry["top_k_peak"] = int(method_cfg["top_k_peak"])
        if "target_rate" in method_cfg:
            entry["target_rate"] = float(method_cfg["target_rate"])
        if "pass_mode" in method_cfg:
            entry["pass_mode"] = method_cfg["pass_mode"]
        # HACK(Shizhuo) [ProphetKV-Probe]: thread the probe marker into the doc source config.
        # variant "prophetkv-probe" → naive-KV forward + per-layer forward-free U hook
        # (method=prophetkv_probe → plan method=naive+kvfocus=True).
        if method_cfg.get("kvfocus_variant") == "prophetkv-probe":
            entry["kvfocus_variant"] = method_cfg["kvfocus_variant"]
            if method_cfg.get("deep_layer") is not None:
                entry["deep_layer"] = int(method_cfg["deep_layer"])
        sources.append(entry)

    # --- Source N+1: Query (if warmup_with_query=True) ---
    if warmup_with_query:
        # Query was warmed up as seg_ids[0] + seg_ids[-1] (with sys prefix),
        # same as docs. Use sys+query for KV lookup and skip sys part when copying.
        query_token_ids = seg_ids[0] + seg_ids[-1][:-suffix_len] if suffix_len > 0 else seg_ids[0] + seg_ids[-1]
        query_entry = {
            "token_ids": query_token_ids,
            "method": method_cfg.get("method", "naive"),  # Same method as docs
            "sink_token_len": sys_token_len,  # Skip sys part when copying (same as docs)
            "cached_offset": 0,
        }
        # HACK(Shizhuo) [ProphetKV-Probe]: query forced full-recompute (= ProphetKV's query-only
        # Stage-I pass). Keeps the query out of the reused doc region → the probe's doc-region U
        # is computed against a fresh, correct query; docs themselves stay reused (zero context
        # recompute).
        if method_cfg.get("kvfocus_variant") == "prophetkv-probe":
            query_entry["method"] = "full"
        # HACK(Shizhuo) [fairness-query-full]: env-gated 对照 —— 强制所有方法 query=full,
        # 检验 headline 对 baseline 的增益是否来自 query 处理差异(baseline query 默认跟随各自
        # method)。默认 OFF, 不改主表行为。
        if os.environ.get("SGLANG_FORCE_QUERY_FULL", "") not in ("", "0", "false", "False"):
            query_entry["method"] = "full"
        # HACK(Shizhuo) [probe-query-naive 对照]: 测 probe 的 query 走 naive(复用 warmup query KV)
        # 而非 full 会掉多少 F1。默认 OFF。放最后 → 覆盖上面的 full。
        if os.environ.get("SGLANG_KVFOCUS_QUERY_NAIVE", "") not in ("", "0", "false", "False") \
                and method_cfg.get("kvfocus_variant") == "prophetkv-probe":
            query_entry["method"] = "naive"
        # HACK(Shizhuo) [epic-chunk-uniform]: EPIC 的 query 也当一个 chunk → 用 matched-rate epic_k(前 K),
        # 与 docs 同 K、进 budget(见上)。与 cacheblend 统一: query 不特殊 full。
        if epic_k_override is not None and method_cfg.get("method") == "epic":
            query_entry["epic_k"] = epic_k_override
        if "recomp_ratio" in method_cfg:
            query_entry["recomp_ratio"] = float(method_cfg["recomp_ratio"])
        if "check_layer" in method_cfg:
            query_entry["check_layer"] = int(method_cfg["check_layer"])
        if "solver" in method_cfg:
            query_entry["solver"] = method_cfg["solver"]
        if "scaling" in method_cfg:
            query_entry["scaling"] = method_cfg["scaling"]
        if "beta" in method_cfg:
            query_entry["beta"] = float(method_cfg["beta"])
        if "eta" in method_cfg:
            query_entry["eta"] = float(method_cfg["eta"])
        if "gamma" in method_cfg:
            query_entry["gamma"] = float(method_cfg["gamma"])
        if "rho" in method_cfg:
            query_entry["rho"] = float(method_cfg["rho"])
        if "lam" in method_cfg and method_cfg["lam"] is not None:
            query_entry["lam"] = float(method_cfg["lam"])
        if "max_rate" in method_cfg:
            query_entry["max_rate"] = float(method_cfg["max_rate"])
        if "n_ref" in method_cfg:
            query_entry["n_ref"] = int(method_cfg["n_ref"])
        if "b0" in method_cfg:
            query_entry["b0"] = int(method_cfg["b0"])
        if "b0_mode" in method_cfg:
            query_entry["b0_mode"] = method_cfg["b0_mode"]
        if "num_probes" in method_cfg:
            query_entry["num_probes"] = int(method_cfg["num_probes"])
        if "top_k_peak" in method_cfg:
            query_entry["top_k_peak"] = int(method_cfg["top_k_peak"])
        if "target_rate" in method_cfg:
            query_entry["target_rate"] = float(method_cfg["target_rate"])
        if "pass_mode" in method_cfg:
            query_entry["pass_mode"] = method_cfg["pass_mode"]
        sources.append(query_entry)

    return sources


# HACK(Shizhuo) [epic-plan-rate] ===============================================================
# EPIC 的重算率由构造决定、引擎不上报(static plan 不过打分趟, profiling 的 recompute_rate
# 恒为 0)。下面两个 helper 只做记录、不改任何行为: 从本次请求实际发送的 sources 算出
# 引擎将执行的率, 随结果落盘, 免去事后离线重建。
def _cacheflex_src_plan(sources) -> list:
    """每个 source 记 [method, 可复用长度, epic_k]。可复用长度 = len(token_ids) - sink_token_len,
    与 scheduler.py 的 effective_src_len 同一定义(engine get_plan 收到的 src_len 就是它)。"""
    return [
        [s.get("method"),
         max(0, len(s.get("token_ids", ())) - int(s.get("sink_token_len", 0))),
         s.get("epic_k")]
        for s in sources
    ]


def _epic_plan_rate(sources) -> float:
    """EPIC 实际重算率(构造值): 每个 epic source 重算 min(epic_k, 可复用长度)
    (cacheflex_manager.py:41 的 k=min(k, src_len)), 率 = Σ min(epic_k, L) / Σ L。
    分母 = 全部 epic source 的可复用长度之和(docs + 去掉 suffix 的 query),
    与 S/CacheBlend 引擎上报率的分母 total_cached_tokens 同一口径。"""
    num = den = 0
    for m, n, k in _cacheflex_src_plan(sources):
        if m == "epic" and k is not None and n > 0:
            num += min(int(k), n)
            den += n
    return (num / den) if den > 0 else 0.0
# HACK(Shizhuo) [epic-plan-rate] end ===========================================================


# HACK(Shizhuo) [Scenario-Chunking] ============================================================
# Scenario-1: re-cut the docs region into fixed-N-token chunks. Only docs
# (seg_ids[1:-1]) are reshaped; sys (seg_ids[0]) and query (seg_ids[-1]) are
# preserved verbatim. Each original doc segment is BOS-leading (vLLM-aligned
# encoding), so we strip the leading BOS, concatenate all doc CONTENT tokens,
# slice into contiguous `chunk_tokens`-sized pieces (last piece may be shorter),
# then re-prepend one BOS per piece → new doc segments keep the "BOS-leading"
# format the rest of the pipeline (warmup, _build_sources_config_sys_prefix)
# expects. chunk_tokens<=0 → no-op (returns seg_ids unchanged, byte-identical).
#
# Qwen (Qwen2.5/Qwen3) tokenizers have NO BOS and docs are encoded with
# add_special_tokens=False → the qwen call site passes bos_token_id=None, so this
# function neither strips nor prepends any special token (pure concat + hard
# split). The same single code path serves both model families; behavior branches
# on bos_token_id being None. Token conservation is asserted below: strict
# equality when bos_token_id is None (no BOS bookkeeping), and an exact BOS-aware
# identity otherwise (each stripped original BOS offsets each prepended chunk BOS).
def _rechunk_docs_fixed(
    seg_ids: List[List[int]],
    chunk_tokens: int,
    bos_token_id,
    model_type: str = "",
) -> List[List[int]]:
    if not chunk_tokens or chunk_tokens <= 0:
        return seg_ids

    sys_ids = seg_ids[0]
    query_ids = seg_ids[-1]
    doc_segs = seg_ids[1:-1]

    # Strip leading BOS from each doc (if present), concatenate CONTENT tokens.
    content: List[int] = []
    for d in doc_segs:
        if bos_token_id is not None and len(d) > 0 and d[0] == bos_token_id:
            content.extend(d[1:])
        else:
            content.extend(d)

    if len(content) == 0:
        return seg_ids

    # Slice into contiguous chunks; prepend one BOS to each when the model uses BOS
    # (mistral/Llama-family vLLM-aligned encoding). For BOS-less tokenizers (Qwen),
    # bos_token_id is None → chunks are pure content (no special token added).
    new_doc_segs: List[List[int]] = []
    for start in range(0, len(content), chunk_tokens):
        chunk = content[start:start + chunk_tokens]
        if bos_token_id is not None:
            new_doc_segs.append([bos_token_id] + chunk)
        else:
            new_doc_segs.append(list(chunk))

    # Token-conservation invariant on the docs region (sys/query untouched).
    doc_total_before = sum(len(d) for d in doc_segs)
    doc_total_after = sum(len(c) for c in new_doc_segs)
    num_chunks = len(new_doc_segs)
    if bos_token_id is None:
        # No BOS stripped/prepended → docs-region total must be EXACTLY conserved.
        assert doc_total_before == doc_total_after, (
            "[Scenario-Chunking] token conservation violated (BOS-less model, strict): "
            f"doc_total_before={doc_total_before} doc_total_after={doc_total_after} "
            f"num_chunks={num_chunks} chunk_tokens={chunk_tokens}"
        )
    else:
        # Each original doc whose first token was BOS contributed 1 BOS (stripped into
        # 'content'); each new chunk gets 1 BOS prepended. Content tokens are partitioned
        # exactly → docs-region delta == num_chunks - num_stripped (always holds for the
        # correct implementation; catches off-by-one / dropped-token bugs).
        num_stripped = sum(1 for d in doc_segs if len(d) > 0 and d[0] == bos_token_id)
        assert doc_total_after - doc_total_before == num_chunks - num_stripped, (
            "[Scenario-Chunking] token conservation violated (BOS-aware): "
            f"doc_total_before={doc_total_before} doc_total_after={doc_total_after} "
            f"num_chunks={num_chunks} num_stripped={num_stripped} "
            f"chunk_tokens={chunk_tokens} delta={doc_total_after - doc_total_before}"
        )

    logger.info(
        f"[Scenario-Chunking] model_type={model_type or 'unknown'} "
        f"chunks={num_chunks} chunk_tokens={chunk_tokens}"
    )

    return [sys_ids] + new_doc_segs + [query_ids]
# HACK(Shizhuo) [Scenario-Chunking] end ========================================================


# HACK(Shizhuo) [Scenario-Perturb] =============================================================
# Scenario: cache perturbation. Return a SAME-LENGTH copy of `doc_ids` with a fraction `p`
# of its CONTENT positions overwritten by tokens drawn from OTHER content positions of the
# SAME doc (self-transfusion → keeps the token distribution natural). The leading token is
# preserved when it equals the model BOS, because doc segments are BOS-leading under the
# vLLM-aligned encoding and the rest of the pipeline (warmup, _build_sources_config_sys_prefix)
# relies on that format. p<=0 (or <2 content positions) → verbatim copy, no-op. Always
# returns a NEW list of identical length (caller asserts len(new)==len(doc_ids)).
def _perturb_doc_ids(
    doc_ids: List[int],
    p: float,
    rng,  # random.Random instance (seeded per-sample/per-seg by the caller)
    bos_token_id=None,
) -> List[int]:
    import math as _math
    new_ids = list(doc_ids)
    if not doc_ids or not p or p <= 0:
        return new_ids

    n = len(new_ids)
    # Candidate content positions = all positions except a leading BOS (if present).
    if bos_token_id is not None and new_ids[0] == bos_token_id:
        content_positions = list(range(1, n))
    else:
        content_positions = list(range(0, n))

    # Need ≥2 content positions to self-transfuse to a DISTINCT other position.
    if len(content_positions) < 2:
        return new_ids

    num_perturb = min(_math.ceil(p * n), len(content_positions))
    if num_perturb <= 0:
        return new_ids

    chosen = rng.sample(content_positions, num_perturb)
    for j in chosen:
        # Replace token at j with a token from a DIFFERENT content position k.
        candidates_k = [k for k in content_positions if k != j]
        k = rng.choice(candidates_k)
        new_ids[j] = doc_ids[k]

    assert len(new_ids) == len(doc_ids), (
        "[Scenario-Perturb] _perturb_doc_ids length changed: "
        f"{len(new_ids)} vs {len(doc_ids)}"
    )
    return new_ids


# Scenario: distractor injection. Insert up to `num` full-recompute distractor segments
# BETWEEN adjacent doc segments (at most (#docs - 1) gaps). Distractor text = the FIRST
# Paul Graham essay (sorted .txt under data_sets/PaulGrahamEssays/) tokenized and cut into
# deterministic 64-token windows; the k-th inserted distractor uses the k-th window. Each
# window is BOS-prepended to match the BOS-leading doc format. Returns (new_seg_ids,
# force_full_idx) where force_full_idx holds the seg-indices of inserted distractor segments
# (1-based within seg, matching _build_sources_config_sys_prefix's doc loop `i`) so they get
# method="full" (full recompute, no KV reuse). num<=0 or <2 docs → no-op (seg_ids unchanged).
_PAUL_GRAHAM_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_sets", "PaulGrahamEssays",
)
_DISTRACTOR_WINDOW = 64


def _inject_distractor_segments(
    seg_ids: List[List[int]],
    num: int,
    tokenizer,
    bos_token_id,
) -> Tuple[List[List[int]], set]:
    if not num or num <= 0:
        return seg_ids, set()

    sys_ids = seg_ids[0]
    query_ids = seg_ids[-1]
    doc_segs = seg_ids[1:-1]
    num_docs = len(doc_segs)
    num_insert = min(num, max(num_docs - 1, 0))
    if num_insert <= 0:
        return seg_ids, set()

    # Load + tokenize the FIRST essay (sorted → deterministic across machines).
    import glob as _glob
    txt_files = sorted(_glob.glob(os.path.join(_PAUL_GRAHAM_DIR, "*.txt")))
    if not txt_files:
        raise FileNotFoundError(
            f"[Scenario-Perturb] no Paul Graham essays under {_PAUL_GRAHAM_DIR}"
        )
    with open(txt_files[0], "r", encoding="utf-8") as _f:
        essay_text = _f.read()
    essay_ids = tokenizer.encode(essay_text, add_special_tokens=False)

    # Cut into 64-token windows; the k-th distractor uses the k-th window (wrap if short).
    windows = [
        essay_ids[i:i + _DISTRACTOR_WINDOW]
        for i in range(0, len(essay_ids), _DISTRACTOR_WINDOW)
    ]
    if not windows:
        return seg_ids, set()

    new_doc_segs: List[List[int]] = []
    force_full_idx: set = set()
    inserted = 0
    for d in range(num_docs):
        new_doc_segs.append(doc_segs[d])  # original doc
        # Insert one distractor AFTER this doc if a following doc exists and budget remains.
        if d < num_docs - 1 and inserted < num_insert:
            win = windows[inserted % len(windows)]
            distractor_seg = ([bos_token_id] + list(win)) if bos_token_id is not None else list(win)
            new_doc_segs.append(distractor_seg)
            # seg index of this distractor = (0-based pos in new_doc_segs) + 1 (sys is idx 0).
            # After the append, len(new_doc_segs) == that seg index.
            force_full_idx.add(len(new_doc_segs))
            inserted += 1

    return [sys_ids] + new_doc_segs + [query_ids], force_full_idx
# HACK(Shizhuo) [Scenario-Perturb] end =========================================================


def _generate_with_timing_best_effort(
    engine: Engine,
    input_ids: List[int],
    sampling_params: Dict[str, Any],
) -> Tuple[str, float, float, float, dict, int, int, int, float, float, float, float, float, float, dict]:
    """
    Returns:
      text: generated text
      ttft: client-side time to first streamed chunk (best-effort)
      total: total wall time for this generate call
      recompute_rate: actual recompute rate from KVFocus (0.0 if not applicable)
      probe_residual: per-segment probe residual dict from check layer ({} if not applicable)
      prompt_tokens: number of input tokens from meta_info
      completion_tokens: number of generated tokens from meta_info
      cached_tokens: number of cache-hit tokens from meta_info
      ttft_server: server-side TTFT = prefill_finished_ts - request_sent_to_scheduler_ts (0.0 if unavailable)
    """
    torch.cuda.synchronize()
    start = time.perf_counter()

    # Try streaming mode
    try:
        ttft = None
        last = None
        stream_iter = engine.generate(
            input_ids=[input_ids],
            sampling_params=sampling_params,
            stream=True,
        )
        for chunk in stream_iter:
            if ttft is None:
                torch.cuda.synchronize()
                ttft = time.perf_counter() - start

            last = chunk

        torch.cuda.synchronize()
        total = time.perf_counter() - start

        if last is None:
            return "", float(ttft if ttft is not None else total), float(total), 0.0, {}, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}
        # normalize last chunk
        last0 = last[0] if isinstance(last, list) else last
        text = (last0.get("text") or "").strip()
        meta = last0.get("meta_info") or {}
        recompute_rate = meta.get("recompute_rate", 0.0)
        probe_residual = meta.get("probe_residual", {})
        prompt_tokens = meta.get("prompt_tokens", 0)
        completion_tokens = meta.get("completion_tokens", 0)
        cached_tokens = meta.get("cached_tokens", 0)
        total_copy_ms = meta.get("total_copy_ms", 0.0)
        total_sync_ms = meta.get("total_sync_ms", 0.0)
        total_gather_ms = meta.get("total_gather_ms", 0.0)
        total_layer_ms = meta.get("total_layer_ms", 0.0)
        cacheflex_gather_time_ms = meta.get("cacheflex_gather_time_ms", 0.0)
        # Server-side TTFT
        ttft_server = 0.0
        prefill_ts = meta.get("prefill_finished_ts", 0.0)
        scheduler_ts = meta.get("request_sent_to_scheduler_ts", 0.0)
        if prefill_ts > 0 and scheduler_ts > 0:
            ttft_server = prefill_ts - scheduler_ts

        # Extract detailed per-layer/per-phase profile
        cacheflex_profile = {}
        for entry in meta.get("layer_profile", []):
            lid = entry["layer"]
            cacheflex_profile[f"L{lid}_total_ms"] = round(entry["total_ms"], 3)
        for layer_key, sub in meta.get("attn_profile", {}).items():
            for sub_key, val in sub.items():
                cacheflex_profile[f"{layer_key}_{sub_key}"] = round(val, 3)
        for layer_key, sub in meta.get("backend_profile", {}).items():
            for sub_key, val in sub.items():
                cacheflex_profile[f"{layer_key}_{sub_key}"] = round(val, 3)
        for key, val in meta.get("stage1_profile", {}).items():
            cacheflex_profile[f"S1_{key}"] = round(val, 3)
        for key, val in meta.get("stage2_profile", {}).items():
            cacheflex_profile[f"S2_{key}"] = round(val, 3)
        if "final_profile" in meta:
            for key, val in meta["final_profile"].items():
                cacheflex_profile[f"FINAL_{key}"] = round(val, 3)
        # HACK(Shizhuo): pick up per-checkpoint mem profile (CACHEFLEX_MEM_PROFILE=1)
        for key, val in meta.get("mem_profile", {}).items():
            cacheflex_profile[f"MEM_{key}"] = round(val, 3)

        return text, float(ttft if ttft is not None else total), float(total), recompute_rate, probe_residual, prompt_tokens, completion_tokens, cached_tokens, ttft_server, total_copy_ms, total_sync_ms, total_gather_ms, total_layer_ms, cacheflex_gather_time_ms, cacheflex_profile

    except TypeError:
        pass
    except Exception:
        pass

    # Non-stream fallback
    torch.cuda.synchronize()
    start2 = time.perf_counter()

    out = engine.generate(
        input_ids=[input_ids],
        sampling_params=sampling_params,
    )

    torch.cuda.synchronize()
    total = time.perf_counter() - start2

    text = ""
    ttft = None
    recompute_rate = 0.0
    probe_residual = {}
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    ttft_server = 0.0
    total_copy_ms = 0.0
    total_sync_ms = 0.0
    total_gather_ms = 0.0
    total_layer_ms = 0.0
    try:
        o0 = out[0] if isinstance(out, list) else out
        text = (o0.get("text") or "").strip()
        meta = o0.get("meta_info") or {}
        ttft = meta.get("ttft") or meta.get("first_token_time") or meta.get("time_to_first_token")
        recompute_rate = meta.get("recompute_rate", 0.0)
        probe_residual = meta.get("probe_residual", {})
        total_copy_ms = meta.get("total_copy_ms", 0.0)
        total_sync_ms = meta.get("total_sync_ms", 0.0)
        total_gather_ms = meta.get("total_gather_ms", 0.0)
        total_layer_ms = meta.get("total_layer_ms", 0.0)
        cacheflex_gather_time_ms = meta.get("cacheflex_gather_time_ms", 0.0)
        prompt_tokens = meta.get("prompt_tokens", 0)
        completion_tokens = meta.get("completion_tokens", 0)
        cached_tokens = meta.get("cached_tokens", 0)
        # Server-side TTFT
        prefill_ts = meta.get("prefill_finished_ts", 0.0)
        scheduler_ts = meta.get("request_sent_to_scheduler_ts", 0.0)
        if prefill_ts > 0 and scheduler_ts > 0:
            ttft_server = prefill_ts - scheduler_ts

        # Extract detailed per-layer/per-phase profile
        cacheflex_profile = {}
        for entry in meta.get("layer_profile", []):
            lid = entry["layer"]
            cacheflex_profile[f"L{lid}_total_ms"] = round(entry["total_ms"], 3)
        for layer_key, sub in meta.get("attn_profile", {}).items():
            for sub_key, val in sub.items():
                cacheflex_profile[f"{layer_key}_{sub_key}"] = round(val, 3)
        for layer_key, sub in meta.get("backend_profile", {}).items():
            for sub_key, val in sub.items():
                cacheflex_profile[f"{layer_key}_{sub_key}"] = round(val, 3)
        for key, val in meta.get("stage1_profile", {}).items():
            cacheflex_profile[f"S1_{key}"] = round(val, 3)
        for key, val in meta.get("stage2_profile", {}).items():
            cacheflex_profile[f"S2_{key}"] = round(val, 3)
        if "final_profile" in meta:
            for key, val in meta["final_profile"].items():
                cacheflex_profile[f"FINAL_{key}"] = round(val, 3)
        # HACK(Shizhuo): pick up per-checkpoint mem profile (CACHEFLEX_MEM_PROFILE=1)
        for key, val in meta.get("mem_profile", {}).items():
            cacheflex_profile[f"MEM_{key}"] = round(val, 3)
    except Exception:
        cacheflex_profile = {}

    return text, float(ttft if ttft is not None else total), float(total), recompute_rate, probe_residual, prompt_tokens, completion_tokens, cached_tokens, ttft_server, total_copy_ms, total_sync_ms, total_gather_ms, total_layer_ms, cacheflex_gather_time_ms, cacheflex_profile


def benchmark_ours_vllm_aligned_sys_prefix(configs: EvalConfigs) -> None:
    """
    SGLang version with sys_prefix warmup strategy:

    Warmup Strategy:
      - sys:  [<s>, sys...]
      - doc1: [<s>, sys..., <s>, doc1...]  ← doc sees sys context
      - doc2: [<s>, sys..., <s>, doc2...]  ← doc sees sys context
      - ...
      - query: [<s>, query...] (if warmup_with_query=True)

    KV Reuse:
      - sys:  Full copy (no sink)
      - doc:  Skip sys part (sink_token_len = len(sys))
              → Only copy [<s>, doc...] part
              → Matches vllm_aligned's doc KV exactly!

    This tests whether seeing sys context during warmup improves accuracy.
    """
    set_seed(configs.seed)

    # HACK(Shizhuo) [Scenario-Chunking]: read scenario flags (default 0 = disabled).
    # Threaded onto `configs` by the __main__ pre-strip (EvalConfigs / config.py is
    # NOT modified — the scenario flags live entirely in this file). Both 0 → all
    # scenario code below short-circuits, byte-identical to the original flow.
    fixed_chunk_tokens = int(getattr(configs, "fixed_chunk_tokens", 0) or 0)
    interleave_full = int(getattr(configs, "interleave_full", 0) or 0)
    # HACK(Shizhuo) [Scenario-Perturb] ============================================
    # Read the two new scenario flags + the perturb RNG seed (threaded onto configs by
    # the __main__ pre-strip). All default-disabled → scenario code below short-circuits.
    perturb_cached = float(getattr(configs, "perturb_cached", 0.0) or 0.0)
    perturb_seed = int(getattr(configs, "perturb_seed", 20260724))
    inject_distractor = int(getattr(configs, "inject_distractor", 0) or 0)
    # --interleave-full and --inject-distractor both override per-doc method=full with
    # overlapping semantics → forbid combining (fail fast, before any GPU work).
    if interleave_full and inject_distractor:
        raise ValueError(
            "[Scenario-Perturb] --interleave-full and --inject-distractor are mutually "
            "exclusive (both force per-doc method=full); pick one."
        )
    # HACK(Shizhuo) [Scenario-Perturb] end =========================================
    if fixed_chunk_tokens or interleave_full:
        logger.info(
            f"[Scenario-Chunking] model_type={configs.model_type} "
            f"fixed_chunk_tokens={fixed_chunk_tokens} "
            f"interleave_full={interleave_full}"
        )
    # HACK(Shizhuo) [Scenario-Perturb] ============================================
    if perturb_cached or inject_distractor:
        logger.info(
            f"[Scenario-Perturb] perturb_cached={perturb_cached} "
            f"perturb_seed={perturb_seed} inject_distractor={inject_distractor}"
        )
    # HACK(Shizhuo) [Scenario-Perturb] end =========================================

    # 检查已有结果（在清理 data.json 之前，因为需要读取 data.json 获取期望样本数）
    from config import check_existing_result
    dataset_name_for_file = configs.dataset
    if check_existing_result(configs.result_path, dataset_name_for_file, configs.approach, configs.resume):
        return

    # 清理上次残留：删 data.json，保留 summary_results.txt
    _clean_previous_run_files(configs.result_path)

    logger.info(f"Loading tokenizer: {configs.model}")
    # 检测是否为本地路径
    is_local_path = os.path.isdir(configs.model)
    try:
        if is_local_path:
            tokenizer = AutoTokenizer.from_pretrained(
                configs.model, trust_remote_code=True, local_files_only=True
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                configs.model, trust_remote_code=True, add_bos_token=True
            )
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(configs.model, trust_remote_code=True)

    # Determine load count
    if configs.limit > 0:
        logger.info(f"Quick Test Mode: Limiting dataset to first {configs.limit} samples.")
        num_data_to_load = configs.limit
    else:
        num_data_to_load = configs.tot_num_data

    logger.info(f"Loading dataset: {configs.dataset} (Count: {num_data_to_load})")
    ds_kwargs = {}
    if getattr(configs, 'num_distractors', 0) != 0:
        ds_kwargs['num_distractors'] = configs.num_distractors
    # HACK(Shizhuo) [MHR-distractor-forward] =====================================
    # multihoprag: 无条件转发 --num-distractors (含 0/-1), 覆盖 adapter 默认 -1
    # (multihoprag.py self.kwargs.get('num_distractors', -1)). 上面的通用
    # `!= 0` gate 挡掉了 0, 这里补上 multihoprag 专属无条件转发:
    #   0 = no distractor (paper setting); -1 = official-aligned setting (distractor count = evidence count).
    # gate 在 multihoprag 上, 避免给其他 adapter 传未知 kwarg.
    if configs.dataset == 'multihoprag':
        ds_kwargs['num_distractors'] = int(getattr(configs, 'num_distractors', 0))
        logger.info(f"[MHR] num_distractors={ds_kwargs['num_distractors']}")
        # HACK(Shizhuo) [MHR-no-abstain-forward, 2026-07-26]: 可选去掉 sys prompt 的
        # 'Insufficient Information' 逃生口(见 multihoprag.py _append_system_prompt)。
        if getattr(configs, 'mhr_no_abstain', False):
            ds_kwargs['no_abstain'] = True
            logger.info("[MHR] no_abstain=True (Insufficient-Information clause removed from sys prompt)")
    # ==========================================================================
    dataset = str2class[configs.dataset](
        tokenizer=tokenizer,
        path=configs.result_path,
        tot_num_data=num_data_to_load,
        **ds_kwargs,
    )
    dataset.save_dataset(configs.result_path)

    # SGLang Engine init
    tp_size = int(os.environ.get("SGLANG_TP_SIZE", "1"))
    mem_fraction_static = float(os.environ.get("SGLANG_MEM_FRACTION", "0.8"))
    disable_cuda_graph = os.environ.get("SGLANG_DISABLE_CUDA_GRAPH", "true").lower() == "true"
    enable_cacheflex = os.environ.get("SGLANG_ENABLE_CACHEFLEX", "true").lower() == "true"
    log_level = os.environ.get("SGLANG_LOG_LEVEL", "error")

    logger.info(
        f"Initializing SGLang Engine (sys_prefix) | model={configs.model} tp={tp_size} "
        f"mem_fraction={mem_fraction_static} radix_cache_disabled= False "
        f"enable_cacheflex={enable_cacheflex}"
    )
    nccl_port = getattr(configs, "nccl_port", None)
    if nccl_port is not None:
        logger.info(f"Using nccl_port={nccl_port}")

    engine = Engine(
        model_path=configs.model,
        tp_size=tp_size,
        trust_remote_code=True,
        mem_fraction_static=mem_fraction_static,
        disable_cuda_graph=disable_cuda_graph,
        chunked_prefill_size=-1,
        disable_radix_cache=False,
        attention_backend="triton",
        enable_cacheflex=enable_cacheflex,
        log_level=log_level,
        nccl_port=nccl_port,
    )

    # HACK(Shizhuo) [2026-05-26 IPC race diag] sleep after Engine init,
    # before any generate(), to test hypothesis that multihoprag hang is caused by
    # ZMQ ipc:// connection not fully established when concurrent procs first send.
    # If hang disappears with this sleep, race window is during Engine init.
    _ipc_warmup_sleep = float(os.environ.get("CACHEFLEX_IPC_WARMUP_SLEEP", "0"))
    if _ipc_warmup_sleep > 0:
        logger.warning(f"[IPC-WARMUP] sleeping {_ipc_warmup_sleep}s after Engine init")
        time.sleep(_ipc_warmup_sleep)

    # Build method_cfg: from --method style CLI or from --approach string
    if getattr(configs, "method", None):
        # New unified CLI: build method_cfg directly from configs fields
        m = configs.method
        if m == "fr":
            method_cfg = {"mode": "fr", "method": None}
        elif m == "naive":
            method_cfg = {"mode": "multiseg", "method": "naive"}
        elif m == "epic":
            if configs.epic_k is not None:
                method_cfg = {"mode": "multiseg", "method": "epic", "epic_k": configs.epic_k}
            elif configs.epic_rate is not None:
                method_cfg = {"mode": "multiseg", "method": "epic", "epic_rate": configs.epic_rate}
            else:
                method_cfg = {"mode": "multiseg", "method": "epic", "epic_rate": configs.recomp_ratio}
        elif m == "cacheblend":
            method_cfg = {"mode": "multiseg", "method": "cacheblend", "recomp_ratio": configs.recomp_ratio, "check_layer": configs.check_layer}
        elif m == "external":
            method_cfg = {"mode": "multiseg", "method": "external", "recomp_ratio": configs.recomp_ratio}
        elif m == "kvfocus":
            if configs.solver == "topk" and configs.lam is None:
                # Fixed ratio mode — must include solver for correct dispatch
                r = configs.target_rate if configs.target_rate > 0 else configs.recomp_ratio
                method_cfg = {
                    "mode": "multiseg", "method": "kvfocus",
                    "recomp_ratio": r, "check_layer": configs.check_layer,
                    "solver": configs.solver,
                    "scaling": "none",
                    "beta": 0.0,
                    "eta": 0.0,
                    "target_rate": configs.target_rate,
                    "max_rate": configs.max_rate,
                    "rho": configs.rho,
                    "gamma": configs.gamma,
                    "n_ref": configs.n_ref,
                    "num_probes": configs.num_probes,
                    "top_k_peak": configs.top_k_peak,
                    "pass_mode": configs.pass_mode,
                }
            else:
                # Auto mode
                method_cfg = {
                    "mode": "multiseg", "method": "kvfocus",
                    "recomp_ratio": 1.0,
                    "check_layer": configs.check_layer,
                    "solver": configs.solver,
                    "scaling": configs.scaling,
                    "beta": configs.beta,
                    "eta": configs.eta,
                    "gamma": configs.gamma,
                    "rho": configs.rho,
                    "lam": configs.lam,
                    "max_rate": configs.max_rate,
                    "n_ref": configs.n_ref,
                    "b0": configs.b0,
                    "b0_mode": configs.b0_mode,
                    "num_probes": configs.num_probes,
                    "top_k_peak": configs.top_k_peak,
                    "target_rate": configs.target_rate,
                    "pass_mode": configs.pass_mode,
                }
        else:
            raise ValueError(f"Unknown method: {m}")
    else:
        # Legacy: parse approach string
        method_cfg = _parse_approach(configs.approach)

    # HACK(Shizhuo) [External-mask]: fail fast — the 'external' approach replays a pre-computed
    # per-sample mask, so the mask directory must be set before any GPU work.
    if method_cfg.get("method") == "external" and not os.environ.get("EXTERNAL_MASK_DIR"):
        raise RuntimeError(
            "EXTERNAL_MASK_DIR is not set: the 'external' approach replays a pre-computed "
            "per-sample mask. Set EXTERNAL_MASK_DIR to a directory of sample_<idx>.json files, "
            "each with a boolean 'docs_mask' list (plus an optional 'query_mask' list for "
            "budget-matched replay)."
        )

    # max_new_tokens: try to read from configs, else env, else default
    max_new_tokens = getattr(configs, "max_new_tokens", None)
    if max_new_tokens is None:
        max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "256"))

    results = defaultdict(list)

    try:
        logger.info(f"Starting Inference (sys_prefix) | Approach: {configs.approach}")
        for idx, (sys_prompt, mod_prompts, free_prompt) in tenumerate(
            dataset, desc="Evaluating(SGLang-sys_prefix)", leave=True
        ):
            # === [TIMER] sample start ===
            torch.cuda.synchronize()
            t_sample0 = time.perf_counter()

            # 1) tokenize
            if configs.model_type == "qwen":
                seg_ids, full_input_ids, plain_doc_ids_list, plain_query_ids, suffix_len = _encode_segments_qwen(
                    tokenizer, sys_prompt, mod_prompts, free_prompt
                )
                # HACK(Shizhuo) [Scenario-Chunking] ============================================
                # Scenario-1 (Qwen): re-cut docs into fixed-N-token chunks. Qwen tokenizers
                # have NO BOS and _encode_segments_qwen encodes every segment with
                # add_special_tokens=False → docs carry no leading special token, so we pass
                # bos_token_id=None and _rechunk_docs_fixed does a pure concat + hard split
                # (no strip, no prepend). The query segment already carries its no-think
                # suffix from the encoder, and only docs (seg_ids[1:-1]) are reshaped, so the
                # suffix stays put. Disabled (fixed_chunk_tokens<=0) → no-op, byte-identical.
                if fixed_chunk_tokens and fixed_chunk_tokens > 0:
                    seg_ids = _rechunk_docs_fixed(
                        seg_ids, fixed_chunk_tokens, None, configs.model_type
                    )
                    # Re-derive full_input_ids from FINAL seg_ids so the
                    # sum(seg_ids) == len(full_input_ids) invariant still holds.
                    full_input_ids = []
                    for _s in seg_ids:
                        full_input_ids.extend(_s)
                    assert sum(len(s) for s in seg_ids) == len(full_input_ids), (
                        "[Scenario-Chunking] invariant violated (qwen): "
                        "sum(len(seg_ids)) != len(full_input_ids)"
                    )
                # HACK(Shizhuo) [Scenario-Chunking] end =======================================
            elif configs.model_type == "llama":  # HACK(Shizhuo) [Llama-template]: Llama chat template
                seg_ids, full_input_ids, plain_doc_ids_list, plain_query_ids, suffix_len = _encode_segments_llama(
                    tokenizer, sys_prompt, mod_prompts, free_prompt
                )
            else:
                seg_ids, full_input_ids = _encode_segments_vllm_aligned(
                    tokenizer, sys_prompt, mod_prompts, free_prompt
                )
                # HACK(Shizhuo) [Scenario-Chunking] ============================================
                # Scenario-1: re-cut docs into fixed-N-token chunks. Done BEFORE the
                # Answer-suffix merge so only the docs region (seg_ids[1:-1]) is reshaped;
                # sys and query (incl. its later-appended suffix) stay untouched. Disabled
                # (fixed_chunk_tokens<=0) → no-op, byte-identical to the original flow.
                if fixed_chunk_tokens and fixed_chunk_tokens > 0:
                    seg_ids = _rechunk_docs_fixed(
                        seg_ids, fixed_chunk_tokens, tokenizer.bos_token_id,
                        configs.model_type
                    )
                # HACK(Shizhuo) [Scenario-Chunking] end =======================================
                # Merge Answer suffix into seg_ids[-1] so that sum(seg_ids) == full_input_ids
                answer_suffix_token = tokenizer.encode("\nAnswer:\n", add_special_tokens=False)
                seg_ids[-1] = seg_ids[-1] + answer_suffix_token
                plain_doc_ids_list = None
                plain_query_ids = None
                suffix_len = len(answer_suffix_token)  # Mistral: \nAnswer:\n suffix
                # HACK(Shizhuo) [Scenario-Chunking] ============================================
                # After reshaping docs (if any), full_input_ids MUST be re-derived from the
                # FINAL seg_ids so the sum(seg_ids) == len(full_input_ids) invariant holds.
                # Only on the rechunk path: in the default path flatten(seg_ids) is
                # byte-identical to the function output, so we leave full_input_ids untouched
                # (zero behavior change when the flag is disabled).
                if fixed_chunk_tokens and fixed_chunk_tokens > 0:
                    full_input_ids = []
                    for _s in seg_ids:
                        full_input_ids.extend(_s)
                    assert sum(len(s) for s in seg_ids) == len(full_input_ids), (
                        "[Scenario-Chunking] invariant violated: "
                        "sum(len(seg_ids)) != len(full_input_ids)"
                    )
                # HACK(Shizhuo) [Scenario-Chunking] end =======================================

            sys_token_len = len(seg_ids[0])

            # HACK(Shizhuo) [Scenario-Perturb] ============================================
            # Combo order is FIXED: rechunk (inside the encode branch above, default/mistral
            # path only) → inject-distractor → perturb. Both new flags default-disabled →
            # both blocks short-circuit, force_full_idx stays empty and warm_seg_ids stays
            # None → warmup / sources / prompt are byte-identical to the original flow.
            #
            # (1) inject-distractor: insert full-recompute segments BETWEEN adjacent docs.
            #     Mutates seg_ids (→ enters the prompt) and re-derives full_input_ids so the
            #     sum(seg_ids) == len(full_input_ids) invariant still holds. force_full_idx
            #     records the inserted seg indices for the method=full override.
            force_full_idx: set = set()
            if inject_distractor and inject_distractor > 0:
                seg_ids, force_full_idx = _inject_distractor_segments(
                    seg_ids, inject_distractor, tokenizer, tokenizer.bos_token_id
                )
                full_input_ids = []
                for _s in seg_ids:
                    full_input_ids.extend(_s)
                assert sum(len(s) for s in seg_ids) == len(full_input_ids), (
                    "[Scenario-Perturb] invariant violated after distractor inject: "
                    "sum(len(seg_ids)) != len(full_input_ids)"
                )

            # (2) perturb-cached: build a PARALLEL warm list (perturbed docs). Used by the
            #     warmup loop + source token_ids ONLY; sys/query referenced verbatim, docs
            #     (incl. any distractors) perturbed. prompt full_input_ids is NOT touched
            #     (prompt stays original — this is the scenario definition). Per-seg RNG
            #     seed = perturb_seed + sample_idx*1000 + seg_idx → fully reproducible.
            warm_seg_ids = None
            if perturb_cached and perturb_cached > 0:
                import random as _random
                warm_seg_ids = [seg_ids[0]]  # sys verbatim
                for _si in range(1, len(seg_ids) - 1):  # docs only (incl. distractors)
                    _seed = perturb_seed + idx * 1000 + _si
                    _rng = _random.Random(_seed)
                    warm_seg_ids.append(
                        _perturb_doc_ids(
                            seg_ids[_si], perturb_cached, _rng, tokenizer.bos_token_id
                        )
                    )
                warm_seg_ids.append(seg_ids[-1])  # query verbatim
                assert len(warm_seg_ids) == len(seg_ids), (
                    "[Scenario-Perturb] warm_seg_ids / seg_ids length mismatch"
                )
            # HACK(Shizhuo) [Scenario-Perturb] end =========================================

            # === [TIMER] warmup start ===
            torch.cuda.synchronize()
            t_warm0 = time.perf_counter()

            # 2) prefill segments into radix cache (sys_prefix style)
            # - sys:  seg[0]
            # - docs: seg[0] + seg[i]  ← with sys prefix!
            # - query: seg[-1] (if warmup_with_query=True)

            # 2.1) Warmup sys
            engine.generate(
                input_ids=[seg_ids[0]],
                sampling_params={"temperature": 0, "max_new_tokens": 1},
            )

            # 2.2) Warmup docs with sys prefix
            # HACK(Shizhuo) [Scenario-Perturb]: warmup the PERTURBED doc list when active so
            # the radix cache holds the perturbed KV (prompt stays original). warm_seg_ids is
            # None by default → _warm_seg aliases seg_ids → byte-identical warmup.
            _warm_seg = warm_seg_ids if warm_seg_ids is not None else seg_ids
            for i in range(1, len(seg_ids) - 1):  # docs only, exclude query
                warmup_ids = _warm_seg[0] + _warm_seg[i]
                engine.generate(
                    input_ids=[warmup_ids],
                    sampling_params={"temperature": 0, "max_new_tokens": 1},
                )

            # 2.3) Warmup query (if enabled) — with sys prefix for consistent context
            if configs.warmup_with_query:
                engine.generate(
                    input_ids=[seg_ids[0] + seg_ids[-1]],
                    sampling_params={"temperature": 0, "max_new_tokens": 1},
                )

            torch.cuda.synchronize()
            t_warm1 = time.perf_counter()
            warmup_s = t_warm1 - t_warm0

            # 3) build custom_params (if multiseg)
            sampling_params: Dict[str, Any] = {
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
                "custom_params": {}  # 初始化为空字典
            }

            # 设置 Debug Dump Name
            # NOTE: Use approach (full rate-aware string like "kvfocus-15") not just
            # method ("kvfocus"). Otherwise kvfocus-5/10/15/20 collide on the same
            # "kvfocus_sys_prefix" prefix, breaking per-rate dump separation in
            # parallel runs (4 modes on 4 GPUs would write to indistinguishable session names).
            current_dump_name = "fr"
            if method_cfg["mode"] == "multiseg":
                _approach_str = (configs.approach if configs.approach
                                 else method_cfg.get("method", "naive"))
                current_dump_name = f"{_approach_str}_sys_prefix"
            if configs.dump:
                # Include GPU ID, dataset, sample idx to avoid conflicts in parallel runs
                gpu_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
                current_dump_name = f"{current_dump_name}_gpu{gpu_id}_{configs.dataset}_sample{idx}"
                # HACK(Shizhuo): 当 SGLANG_CACHEFLEX_DUMP_LAYERS 激活（per-layer dump 模式），
                # 命名带 qk_only → 模型文件只 dump q_full(+positions)，跳过
                # q_rope/k_rope_sliced/attn_output；LAYER_KV 仍 dump K+V(见 triton_backend
                # 的 layer_filter_active 分支)。省 ~3x 磁盘。ProphetKV 自带 qk_only 命名，不受影响。
                if os.environ.get("SGLANG_CACHEFLEX_DUMP_LAYERS", "") != "":
                    current_dump_name = f"{current_dump_name}_qk_only"
                sampling_params["custom_params"]["debug_dump_name"] = current_dump_name

                # HACK(Shizhuo): dump context token ids aligned to the probe's per-layer alpha
                # (position i in alpha_per_layer <-> full_input_ids[i]); gated, same session key.
                _f2dir = os.environ.get("SGLANG_PROPHETKV_PROBE_PERLAYER_DIR", "")
                if _f2dir:
                    try:
                        import torch as _t2
                        os.makedirs(_f2dir, exist_ok=True)
                        _t2.save({"full_input_ids": list(full_input_ids),
                                  "sys_len": len(seg_ids[0]),
                                  "doc_lens": [len(s) for s in seg_ids[1:-1]],
                                  "query_len": len(seg_ids[-1])},
                                 os.path.join(_f2dir, f"{current_dump_name}__req0__tokens.pt"))
                    except Exception:
                        pass

            if method_cfg["mode"] == "multiseg":
                # Build sources: sys + docs + query (if warmup_with_query=True)
                sources = _build_sources_config_sys_prefix(
                    seg_ids=seg_ids,
                    method_cfg=method_cfg,
                    sys_token_len=sys_token_len,
                    warmup_with_query=configs.warmup_with_query,
                    suffix_len=suffix_len,
                    interleave_full=interleave_full,  # HACK(Shizhuo) [Scenario-Chunking]
                    # HACK(Shizhuo) [Scenario-Perturb]: perturbed token_ids for cache lookup
                    # + distractor full-method override set.
                    warm_seg_ids=warm_seg_ids,
                    force_full_idx=force_full_idx,
                )
                sampling_params["custom_params"]["cacheflex"] = {
                    "sources": sources,
                    "num_probes": configs.num_probes,
                    "kv_mode": configs.cacheflex_kv_mode,
                    "use_contiguous_old_kv": getattr(configs, "use_contiguous_old_kv", False),
                    "prefix_hash": (hashlib.sha256(
                        np.array(full_input_ids[:sum(len(s) for s in seg_ids[:-1])], dtype=np.int64).tobytes()
                    ).hexdigest()[:16] if getattr(configs, "use_contiguous_old_kv", False) else None),
                }

                # HACK(Shizhuo) [External-mask]: 注入外部 check-layer mask (实验/诊断)。
                # EXTERNAL_MASK_DIR 下每样本一个 sample_<idx>.json（字段 docs_mask），拼成完整
                # external_mask 注入 custom_params → 预设 cacheflex_global_mask → radix_attention
                # 在 check_layer 跳过 scorer 用此 mask 稀疏化。配 --method cacheblend (compute-all)
                # 即「外部 mask + compute-all」的正确载体, 走主 eval driver 同一条路径。
                _ext_mask_dir = os.environ.get("EXTERNAL_MASK_DIR")
                if _ext_mask_dir:
                    import json as _json2
                    _mask_file = os.path.join(_ext_mask_dir, f"sample_{idx}.json")
                    if not os.path.exists(_mask_file):
                        raise FileNotFoundError(
                            f"EXTERNAL_MASK_DIR has no mask for this sample: {_mask_file} "
                            f"(expected sample_<idx>.json with a boolean 'docs_mask' list; "
                            f"pass1/pass2 dataset construction diverged? Regenerate masks with "
                            f"the same build.)"
                        )
                    with open(_mask_file) as _mf:
                        _mjson = _json2.load(_mf)
                    _docs_mask = [bool(x) for x in _mjson["docs_mask"]]
                    _qlen = len(seg_ids[-1])
                    # HACK(Shizhuo) [replay-mask-consistency]: mask 与本次构造的 sys+docs 区必须
                    # 逐 token 对齐, 否则 fail-fast(旧行为: 静默漂移 → 模型侧空切片 IndexError)。
                    _expected_docs = len(seg_ids[0]) + sum(len(s) for s in seg_ids[1:-1])
                    assert len(_docs_mask) == _expected_docs, (
                        f"[replay-mask-consistency] sample {idx}: mask docs region "
                        f"{len(_docs_mask)} != this run's sys+docs {_expected_docs}. "
                        f"pass1/pass2 dataset construction diverged (non-deterministic "
                        f"adapter? seed drift?). Regenerate masks with the same build."
                    )
                    # query 必须全部重算 (它是生成探针, 需看到文档上下文; warmup 时只见过
                    # sys+query 没见 doc, 复用其老 KV 会丢上下文 → 退化成 naive)。
                    # ------------------------------------------------------------------
                    # HACK(Shizhuo) [external-budget]: "query 全 True" 会让 external 臂
                    # (全部 oracle / random / ProphetKV pass2) 白拿整段 query 重算且不占 r% 预算,
                    # 而 KVFocus-S / CacheBlend 的 query 是同一预算池里的竞争者 (分母含
                    # query−suffix)。mask 可多带一个 "query_mask" 字段 (长度 = query_len, 末
                    # suffix_len 位恒 True = 全臂共有的必重算段) → 这里优先用它。
                    # 不带该字段的旧 mask 走原分支, 逐字节不变 (向后兼容, 默认行为不动)。
                    _qmask = _mjson.get("query_mask")
                    if _qmask is not None:
                        assert len(_qmask) == _qlen, (
                            f"[external-budget] sample {idx}: query_mask "
                            f"{len(_qmask)} != this run's query_len {_qlen}."
                        )
                        _ext = _docs_mask + [bool(x) for x in _qmask]
                    else:
                        _ext = _docs_mask + [True] * _qlen
                    sampling_params["custom_params"]["external_mask"] = _ext

            # === [TIMER] final generate ===
            try:
                gen_text, ttft, gen_total, recompute_rate, probe_residual, prompt_tokens, completion_tokens, cached_tokens, ttft_server, total_copy_ms, total_sync_ms, total_gather_ms, total_layer_ms, cacheflex_gather_time_ms, cacheflex_profile = _generate_with_timing_best_effort(
                    engine=engine,
                    input_ids=full_input_ids,
                    sampling_params=sampling_params,
                )
            except ValueError as e:
                if "longer than the model's context length" in str(e):
                    logger.warning(f"[SKIP] Sample {idx} exceeds model context length ({len(full_input_ids)} tokens), skipping.")
                    # Fill placeholder so results stay aligned with dataset rows
                    results[f"output_{configs.approach}"].append("")
                    results[f"TTFT_{configs.approach}"].append(0.0)
                    results[f"TTFT_SERVER_{configs.approach}"].append(0.0)
                    results[f"WARMUP_{configs.approach}"].append(warmup_s)
                    results[f"GEN_TOTAL_{configs.approach}"].append(0.0)
                    results[f"E2E_{configs.approach}"].append(0.0)
                    results.setdefault(f"PROMPT_TOKENS_{configs.approach}", []).append(0)
                    results.setdefault(f"COMPLETION_TOKENS_{configs.approach}", []).append(0)
                    results.setdefault(f"CACHED_TOKENS_{configs.approach}", []).append(0)
                    # HACK(Shizhuo) [epic-plan-rate] 跳过样本也补占位, 保持各列表等长
                    if method_cfg["mode"] == "multiseg":
                        results.setdefault(f"CACHEFLEX_SRC_PLAN_{configs.approach}", []).append([])
                        if method_cfg.get("method") == "epic":
                            results.setdefault(f"EPIC_PLAN_RATE_{configs.approach}", []).append(0.0)
                    continue
                raise

            torch.cuda.synchronize()
            t_sample1 = time.perf_counter()
            e2e_s = t_sample1 - t_sample0

            # save results
            results[f"output_{configs.approach}"].append(gen_text)
            results[f"TTFT_{configs.approach}"].append(ttft)
            results[f"TTFT_SERVER_{configs.approach}"].append(ttft_server)

            # === optional extra timing columns ===
            results[f"WARMUP_{configs.approach}"].append(warmup_s)
            results[f"GEN_TOTAL_{configs.approach}"].append(gen_total)
            results[f"E2E_{configs.approach}"].append(e2e_s)

            # [Token count] per-sample token counts from engine meta_info
            results.setdefault(f"PROMPT_TOKENS_{configs.approach}", []).append(prompt_tokens)
            results.setdefault(f"COMPLETION_TOKENS_{configs.approach}", []).append(completion_tokens)
            results.setdefault(f"CACHED_TOKENS_{configs.approach}", []).append(cached_tokens)

            # [KVFocus] per-sample recompute rate
            if recompute_rate > 0:
                results.setdefault(f"RECOMPUTE_RATE_{configs.approach}", []).append(recompute_rate)

            # HACK(Shizhuo) [epic-plan-rate] 记录本次请求的 source 构成; EPIC 另记构造出的
            # 实际重算率(引擎不上报, 见 _epic_plan_rate)。SRC_PLAN 全 multiseg 方法都记,
            # 供离线核对(S/CB 可由其长度复算 int(r*t)/t 与引擎记录的率比对)。
            if method_cfg["mode"] == "multiseg":
                results.setdefault(f"CACHEFLEX_SRC_PLAN_{configs.approach}", []).append(
                    _cacheflex_src_plan(sources))
                if method_cfg.get("method") == "epic":
                    results.setdefault(f"EPIC_PLAN_RATE_{configs.approach}", []).append(
                        _epic_plan_rate(sources))

            # [KVFocus] per-sample probe residual data
            if probe_residual:
                results.setdefault(f"PROBE_RESIDUAL_{configs.approach}", []).append(probe_residual)

            # [CacheFlex Profile] per-sample copy/layer timing
            if total_copy_ms > 0 or total_sync_ms > 0 or total_gather_ms > 0 or total_layer_ms > 0:
                results.setdefault(f"TOTAL_COPY_MS_{configs.approach}", []).append(total_copy_ms)
                results.setdefault(f"TOTAL_SYNC_MS_{configs.approach}", []).append(total_sync_ms)
                results.setdefault(f"TOTAL_GATHER_MS_{configs.approach}", []).append(total_gather_ms)
                results.setdefault(f"TOTAL_LAYER_MS_{configs.approach}", []).append(total_layer_ms)

            # [CacheFlex Detailed Profile] per-sample per-layer/per-phase timing
            if cacheflex_profile:
                results.setdefault(f"CACHEFLEX_PROFILE_{configs.approach}", []).append(cacheflex_profile)

            # [Contiguous] Fair TTFT: strip gather time for symmetric comparison with vLLM
            if cacheflex_gather_time_ms > 0:
                ttft_fair = ttft - cacheflex_gather_time_ms / 1000.0
                results.setdefault(f"TTFT_FAIR_{configs.approach}", []).append(ttft_fair)
                results.setdefault(f"GATHER_MS_{configs.approach}", []).append(cacheflex_gather_time_ms)

            # log occasionally
            if (idx + 1) % 10 == 0:
                logger.info(
                    f"[{idx+1}/{num_data_to_load}] "
                    f"warmup={warmup_s:.4f}s gen_total={gen_total:.4f}s ttft={ttft:.4f}s e2e={e2e_s:.4f}s "
                    f"lens: sys={len(seg_ids[0])} docs={[len(x) for x in seg_ids[1:-1]]} query={len(seg_ids[-1])} full={len(full_input_ids)}"
                )

            if os.environ.get("CLEAR_CACHE_EACH_SAMPLE", "false").lower() == "true":
                _clear_engine_cache_strict(engine, reason=f"before_sample_{idx}")

        # save outputs
        dataset.update(results)
        dataset.save_dataset(configs.result_path)
        dataset.calc_accuracy(configs.dataset, configs.approach)
        dataset.save_dataset(configs.result_path)

        # score
        logger.info("Calculating Accuracy...")

        score_key = f"score_{configs.approach}"
        time_key = f"TTFT_{configs.approach}"

        if score_key in dataset.data:
            # HACK(Shizhuo) [multi-question-summary-fix, 2026-06-26]: multi-question 数据集
            # (2wikimqa 等 LongBench "一个 context 多 question")每 sample 的 score 是 dict{qid->f1},
            # 旧 np.mean(dict 列) 算成 0.000(dict 非数值)。展平所有 per-question score 再平均;
            # 单 question 数据集(score 是 float)行为不变。仅修 summary_results.txt 摘要, 不影响
            # 主表(analyze 读 per-qid json, 一直正确)。
            _flat = []
            for _s in dataset.data[score_key]:
                if isinstance(_s, dict):
                    _flat.extend(float(_v) for _v in _s.values())
                elif _s is not None:
                    _flat.append(float(_s))
            avg_acc = float(np.mean(_flat)) if _flat else 0.0
            avg_ttft = float(np.mean(dataset.data[time_key]))
            avg_ttft_server = float(np.mean(results[f"TTFT_SERVER_{configs.approach}"]))
            avg_warm = float(np.mean(results[f"WARMUP_{configs.approach}"]))
            avg_gen_total = float(np.mean(results[f"GEN_TOTAL_{configs.approach}"]))
            avg_e2e = float(np.mean(results[f"E2E_{configs.approach}"]))

            print("=" * 50)
            print(f"RESULTS FOR {configs.approach} (SGLang-sys_prefix)")
            print(f"Dataset: {configs.dataset}")
            print(f"Samples: {len(dataset.data)}")
            print(f"Avg Accuracy: {avg_acc:.3f}")
            print(f"Avg TTFT (client):     {avg_ttft:.4f} s")
            print(f"Avg TTFT (server):     {avg_ttft_server:.4f} s")
            print(f"Avg Warmup:   {avg_warm:.4f} s")
            print(f"Avg GenTotal: {avg_gen_total:.4f} s")
            print(f"Avg E2E:      {avg_e2e:.4f} s")

            # [KVFocus-Adaptive] Report dataset-level average recompute rate
            recomp_key = f"RECOMPUTE_RATE_{configs.approach}"
            if recomp_key in results and results[recomp_key]:
                avg_rate = sum(results[recomp_key]) / len(results[recomp_key])
                print(f"Avg Recompute Rate: {avg_rate:.4f}")

            print("=" * 50)

            txt_file_path = os.path.join(configs.result_path, "summary_results.txt")
            with open(txt_file_path, "a", encoding="utf-8") as f:
                f.write(f"[{configs.approach}] Results (SGLang-sys_prefix):\n")
                f.write(f"Average accuracy of {configs.approach}: {avg_acc:.3f}\n")
                f.write(f"Average TTFT (client) of {configs.approach}: {avg_ttft:.4f} s\n")
                f.write(f"Average TTFT (server) of {configs.approach}: {avg_ttft_server:.4f} s\n")
                # HACK(Shizhuo) [Scenario-Chunking]: persist the two scenario flags into
                # the run summary (approach string / JSON columns unchanged). Only written
                # when a flag is active, so the default (both 0) summary is byte-identical.
                if fixed_chunk_tokens or interleave_full:
                    f.write(f"Scenario fixed_chunk_tokens: {fixed_chunk_tokens}\n")
                    f.write(f"Scenario interleave_full: {interleave_full}\n")
                # HACK(Shizhuo) [Scenario-Perturb]: persist the new flag values into the run
                # summary (only when a flag is active → default summary byte-identical).
                if perturb_cached or inject_distractor:
                    f.write(f"Scenario perturb_cached: {perturb_cached}\n")
                    f.write(f"Scenario perturb_seed: {perturb_seed}\n")
                    f.write(f"Scenario inject_distractor: {inject_distractor}\n")
                f.write("-" * 30 + "\n")

            # Save concise results in list format
            concise_results = []
            num_samples = len(results[f"output_{configs.approach}"])
            for i in range(num_samples):
                sample_result = {
                    "qid": f"sample_{i}",
                    "question": "",
                    "pred": results[f"output_{configs.approach}"][i] if i < len(results[f"output_{configs.approach}"]) else "",
                    "gt": "",
                    "score": 0.0,
                    "ttft": results[f"TTFT_{configs.approach}"][i] if i < len(results[f"TTFT_{configs.approach}"]) else 0.0,
                    "ttft_server": results[f"TTFT_SERVER_{configs.approach}"][i] if i < len(results[f"TTFT_SERVER_{configs.approach}"]) else 0.0,
                    "warmup": results[f"WARMUP_{configs.approach}"][i] if i < len(results[f"WARMUP_{configs.approach}"]) else 0.0,
                    "gen_total": results[f"GEN_TOTAL_{configs.approach}"][i] if i < len(results[f"GEN_TOTAL_{configs.approach}"]) else 0.0,
                    "e2e": results[f"E2E_{configs.approach}"][i] if i < len(results[f"E2E_{configs.approach}"]) else 0.0,
                    "recompute_rate": results.get(f"RECOMPUTE_RATE_{configs.approach}", [0.0])[i] if i < len(results.get(f"RECOMPUTE_RATE_{configs.approach}", [])) else 0.0,
                    "prompt_tokens": results.get(f"PROMPT_TOKENS_{configs.approach}", [0])[i] if i < len(results.get(f"PROMPT_TOKENS_{configs.approach}", [])) else 0,
                    "completion_tokens": results.get(f"COMPLETION_TOKENS_{configs.approach}", [0])[i] if i < len(results.get(f"COMPLETION_TOKENS_{configs.approach}", [])) else 0,
                    "cached_tokens": results.get(f"CACHED_TOKENS_{configs.approach}", [0])[i] if i < len(results.get(f"CACHED_TOKENS_{configs.approach}", [])) else 0,
                }
                # [KVFocus] per-sample probe residual
                probe_residual_key = f"PROBE_RESIDUAL_{configs.approach}"
                if probe_residual_key in results and i < len(results[probe_residual_key]):
                    sample_result["probe_residual"] = results[probe_residual_key][i]
                # [CacheFlex Profile] per-sample copy/layer timing
                copy_key = f"TOTAL_COPY_MS_{configs.approach}"
                if copy_key in results and i < len(results[copy_key]):
                    sample_result["total_copy_ms"] = results[copy_key][i]
                    sample_result["total_sync_ms"] = results.get(f"TOTAL_SYNC_MS_{configs.approach}", [])[i] if i < len(results.get(f"TOTAL_SYNC_MS_{configs.approach}", [])) else 0.0
                    sample_result["total_gather_ms"] = results.get(f"TOTAL_GATHER_MS_{configs.approach}", [])[i] if i < len(results.get(f"TOTAL_GATHER_MS_{configs.approach}", [])) else 0.0
                    sample_result["total_layer_ms"] = results.get(f"TOTAL_LAYER_MS_{configs.approach}", [])[i] if i < len(results.get(f"TOTAL_LAYER_MS_{configs.approach}", [])) else 0.0
                # [CacheFlex Detailed Profile] per-sample per-layer/per-phase timing
                profile_key = f"CACHEFLEX_PROFILE_{configs.approach}"
                if profile_key in results and i < len(results[profile_key]):
                    sample_result["cacheflex_profile"] = results[profile_key][i]
                # [Contiguous] Per-sample gather timing and fair TTFT
                gather_key = f"GATHER_MS_{configs.approach}"
                if gather_key in results and i < len(results[gather_key]):
                    sample_result["gather_ms"] = results[gather_key][i]
                ttft_fair_key = f"TTFT_FAIR_{configs.approach}"
                if ttft_fair_key in results and i < len(results[ttft_fair_key]):
                    sample_result["ttft_fair"] = results[ttft_fair_key][i]
                # [KVFocus] per-sample config for ablation traceability
                if method_cfg.get("method") in ("kvfocus", "cacheblend"):
                    sample_result["kvfocus_config"] = {
                        "method": method_cfg.get("method", ""),
                        "solver": method_cfg.get("solver", ""),
                        "scaling": method_cfg.get("scaling", "linear"),
                        "beta": method_cfg.get("beta", 0.0),
                        "eta": method_cfg.get("eta", 0.0),
                        "gamma": method_cfg.get("gamma", 2.0),
                        "rho": method_cfg.get("rho", 0.05),
                        "lam": method_cfg.get("lam"),
                        "max_rate": method_cfg.get("max_rate", 0.20),
                        "pass_mode": method_cfg.get("pass_mode", "reuse_full"),
                        "target_rate": method_cfg.get("target_rate", 0.0),
                        "n_ref": method_cfg.get("n_ref", 11),
                        "b0": method_cfg.get("b0", 0),
                        "b0_mode": method_cfg.get("b0_mode", "topk"),
                        "num_probes": method_cfg.get("num_probes", 2),
                        "top_k_peak": method_cfg.get("top_k_peak", 3),
                        "recomp_ratio": method_cfg.get("recomp_ratio"),
                        "check_layer": method_cfg.get("check_layer", 1),
                    }
                # Get additional info from dataset.data (pandas DataFrame)
                try:
                    row = dataset.data.iloc[i]
                    if "answers" in dataset.data.columns:
                        answers = row["answers"]
                        if isinstance(answers, (list, np.ndarray)) and len(answers) > 0:
                            sample_result["gt"] = answers[0]
                        elif isinstance(answers, str) and answers:
                            sample_result["gt"] = answers
                    if "_id" in dataset.data.columns and row["_id"] is not None:
                        sample_result["qid"] = str(row["_id"])
                    if "input" in dataset.data.columns and row["input"] is not None:
                        inp = str(row["input"])
                        sample_result["question"] = inp[-500:] if len(inp) > 500 else inp
                    if score_key in dataset.data.columns:
                        score_val = row[score_key]
                        if isinstance(score_val, (int, float)):
                            sample_result["score"] = float(score_val)
                except Exception as e:
                    logger.warning(f"Failed to get dataset info for sample {i}: {e}")
                concise_results.append(sample_result)

            # Save to JSON file
            dataset_name_for_file = configs.dataset
            concise_json_path = os.path.join(configs.result_path, f"{dataset_name_for_file}_{configs.approach}.json")
            with open(concise_json_path, "w", encoding="utf-8") as f:
                json.dump(concise_results, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved concise results to {concise_json_path}")

        else:
            logger.warning("Score column not found. Accuracy calculation might have failed.")

    finally:
        engine.shutdown()


# HACK(Shizhuo) [Scenario-Chunking] ============================================================
# The real argparse lives in EvalConfigs.from_cli_args() (config.py), which calls
# parser.parse_args() and rejects unknown flags. To keep config.py untouched,
# the two scenario flags are self-contained here: a small
# argparse parse_known_args() pre-pass consumes them + their help semantics, then
# we rebuild sys.argv from the leftover args so from_cli_args() runs unchanged.
def _extract_scenario_flags() -> Tuple[int, int, float, int, int]:
    """
    Parse the scenario flags off the command line, STRIP them from sys.argv, and return
    (fixed_chunk_tokens, interleave_full, perturb_cached, perturb_seed, inject_distractor).

    All default to disabled. When none are given sys.argv is rebuilt to the identical
    original -> from_cli_args() sees the exact same args (zero change).
    """
    import sys as _sys
    import argparse as _ap

    _p = _ap.ArgumentParser(
        prog="scenario-flags",
        description="KVFocus scenario flags (parsed before EvalConfigs).",
        add_help=False,
        allow_abbrev=False,
    )
    _p.add_argument(
        "--fixed-chunk-tokens", type=int, default=0, metavar="N",
        help="Scenario-1: re-cut docs into fixed N-token chunks (0=disabled, default 0). "
             "Only the docs region is reshaped; sys/query are preserved. Mistral path only.",
    )
    _p.add_argument(
        "--interleave-full", type=int, default=0, metavar="K",
        help="Scenario-2: force every K-th doc to method=full recompute (0=disabled, default 0). "
             "Counts the CURRENT doc order (post-rechunk when combined with --fixed-chunk-tokens). "
             "Mutually exclusive with --inject-distractor.",
    )
    # HACK(Shizhuo) [Scenario-Perturb] ============================================
    _p.add_argument(
        "--perturb-cached", type=float, default=0.0, metavar="P",
        help="Scenario: warmup/cache uses a P-fraction perturbed copy of each doc "
             "(self-transfusion, BOS preserved); the prompt stays the ORIGINAL doc text "
             "(0=disabled, default 0.0).",
    )
    _p.add_argument(
        "--perturb-seed", type=int, default=20260724, metavar="SEED",
        help="Base RNG seed for --perturb-cached (per-sample idx*1000 + per-seg idx offsets "
             "are added on top; default 20260724).",
    )
    _p.add_argument(
        "--inject-distractor", type=int, default=0, metavar="N",
        help="Scenario: insert up to N full-recompute distractor segments between adjacent "
             "docs (text from the first Paul Graham essay, 64-token windows; 0=disabled, "
             "default 0). Mutually exclusive with --interleave-full.",
    )
    # HACK(Shizhuo) [Scenario-Perturb] end =========================================

    _known, _rest = _p.parse_known_args(_sys.argv[1:])
    # Rebuild sys.argv WITHOUT the scenario flags so EvalConfigs.from_cli_args()
    # (parse_args, rejects unknowns) works. parse_known_args preserves the order of
    # the leftover tokens, so _rest is the original argv minus the flags.
    _sys.argv = [_sys.argv[0]] + _rest
    return (
        int(_known.fixed_chunk_tokens),
        int(_known.interleave_full),
        float(_known.perturb_cached),
        int(_known.perturb_seed),
        int(_known.inject_distractor),
    )
# HACK(Shizhuo) [Scenario-Chunking] end ========================================================


if __name__ == "__main__":
    try:
        # HACK(Shizhuo) [Scenario-Chunking]: parse + strip scenario flags BEFORE
        # EvalConfigs.from_cli_args() (which would otherwise reject unknown args),
        # then thread them onto configs (config.py untouched).
        _fixed_chunk_tokens, _interleave_full, _perturb_cached, _perturb_seed, _inject_distractor = _extract_scenario_flags()
        eval_configs = EvalConfigs.from_cli_args()
        eval_configs.fixed_chunk_tokens = _fixed_chunk_tokens
        eval_configs.interleave_full = _interleave_full
        # HACK(Shizhuo) [Scenario-Perturb]: thread the new flags onto configs.
        eval_configs.perturb_cached = _perturb_cached
        eval_configs.perturb_seed = _perturb_seed
        eval_configs.inject_distractor = _inject_distractor
        benchmark_ours_vllm_aligned_sys_prefix(eval_configs)
    except Exception as e:
        logger.exception("An error occurred during execution.")
        raise
