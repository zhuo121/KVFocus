import json
import logging
import os
import random
from typing import Dict, List, Any

import pandas as pd

from llm_benchmarks.data_sets.data_set import Data_set

logger = logging.getLogger(__name__)


class MultiHopRAG(Data_set):

    # Maximum context tokens (reserve 1k for sys+query+ChatML overhead)
    MAX_CONTEXT_TOKENS = 31768
    # Rough chars-per-token ratio for Qwen tokenizer on English news text
    CHARS_PER_TOKEN = 3.5

    def load_data_from_hf(self) -> pd.DataFrame:
        """
        Load MultiHopRAG from local JSON files.
        Build full-article context from corpus.json using evidence_list titles.
        When num_distractors > 0, add that many distractor articles from corpus
        (same category as evidence, shuffled among evidence passages).
        When num_distractors == -1, add same number of distractors as evidence articles.
        Filter out null_query (unanswerable) samples.
        Truncate long articles to fit within model context length.
        """
        _ds_root = os.environ.get("CACHEFLEX_DATASETS", "")
        if not _ds_root:
            raise RuntimeError("CACHEFLEX_DATASETS is not set; see setup_datasets.sh")
        mhr_root = os.path.join(_ds_root, "MultiHopRAG")
        qa_path = os.path.join(mhr_root, "MultiHopRAG.json")
        corpus_path = os.path.join(mhr_root, "corpus.json")

        with open(qa_path) as f:
            qa_data = json.load(f)
        with open(corpus_path) as f:
            corpus = json.load(f)
        corpus_by_title = {d['title']: d for d in corpus}

        # Distractor configuration.
        # HACK(Shizhuo) [multihoprag-official-align, 2026-06-25]: 默认 -1 (干扰数=evidence 数),
        # 近似官方 retrieval 情景(top-k retrieved = 部分正确 evidence + 部分干扰), 而非只拼全正确
        # evidence。官方 qa_llama.py 的 context 来自 retrieval_list(含干扰), 见 yixuantt/MultiHop-RAG。
        num_distractors = self.kwargs.get('num_distractors', -1)
        corpus_by_cat: Dict[str, List[dict]] = {}
        if num_distractors != 0:
            for c in corpus:
                cat = c.get('category', 'unknown')
                corpus_by_cat.setdefault(cat, []).append(c)
            logger.info(
                f"MultiHopRAG: distractors enabled (num_distractors={num_distractors})"
            )

        # Filter out null_query (unanswerable, no evidence)
        total_before = len(qa_data)
        qa_data = [d for d in qa_data if d['question_type'] != 'null_query']
        logger.info(
            f"MultiHopRAG: filtered {total_before - len(qa_data)} null_query samples, "
            f"remaining {len(qa_data)}"
        )

        # HACK(Shizhuo) [multihoprag-skip-not-truncate, 2026-06-25]: 不再按字符截断 doc body
        # (旧逻辑会丢 evidence → 害 multi-hop)。改为: evidence 全文保留 + 真 tokenizer 算长度;
        # evidence 本身超 MAX → 整样本 skip(只测能完整装下的); distractor 加到不超 MAX 即停。
        rows = []
        skipped = 0
        for d in qa_data:
            # Collect unique article titles from evidence_list (preserving order)
            seen_titles = []
            for ev in d['evidence_list']:
                if ev['title'] not in seen_titles:
                    seen_titles.append(ev['title'])

            # Build evidence passages (FULL body, no truncation)
            evidence_passages = [
                f'Passage {i + 1}:\nTitle: {title}\n{corpus_by_title[title]["body"]}'
                for i, title in enumerate(seen_titles)
            ]
            ev_tokens = len(self.tokenizer.encode('\n\n'.join(evidence_passages)))
            # evidence 装不下 → skip 整样本(绝不截断丢 evidence)
            if ev_tokens > self.MAX_CONTEXT_TOKENS:
                skipped += 1
                continue

            # Add distractor articles (same category as evidence), 加到不超 MAX 即停
            distractor_passages = []
            if num_distractors != 0:
                n_dist = len(seen_titles) if num_distractors == -1 else num_distractors
                ev_title_set = set(seen_titles)
                # HACK(Shizhuo) [mhr-deterministic-categories, 2026-07-27]: sorted() 固定类别
                # 迭代序。裸 set 迭代受 PYTHONHASHSEED 影响, 多类别样本的 candidates 顺序随
                # 进程漂移 → 同 seed 两次 run 构造出不同 distractor 集(ProphetKV pass1 mask
                # 对不上 pass2 时间轴, replay 崩溃的根因)。sorted 后同 seed 构造完全确定。
                ev_categories = sorted(set(
                    ev.get('category', 'unknown') for ev in d['evidence_list']
                ))
                # Same-category candidates (harder distractors)
                candidates = [
                    c for cat in ev_categories
                    for c in corpus_by_cat.get(cat, [])
                    if c['title'] not in ev_title_set
                ]
                random.shuffle(candidates)
                cur_tokens = ev_tokens
                for dist in candidates[:n_dist]:
                    passage = (
                        f'Passage {len(evidence_passages) + len(distractor_passages) + 1}:\n'
                        f'Title: {dist["title"]}\n{dist["body"]}'
                    )
                    d_tokens = len(self.tokenizer.encode(passage))
                    if cur_tokens + d_tokens > self.MAX_CONTEXT_TOKENS:
                        break  # 加不下就停; evidence 已齐, distractor 少几个无妨
                    distractor_passages.append(passage)
                    cur_tokens += d_tokens

            # Shuffle evidence + distractor passages together
            all_passages = evidence_passages + distractor_passages
            if distractor_passages:
                random.shuffle(all_passages)
                # Renumber passages after shuffle
                renumbered = []
                for i, p in enumerate(all_passages):
                    lines = p.split('\n', 1)
                    lines[0] = f'Passage {i + 1}:'
                    renumbered.append('\n'.join(lines))
                all_passages = renumbered

            context_str = '\n\n'.join(all_passages)
            total_tokens = len(self.tokenizer.encode(context_str))

            rows.append({
                '_id': d['query'][:50],
                'context': context_str,
                'input': d['query'],
                'answers': [d['answer']],
                'length': total_tokens,
                'question_type': d['question_type'],
            })

        if skipped > 0:
            logger.warning(
                f"MultiHopRAG: skipped {skipped} samples (evidence alone exceeds "
                f"{self.MAX_CONTEXT_TOKENS} tokens; NOT truncated)"
            )

        return pd.DataFrame(rows)

    def _split_docs(self, row: Dict) -> Dict:
        """Split Passage-formatted context into list of doc strings."""
        all_docs: str = row['context']
        delimiter = r'(Passage \d+:\n)'
        docs: List[str] = delimiter_split(all_docs)
        row['context'] = docs
        return row

    def _append_input(self, row: Dict) -> Dict:
        row['input'] = (
            '\n\nQuestion: ' + row['input']
        )
        return row

    def _append_system_prompt(self, row: Dict) -> Dict:
        # HACK(Shizhuo) [multihoprag-ctx-first]: 措辞从官方的 "question followed by
        # context"(官方 question-first)改为 context-first(本管线 sys→docs→query, KV 复用要求
        # docs 在 query 前), 让 sys 措辞与实际布局一致。
        # HACK(Shizhuo) [multihoprag-no-abstain]: no_abstain=True 时去掉
        # 'Insufficient Information' 逃生口——本 adapter 已滤掉全部 null_query, 该回答
        # 在剩余样本上永远不正确, 保留它会把模型弃答倾向混进 F1。默认 False = 原 prompt
        # 逐字节不变。
        abstain_clause = (
            ''
            if self.kwargs.get('no_abstain', False)
            else "If the provided information is insufficient to answer the question, respond 'Insufficient Information'. "
        )
        row['system_prompt'] = (
            'Below is some context from different sources, followed by a question. '
            'Please answer the question based on the context. '
            'The answer to the question is a word or entity. '
            + abstain_clause +
            'Answer directly without explanation.'
            '\n\nContext:\n\n'
        )
        return row

    def _custom_process_data(self) -> None:
        pass


def delimiter_split(all_docs: str) -> List[str]:
    """Split 'Passage N:\n...' formatted string into list of doc strings."""
    import re
    delimiter = r'(Passage \d+:\n)'
    docs: List[str] = re.split(delimiter, all_docs)
    assert docs[0] == '', f'First element of docs is not empty: {docs[0]}'
    docs = docs[1:]
    return [docs[i] + docs[i + 1] for i in range(0, len(docs), 2)]


if __name__ == '__main__':
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2", trust_remote_code=True
    )
    dataset = MultiHopRAG(tokenizer=tokenizer, tot_num_data=10)
    print(f"Loaded {len(dataset)} samples")
    for i, (sys_prompt, docs, question) in enumerate(dataset):
        print(f"\n--- Sample {i} ---")
        print(f"System prompt: {sys_prompt[:80]}...")
        print(f"Docs count: {len(docs)}, first doc len: {len(docs[0])}")
        print(f"Question: {question[:100]}...")
    import pdb; pdb.set_trace()
