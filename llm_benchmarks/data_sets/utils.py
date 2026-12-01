import re
import string

import jieba
from fuzzywuzzy import fuzz
import difflib

from typing import List
from collections import Counter
from rouge import Rouge

from typing import Dict

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        if text is None:
            return ""
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def normalize_zh_answer(s):
    """Lower text and remove punctuation, extra whitespace."""

    def white_space_fix(text):
        return "".join(text.split())

    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))

def count_score(prediction, ground_truth, **kwargs):
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)

def retrieval_score(prediction, ground_truth, **kwargs):
    pattern = r'Paragraph (\d+)'
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)

def retrieval_zh_score(prediction, ground_truth, **kwargs):
    pattern = r'段落(\d+)'
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)

def code_sim_score(prediction, ground_truth, **kwargs):
    all_lines = prediction.lstrip('\n').split('\n')
    prediction = ""
    for line in all_lines:
        if ('`' not in line) and ('#' not in line) and ('//' not in line):
            prediction = line
            break
    return (fuzz.ratio(prediction, ground_truth) / 100)

def classification_score(prediction, ground_truth, **kwargs):
    em_match_list = []
    all_classes = kwargs["all_classes"]
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    if ground_truth in em_match_list:
        score = (1.0 / len(em_match_list))
    else:
        score = 0.0
    return score
    
def rouge_score(prediction, ground_truth, **kwargs):
    rouge = Rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except:
        return 0.0
    return scores["rouge-l"]["f"]

def rouge_zh_score(prediction, ground_truth, **kwargs):
    prediction = " ".join(list(jieba.cut(prediction, cut_all=False)))
    ground_truth = " ".join(list(jieba.cut(ground_truth, cut_all=False))) 
    score = rouge_score(prediction, ground_truth)
    return score

def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)


def qa_f1_zh_score(prediction, ground_truth, **kwargs):
    prediction_tokens = list(jieba.cut(prediction, cut_all=False))
    ground_truth_tokens = list(jieba.cut(ground_truth, cut_all=False))
    prediction_tokens = [normalize_zh_answer(token) for token in prediction_tokens]
    ground_truth_tokens = [normalize_zh_answer(token) for token in ground_truth_tokens]
    prediction_tokens = [token for token in prediction_tokens if len(token) > 0]
    ground_truth_tokens = [token for token in ground_truth_tokens if len(token) > 0]
    return f1_score(prediction_tokens, ground_truth_tokens)


def longbench_v2_score(prediction: str, ground_truth: str, **kwargs) -> float:
    """LongBench v2 multiple-choice metric (official THUDM pred.py::extract_answer).

    Extract the predicted letter A-D from the model response, compare to the gold
    letter. Mirrors the official LongBench v2 pred.py, with a loose
    standalone-letter fallback for models that omit the requested format.
    """
    import re
    m = re.search(r"The correct answer is \(([A-D])\)", prediction)
    if not m:
        m = re.search(r"The correct answer is ([A-D])", prediction)
    if not m:
        m = re.search(r"\b([A-D])\b", prediction)
    pred = m.group(1) if m else ""
    gold = ground_truth.strip().strip("()").strip().upper()
    return 1.0 if pred == gold else 0.0


def _finqa_str_to_num(text):
    """Mirror official FinQA evaluate.py::str_to_num (strip commas/$, %/100)."""
    text = str(text).replace(",", "").replace("$", "").strip()
    text = text.split("(")[0].strip()  # FinQA process_row strips trailing "(...)"
    try:
        return float(text)
    except ValueError:
        if "%" in text:
            try:
                return float(text.replace("%", "")) / 100.0
            except ValueError:
                return None
        return None


def docfinqa_score(prediction: str, ground_truth: str, **kwargs) -> float:
    """DocFinQA numerical-match metric (FinQA execution-accuracy style).

    Normalize gold via FinQA str_to_num; scan the model's free-text answer for
    numeric candidates and count it correct if any matches gold within 1%
    relative tolerance (or 1e-4 absolute). Random/garbage answers score 0.
    """
    import re
    gold = _finqa_str_to_num(ground_truth)
    if gold is None:
        return 0.0
    for c in re.findall(r"-?\$?\d[\d,]*\.?\d*\s*%?", prediction):
        v = _finqa_str_to_num(c)
        if v is None:
            continue
        if abs(v - gold) <= 1e-4 or abs(v - gold) / max(abs(gold), 1e-6) < 0.01:
            return 1.0
    return 0.0


def string_match_all(prediction: str, ground_truth: str, **kwargs) -> float:
    """RULER metric: check if ground_truth appears in prediction (case-insensitive)."""
    return 1.0 if ground_truth.lower() in prediction.lower() else 0.0

def string_match_part(prediction: str, ground_truth: str, **kwargs) -> float:
    """RULER metric: check if ground_truth appears in prediction (case-insensitive)."""
    return 1.0 if ground_truth.lower() in prediction.lower() else 0.0


dataset2metric = {
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "2wikimqa-beginning": qa_f1_score,
    "2wikimqa-middle": qa_f1_score,
    "2wikimqa-end": qa_f1_score,
    "2wikimqa-original": qa_f1_score,
    "needle": qa_f1_score,
    "nolima": qa_f1_score,
    "musique": qa_f1_score,
    "multihoprag": qa_f1_score,
    "longbench_v2": longbench_v2_score,
    "docfinqa": docfinqa_score,
    "babilong": string_match_all,
    "crag": qa_f1_score,
    "dummy": qa_f1_score,
    "ruler": string_match_all,
    "multi_news": rouge_score,
    "samsum": rouge_score,
    "passage_retrieval_en": retrieval_score,
    # LongBench full-suite tasks (loaded by the LongBench loader's per-task dispatch)
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "triviaqa": qa_f1_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "trec": classification_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
    "dureader": rouge_zh_score,
    "vcsum": rouge_zh_score,
    "lsht": classification_score,
    "longbench": qa_f1_score,  # fallback; the LongBench loader dispatches per-task metrics
}


def scorer(row: Dict, approach: str, dataset_name: str) -> Dict:
    score = 0.
    prediction = row[f'output_{approach}']
    ground_truths = row['answers']
    if dataset_name in ["trec", "triviaqa", "samsum", "lsht"]:
        prediction = prediction.lstrip('\n').split('\n')[0]
    for ground_truth in ground_truths:
        score = max(score, dataset2metric[dataset_name](prediction, ground_truth))
    row[f'score_{approach}'] = score

    # For too long context + output, we do not count the accuracy
    # This is especially for Yi model
    prompt_length = row['context_length'] if dataset_name in ('needle', 'nolima') else row['length']
    output_length = row['output_length']
    if prompt_length + output_length > (128<<10):
        row[f'score_{approach}'] = None
    return row