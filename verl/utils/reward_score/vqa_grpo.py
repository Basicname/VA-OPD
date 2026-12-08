"""Binary 0/1 GRPO reward (authors' scheme): two-stage tiered.
Stage 1 rule-based (exact/symbolic) match; only when rule cannot resolve, fall back
to an LLM-as-a-Judge (gpt-oss-120b) returning 0/1. NO format bonus (pure binary).

The LLM-judge fallback is gated by env VQA_JUDGE_API_BASE (an OpenAI-compatible
endpoint, e.g. http://localhost:8200/v1). If unset, unresolved cases score 0.0.
For MCQ/letter data the rule resolves everything, so the judge rarely fires.
"""
import re, os, json, urllib.request

_LETTERS = "ABCDEFGHIJ"


def _strip_think(s):
    if not isinstance(s, str):
        return ""
    if "</think>" in s:
        s = s.split("</think>")[-1]
    return s


def _extract_letter(s):
    s = _strip_think(s)
    for p in [r"\(([A-J])\)", r"[Aa]nswer[:\s]*\(?([A-J])\)?", r"\b([A-J])\b"]:
        m = re.search(p, s)
        if m:
            return m.group(1).upper()
    return ""


def _norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def _rule_match(solution_str, gt):
    """Return True/False if rule resolves, or None if it cannot."""
    gt = str(gt).strip()
    if not gt:
        return None
    # MCQ single-letter ground truth
    if len(gt) == 1 and gt.upper() in _LETTERS:
        pred = _extract_letter(solution_str)
        return (pred == gt.upper()) if pred else None
    # short free-form: normalized exact / containment
    ng, ns = _norm(gt), _norm(_strip_think(solution_str))
    if not ng:
        return None
    if ng == ns or ng in ns:
        return True
    # numeric exact match (symbolic-ish)
    gm = re.findall(r"-?\d+\.?\d*", gt)
    sm = re.findall(r"-?\d+\.?\d*", _strip_think(solution_str))
    if gm and sm:
        try:
            return abs(float(gm[-1]) - float(sm[-1])) < 1e-6
        except Exception:
            pass
    return None


def _llm_judge(question, pred, gt, api_base, model):
    prompt = (
        f"Question: {question}\nGround-truth answer: {gt}\nModel answer: {pred}\n"
        "Is the model answer correct? Reply with a single character: 1 if correct, 0 if not."
    )
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 4,
    }).encode()
    req = urllib.request.Request(
        api_base.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=40).read())
        t = r["choices"][0]["message"]["content"].strip()
        for ch in t:
            if ch == "1":
                return 1.0
            if ch == "0":
                return 0.0
        return 0.0
    except Exception:
        return 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    gt = ground_truth
    if isinstance(ground_truth, dict):
        gt = ground_truth.get("ground_truth", "")
    r = _rule_match(solution_str, gt)
    if r is not None:
        return 1.0 if r else 0.0
    api = os.environ.get("VQA_JUDGE_API_BASE")
    if api:
        q = extra_info.get("question", "") if isinstance(extra_info, dict) else ""
        return _llm_judge(q, _strip_think(solution_str), gt, api,
                          os.environ.get("VQA_JUDGE_MODEL", "gpt-oss-120b"))
    return 0.0
