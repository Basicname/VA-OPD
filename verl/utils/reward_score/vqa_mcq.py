import re
def _extract(s):
    if not isinstance(s, str): return ""
    if "</think>" in s: s = s.split("</think>")[-1]
    for p in [r"\(([A-H])\)", r"[Aa]nswer[:\s]*\(?([A-H])\)?", r"\b([A-H])\b"]:
        m = re.search(p, s)
        if m: return m.group(1).upper()
    return ""
def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    gt = str(ground_truth).strip().upper()
    if isinstance(ground_truth, dict): gt = str(ground_truth.get("ground_truth","")).strip().upper()
    gt = gt[:1]
    pred = _extract(solution_str)
    acc = 1.0 if (pred and pred == gt) else 0.0
    fmt = 0.1 if re.search(r"\(?[A-H]\)?", solution_str or "") else 0.0
    return 0.9 * acc + 0.1 * fmt
