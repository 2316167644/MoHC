"""Evaluate QA ColBERTv2 rerank outputs (qa_<task>.json) for the 3 multihop tasks (R@5).
--task_set qa (one qa_<task>.json per task, {qid: {docid: score}}).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    from beir.retrieval.evaluation import EvaluateRetrieval
except Exception:
    EvaluateRetrieval = None


ALLOWED_QA_TASKS = {"2wikimultihopqa_colbertv2", "hotpotqa_colbertv2", "musique_colbertv2"}

_RAW_DATA_FILE = {
    "2wikimultihopqa_colbertv2": "2wikimultihopqa_colbertv2_top_20.json",
    "hotpotqa_colbertv2": "hotpotqa_colbertv2_top_20.json",
    "musique_colbertv2": "musique_colbertv2_top_20.json",
} # path to place QA reranking source files for obtaining labels

_QRELS_CACHE: Dict[str, Dict[str, Dict[str, int]]] = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate QA ColBERTv2 rerank outputs for the 3 multihop tasks (R@5 only).")
    p.add_argument("--input_dir", type=str, default="", help="Directory containing qa_xx.json files")
    p.add_argument("--input_file", type=str, default="", help="Single qa rerank result file")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True,
                   help="Directory holding the raw QA input files used to derive labels")
    return p.parse_args()


def load_qrels(task: str, data_dir: Path) -> Dict[str, Dict[str, int]]:
    """Build {query_id: {paragraph_idx: 1}} from the raw file's is_supporting labels."""
    if task in _QRELS_CACHE:
        return _QRELS_CACHE[task]
    raw_path = data_dir / _RAW_DATA_FILE[task]
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Missing raw QA input for task {task!r}; check --data_dir"
        )
    samples = json.loads(raw_path.read_text(encoding="utf-8"))
    qrels: Dict[str, Dict[str, int]] = {}
    for sample in samples:
        qid = str(sample.get("query_id"))
        gold = {
            str(p["idx"]): 1
            for p in sample.get("paragraphs", [])
            if bool(p.get("is_supporting", False)) and p.get("idx") is not None
        }
        if gold:
            qrels[qid] = gold
    _QRELS_CACHE[task] = qrels
    return qrels


def _r5(results: Dict[str, Dict[str, float]], task: str, data_dir: Path) -> float:
    if EvaluateRetrieval is None:
        raise RuntimeError("beir package is unavailable")
    qrels_raw = load_qrels(task, data_dir)
    if not qrels_raw:
        return 0.0

    qrels = {}
    pred = {}
    for qid, score_map in results.items():
        qid_s = str(qid)
        if qid_s not in qrels_raw:
            continue
        qrels[qid_s] = {str(k): int(v) for k, v in qrels_raw[qid_s].items() if int(v) > 0}
        pred[qid_s] = {str(k): float(v) for k, v in score_map.items()}

    if not qrels:
        return 0.0

    evaluator = EvaluateRetrieval()
    _, _, recall, _ = evaluator.evaluate(qrels, pred, [5])
    return float(recall.get("Recall@5", 0.0))


def _infer_task_from_name(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("qa_"):
        return stem[len("qa_"):]
    return ""


def _write_table(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    tsv_path = out_dir / "table.tsv"
    summary_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["file\tR@5"]
    for row in rows:
        lines.append(f"{row['file']}\t{row['R@5']}")
    tsv_path.write_text("\n".join(lines), encoding="utf-8")

    vals = [float(r["R@5"]) for r in rows]
    avg = float(sum(vals) / len(vals)) if vals else 0.0
    per_task = {
        (_infer_task_from_name(str(row["file"])) or Path(str(row["file"])).stem): float(row["R@5"])
        for row in rows
    }

    summary = {
        "num_files": int(len(rows)),
        "avg_R@5": avg,
        "per_task": per_task,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if bool(args.input_dir) == bool(args.input_file):
        raise ValueError("input_dir and input_file must provide exactly one")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    rows: List[Dict[str, Any]] = []

    if args.input_dir:
        in_dir = Path(args.input_dir)
        files = sorted(
            [
                fp
                for fp in in_dir.glob("*.json")
                if fp.name not in {"results.json", "summary.json"}
            ]
        )
        for fp in files:
            task = _infer_task_from_name(fp.name)
            if task not in ALLOWED_QA_TASKS:
                continue
            results = json.loads(fp.read_text(encoding="utf-8"))
            r5 = _r5(results, task, data_dir)
            rows.append({"file": fp.name, "R@5": r5})
    else:
        fp = Path(args.input_file)
        task = _infer_task_from_name(fp.name)
        if task not in ALLOWED_QA_TASKS:
            raise ValueError(
                f"{fp.name}: task '{task}' is not one of the 3 QA tasks: {sorted(ALLOWED_QA_TASKS)}"
            )
        results = json.loads(fp.read_text(encoding="utf-8"))
        r5 = _r5(results, task, data_dir)
        rows.append({"file": fp.name, "R@5": r5})

    _write_table(out_dir, rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
