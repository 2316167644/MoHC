
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_beir as eb  

SUBSAMPLE_LIMIT = 512
SUBSAMPLE_SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate the raw BM25 top-100 first-stage retrieval (no reranking) as the nDCG@10 "
            "baseline for the 14 target BEIR tasks, downsampled to <=512 unique queries with "
            "seed=42, using eval_beir.py's nDCG@10 logic."
        )
    )
    p.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing raw <task>_bm25_top_100.json files",
    )
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def _extract_query_id(item: Dict[str, Any]) -> str:
    return str(item.get("idx") or item.get("query_id") or item.get("id") or "")


def _subsample_unique_queries(data_instances: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(data_instances) <= SUBSAMPLE_LIMIT:
        return data_instances
    rng = np.random.RandomState(SUBSAMPLE_SEED)
    selected = []
    seen_query_ids = set()
    for idx in rng.permutation(len(data_instances)).tolist():
        instance = data_instances[int(idx)]
        query_id = _extract_query_id(instance)
        if query_id in seen_query_ids:
            continue
        seen_query_ids.add(query_id)
        selected.append(instance)
        if len(selected) >= SUBSAMPLE_LIMIT:
            break
    return selected


def _build_bm25_results(data_instances: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Score = original BM25 candidate rank (first candidate = highest score); no LLM involved."""
    results: Dict[str, Dict[str, float]] = {}
    for rec in data_instances:
        qid = _extract_query_id(rec)
        paragraphs = rec.get("paragraphs")
        if paragraphs is None:
            paragraphs = rec.get("candidates") or []
        n = len(paragraphs)
        score_map = {}
        for rank, p in enumerate(paragraphs):
            doc_id = str(p.get("idx") or p.get("doc_id") or p.get("paragraph_id"))
            score_map[doc_id] = float(n - rank)
        results[qid] = score_map
    return results


def _task_from_filename(fp: Path) -> str:
    stem = fp.stem
    suffix = "_bm25_top_100"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def _write_table(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["task\tnum_queries\tnDCG@10"]
    for row in rows:
        lines.append(f"{row['task']}\t{row['num_queries']}\t{row['nDCG@10']}")
    (out_dir / "table.tsv").write_text("\n".join(lines), encoding="utf-8")

    vals = [float(r["nDCG@10"]) for r in rows]
    avg = float(sum(vals) / len(vals)) if vals else 0.0
    summary = {
        "num_tasks": int(len(rows)),
        "subsample_limit": SUBSAMPLE_LIMIT,
        "subsample_seed": SUBSAMPLE_SEED,
        "avg_nDCG@10": avg,
        "per_task": {str(row["task"]): float(row["nDCG@10"]) for row in rows},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not in_dir.is_dir():
        raise NotADirectoryError("--input_dir must point to an existing directory")

    files = sorted(in_dir.glob("*_bm25_top_100.json"))
    if not files:
        raise FileNotFoundError("No *_bm25_top_100.json files found under --input_dir")
    rows: List[Dict[str, Any]] = []
    for fp in files:
        task = _task_from_filename(fp)
        if task not in eb.ALLOWED_BEIR_TASKS:
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        data_sub = _subsample_unique_queries(data)
        results = _build_bm25_results(data_sub)
        ndcg10 = eb._ndcg10(results, task)
        rows.append({"task": task, "num_queries": len(data_sub), "nDCG@10": ndcg10})

    _write_table(out_dir, rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
