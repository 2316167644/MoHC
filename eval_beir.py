
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import requests

try:
    from beir.retrieval.evaluation import EvaluateRetrieval
except Exception:
    EvaluateRetrieval = None


_QRELS_CACHE: Dict[str, Dict[str, Dict[str, int]]] = {}
_QRELS_DIR = Path(__file__).resolve().parent / "qrels_cache"

BEIR_TASK_ALIASES = {
    "signal": "signal1m",
    "touche": "webis-touche2020",
}


ALLOWED_BEIR_TASKS = {
    "nq",
    "trec-covid",
    "nfcorpus",
    "fiqa",
    "scifact",
    "scidocs",
    "fever",
    "climate-fever",
    "dbpedia-entity",
    "robust04",
    "trec-news",
    "signal",
    "bioasq",
    "touche",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate BEIR rerank outputs for the 14 target tasks (nDCG@10).")
    p.add_argument("--input_dir", type=str, default="", help="Directory containing beir_xx.json files")
    p.add_argument("--input_file", type=str, default="", help="Single beir rerank result file")
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def get_qrels_url(task: str) -> str:
    return "https://raw.githubusercontent.com/castorini/anserini-tools/master/topics-and-qrels/qrels.beir-v1.0.0-{}.test.txt".format(task)


def ensure_local_qrels(task: str) -> Path | None:
    _QRELS_DIR.mkdir(parents=True, exist_ok=True)
    path = _QRELS_DIR / f"qrels.beir-v1.0.0-{task}.test.txt"
    if path.exists():
        return path
    try:
        resp = requests.get(get_qrels_url(task), timeout=15)
        resp.raise_for_status()
        path.write_text(resp.text, encoding="utf-8")
        return path
    except Exception:
        return None


def load_qrels(task: str) -> Dict[str, Dict[str, int]]:
    if task in _QRELS_CACHE:
        return _QRELS_CACHE[task]
    canonical_task = BEIR_TASK_ALIASES.get(task, task)
    if canonical_task in _QRELS_CACHE:
        return _QRELS_CACHE[canonical_task]
    path = ensure_local_qrels(canonical_task)
    if path is None:
        return {}
    qrels = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 4:
            qid, _, docid, rel = parts
        elif len(parts) == 3:
            qid, docid, rel = parts
        else:
            continue
        rel_i = int(rel)
        if rel_i > 0:
            qrels[str(qid)][str(docid)] = rel_i
    out = dict(qrels)
    _QRELS_CACHE[canonical_task] = out
    if canonical_task != task:
        _QRELS_CACHE[task] = out
    return out


def _ndcg10(results: Dict[str, Dict[str, float]], task: str) -> float:
    if EvaluateRetrieval is None:
        raise RuntimeError("beir package is unavailable")
    qrels_raw = load_qrels(task)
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
    ndcg, _, _, _ = evaluator.evaluate(qrels, pred, [10])
    return float(ndcg.get("NDCG@10", 0.0))


def _infer_task_from_name(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("beir_"):
        return stem[len("beir_"):]
    return ""


def _write_table(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    tsv_path = out_dir / "table.tsv"
    summary_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["file\tnDCG@10"]
    for row in rows:
        lines.append(f"{row['file']}\t{row['nDCG@10']}")
    tsv_path.write_text("\n".join(lines), encoding="utf-8")

    vals = [float(r["nDCG@10"]) for r in rows]
    avg = float(sum(vals) / len(vals)) if vals else 0.0
    per_task = {
        (_infer_task_from_name(str(row["file"])) or Path(str(row["file"])).stem): float(row["nDCG@10"])
        for row in rows
    }

    summary = {
        "num_files": int(len(rows)),
        "avg_nDCG@10": avg,
        "per_task": per_task,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if bool(args.input_dir) == bool(args.input_file):
        raise ValueError("input_dir and input_file must provide exactly one")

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
            if task not in ALLOWED_BEIR_TASKS:
                continue
            results = json.loads(fp.read_text(encoding="utf-8"))
            ndcg10 = _ndcg10(results, task)
            rows.append({"file": fp.name, "nDCG@10": ndcg10})
    else:
        fp = Path(args.input_file)
        task = _infer_task_from_name(fp.name)
        if task not in ALLOWED_BEIR_TASKS:
            raise ValueError(
                f"{fp.name}: task '{task}' is not one of the 14 target BEIR tasks: "
                f"{sorted(ALLOWED_BEIR_TASKS)}"
            )
        results = json.loads(fp.read_text(encoding="utf-8"))
        ndcg10 = _ndcg10(results, task)
        rows.append({"file": fp.name, "nDCG@10": ndcg10})

    _write_table(out_dir, rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
