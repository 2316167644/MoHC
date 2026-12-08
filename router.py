"""Query-adaptive soft-top-2 reranking with a cluster file from ``cluster.py``.

One input file per invocation; loop the shell command over files to cover multiple
tasks (the 14 BEIR files, or the 3 ColBERTv2 multi-hop QA files). ``--task_names``
selects both how the task name is derived from --input_file and the output filename
prefix (so eval_beir.py / eval_qa.py can find them); repeated invocations into the
same --output_dir accumulate into a shared manifest.txt:
  beir: "<task>_bm25_top_<k>.json"    -> writes "beir_<task>.json"
  qa:   "<task>_top_20.json"          -> writes "qa_<task>.json"
        (task in {2wikimultihopqa_colbertv2, hotpotqa_colbertv2, musique_colbertv2})
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

CONFIG_DIR = Path(__file__).resolve().parent / "qrretriever" / "configs"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    build_retriever, compute_scores_for_file, _build_cluster_pool,
    prepare_query_routing_inputs, route_from_precomputed, _truncate_score_map,
)

SEED = 42


# =========================================================================== #
#                             Cluster file loading                            #
# =========================================================================== #
def load_cluster(cluster_file: Path) -> Dict[str, Any]:
    payload = json.loads(Path(cluster_file).read_text(encoding="utf-8"))
    clusters = payload.get("clusters", [])
    if not isinstance(clusters, list) or not clusters:
        raise ValueError(f"Invalid cluster payload: {cluster_file}")
    cluster_ids = [str(row["cluster_id"]) for row in clusters]
    cluster_head_pools: Dict[str, List[Tuple[int, int]]] = {}
    for row in clusters:
        head_pool = row.get("head_pool") or row.get("top64_heads") or []
        cluster_head_pools[str(row["cluster_id"])] = [(int(l), int(h)) for l, h in head_pool]
    global_pool = [(int(l), int(h)) for l, h in payload.get("global_top64_heads", [])]
    if not global_pool:
        raise ValueError(f"Missing global_top64_heads in cluster file: {cluster_file}")
    return {"cluster_ids": cluster_ids, "cluster_head_pools": cluster_head_pools,
            "global_top64_heads": global_pool}


# =========================================================================== #
#                                     Rerank                                  #
# =========================================================================== #
def derive_beir_task_name(input_file) -> str:
    """``trec-covid_bm25_top_100.json`` -> ``trec-covid``; otherwise the bare stem."""
    stem = Path(input_file).stem
    if "_bm25" in stem:
        stem = stem.split("_bm25", 1)[0]
    return stem


def derive_qa_task_name(input_file) -> str:
    """``2wikimultihopqa_colbertv2_top_20.json`` -> ``2wikimultihopqa_colbertv2``."""
    stem = Path(input_file).stem
    if "_top_" in stem:
        stem = stem.split("_top_", 1)[0]
    return stem


def rerank_from_scores(query_ids, doc_scores, cluster, args) -> Dict[str, Dict[str, float]]:
    cluster_ids = cluster["cluster_ids"]
    global_pool = cluster["global_top64_heads"][: int(args.num_head)]
    cluster_pools = [_build_cluster_pool(cluster["cluster_head_pools"][cid], int(args.num_head)) for cid in cluster_ids]

    results: Dict[str, Dict[str, float]] = {}
    for qid in tqdm(query_ids, desc="[route]", leave=False):
        per_query = doc_scores.get(qid, {})
        if not per_query:
            results[qid] = {}
            continue
        cluster_maps, components_by_cid = prepare_query_routing_inputs(
            per_query, cluster_ids, cluster_pools, global_pool, args)
        fused, _scores, _weights = route_from_precomputed(cluster_maps, components_by_cid, cluster_ids, args)
        results[qid] = _truncate_score_map(fused, 100)
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Query-adaptive soft-top-2 reranking from a cluster file.")
    p.add_argument("--input_file", required=True, help="raw JSON file to rerank")
    p.add_argument("--task_names", default="beir", choices=["beir", "qa"],
                   help="input-file naming convention + output prefix: 'beir' expects "
                        "<task>_bm25_top_<k>.json and writes beir_<task>.json; 'qa' expects the "
                        "3 supported multi-hop QA files and writes qa_<task>.json")
    p.add_argument("--cluster_file", required=True)
    p.add_argument("--config_or_config_path",
                   default=str(CONFIG_DIR / "Llama-3.1-8B-Instruct_full_head.yaml"),
                   help="full-head YAML config (model fields overridden by --use_model)")
    p.add_argument("--use_model", default="llama",
                   choices=["llama", "qwen", "mistral", "rankmistral", "llama32"])
    p.add_argument("--truncate_by_space", type=int, default=400)
    p.add_argument("--top_k_docs", type=int, default=100)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_head", type=int, default=8)
    p.add_argument("--rrf_k", type=int, default=10,
                   help="RRF k shared by routing signals (dist) and final cluster-map fusion")
    p.add_argument("--topk", type=int, default=2, help="soft-top-k over clusters")
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--dist_lambda", type=float, default=1.0, help="dist penalty coefficient")
    return p.parse_args()


def main() -> None:
    np.random.seed(SEED)
    args = parse_args()

    input_file = Path(args.input_file)
    if args.task_names == "qa":
        derive_fn, prefix = derive_qa_task_name, "qa"
    else:
        derive_fn, prefix = derive_beir_task_name, "beir"
    task = derive_fn(input_file)

    if not input_file.exists():
        raise FileNotFoundError(f"input file not found: {input_file}")

    cluster = load_cluster(Path(args.cluster_file))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    retriever = build_retriever(args.config_or_config_path, args.use_model)

    query_ids, doc_scores, _doc_labels = compute_scores_for_file(
        retriever, input_file,
        truncate_by_space=args.truncate_by_space, top_k_docs=args.top_k_docs,
        desc=f"[route:lm:{task}]")
    results = rerank_from_scores(query_ids, doc_scores, cluster, args)

    # manifest as .txt (a manifest.json would be counted as a fake task); merge with any
    # existing manifest so repeated single-file invocations into the same --output_dir accumulate.
    manifest_path = out_dir / "manifest.txt"
    manifest: Dict[str, str] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            manifest = {}
    if results:
        out_name = f"{prefix}_{task}.json"
        (out_dir / out_name).write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
        manifest[task] = out_name
        print(json.dumps({"task": task, "num_queries": len(results), "file": out_name}, ensure_ascii=False))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
