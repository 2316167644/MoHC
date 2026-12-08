"""Offline UMAP+HDBSCAN clustering of per-query head-utility profiles, followed by
the anchor / backup / rescue complementary-cluster selection. Produces the cluster file consumed by ``router.py``."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import normalize
from tqdm import tqdm

CONFIG_DIR = Path(__file__).resolve().parent / "qrretriever" / "configs"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    build_retriever, compute_scores_for_file, _build_cluster_pool, _rrf_fuse,
    _truncate_score_map, prepare_query_routing_inputs, route_from_precomputed,
)

_DISC = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))


def ndcg10_score_map(score_map: Dict[str, float], gold: Dict[str, int]) -> float:
    pos_count = int(sum(int(v) > 0 for v in gold.values()))
    if pos_count <= 0:
        return 0.0
    ranked = sorted(score_map.items(), key=lambda item: (-float(item[1]), str(item[0])))[:10]
    dcg = sum(_DISC[i] for i, (doc_id, _) in enumerate(ranked) if int(gold.get(str(doc_id), 0)) > 0)
    idcg = float(_DISC[: min(pos_count, 10)].sum())
    return float(dcg / idcg) if idcg > 0 else 0.0


#ensure each query belongs to its dominant cluster
def reassign_queries_by_best_cluster(results, query_ids, doc_scores, doc_labels, num_head, rrf_k) -> Dict[str, Any]:
    cluster_ids = [str(c["cluster_id"]) for c in results["clusters"]]
    cluster_pools = {
        str(c["cluster_id"]): _build_cluster_pool(
            [(int(l), int(h)) for l, h in (c.get("head_pool") or c.get("top64_heads") or [])], int(num_head))
        for c in results["clusters"]
    }
    original_assignments = {
        str(row["query_id"]): str(row["cluster_id"]) for row in results.get("cluster_assignments", [])
    }

    reassigned = []
    counts = {str(cid): 0 for cid in cluster_ids}
    for qid in query_ids:
        pq = doc_scores.get(qid, {})
        gold = {str(doc_id): int(label) for doc_id, label in doc_labels.get(qid, {}).items()}
        fallback = original_assignments.get(str(qid), cluster_ids[0])
        best_cid = fallback if fallback in counts else cluster_ids[0]
        fallback_scores, _ = _rrf_fuse(pq, cluster_pools[best_cid], int(rrf_k))
        best_ndcg = ndcg10_score_map(fallback_scores, gold)
        for cid in cluster_ids:
            cluster_scores, _ = _rrf_fuse(pq, cluster_pools[cid], int(rrf_k))
            ndcg = ndcg10_score_map(cluster_scores, gold)
            if ndcg > best_ndcg + 1e-12:
                best_ndcg = ndcg
                best_cid = cid
        counts[best_cid] += 1
        reassigned.append({"query_id": str(qid), "cluster_id": int(best_cid)})

    out = dict(results)
    out["cluster_assignments"] = reassigned
    out["clusters"] = [
        {**cluster_row, "num_queries": int(counts.get(str(cluster_row["cluster_id"]), 0))}
        for cluster_row in results["clusters"]
    ]
    return out


# ========================================== #
# Per-head nDCG matrix + clustering features #
# ========================================== #
def unflatten_head_index(index: int, num_heads: int) -> Tuple[int, int]:
    return int(index) // int(num_heads), int(index) % int(num_heads)


def compute_single_head_ndcgs(doc_score_tensors: Dict[str, Any], labels: Dict[str, int]) -> Optional[np.ndarray]:
    if not doc_score_tensors or not labels:
        return None
    discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float32))
    doc_ids = list(doc_score_tensors.keys())
    if not doc_ids:
        return None
    label_vec = np.asarray([int(labels.get(str(d), labels.get(d, 0))) for d in doc_ids], dtype=np.float32)
    pos_count = int(np.sum(label_vec))
    if pos_count <= 0 or int(label_vec.shape[0] - pos_count) <= 0:
        return None
    score_tensor = np.stack([np.asarray(doc_score_tensors[d], dtype=np.float32) for d in doc_ids], axis=0)
    num_docs, num_layers, num_heads = score_tensor.shape
    flat_scores = score_tensor.reshape(num_docs, num_layers * num_heads)
    order = np.argsort(-flat_scores, axis=0)
    topk = min(10, num_docs)
    ranked_labels = label_vec[order[:topk]]
    dcg = np.sum(ranked_labels * discounts[:topk, None], axis=0)
    idcg = float(np.sum(discounts[: min(topk, pos_count)]))
    if idcg <= 0:
        return None
    return (dcg / idcg).astype(np.float32)


def compute_head_ndcg_matrix(query_ids, doc_scores_per_head, doc_labels_per_query, progress_desc) -> Tuple[np.ndarray, int]:
    num_heads = num_layers = None
    for qid in query_ids:
        per_q = doc_scores_per_head.get(qid, {})
        if per_q:
            shape = np.asarray(per_q[next(iter(per_q))]).shape
            num_layers, num_heads = int(shape[0]), int(shape[1])
            break
    if num_layers is None or num_heads is None:
        raise RuntimeError("Unable to infer head tensor shape from doc_scores_per_head.")
    num_flat = num_layers * num_heads
    rows: List[np.ndarray] = []
    for qid in tqdm(query_ids, desc=progress_desc, leave=False):
        per_q = doc_scores_per_head.get(qid, {})
        single = compute_single_head_ndcgs(per_q, doc_labels_per_query.get(qid, {})) if per_q else None
        rows.append((single if single is not None else np.zeros(num_flat, dtype=np.float32)).astype(np.float32))
    return np.stack(rows, axis=0), int(num_heads)


def _top_head_pool(mean_scores: np.ndarray, topk: int, nhpl: int) -> List[List[int]]:
    top = np.argsort(-mean_scores)[: int(topk)]
    return [list(unflatten_head_index(int(i), nhpl)) for i in top.tolist()]


def _build_cluster_result(query_ids, labels, ndcg_matrix, nhpl, cluster_head_count) -> Dict[str, Any]:
    k = int(np.max(labels)) + 1
    summaries: List[Dict[str, Any]] = []
    for cid in range(k):
        idx = np.where(labels == cid)[0]
        mean_scores = np.mean(ndcg_matrix[idx], axis=0) if idx.size > 0 else np.mean(ndcg_matrix, axis=0)
        top64 = np.argsort(-mean_scores)[:64]
        top_heads = [{"layer": int(i // nhpl), "head": int(i % nhpl), "score": float(mean_scores[int(i)])}
                     for i in top64.tolist()]
        summaries.append({"cluster_id": int(cid), "num_queries": int(idx.size), "top64_heads": top_heads,
                          "head_pool": _top_head_pool(mean_scores, int(cluster_head_count), nhpl),
                          "head_set_method": "query_rerank_generate"})
    assign = [{"query_id": str(q), "cluster_id": int(labels[i])} for i, q in enumerate(query_ids)]
    return {"num_clusters": int(k), "cluster_assignments": assign, "clusters": summaries,
            "global_top64_heads": _top_head_pool(np.mean(ndcg_matrix, axis=0), 64, nhpl)}


def _remap_labels_dense(labels: np.ndarray) -> np.ndarray:
    unique = sorted(int(x) for x in np.unique(labels))
    mapping = {old: new for new, old in enumerate(unique)}
    return np.asarray([mapping[int(x)] for x in labels.tolist()], dtype=np.int32)


def _assign_hdbscan_noise_to_nearest_cluster(embedding: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int32)
    valid = [int(c) for c in sorted(np.unique(labels)) if int(c) >= 0]
    if not valid:
        raise RuntimeError("HDBSCAN did not produce any non-noise clusters.")
    if np.all(labels >= 0):
        return _remap_labels_dense(labels)
    centroids = np.stack([embedding[labels == cid].mean(axis=0) for cid in valid], axis=0)
    reassigned = labels.copy()
    noise_idx = np.where(reassigned < 0)[0]
    noise_dists = ((embedding[noise_idx, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argmin(noise_dists, axis=1).astype(np.int32)
    id_map = {new: old for new, old in enumerate(valid)}
    for row_idx, nc in zip(noise_idx.tolist(), nearest.tolist()):
        reassigned[row_idx] = int(id_map[int(nc)])
    return _remap_labels_dense(reassigned)


def cluster_umap_hdbscan(feats: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, Dict[str, Any]]:
    try:
        import umap  # type: ignore
    except ImportError as exc:
        raise RuntimeError("umap_hdbscan requires `umap-learn`") from exc
    try:
        import hdbscan  # type: ignore
    except ImportError as exc:
        raise RuntimeError("umap_hdbscan requires `hdbscan`") from exc

    unit = normalize(np.asarray(feats, dtype=np.float32), norm="l2")
    umap_dim = max(2, min(int(args.umap_dim), unit.shape[1]))
    reducer = umap.UMAP(n_components=int(umap_dim),
                        n_neighbors=max(10, min(50, unit.shape[0] // 20 if unit.shape[0] >= 20 else 10)),
                        min_dist=0.0, metric="cosine", random_state=int(args.seed))
    embedding = np.asarray(reducer.fit_transform(unit), dtype=np.float32)
    min_cluster_size = max(8, min(64, unit.shape[0] // 32 if unit.shape[0] >= 32 else 8))
    clusterer = hdbscan.HDBSCAN(min_cluster_size=int(min_cluster_size),
                                min_samples=max(4, int(min_cluster_size) // 2), metric="euclidean")
    raw_labels = np.asarray(clusterer.fit_predict(embedding), dtype=np.int32)
    labels = _assign_hdbscan_noise_to_nearest_cluster(embedding, raw_labels)
    meta = {"resolved_method": "umap_hdbscan", "umap_dim": int(umap_dim), "min_cluster_size": int(min_cluster_size),
            "hdbscan_raw_clusters": len([c for c in np.unique(raw_labels).tolist() if int(c) >= 0]),
            "hdbscan_final_clusters": int(np.max(labels)) + 1, "hdbscan_noise_points": int(np.sum(raw_labels < 0))}
    return labels, meta


def build_features(ndcg_matrix: np.ndarray) -> np.ndarray:
    """head_profile_top64: per query keep only the 64 highest per-head nDCG values."""
    topk = 64
    limited = np.zeros_like(ndcg_matrix, dtype=np.float32)
    for i in range(ndcg_matrix.shape[0]):
        row = ndcg_matrix[i]
        if topk >= row.shape[0]:
            limited[i] = row
        else:
            idx = np.argpartition(-row, topk - 1)[:topk]
            limited[i, idx] = row[idx]
    return limited


# ===============================#
# Anchor-backup-rescue selection #
# ===============================#
def _build_pools(results: Dict[str, Any], num_head: int):
    cluster_ids = [str(c["cluster_id"]) for c in results["clusters"]]
    cluster_pools = {
        str(c["cluster_id"]): _build_cluster_pool(
            [(int(l), int(h)) for l, h in (c.get("head_pool") or c.get("top64_heads") or [])], num_head)
        for c in results["clusters"]
    }
    global_pool = [(int(l), int(h)) for l, h in results["global_top64_heads"]][:num_head]
    return cluster_ids, global_pool, cluster_pools


def _precompute_indomain(query_ids, doc_scores, doc_labels, cluster_ids, cluster_pools, global_pool, args):
    rows = []
    for qid in query_ids:
        pq = doc_scores.get(qid, {})
        if not pq:
            continue
        gold = {str(d): int(v) for d, v in doc_labels.get(qid, {}).items()}
        if not any(int(v) > 0 for v in gold.values()):
            continue  # ndcg10 is 0 without a positive; skip so it does not dilute the mean
        bmaps, comps = prepare_query_routing_inputs(
            pq, cluster_ids, [cluster_pools[cid] for cid in cluster_ids], global_pool, args)
        rows.append((qid, bmaps, comps, gold))
    return rows


def _indomain_vals(rows, active, args) -> np.ndarray:
    if not rows or not active:
        return np.zeros(0, dtype=np.float32)
    nds: List[float] = []
    for _qid, bmaps, comps, gold in rows:
        fused, _scores, _weights = route_from_precomputed(bmaps, comps, list(active), args)
        nds.append(ndcg10_score_map(_truncate_score_map(fused, 100), gold))
    return np.asarray(nds, dtype=np.float32)


def _cluster_support(single_vals: Dict[str, np.ndarray], cluster_ids: List[str]) -> Dict[str, float]:
    if not cluster_ids:
        return {}
    all_single = np.stack([np.asarray(single_vals[cid], dtype=np.float32) for cid in cluster_ids], axis=1)
    row_best = np.max(all_single, axis=1)
    return {
        cid: float(np.mean(np.abs(np.asarray(single_vals[cid], dtype=np.float32) - row_best) < 1e-12))
        for cid in cluster_ids
    }


def simple_anchor_backup_rescue_select(cluster_ids: List[str], route_rows, args: argparse.Namespace) -> Tuple[List[str], Dict[str, Any]]:
    """Three-rule complementary-cluster selection.

    Rule 1: keep the anchor cluster with the best single-cluster average.
    Rule 2: add the non-anchor cluster that is a best single cluster for the
    largest fraction of queries.
    Rule 3: iteratively add rescue clusters that recover any currently failed
    queries and do not lower the overall average.
    """
    if not cluster_ids:
        return [], {"reason": "no_clusters"}

    single_vals = {cid: _indomain_vals(route_rows, [cid], args) for cid in cluster_ids}
    avg_single = {cid: float(vals.mean()) if vals.size > 0 else 0.0 for cid, vals in single_vals.items()}
    support = _cluster_support(single_vals, cluster_ids)

    anchor = max(cluster_ids, key=lambda cid: (avg_single[cid], support[cid], -int(cid)))
    selected: List[str] = [anchor]
    steps: List[Dict[str, Any]] = [{
        "step": 0, "reason": "anchor_cluster", "anchor": str(anchor),
        "anchor_avg_single": float(avg_single[anchor]),
        "anchor_support": float(support[anchor]), "selected": list(selected),
    }]

    remaining = [cid for cid in cluster_ids if cid not in selected]
    if remaining:
        current_vals = _indomain_vals(route_rows, selected, args)
        current_mean = float(current_vals.mean()) if current_vals.size > 0 else 0.0
        best_backup = None
        for cid in remaining:
            trial_selected = list(selected) + [cid]
            trial_vals = _indomain_vals(route_rows, trial_selected, args)
            delta = float(trial_vals.mean() - current_mean) if trial_vals.size > 0 else 0.0
            score = (support[cid], avg_single[cid], delta, -int(cid))
            row = {"cluster": str(cid), "support": float(support[cid]),
                   "avg_single": float(avg_single[cid]), "delta": float(delta)}
            if best_backup is None or score > best_backup[0]:
                best_backup = (score, cid, row)
        if best_backup is not None:
            _score, cid, row = best_backup
            selected.append(cid)
            steps.append({"step": len(steps), "reason": "add_backup_cluster", **row, "selected": list(selected)})

    current_vals = _indomain_vals(route_rows, selected, args)

    while len(selected) < len(cluster_ids):
        fail_mask = current_vals <= 1e-12
        best = None
        candidate_rows: List[Dict[str, Any]] = []
        for cid in cluster_ids:
            if cid in selected:
                continue
            cand_vals = np.asarray(single_vals[cid], dtype=np.float32)
            rescue_mask = np.logical_and(fail_mask, cand_vals > current_vals)
            rescue_support = float(rescue_mask.mean()) if rescue_mask.size > 0 else 0.0
            rescue_gain = float((cand_vals[rescue_mask] - current_vals[rescue_mask]).mean()) if np.any(rescue_mask) else 0.0
            trial_selected = list(selected) + [cid]
            trial_vals = _indomain_vals(route_rows, trial_selected, args)
            overall_gain = float(trial_vals.mean() - current_vals.mean()) if current_vals.size > 0 else 0.0
            row = {"cluster": str(cid),
                   "rescue_support": float(rescue_support), "rescue_gain": float(rescue_gain),
                   "overall_gain": float(overall_gain)}
            candidate_rows.append(row)
            if rescue_support <= 0.0:
                continue
            if overall_gain < 0.0:
                continue
            score = (overall_gain, rescue_support, rescue_gain, -int(cid))
            if best is None or score > best[0]:
                best = (score, cid, row)

        if best is None:
            steps.append({"step": len(steps), "reason": "stop_no_rescue_cluster", "selected": list(selected),
                          "avg_ndcg": float(current_vals.mean()) if current_vals.size > 0 else 0.0,
                          "candidates": candidate_rows})
            break

        _score, best_cid, best_row = best
        selected.append(best_cid)
        current_vals = _indomain_vals(route_rows, selected, args)
        steps.append({"step": len(steps), "reason": "add_rescue_cluster", "chosen": best_row,
                      "selected": list(selected),
                      "avg_ndcg": float(current_vals.mean()) if current_vals.size > 0 else 0.0,
                      "candidates": candidate_rows})

    selected = sorted(set(selected), key=lambda x: int(x))
    return selected, {
        "method": "simple_anchor_backup_rescue_select", "anchor": str(anchor),
        "support": {cid: float(v) for cid, v in support.items()},
        "avg_single": {cid: float(v) for cid, v in avg_single.items()},
        "kept": list(selected), "steps": steps,
    }


# ===== #
# main  #
# ===== #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UMAP+HDBSCAN clustering with anchor/backup/rescue complementary-cluster selection.")
    # --- input / model ---
    p.add_argument("--input_file", required=True)
    p.add_argument("--config_or_config_path",
                   required=True,
                   help="full-head YAML config (model fields overridden by --use_model)")
    p.add_argument("--use_model", default="llama",
                   choices=["llama", "qwen", "mistral", "rankmistral", "llama32"])
    p.add_argument("--truncate_by_space", type=int, default=400)
    p.add_argument("--top_k_docs", type=int, default=100)
    # --- clustering / selection ---
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--umap_dim", type=int, default=16)
    p.add_argument("--cluster_head_count", type=int, default=64)
    p.add_argument("--no_prune", action="store_true",
                   help="skip anchor-backup-rescue selection and emit the full clustering")
    p.add_argument("--num_head", type=int, default=8)
    p.add_argument("--rrf_k", type=int, default=10)
    p.add_argument("--topk", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--dist_lambda", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    retriever = build_retriever(args.config_or_config_path, args.use_model)

    # ---- run LM on the clustering input file ----
    query_ids, input_scores_raw, input_labels = compute_scores_for_file(
        retriever, args.input_file,
        truncate_by_space=args.truncate_by_space, top_k_docs=args.top_k_docs, desc="[cluster:lm:input]")
    doc_scores = input_scores_raw
    doc_labels = {str(k): v for k, v in input_labels.items()}

    # ---- cluster ----
    ndcg_matrix, nhpl = compute_head_ndcg_matrix(query_ids, doc_scores, doc_labels, "[cluster:head_profile]")
    feats = build_features(ndcg_matrix)
    labels, method_meta = cluster_umap_hdbscan(feats, args)
    results = _build_cluster_result(query_ids, labels, ndcg_matrix, int(nhpl), int(args.cluster_head_count))
    results["clustering_feature"] = "head_profile_top64"
    results["clustering_method"] = "umap_hdbscan"
    results["clustering_method_meta"] = method_meta
    results["head_set_method"] = "query_rerank_generate"
    print(f"[cluster] umap_hdbscan -> {results['num_clusters']} clusters "
          f"(sizes {[c['num_queries'] for c in results['clusters']]})", flush=True)

    (out_dir / "results_unpruned.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- anchor-backup-rescue selection on the input file ----
    final = results
    do_prune = (not bool(args.no_prune)) and results["num_clusters"] > 2 #ensure soft-top-2
    if do_prune:
        cluster_ids, global_pool, cluster_pools = _build_pools(results, int(args.num_head))
        route_rows = _precompute_indomain(query_ids, doc_scores, doc_labels, cluster_ids, cluster_pools, global_pool, args)
        kept, meta = simple_anchor_backup_rescue_select(cluster_ids, route_rows, args)
        keptset = set(kept)
        final = dict(results)
        final["clusters"] = [c for c in results["clusters"] if str(c["cluster_id"]) in keptset]
        final["num_clusters"] = len(final["clusters"])
        final["selection_meta"] = {
            **meta,
            "orig_clusters": [str(c["cluster_id"]) for c in results["clusters"]],
            "input_file": str(Path(args.input_file).resolve()),
        }

    final = reassign_queries_by_best_cluster(
        final, query_ids=query_ids, doc_scores=doc_scores, doc_labels=doc_labels,
        num_head=int(args.num_head), rrf_k=int(args.rrf_k))

    (out_dir / "results.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "input_file": str(Path(args.input_file).resolve()),
        "use_model": str(args.use_model),
        "config_or_config_path": str(args.config_or_config_path),
        "clustering_method": "umap_hdbscan",
        "clustering_feature": "head_profile_top64",
        "selection_method": "simple_anchor_backup_rescue_select" if do_prune else "none",
        "method_head_set": "query_rerank_generate",
        "seed": int(args.seed),
        "umap_dim": method_meta.get("umap_dim"),
        "cluster_head_count": int(args.cluster_head_count),
        "truncate_by_space": int(args.truncate_by_space),
        "top_k_docs": int(args.top_k_docs),
        "pruned": bool(do_prune),
        "command": " ".join(["python"] + sys.argv),
        "cwd": os.getcwd(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] wrote {out_dir/'results.json'} (num_clusters={final['num_clusters']})", flush=True)


if __name__ == "__main__":
    main()
