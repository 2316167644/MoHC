"""Shared input preprocessing and routing primitives for cluster.py and router.py.

"""

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qrretriever.attn_retriever import FullHeadRetriever
from qrretriever.config import load_config


# ================================= #
# Input preprocessing + LM scoring  #
# ================================= #
ORDER_KEEP = "keep"
ORDER_REVERSE = "reverse"
ORDER_SHUFFLE = "shuffle"

MODEL_VARIANTS: Dict[str, Dict[str, str]] = {
    "llama": {"model_base_class": "Llama-3.1-8B-Instruct", "model_name_or_path": "model/llama-3.1-8b-instruct"},
    "qwen": {"model_base_class": "Qwen2.5-7B-Instruct", "model_name_or_path": "model/qwen2.5-7b-instruct"},
    "mistral": {"model_base_class": "Mistral-7B-Instruct", "model_name_or_path": "model/mistral-7b-instruct"},
    "rankmistral": {"model_base_class": "RankMistral-7B", "model_name_or_path": "model/rankmistral-7b"},
    "llama32": {"model_base_class": "Llama-3.2-1B-Instruct", "model_name_or_path": "model/llama-3.2-1b-instruct"},
}


def _resolve_local_model_path(raw_model_path: str) -> str:
    """Resolve a local model directory relative to the current working directory;
    fall back to the raw string (e.g. a Hugging Face hub id) if no local dir exists."""
    path = Path(str(raw_model_path).strip())
    if not str(path):
        return str(raw_model_path)
    if path.is_absolute():
        return str(path) if path.exists() else str(raw_model_path)
    candidate = (Path.cwd() / path).resolve()
    if candidate.exists():
        return str(candidate)
    return str(raw_model_path)


def _coerce_is_supporting(value) -> int:
    # Robustly map an is_supporting flag to 0/1. BEIR JSON may store it as a bool
    # (true/false) OR as a string ("True"/"False"); a bare `1 if value else 0`
    # would treat the non-empty string "False" as truthy and mislabel it as gold.
    if isinstance(value, str):
        return 1 if value.strip().lower() in ("true", "1", "yes") else 0
    return 1 if value else 0


def normalize_detection_instance(data: dict) -> dict:
    if "question" in data and "paragraphs" in data:
        query = data["question"]
        paragraphs = data["paragraphs"]
        query_id = str(data.get("idx") or data.get("query_id") or data.get("id"))
    elif "query" in data and "candidates" in data:
        query = data["query"]
        query_id = str(data.get("query_id") or data.get("idx") or data.get("id"))
        paragraphs = []
        for candidate in data["candidates"]:
            paragraphs.append({
                "idx": candidate.get("doc_id") or candidate.get("idx"),
                "paragraph_text": candidate.get("text") or candidate.get("paragraph_text") or "",
                "title": candidate.get("title", ""),
                "label": candidate.get("label"),
                "rank": candidate.get("rank"),
                "source": candidate.get("source"),
            })
    else:
        raise KeyError("Unsupported input schema. Expected {question, paragraphs} or {query, candidates}.")

    docs = []
    for paragraph in paragraphs:
        normalized = dict(paragraph)
        normalized["idx"] = normalized.get("idx") or normalized.get("doc_id") or normalized.get("_id") or normalized.get("id")
        normalized["paragraph_text"] = normalized.get("paragraph_text") or normalized.get("text") or ""
        normalized["title"] = normalized.get("title", "") or ""
        if normalized["idx"] is None:
            raise KeyError("Each paragraph/candidate must provide idx or doc_id.")
        if "label" not in normalized and "is_supporting" in normalized:
            normalized["label"] = _coerce_is_supporting(normalized["is_supporting"])
        docs.append(normalized)
    return {"query_id": query_id, "query": query, "docs": docs}


def prepare_docs(docs: List[Dict[str, Any]], truncate_by_space: int) -> List[Dict[str, Any]]:
    prepared = []
    for i, raw_doc in enumerate(docs):
        doc = dict(raw_doc)
        doc["idx"] = str(doc.get("idx") or doc.get("doc_id") or doc.get("_id") or f"doc-{i}")
        paragraph_text = str(doc.get("paragraph_text") or doc.get("text") or "").strip()
        if truncate_by_space > 0:
            paragraph_text = " ".join(paragraph_text.split(" ")[:truncate_by_space])
        doc["paragraph_text"] = paragraph_text
        doc["title"] = str(doc.get("title", "") or "")
        prepared.append(doc)
    return prepared


def load_instances(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_query_id(item: Dict[str, Any]) -> str:
    return str(item.get("idx") or item.get("query_id") or item.get("id") or "")


#keep all baselines consistent
def subsample(input_file: Path, instances: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = str(input_file).lower()
    if "bm25_top" not in normalized:
        return instances
    if len(instances) <= 512:
        return instances
    rng = np.random.RandomState(42)
    selected: List[Dict[str, Any]] = []
    seen_query_ids = set()
    for idx in rng.permutation(len(instances)).tolist():
        instance = instances[int(idx)]
        query_id = extract_query_id(instance)
        if query_id in seen_query_ids:
            continue
        seen_query_ids.add(query_id)
        selected.append(instance)
        if len(selected) >= 512:
            break
    if len(selected) < 512:
        print(f"[warn] Only sampled {len(selected)} unique queries from {input_file.name}.", flush=True)
    return selected


#keep all attention-based reranking consistent.
def resolve_order_mode(input_file: Path) -> str:
    normalized_name = input_file.name.lower()
    if "top_" in normalized_name or "_test" in normalized_name:
        return ORDER_REVERSE
    return ORDER_SHUFFLE


def prepare_fixed_order_rows(data_instances, truncate_by_space, top_k_docs, order_mode, seed=42):
    rows: List[Dict[str, Any]] = []
    rng = random.Random(seed)
    for data in data_instances:
        normalized = normalize_detection_instance(data)
        docs = prepare_docs(normalized["docs"], truncate_by_space)
        if order_mode == ORDER_REVERSE:
            docs = list(reversed(docs))
        elif order_mode == ORDER_SHUFFLE:
            docs = [dict(doc) for doc in docs]
            rng.shuffle(docs)
        elif order_mode != ORDER_KEEP:
            raise ValueError(f"Unsupported order_mode: {order_mode}")
        if top_k_docs > 0:
            docs = docs[:top_k_docs]
        doc_id2label: Dict[str, int] = {}
        for doc in docs:
            if doc.get("label") in (0, 1):
                doc_id2label[str(doc["idx"])] = int(doc["label"])
        rows.append({"query_id": str(normalized["query_id"]), "query": normalized["query"],
                     "docs": docs, "labels": doc_id2label})
    return rows


def build_full_head_config(config_path: Path, use_model: str) -> Dict[str, Any]:
    config = load_config(str(config_path))
    variant = MODEL_VARIANTS[use_model]
    config["model_base_class"] = variant["model_base_class"]
    config["model_name_or_path"] = _resolve_local_model_path(variant["model_name_or_path"])
    config["attn_head_set"] = "full_heads"
    return config


def build_retriever(config_path, use_model: str) -> FullHeadRetriever:
    return FullHeadRetriever(config_or_config_path=build_full_head_config(Path(config_path), use_model))


def _to_np(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def compute_scores_for_file(
    retriever: FullHeadRetriever,
    input_file,
    *,
    truncate_by_space: int = 400,
    top_k_docs: int = 100,
    desc: str = "[lm]",
) -> Tuple[List[str], Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, int]]]:
    #Run the LM over one raw input JSON -> ``(query_ids, doc_scores, doc_labels)``.

    input_file = Path(input_file).resolve()
    instances = subsample(input_file, load_instances(input_file))
    order_mode = resolve_order_mode(input_file)
    rows = prepare_fixed_order_rows(instances, int(truncate_by_space), int(top_k_docs), order_mode, seed=42)

    query_ids: List[str] = []
    doc_scores: Dict[str, Dict[str, np.ndarray]] = {}
    doc_labels: Dict[str, Dict[str, int]] = {}
    for row in tqdm(rows, desc=f"{desc} {input_file.name}"):
        qid = str(row["query_id"])
        per_doc_scores = retriever.score_docs_per_head_for_detection(
            query=row["query"], docs=row["docs"],
        )
        doc_scores[qid] = {str(d): _to_np(t) for d, t in per_doc_scores.items()}
        doc_labels[qid] = {str(k): int(v) for k, v in row["labels"].items()}
        query_ids.append(qid)
    return query_ids, doc_scores, doc_labels


# =================================== #
# Routing primitives   #
# ==================================  #
def _build_cluster_pool(cluster_heads: List[Tuple[int, int]], num_head: int) -> List[Tuple[int, int]]:
    return cluster_heads[:num_head]


def _rrf_fuse(pq: Dict[str, Any], hp: List[Tuple[int, int]], rk: int = 100) -> Tuple[Dict[str, float], np.ndarray]:
    if not hp:
        return {}, np.zeros(0, dtype=np.float32)
    doc_ids = list(pq.keys())
    if not doc_ids:
        return {}, np.zeros(0, dtype=np.float32)
    fused = np.zeros(len(doc_ids), dtype=np.float32)
    for layer, head in hp:
        scores = np.asarray([float(pq[d][layer][head]) for d in doc_ids], dtype=np.float32)
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(doc_ids), dtype=np.float32)
        ranks[order] = np.arange(1, len(doc_ids) + 1, dtype=np.float32)
        fused += 1.0 / (float(rk) + ranks)
    return {str(d): float(fused[i]) for i, d in enumerate(doc_ids)}, fused


def cluster_safe_components(per_query, cluster_pool, cluster_fused, global_fused) -> Dict[str, float]:
    doc_ids = list(per_query.keys())
    if not doc_ids or len(cluster_pool) < 2:
        return {"cons": 0.0, "vote_k": 0.0, "dist": 1.0}

    head_top1: List[int] = []
    vote_counts: Counter = Counter()
    vote_topk = min(5, len(doc_ids))
    for l, h in cluster_pool:
        scores = np.asarray([float(per_query[d][l][h]) for d in doc_ids], dtype=np.float32)
        order = np.argsort(-scores, kind="stable")
        head_top1.append(int(order[0]))
        for idx in order[:vote_topk]:
            vote_counts[int(idx)] += 1
    cons = float(Counter(head_top1).most_common(1)[0][1]) / max(len(cluster_pool), 1)
    if vote_counts and vote_topk > 0:
        top_vote_mass = float(sum(sorted(vote_counts.values(), reverse=True)[:vote_topk]))
        vote_k = top_vote_mass / max(len(cluster_pool) * vote_topk, 1)
    else:
        vote_k = 0.0

    if cluster_fused.size == global_fused.size and cluster_fused.size > 1:
        cluster_ranks = np.argsort(np.argsort(-cluster_fused))
        global_ranks = np.argsort(np.argsort(-global_fused))
        n = len(cluster_ranks)
        rho = 1.0 - 6.0 * np.sum((cluster_ranks - global_ranks) ** 2) / (n * (n ** 2 - 1) + 1e-12)
        dist = 1.0 - max(0.0, float(rho))
    else:
        dist = 1.0

    return {"cons": float(cons), "vote_k": float(vote_k), "dist": float(dist)}


def _confidence_sum(component: Dict[str, float]) -> float:
    return float(component["cons"]) + float(component.get("vote_k", 0.0))


def _safe_score(component: Dict[str, float], dist_lambda: float = 1.0) -> float:
    confidence = _confidence_sum(component)
    dist_term = float(dist_lambda) * max(0.0, float(component["dist"]))
    penalty = max(1.0 + dist_term, 1e-6)
    if confidence <= 0.0:
        return 0.0
    return float(confidence / penalty)


def _softmax_from_scores(scores: np.ndarray, temperature: float) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64)
    if x.size == 0:
        return x.astype(np.float32)
    if float(np.max(x)) <= 0.0:
        return (np.ones_like(x, dtype=np.float64) / max(len(x), 1)).astype(np.float32)
    x = x / max(temperature, 1e-6)
    x = x - np.max(x)
    p = np.exp(x)
    p = p / (np.sum(p) + 1e-12)
    return p.astype(np.float32)


def _soft_topk_from_scores(scores: np.ndarray, topk: int, temperature: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores.astype(np.float32)
    if 0 < int(topk) < scores.size:
        keep = np.argsort(-scores)[: int(topk)]
    else:
        keep = np.arange(scores.size)
    weights = np.zeros_like(scores, dtype=np.float64)
    weights[keep] = _softmax_from_scores(scores[keep], float(temperature))
    return weights.astype(np.float32)


def apply_routing(weights, cluster_maps, cluster_ids) -> Dict[str, float]:
    w = np.asarray(weights, dtype=np.float64)
    w = w / (w.sum() + 1e-12)
    fused: Dict[str, float] = {}
    for i, cid in enumerate(cluster_ids):
        if w[i] < 0.001:
            continue
        for doc_id, score in cluster_maps[cid].items():
            fused[doc_id] = fused.get(doc_id, 0.0) + float(w[i]) * float(score)
    return fused


def _truncate_score_map(score_map: Dict[str, float], k: int) -> Dict[str, float]:
    if k <= 0 or len(score_map) <= k:
        return {str(doc): float(score) for doc, score in score_map.items()}
    ranked = sorted(score_map.items(), key=lambda x: (-float(x[1]), str(x[0])))[:k]
    return {str(doc): float(score) for doc, score in ranked}


def safe_scores_for_clusters(components_by_cluster, args) -> np.ndarray:
    return np.asarray([_safe_score(c, dist_lambda=float(args.dist_lambda)) for c in components_by_cluster],
                      dtype=np.float64)


def route_weights_from_scores(scores: np.ndarray, args) -> np.ndarray:
    return _soft_topk_from_scores(scores, int(args.topk), float(args.temperature))


def prepare_query_routing_inputs(per_query, cluster_ids, cluster_pools, global_pool, args):
    cluster_maps: Dict[str, Dict[str, float]] = {}
    components_by_cid: Dict[str, Dict[str, float]] = {}
    _global_map, global_fused = _rrf_fuse(per_query, global_pool, int(args.rrf_k))
    for cid, pool in zip(cluster_ids, cluster_pools):
        cluster_maps[cid], cluster_fused = _rrf_fuse(per_query, pool, int(args.rrf_k))
        components_by_cid[cid] = cluster_safe_components(per_query, pool, cluster_fused, global_fused)
    return cluster_maps, components_by_cid


def route_from_precomputed(cluster_maps, components_by_cid, active_cluster_ids, args):
    comp_list = [dict(components_by_cid[cid]) for cid in active_cluster_ids]
    scores = safe_scores_for_clusters(comp_list, args)
    weights = route_weights_from_scores(scores, args)
    fused = apply_routing(weights, {cid: cluster_maps[cid] for cid in active_cluster_ids}, active_cluster_ids)
    return fused, scores, weights
