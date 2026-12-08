"""Run an attention reranking baseline over one input file and write the reranking
scores (beir_<task>.json / qa_<task>.json). ``--retriever_type full_head`` is the ICR
baseline; ``--retriever_type qr_head`` covers QRHead / CoreHead (the head set is chosen
by the ``--config_or_config_path`` YAML)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qrretriever.attn_retriever import (
    FullHeadRetriever,
    QRRetriever,
)


def str_to_bool(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def truncate_head_set(head_set: str, num: int, label: str) -> str:
    if num is None:
        return head_set
    if num < 0:
        raise ValueError(f"{label} num must be non-negative.")
    items = [h.strip() for h in head_set.split(",") if h.strip()] if head_set else []
    if num > len(items):
        raise ValueError(f"{label} size {len(items)} smaller than requested {num}.")
    return ",".join(items[:num])


def extract_query_id(item):
    return str(item.get("idx") or item.get("query_id") or item.get("id") or "")


def normalize_instance(data):
    """Accept either input schema and return ``(query, docs)``.

    ``{question, paragraphs}`` is passed through unchanged. ``{query, candidates}``
    is mapped onto the same field names the retriever expects (``idx``,
    ``paragraph_text``, ``title``), matching the normalization in common.py so that
    a given input file yields the same prompt for the baselines and for MoHC.
    """
    if "question" in data and "paragraphs" in data:
        return data["question"], data["paragraphs"]
    if "query" in data and "candidates" in data:
        docs = []
        for i, candidate in enumerate(data["candidates"]):
            doc = dict(candidate)
            doc["idx"] = str(
                candidate.get("idx")
                or candidate.get("doc_id")
                or candidate.get("_id")
                or f"doc-{i}"
            )
            doc["paragraph_text"] = candidate.get("paragraph_text") or candidate.get("text") or ""
            doc["title"] = candidate.get("title", "")
            docs.append(doc)
        return data["query"], docs
    raise KeyError(
        "Unsupported input schema. Expected {question, paragraphs} or {query, candidates}."
    )


BEIR_TASKS = [
    "trec-covid", "nfcorpus", "scifact", "robust04", "dbpedia-entity", "fiqa",
    "trec-news", "scidocs", "fever", "climate-fever", "nq", "bioasq", "signal", "touche",
]


def derive_beir_task_name(input_file) -> str:
    """``trec-covid_bm25_top_100.json`` -> ``trec-covid`` (via the known-task prefix list,
    falling back to the first ``_``-separated token of the stem)."""
    input_name = Path(input_file).name
    for candidate in BEIR_TASKS:
        if input_name.startswith(candidate):
            return candidate
    stem = Path(input_file).stem
    return stem.split("_")[0] if "_" in stem else stem


def derive_qa_task_name(input_file) -> str:
    """``musique_colbertv2_top_20.json`` -> ``musique_colbertv2``."""
    stem = Path(input_file).stem
    if "_top_" in stem:
        stem = stem.split("_top_", 1)[0]
    return stem


def subsample_unique_queries(data_instances, limit=512, seed=42):
    if len(data_instances) <= limit:
        return data_instances
    rng = np.random.RandomState(seed)
    selected = []
    seen_query_ids = set()
    for idx in rng.permutation(len(data_instances)).tolist():
        instance = data_instances[int(idx)]
        query_id = extract_query_id(instance)
        if query_id in seen_query_ids:
            continue
        seen_query_ids.add(query_id)
        selected.append(instance)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        print(
            f"Warning: only sampled {len(selected)} unique queries out of requested {limit}.",
            flush=True,
        )
    return selected

def main():

    parser = argparse.ArgumentParser(description="Run FullHeadRetriever on input file and write to output file.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input JSON file.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write output JSON.")
    parser.add_argument("--data_type", type=str, choices=["beir", "qa"], required=True, help="Type of data.")
    parser.add_argument("--truncate_by_space", type=int, default=400, help="Truncate paragraphs by number of words.")
    parser.add_argument("--retriever_type", type=str, choices=["full_head", "qr_head"], default="full_head", help="Type of retriever to use. Default is 'full_head'.")
    parser.add_argument("--config_or_config_path", type=str, required=True, help="Path to the configuration YAML file.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.data_type == "beir":
        task = derive_beir_task_name(args.input_file)
        output_path = output_dir / f"beir_{task}.json"
    else:  # qa
        task = derive_qa_task_name(args.input_file)
        output_path = output_dir / f"qa_{task}.json"

    if args.retriever_type == "full_head":    #ICR
        retriever = FullHeadRetriever(
            config_or_config_path=args.config_or_config_path,
        )
    elif args.retriever_type == "qr_head":    #QRHead,CoreHead
        retriever = QRRetriever(
            config_or_config_path=args.config_or_config_path,
        )

    # read input file
    print(f"Reading input file: {args.input_file}", flush=True)
    with open(args.input_file, "r") as f:
        data_instances = json.load(f)

    # Subsample to 512 data instances for BEIR
    if args.data_type == "beir":
        if len(data_instances) > 512:
            data_instances = subsample_unique_queries(data_instances, limit=512, seed=42)

    results = {}
    latency_list = []

    for i, data in enumerate(tqdm(data_instances)):

        query, docs = normalize_instance(data)
        
        for p in docs:

            paragraph_text = p['paragraph_text'].strip()

            if args.truncate_by_space > 0:
                p['paragraph_text'] = ' '.join(paragraph_text.split(' ')[:args.truncate_by_space])

            else:
                p['paragraph_text'] = paragraph_text

        if args.data_type in ("beir", "qa"):
            # Reverse the order of docs, to match the document order used in the ICR baseline
            docs = docs[::-1]

        query_id = extract_query_id(data)
        if hasattr(retriever, "set_active_query_id"):
            retriever.set_active_query_id(query_id)
        start_time = time.time()
        retrieval_scores = retriever.score_docs(query, docs) # doc_id -> score
        end_time = time.time()
        print(f"Query {i} processed in {(end_time - start_time) * 1000} ms", flush=True)
        latency_list.append((end_time - start_time) * 1000)  # Convert to milliseconds

        results[query_id] = retrieval_scores
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Average Latency: {np.mean(latency_list)} ms", flush=True)


if __name__ == "__main__":
    main()
