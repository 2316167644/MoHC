import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from tqdm import tqdm

from rank_gpt_reranker import RankGPTModel


NO_TITLE_DATASETS = {"fiqa"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run RankGPT reranking from an existing initial-rank json file.")
    parser.add_argument("--input_file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--llm_name", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--disable_vllm", action="store_true")
    parser.add_argument("--truncate_by_space", type=int, default=400)
    parser.add_argument("--actual_topk", type=int, default=100)
    parser.add_argument("--shuffle_documents", action="store_true")
    parser.add_argument("--reverse_doc_order", action="store_true")
    parser.add_argument("--rerank_sliding_window_size", type=int, default=20)
    parser.add_argument("--rerank_sliding_window_stride", type=int, default=10)
    return parser.parse_args()


def infer_dataset_name(input_file: Path) -> str:
    stem = input_file.stem
    if stem.startswith("beir_"):
        stem = stem[len("beir_") :]
    marker = "_bm25_top_"
    if marker in stem:
        stem = stem[: stem.index(marker)]
    return stem.lower()


def infer_output_file(input_file: Path, output_dir: Path, dataset_name: str) -> Path:
    if "bm25_top" in input_file.stem.lower() or input_file.stem.startswith("beir_"):
        return output_dir / f"beir_{dataset_name}.json"
    return output_dir / input_file.name


SUBSAMPLE_LIMIT = 512
SUBSAMPLE_SEED = 42


def extract_query_id(item: Dict[str, Any]) -> str:
    return str(item.get("idx") or item.get("query_id") or item.get("id") or "")


def subsample(input_file: Path, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same downsample as the attention pipeline (common.py::subsample): numpy
    RandomState(42) permutation over <=512 unique query ids, gated on
    *_bm25_top_* files, so RankGPT reranks exactly the queries the attention
    methods are evaluated on."""
    if "bm25_top" not in str(input_file).lower():
        return rows
    if len(rows) <= SUBSAMPLE_LIMIT:
        return rows
    rng = np.random.RandomState(SUBSAMPLE_SEED)
    selected: List[Dict[str, Any]] = []
    seen_query_ids = set()
    for idx in rng.permutation(len(rows)).tolist():
        instance = rows[int(idx)]
        query_id = extract_query_id(instance)
        if query_id in seen_query_ids:
            continue
        seen_query_ids.add(query_id)
        selected.append(instance)
        if len(selected) >= SUBSAMPLE_LIMIT:
            break
    if len(selected) < SUBSAMPLE_LIMIT:
        print(f"[warn] Only sampled {len(selected)} unique queries from {input_file.name}.", flush=True)
    return selected


def normalize_instance(data: Dict[str, Any]) -> Dict[str, Any]:
    if "question" in data and "paragraphs" in data:
        query = data["question"]
        paragraphs = data["paragraphs"]
        query_id = str(data.get("idx") or data.get("query_id") or data.get("id"))
    elif "query" in data and "candidates" in data:
        query = data["query"]
        query_id = str(data.get("query_id") or data.get("idx") or data.get("id"))
        paragraphs = []
        for candidate in data["candidates"]:
            paragraphs.append(
                {
                    "idx": candidate.get("doc_id") or candidate.get("idx"),
                    "paragraph_text": candidate.get("text") or candidate.get("paragraph_text") or "",
                    "title": candidate.get("title", ""),
                    "is_supporting": candidate.get("is_supporting", False),
                    "label": candidate.get("label"),
                }
            )
    else:
        raise KeyError("Unsupported input schema. Expected either {question, paragraphs} or {query, candidates}.")

    docs = []
    for i, paragraph in enumerate(paragraphs):
        normalized = dict(paragraph)
        normalized["idx"] = str(
            normalized.get("idx")
            or normalized.get("doc_id")
            or normalized.get("_id")
            or normalized.get("id")
            or f"doc-{i}"
        )
        normalized["paragraph_text"] = str(normalized.get("paragraph_text") or normalized.get("text") or "").strip()
        normalized["title"] = str(normalized.get("title", "") or "")
        if "is_supporting" not in normalized:
            normalized["is_supporting"] = bool(int(normalized.get("label", 0)) > 0) if normalized.get("label") is not None else False
        docs.append(normalized)

    return {"query_id": query_id, "query": query, "docs": docs}


def prepare_passages(paragraphs: List[Dict[str, Any]], dataset_name: str, truncate_by_space: int) -> List[str]:
    passages = []
    for paragraph in paragraphs:
        paragraph_text = paragraph["paragraph_text"]
        if truncate_by_space > 0:
            paragraph_text = " ".join(paragraph_text.split(" ")[:truncate_by_space])
        if dataset_name in NO_TITLE_DATASETS:
            passages.append(paragraph_text.strip())
        else:
            passages.append((paragraph["title"] + "\n" + paragraph_text).strip())
    return passages


def build_metadata(args, dataset_name: str, mean_sr: float, num_queries: int, output_file: Path) -> Dict[str, Any]:
    return {
        "method": "rankgpt",
        "model_name": args.llm_name,
        "dataset_name": dataset_name,
        "input_file": str(args.input_file.resolve()),
        "output_file": str(output_file.resolve()),
        "num_queries": int(num_queries),
        "seed": int(args.seed),
        "truncate_by_space": int(args.truncate_by_space),
        "actual_topk": int(args.actual_topk),
        "sliding_window_size": int(args.rerank_sliding_window_size),
        "sliding_window_stride": int(args.rerank_sliding_window_stride),
        "reverse_doc_order": bool(args.reverse_doc_order),
        "shuffle_documents": bool(args.shuffle_documents),
        "sr": float(mean_sr),
        "format_correct_rate": float(mean_sr),
    }


def main():
    args = parse_args()
    random.seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = infer_dataset_name(args.input_file)

    rows = json.loads(args.input_file.read_text(encoding="utf-8"))
    if args.debug > 0:
        rows = rows[: args.debug]
    #keep all baselines consistent: rerank exactly the <=512 unique-query subset
    #the attention pipeline scores, and write out only those queries.
    num_input_queries = len(rows)
    rows = subsample(args.input_file, rows)
    if len(rows) < num_input_queries:
        print(
            f"Input has {num_input_queries} queries; reranking the shared "
            f"seed-{SUBSAMPLE_SEED} subset of {len(rows)} unique queries."
        )

    reranker = RankGPTModel(
        args.llm_name,
        use_vllm=not args.disable_vllm,
        sliding_window_size=args.rerank_sliding_window_size,
        sliding_window_stride=args.rerank_sliding_window_stride,
    )

    retrieval_results = {}
    format_correct_rates = []

    rerank_total = len(rows)
    progress = tqdm(
        total=rerank_total,
        desc=f"RankGPT {args.input_file.stem}",
        unit="query",
    )
    for i, raw_row in enumerate(rows):
        item = normalize_instance(raw_row)
        query = item["query"]
        paragraphs = list(item["docs"])

        if args.actual_topk > 0:
            paragraphs = paragraphs[: args.actual_topk]

        if args.shuffle_documents:
            random.shuffle(paragraphs)
        if args.reverse_doc_order:
            paragraphs = list(reversed(paragraphs))

        query_id = str(item["query_id"] or i)
        progress.set_postfix_str(f"input_idx={i + 1}/{len(rows)}")
        passages = prepare_passages(paragraphs, dataset_name, args.truncate_by_space)

        try:
            sorted_doc_ids, format_correct_rate = reranker.rerank(query, passages)
        except Exception as exc:
            print(exc)
            print(f"Error in retrieval for example No. {i}, fall back to input ranking...")
            sorted_doc_ids = list(range(len(passages)))
            format_correct_rate = 0.0

        format_correct_rates.append(float(format_correct_rate))
        sorted_doc_scores = np.array(list(range(len(passages), 0, -1))) / len(passages)

        retrieval_results[query_id] = {}
        for rank_idx, sorted_idx in enumerate(sorted_doc_ids):
            retrieval_results[query_id][str(paragraphs[sorted_idx]["idx"])] = float(sorted_doc_scores[rank_idx])
        progress.update(1)

    progress.close()

    mean_sr = float(np.mean(format_correct_rates)) if format_correct_rates else 0.0
    print("RankGPT SR / Format Correct Rate: ", mean_sr)

    output_file = infer_output_file(args.input_file, args.output_dir, dataset_name)
    output_file.write_text(json.dumps(retrieval_results, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = build_metadata(args, dataset_name, mean_sr, num_input_queries, output_file)
    meta["reranked_num_queries"] = int(len(rows))
    meta["skipped_num_queries"] = int(num_input_queries - len(rows))
    meta["rerank_query_limit"] = int(SUBSAMPLE_LIMIT)
    meta["subsample_seed"] = int(SUBSAMPLE_SEED)
    summary_file = args.output_dir / "summary.json"
    summary_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved retrieval results to {output_file}")
    print(f"Saved summary to {summary_file}")


if __name__ == "__main__":
    main()
