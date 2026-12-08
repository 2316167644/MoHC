# MoHC: Mixture of Head Clusters for Document Reranking

Reference implementation of **MoHC**, a query-adaptive mixture over complementary attention-head clusters for generation-free document reranking, together with the attention-based baselines (ICR, QRHead, CoRe Head) and the generative baseline (RankGPT) used in the paper.

MoHC scores documents from the query-to-document attention. Offline, it clusters queries by their per-head reranking utility and keeps a small set of complementary head clusters; at inference it estimates each cluster's reliability from its ranking behaviour and softly fuses the two best cluster rankings (soft-top-2). No routing network is trained, and the same cluster file is shared across tasks.

##### Adapted from [https://github.com/princeton-pli/QRHead](https://github.com/princeton-pli/QRHead)

## Layout

```
mohc/
  cluster.py              # offline: clustering + anchor/backup/rescue selection -> cluster file
  router.py               # inference: soft-top-2 query-adaptive reranking from a cluster file
  common.py               # shared LM scoring + RRF + routing-signal primitives
  run_retrieval.py        # ICR (full_head) and QRHead / CoRe Head (qr_head) baselines
  rank_gpt_reranker.py    # RankGPT sliding-window reranker (vLLM / transformers)
  rankgpt_experiments.py  # RankGPT baseline runner (single input file)
  run_rankgpt_beir.sh     # RankGPT over the 14 BEIR tasks
  eval_beir.py            # nDCG@10 evaluation for the 14 BEIR tasks
  eval_qa.py              # R@5 evaluation for the 3 multi-hop QA tasks
  eval_bm25.py            # nDCG@10 of the raw BM25 first stage (reference)
  requirements-main.txt   # environment for ICR / QRHead / CoRe Head / MoHC
  requirements-rankgpt.txt  # environment for the RankGPT baseline (vLLM)
  qrretriever/            # attention-based retriever package
    attn_retriever.py     # AttnBasedRetriever, FullHeadRetriever, QRRetriever
    custom_modeling_*.py  # Llama / Mistral / Qwen2 models that expose prefill attention
    custom_cache.py       # KV cache that also retains query states
    config.py             # YAML config loader
    configs/              # full_head / qr_head / core_head head-set configs (5 models)
```

## Data

The scripts read two input formats (either is accepted per record):

- `{query, candidates: [{doc_id, text, title, label}], query_id}`
- `{question, paragraphs: [{idx, paragraph_text, title, is_supporting}], idx}`

Expected inputs:

- **BEIR**: `<beir-input-dir>/<task>_bm25_top_100.json` (BM25 top-100 per query).
- **Multi-hop QA**: `<qa-input-dir>/<task>_colbertv2_top_20.json`
    (ColBERTv2 top-20; tasks: `2wikimultihopqa`, `hotpotqa`, `musique`).
- **Offline clustering set**: a mixed-difficulty MS MARCO query file with cleaned positive labels and hard
    negatives, used only by `cluster.py`.

Model weights are loaded from the path in each config's `model_name_or_path` (a local directory or a Hugging Face hub id); adjust it to your setup.

## Environment

```bash
pip install -r requirements-main.txt      # ICR / QRHead / CoRe Head / MoHC
pip install -r requirements-rankgpt.txt   # RankGPT baseline (separate env)
```

## Usage

Run from the `mohc/` directory. The random seed is fixed to 42, and the default routing hyperparameters (`--rrf_k 10 --topk 2 --temperature 1.5 --dist_lambda 1.0`, 8 heads per cluster) match the paper. Replace the uppercase path placeholders below with paths from your own setup.

```bash
# 1) Build the cluster file offline (once per model, shared across tasks)
python cluster.py \
  --input_file CLUSTERING_INPUT_JSON \
  --config_or_config_path FULL_HEAD_CONFIG_YAML \
  --use_model llama \
  --output_dir CLUSTER_OUTPUT_DIR

# 2) Rerank a task with query-adaptive soft-top-2 routing (loop over input files)
python router.py \
  --input_file TASK_INPUT_JSON \
  --cluster_file CLUSTER_JSON \
  --config_or_config_path FULL_HEAD_CONFIG_YAML \
  --use_model llama --task_names beir \
  --output_dir RERANK_OUTPUT_DIR

# 3) Evaluate
python eval_beir.py --input_dir RERANK_OUTPUT_DIR --output_dir EVAL_OUTPUT_DIR
python eval_qa.py --input_dir RERANK_OUTPUT_DIR --data_dir QA_INPUT_DIR --output_dir EVAL_OUTPUT_DIR
```

`--use_model` selects the backbone (`llama`, `llama32`, `qwen`, `mistral`,
`rankmistral`). For the QA tasks pass `--task_names qa`.

### Baselines

```bash
# ICR (all heads averaged)
python run_retrieval.py --retriever_type full_head --data_type beir \
  --input_file TASK_INPUT_JSON \
  --config_or_config_path FULL_HEAD_CONFIG_YAML \
  --output_dir BASELINE_OUTPUT_DIR

# QRHead (top-16) / CoRe Head (top-8): choose the corresponding head-set config
python run_retrieval.py --retriever_type qr_head --data_type beir \
  --input_file TASK_INPUT_JSON \
  --config_or_config_path HEAD_SET_CONFIG_YAML \
  --output_dir BASELINE_OUTPUT_DIR

# RankGPT over the 14 BEIR tasks
INPUT_BASE_DIR=BEIR_INPUT_DIR bash run_rankgpt_beir.sh
```

`eval_beir.py` downloads BEIR qrels on first use into a local `qrels_cache/`;
`eval_qa.py` derives QA labels from the raw multi-hop input files.
