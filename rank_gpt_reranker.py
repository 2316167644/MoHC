import re
import os

import numpy as np
import torch
import transformers
from tqdm import tqdm


class RankGPTModel:
    def __init__(
        self,
        base_llm_name,
        tokenizer="",
        use_vllm=True,
        sliding_window_size=20,
        sliding_window_stride=None,
    ) -> None:
        self.use_vllm = use_vllm
        tokenizer = transformers.AutoTokenizer.from_pretrained(base_llm_name)
        self.device = None
        self.torch_dtype = None

        self.base_llm_name = base_llm_name
        self.tokenizer = tokenizer

        if "mistral" in base_llm_name.lower():
            self.prompt_prefix = "[INST]"
            self.prompt_suffix = "[/INST]"
        elif "llama-3" in base_llm_name.lower():
            self.prompt_prefix = "<|start_header_id|>user<|end_header_id|>"
            self.prompt_suffix = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        else:
            self.prompt_prefix = ""
            self.prompt_suffix = ""

        if self.use_vllm:
            try:
                os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
                from vllm import LLM, SamplingParams

                num_gpus = max(1, torch.cuda.device_count())
                llm_kwargs = {
                    "model": base_llm_name,
                    "tensor_parallel_size": num_gpus,
                    "dtype": "half",
                }
                max_model_len = os.environ.get("RANKGPT_VLLM_MAX_MODEL_LEN", "").strip()
                if max_model_len:
                    llm_kwargs["max_model_len"] = int(max_model_len)
                llm = LLM(**llm_kwargs)
                self._SamplingParams = SamplingParams
                if max_model_len:
                    print(
                        "Using vLLM for RankGPT "
                        f"(tp={num_gpus}, dtype=half, max_model_len={max_model_len})"
                    )
                else:
                    print(f"Using vLLM for RankGPT (tp={num_gpus}, dtype=half)")
            except Exception as exc:
                print(f"Failed to initialize vLLM for RankGPT: {exc}")
                print("Falling back to transformers generation for RankGPT.")
                self.use_vllm = False
                llm = self._load_transformers_model(base_llm_name)
                llm.generation_config.pad_token_id = tokenizer.pad_token_id
        else:
            llm = self._load_transformers_model(base_llm_name)
            llm.generation_config.pad_token_id = tokenizer.pad_token_id
            print("Using transformers for RankGPT")

        self.llm = llm
        self.sliding_window_size = sliding_window_size
        if sliding_window_stride is None:
            self.sliding_window_stride = sliding_window_size // 2
        else:
            self.sliding_window_stride = sliding_window_stride

    def _infer_torch_dtype(self):
        if not torch.cuda.is_available():
            return torch.float32
        return torch.float16

    def _load_transformers_model(self, base_llm_name):
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.torch_dtype is None:
            self.torch_dtype = self._infer_torch_dtype()

        model_kwargs = {
            "torch_dtype": self.torch_dtype,
            "low_cpu_mem_usage": True,
        }
        if self.device == "cuda":
            model_kwargs["device_map"] = "auto"

        llm = transformers.AutoModelForCausalLM.from_pretrained(base_llm_name, **model_kwargs)
        if self.device != "cuda":
            llm = llm.to(self.device)
        print(f"Using transformers for RankGPT on {self.device} with dtype={self.torch_dtype}")
        return llm.eval()

    def _create_prompt(self, query, doc_pool):
        documents_prompt = "\n".join([f"[{i + 1}] " + doc for i, doc in enumerate(doc_pool)])
        prompt = (
            f'{self.prompt_prefix} This is an intelligent assistant that can rank passages based on their relevancy to the query.\n\n'
            f'The following are {len(doc_pool)} passages, each indicated by number identifier []. I can rank them based on their relevance to query: "{query}"\n\n'
            f"{documents_prompt}\n\n"
            f'The search query is: "{query}". I will rank the {len(doc_pool)} passages above based on '
            "their relevance to the search query. The passages will be listed in descending order using "
            "identifiers, the most relevant passages should be listed first and the output format should "
            "be [] > [] > etc, e.g., [1] > [2] > etc. Be sure to list all "
            f"{len(doc_pool)} ranked passages and do not explain your ranking until after the list is done. "
            f"{self.prompt_suffix} Ranked Passages: ["
        )
        return prompt

    def _rank_docs_from_output(self, output, doc_pool):
        if self.use_vllm:
            output_str = output.outputs[0].text
        else:
            output_str = output
        output_str = output_str.strip()
        if not output_str.startswith("["):
            output_str = "[" + output_str
        try:
            trim_start = re.search(r"[^ >\[\]0-9]", output_str).start()
        except Exception:
            trim_start = len(output_str)

        trimmed_decoded_output = output_str[:trim_start].strip()
        correct_format = True

        try:
            split_output = trimmed_decoded_output.split(">")
            order = []

            for doc_id in split_output:
                order.append(int(doc_id.strip()[1:-1]) - 1)
                if len(order) == len(doc_pool):
                    break

            assert len(np.unique(order)) == len(doc_pool), f"Duplicate doc ids in the output: {order}"

            for idx in order:
                assert idx > -1, f"Invalid doc id: {idx}"
                assert idx < len(doc_pool), f"Invalid doc id: {idx}"
        except Exception:
            order = list(range(len(doc_pool)))
            correct_format = False
        return order, correct_format

    def get_sorted_docs(self, query, doc_pool):
        permutation_prompt = self._create_prompt(query, doc_pool)
        max_new_tokens = max(1, int(100 * len(doc_pool) / 20))
        if self.use_vllm:
            sampling_params = self._SamplingParams(
                temperature=0,
                top_p=1.00,
                max_tokens=max_new_tokens,
            )
            output = self.llm.generate([permutation_prompt], sampling_params, use_tqdm=False)[0]
        else:
            encoded_prompts = self.tokenizer(permutation_prompt, return_tensors="pt").to(self.llm.device)
            input_length = encoded_prompts["input_ids"].size(1)
            with torch.inference_mode():
                raw_output = self.llm.generate(
                    **encoded_prompts,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )[0][input_length:]
            output = self.tokenizer.decode(raw_output, skip_special_tokens=True)

        return self._rank_docs_from_output(output, doc_pool)

    def rerank(self, query, documents, order="desc"):
        """
        Rerank the documents based on the query using a sliding window strategy.
        Assume that input documents are sorted by their relevance to the query in descending order.
        """
        num_docs = len(documents)

        if self.sliding_window_size < 0:
            self.sliding_window_size = num_docs

        sorted_doc_ids = list(range(num_docs))
        sorted_doc_ids.reverse()

        num_valid_reranks = 0.0
        num_reranks = 0
        start = 0
        end = min(self.sliding_window_size, num_docs)

        while True:
            ids = [sorted_doc_ids[i] for i in range(start, end)]
            ids.reverse()
            docs = [documents[i] for i in ids]

            window_sorted_doc_ids, correct_format = self.get_sorted_docs(query, docs)

            if correct_format:
                num_valid_reranks += 1
            num_reranks += 1

            window_sorted_doc_ids.reverse()
            updated_sorted_doc_ids = [ids[i] for i in window_sorted_doc_ids]

            for idx in range(start, end):
                sorted_doc_ids[idx] = updated_sorted_doc_ids[idx - start]
            if end == num_docs:
                break

            start += self.sliding_window_stride
            end += self.sliding_window_stride
            end = min(end, num_docs)

        if order == "desc":
            sorted_doc_ids.reverse()

        return sorted_doc_ids, num_valid_reranks / num_reranks
