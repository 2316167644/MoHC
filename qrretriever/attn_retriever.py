"""Attention-based reranking retrievers (generation-free scoring).

Used by the MoHC pipeline and the ICR / QRHead / CoreHead
baselines: the base ``AttnBasedRetriever`` (per-head detection scoring and
head-set scoring), ``FullHeadRetriever`` (ICR / MoHC per-head scoring), and
``QRRetriever`` (fixed head-set scoring for QRHead / CoreHead).
"""

import gc
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import transformers
import torch

from .config import load_config
from .custom_cache import DynamicCacheWithQuery
from .custom_modeling_llama import LlamaForCausalLM, repeat_kv
from .custom_modeling_mistral import MistralForCausalLM
from .custom_modeling_qwen2 import Qwen2ForCausalLM

PACKAGE_DIR = Path(__file__).parent
CONFIG_DIR = PACKAGE_DIR / 'configs'


class SPEC_HEAD_SET:
    """A set of fixed attention heads."""
    FULL_SET = "full_heads"


# attention based retriever

class AttnBasedRetriever:
    # core needs: model_name_or_path, model_base_class, attention_head_subset
    def __init__(self,
        config_or_config_path: Optional[Union[Dict, str]] = None,
        model_name_or_path: Optional[str] = None,
        model_base_class: Optional[str] = None,
        attn_head_set: Optional[str] = None, # 1-2,3-4,5-6
        device: Optional[str] = None,
        # controling retriever
        null_query: Optional[str] = "N/A",
    ):
        config = self.setup_config(config_or_config_path, model_name_or_path, model_base_class)
        print("Using config:", config)
        self.config = config
        # override config with kwargs
        for k, v in config.items():
            setattr(self, k, v)

        # init model etc
        if self.model_base_class.lower() in ['llama-3.1-8b-instruct', 'llama-3.1-70b-instruct', 'llama-3.2-3b-instruct', 'llama-3.2-1b-instruct']:
            BaseClass = LlamaForCausalLM
        elif self.model_base_class.lower() in ['mistral-7b-instruct', 'rankmistral-7b']:
            BaseClass = MistralForCausalLM
        elif self.model_base_class.lower() in ['qwen2.5-7b-instruct']:
            BaseClass = Qwen2ForCausalLM
        else:
            raise ValueError(f"Unsupported model class: {self.model_base_class}")
        
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_name_or_path)
        attn_implementation = self._resolve_attn_implementation(
            getattr(self, "attn_implementation", "flash_attention_2")
        )
        self.attn_implementation = attn_implementation
        model_kwargs = {
            "torch_dtype": torch.float16,
            "attn_implementation": attn_implementation,
            "device_map": "auto",
        }
        # Optional per-device memory cap for device_map="auto". Supplying
        # max_memory forces the weights (and their KV) to be split across GPUs and
        # leaves headroom on the gather GPU. Accepts a dict ({0: "9GiB", 1: "22GiB"})
        # or a string ("0:9GiB,1:22GiB"). Default behaviour is unchanged when unset.
        normalized_max_memory = self._normalize_max_memory(getattr(self, "max_memory", None))
        if normalized_max_memory:
            model_kwargs["max_memory"] = normalized_max_memory
            print(f"Using max_memory for device_map: {normalized_max_memory}", flush=True)
        try:
            self.llm = BaseClass.from_pretrained(
                self.model_name_or_path,
                **model_kwargs,
            )
        except ImportError as exc:
            if attn_implementation != "flash_attention_2" or "flash_attn" not in str(exc):
                raise
            print(
                "flash_attention_2 requested but flash_attn is unavailable; "
                "falling back to eager attention.",
                flush=True,
            )
            model_kwargs["attn_implementation"] = "eager"
            self.llm = BaseClass.from_pretrained(
                self.model_name_or_path,
                **model_kwargs,
            )
            self.attn_implementation = "eager"
        self.llm.config.pad_token_id = self.llm.config.eos_token_id

        self.start_layer = 0
        self.end_layer = self.llm.config.num_hidden_layers - 1

        # override config if attn_head_set is provided
        if attn_head_set is not None:
            self.attn_head_set = attn_head_set

        if device is not None:
            self.device = device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.null_query = null_query

    @staticmethod
    def _normalize_max_memory(max_memory) -> Optional[Dict[Union[int, str], str]]:
        """Normalize a max_memory spec into the dict form expected by from_pretrained.

        Accepts a dict ({0: "9GiB", 1: "22GiB"}, values may be ints meaning GiB),
        a string ("0:9GiB,1:22GiB"), or None/empty (returns None -> unchanged behaviour).
        """
        if not max_memory:
            return None
        if isinstance(max_memory, str):
            parsed: Dict[Union[int, str], str] = {}
            for item in max_memory.split(","):
                item = item.strip()
                if not item:
                    continue
                key, _, val = item.partition(":")
                key, val = key.strip(), val.strip()
                if not val:
                    continue
                parsed[key if key == "cpu" else int(key)] = val
            return parsed or None
        if isinstance(max_memory, dict):
            normalized: Dict[Union[int, str], str] = {}
            for key, val in max_memory.items():
                if val is None:
                    continue
                dev = key if (isinstance(key, str) and key == "cpu") else int(key)
                normalized[dev] = val if isinstance(val, str) else f"{int(val)}GiB"
            return normalized or None
        return None

    @staticmethod
    def _visible_cuda_capability() -> Optional[Tuple[int, int]]:
        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            return None
        try:
            return tuple(int(x) for x in torch.cuda.get_device_capability(0))
        except Exception:
            return None

    def _resolve_attn_implementation(self, requested: Optional[str]) -> str:
        attn_implementation = requested or "flash_attention_2"
        capability = self._visible_cuda_capability()

        if attn_implementation == "auto":
            if capability is not None and capability[0] >= 10:
                print(
                    f"Detected CUDA capability {capability[0]}.{capability[1]}; "
                    "using sdpa instead of flash_attention_2.",
                    flush=True,
                )
                return "sdpa"
            return "flash_attention_2"

        if attn_implementation == "flash_attention_2" and capability is not None and capability[0] >= 10:
            print(
                f"flash_attention_2 requested on CUDA capability {capability[0]}.{capability[1]}; "
                "falling back to sdpa for Blackwell-class GPUs.",
                flush=True,
            )
            return "sdpa"

        return attn_implementation

    def _get_model_input_device(self) -> torch.device:
        """
        Resolve the device for input_ids when model is loaded with device_map='auto'.
        """
        try:
            embedding = self.llm.get_input_embeddings()
            if embedding is not None and hasattr(embedding, "weight"):
                weight_device = embedding.weight.device
                if weight_device.type != "meta":
                    return weight_device
        except Exception:
            pass

        for param in self.llm.parameters():
            if param.device.type != "meta":
                return param.device
        return torch.device("cpu")

    def get_content_span(self, prompt: str, char_offset_to_token_idx: dict, content: str):
        if content not in prompt:
            raise ValueError(f"Content not found in the prompt.")
        
        content_char_start = prompt.index(content)
        content_char_end = content_char_start + len(content) - 1 # inclusive end index

        # find the token indices that correspond to the character indices
        start_idx = char_offset_to_token_idx[content_char_start]
        end_idx = char_offset_to_token_idx[content_char_end]
        return start_idx, end_idx
    
    def get_prompt(self, query: str, docs: List[Dict]):
        if self.model_base_class.lower() in ['llama-3.1-8b-instruct', 'llama-3.1-70b-instruct', 'llama-3.2-3b-instruct', 'llama-3.2-1b-instruct']:
            self.prompt_prefix = '<|start_header_id|>user<|end_header_id|>'
            self.prompt_suffix = '<|eot_id|><|start_header_id|>assistant<|end_header_id|>'
        elif self.model_base_class.lower() in ['mistral-7b-instruct', 'rankmistral-7b']:
            self.prompt_prefix = '[INST]'
            self.prompt_suffix = '[/INST]'
        elif self.model_base_class.lower() in ['qwen2.5-7b-instruct']:
            self.prompt_prefix = '<|im_start|>user'
            self.prompt_suffix = '<|im_end|>\n<|im_start|>assistant'
        else:
            raise NotImplementedError("Prompt prefix and suffix not defined for the model of {}.".format(self.model_base_class))
        
        if self.model_base_class.lower() in ['llama-3.1-8b-instruct', 'llama-3.1-70b-instruct', 'llama-3.2-3b-instruct', 'llama-3.2-1b-instruct', 'mistral-7b-instruct', 'rankmistral-7b']:
            self.prompt_separator = ' \n\n'
        elif self.model_base_class.lower() in ['qwen2.5-7b-instruct']:
            self.prompt_separator = '\n\n'
        else:
            self.prompt_separator = '\n\n'

        self.retrieval_instruction = ' Here are some paragraphs:'
        self.retrieval_instruction_late = 'Please find information that are relevant to the following query in the paragraphs above.'
        
        llm_prompt = self.prompt_prefix + self.retrieval_instruction
        for i, doc in enumerate(docs):

            paragraph_text = doc['paragraph_text']
            if doc.get('title', None) is not None:
                paragraph_text = doc['title'] + '\n' + paragraph_text

            doc = f'[{i+1}] {paragraph_text}'
            llm_prompt += self.prompt_separator + doc

        llm_prompt += self.prompt_separator + self.retrieval_instruction_late + self.prompt_separator + 'Query:'
        query_prompt = f' {query}' + self.prompt_suffix
        llm_prompt += query_prompt
        
        return llm_prompt
    
    def compose_scoring_prompt(self, query: str, docs: List[Dict]) -> Tuple:
        # encode query and docs into a prompt
        # return a tuple of (prompt, tokenized_prompt, query_span, doc_spans)
        # use the function I give you to find the spans, do not hard code according to tokenizer
        llm_prompt = self.get_prompt(query, docs)

        prompt_tokenization_output = self.tokenizer(llm_prompt, return_offsets_mapping=True)
        prompt_token_ids = prompt_tokenization_output["input_ids"]
        offset_mapping = prompt_tokenization_output["offset_mapping"]

        # create mapping from character offset to token index
        char_offset_to_token_idx = {}
        for i, (start, end) in enumerate(offset_mapping):
            for j in range(start, end):
                char_offset_to_token_idx[j] = i

        document_span_intervals = []
        for i, doc in enumerate(docs):
            # get the token span for this doc

            paragraph_text = doc['paragraph_text']
            if doc.get('title', None) is not None:
                paragraph_text = doc['title'] + '\n' + paragraph_text

            #################################################### 
            # TODO: should doc_content include the index, e.g. '[1] '?
            doc_content = f'[{i+1}] {paragraph_text}'
            ####################################################

            start_idx, end_idx = self.get_content_span(llm_prompt, char_offset_to_token_idx, doc_content)
            document_span_intervals.append((start_idx, end_idx))

        ################################################ 
        # TODO: should query_content includes 1) instruction, 2) suffix: '<|eot_id|>', '<|start_header_id|>', 'assistant', '<|end_header_id|>'?
        # If we just use the query only, we don't have to do set self.xxx as class attributes in get_prompt() ??
        query_content = self.retrieval_instruction_late + self.prompt_separator + 'Query:' + f' {query}' + self.prompt_suffix
        query_start_idx, query_end_idx = self.get_content_span(llm_prompt, char_offset_to_token_idx, query_content)
        ################################################

        # query_start_idx, query_end_idx = self.get_content_span(llm_prompt, char_offset_to_token_idx, query)
        query_span = (query_start_idx, query_end_idx)

        return llm_prompt, prompt_token_ids, query_span, document_span_intervals            

    def score_docs(self, query: str, docs: List[Dict]) -> Dict[str, Dict]:
        """
        score docs for a given query. return a dict of doc_id to scoring info.
        each doc is a dict with the following keys:
            - doc_id: str
            - text: str
            - title: optional str
        return a dict of doc_id to scoring info.
        """
        prompt, tokenized_prompt, query_span, doc_spans = self.compose_scoring_prompt(query, docs)
        null_prompt, tokenized_null_prompt, null_query_span, _ = self.compose_scoring_prompt(self.null_query, docs)

        # up to query prompt the tokenized_prompt is the same
        assert tokenized_null_prompt[:query_span[0]] == tokenized_prompt[:query_span[0]]
        assert query_span[0] == null_query_span[0], "Query start indices do not match between query and null query."

        # scoring with actual query
        per_token_scores, kv_cache = self.score_per_token_attention_to_query(prompt, query_span, None, 0)

        # use kv_cache from first query to speed up forward() for the calibration query.
        for i in range(len(kv_cache.key_cache)):
            kv_cache.key_cache[i] = kv_cache.key_cache[i][:,:,:query_span[0],:]
            kv_cache.value_cache[i] = kv_cache.value_cache[i][:,:,:query_span[0],:]
        kv_cache.sync_layers_from_legacy_cache()
        kv_cache._seen_tokens = query_span[0]
        start_idx = query_span[0]

        null_per_token_scores, _ = self.score_per_token_attention_to_query(null_prompt, null_query_span, kv_cache, start_idx)

        min_length = min(per_token_scores.shape[-1], null_per_token_scores.shape[-1])
        per_token_scores_CAL = per_token_scores[:,:,:min_length] - null_per_token_scores[:,:,:min_length]

        # Steps:
        # 1. select heads if head_set is not full
        # 2. aggregate scores across heads
        # 3. run remove abnormal scores and aggregate across tokens

        # aggregate scores across layers and heads
        if self.attn_head_set == SPEC_HEAD_SET.FULL_SET:
            per_token_scores_CAL = per_token_scores_CAL.sum(0) # sum per-token scores across layers            
            per_token_scores_CAL = per_token_scores_CAL.sum(0) # sum per-token scores across attention heads
        else:
            # convert self.attn_head_set to a list of tuples
            head_set = self.attn_head_set.split(',')
            head_set = [tuple(map(int, h.split('-'))) for h in head_set]
            # select heads if head_set is not full
            indices = torch.tensor(head_set).to(self.device)
            layers = indices[:, 0]
            heads = indices[:, 1]
            per_token_scores_CAL = per_token_scores_CAL[layers, heads]  # Shape: (num_selected_heads, num_tokens)
            per_token_scores_CAL = per_token_scores_CAL.sum(0)

        # remove abnormally calibrated scores and aggregate scores across tokens to get per-document scores
        per_doc_scores = []
        for i, doc_span in enumerate(doc_spans): 
            curr_doc_per_tok_scores_CAL = per_token_scores_CAL[doc_span[0] : doc_span[1]+1]

            threshold = curr_doc_per_tok_scores_CAL.mean() - 2*curr_doc_per_tok_scores_CAL.std()
            tok_mask = (curr_doc_per_tok_scores_CAL > threshold)

            per_doc_scores.append((curr_doc_per_tok_scores_CAL * tok_mask).sum())  # sum scores for each document

        assert len(per_doc_scores) == len(docs), "Number of per-document scores does not match number of documents."

        results = {} # doc_id -> score
        for i, doc in enumerate(docs):
            doc_id = doc['idx']
            results[doc_id] = per_doc_scores[i].item()
        return results

    def score_docs_per_head_for_detection(self, query: str, docs: List[Dict]) -> Dict[str, Dict]:
        """
        This function is used for QRHead detection.

        similar to score_docs, but return per-head scores for each document.
        each doc is a dict with the following keys:
            - doc_id: str
            - text: str
            - title: optional str
        return a dict of doc_id to scoring info. such as
        {
           "id": Tensor(num_layer, num_heads)
        }
        """
        prompt, tokenized_prompt, query_span, doc_spans = self.compose_scoring_prompt(query, docs)
        null_prompt, tokenized_null_prompt, null_query_span, _ = self.compose_scoring_prompt(self.null_query, docs)

        # up to query prompt the tokenized_prompt is the same
        assert tokenized_null_prompt[:query_span[0]] == tokenized_prompt[:query_span[0]]
        assert query_span[0] == null_query_span[0], "Query start indices do not match between query and null query."

        # scoring with actual query
        per_token_scores, kv_cache = self.score_per_token_attention_to_query(prompt, query_span, None, 0)

        # use kv_cache from first query to speed up forward() for the calibration query.
        for i in range(len(kv_cache.key_cache)):
            kv_cache.key_cache[i] = kv_cache.key_cache[i][:,:,:query_span[0],:]
            kv_cache.value_cache[i] = kv_cache.value_cache[i][:,:,:query_span[0],:]
        kv_cache.sync_layers_from_legacy_cache()
        kv_cache._seen_tokens = query_span[0]
        start_idx = query_span[0]

        null_per_token_scores, _ = self.score_per_token_attention_to_query(null_prompt, null_query_span, kv_cache, start_idx)

        min_length = min(per_token_scores.shape[-1], null_per_token_scores.shape[-1])
        per_token_scores_CAL = per_token_scores[:,:,:min_length] - null_per_token_scores[:,:,:min_length] # shape: (n_layers, n_heads, n_tok)

        # Steps:
        # 1. each doc has a (n_layers, n_heads, n_tok) per_token_scores_CAL Tensor
        # 2. run the calibration to remove abnormal scores and aggregate across tokens
        # 3. for each doc, get a (n_layers, n_heads) score tensor

        # remove abnormally calibrated scores and aggregate scores across tokens to get per-document scores tensor (n_layers, n_heads)
        per_doc_score_tensors = [] # a list of CPU (n_layers, n_heads) tensors
        for i, doc_span in enumerate(doc_spans):
            curr_doc_per_tok_scores_CAL = per_token_scores_CAL[:, :, doc_span[0] : doc_span[1]+1] # shape: (n_layers, n_heads, n_tok)

            threshold = curr_doc_per_tok_scores_CAL.mean(dim=-1) - 2*curr_doc_per_tok_scores_CAL.std(dim=-1) # shape: (n_layers, n_heads)

            # broadcast threshold over tokens: compare (n_layers, n_heads, n_tok) > (n_layers, n_heads, 1)
            tok_mask = curr_doc_per_tok_scores_CAL > threshold.unsqueeze(-1)  # shape (n_layers, n_heads, n_tok)
            
            # zero out tokens below threshold and sum over tokens -> (n_layers, n_heads)
            masked_scores = curr_doc_per_tok_scores_CAL.masked_fill(~tok_mask, 0.0)
            masked_scores = masked_scores.sum(dim=-1)  # (n_layers, n_heads)
            per_doc_score_tensors.append(masked_scores.detach().cpu())

        assert len(per_doc_score_tensors) == len(docs), "Number of per-document scores does not match number of documents."

        results = {} # doc_id -> score tensor
        for i, doc in enumerate(docs):
            doc_id = doc['idx']
            results[doc_id] = per_doc_score_tensors[i]  # shape: (n_layers, n_heads)

        del per_doc_score_tensors
        del per_token_scores
        del null_per_token_scores
        del per_token_scores_CAL
        del kv_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return results

    def _run_input_ids_for_cache(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[DynamicCacheWithQuery] = None,
        query_indices: Optional[List[int]] = None,
        return_hidden_states: bool = False,
    ):
        if kv_cache is None:
            kv_cache = DynamicCacheWithQuery(query_indices=query_indices or [])
        else:
            kv_cache.query_cache = []
            kv_cache._query_indices = query_indices or []

        with torch.inference_mode():
            output = self.llm(
                input_ids=input_ids,
                use_cache=True,
                past_key_values=kv_cache,
                output_attentions=False,
                output_hidden_states=return_hidden_states,
                compute_logits=False,
            )
        next_kv_cache = output.past_key_values
        hidden_states = output.hidden_states if return_hidden_states else None
        del output
        if return_hidden_states:
            return next_kv_cache, hidden_states
        return next_kv_cache

    def _prefill_in_chunks(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 0,
        kv_cache: Optional[DynamicCacheWithQuery] = None,
    ) -> DynamicCacheWithQuery:
        """Prefill the KV cache for a (long) prefix in token chunks.

        Positions are derived from the growing cache length, so chunked prefill
        yields a KV cache numerically identical to a single forward pass, while
        capping peak activation memory at O(chunk_size) instead of O(seq_len).
        This is what lets long top_k prompts fit on the GPU(s). chunk_size <= 0
        falls back to a single forward (unchanged behaviour).
        """
        total = input_ids.size(1)
        step = chunk_size if (chunk_size and chunk_size > 0) else total
        for begin in range(0, total, step):
            chunk = input_ids[:, begin:begin + step]
            if chunk.size(1) == 0:
                continue
            kv_cache = self._run_input_ids_for_cache(
                chunk,
                kv_cache=kv_cache,
                query_indices=[],
                return_hidden_states=False,
            )
        return kv_cache

    def score_per_token_attention_to_query(self, prompt, query_span, kv_cache=None, start_idx=0, return_hidden_states: bool = False):
        # return num_layers * num_heads * num_tokens, up to query_span
        tokenized_input = self.tokenizer(prompt, return_tensors='pt')
        full_input_ids = tokenized_input.input_ids.to(self._get_model_input_device())
        query_start, query_end = query_span
        if query_start < start_idx:
            raise ValueError(f"query_start ({query_start}) must be >= start_idx ({start_idx}).")

        # Prefill the cache with the document/prefix region first so the hidden-state
        # output only covers the short query segment rather than the full prompt.
        if kv_cache is None and start_idx < query_start:
            prefix_input_ids = full_input_ids[:, start_idx:query_start]
            if prefix_input_ids.size(1) > 0:
                kv_cache = self._prefill_in_chunks(
                    prefix_input_ids,
                    chunk_size=int(getattr(self, "prefill_chunk_size", 0) or 0),
                )
            start_idx = query_start

        input_ids = full_input_ids[:, start_idx:]
        query_indices = list(range(query_start - start_idx, query_end - start_idx + 1))

        if return_hidden_states:
            kv_cache, hidden_states = self._run_input_ids_for_cache(
                input_ids,
                kv_cache=kv_cache,
                query_indices=query_indices,
                return_hidden_states=True,
            )
        else:
            kv_cache = self._run_input_ids_for_cache(
                input_ids,
                kv_cache=kv_cache,
                query_indices=query_indices,
                return_hidden_states=False,
            )
            hidden_states = None
        
        per_token_scores = []
        # loop through all layers and compute attention scores
        for i in range(self.start_layer, self.end_layer+1):                     
            attn_weights = self._get_attn_weights(kv_cache.key_cache[i], kv_cache.query_cache[i]).to(self.device).squeeze(0)  ######## TODO: [:,:,:query_span[0]+1] OR [:,:,:query_span[1]+1] OR [:,:,:] ???
            attn_weights = attn_weights.mean(1) # average over query tokens
            per_token_scores.append(attn_weights.squeeze(0))

        per_token_scores = torch.stack(per_token_scores, dim=0) # (num_layers, num_heads, num_tokens)
        if return_hidden_states:
            hidden_state_query_span = (query_start - start_idx, query_end - start_idx)
            return per_token_scores, kv_cache, hidden_states, hidden_state_query_span
        return per_token_scores, kv_cache

    def _get_attn_weights(self, key_states, query_states):
        bsz, num_heads, q_len, head_dim = query_states.size()
        num_key_value_heads = key_states.size(1)
        num_key_value_groups = num_heads // num_key_value_heads
        kv_seq_len = key_states.size(-2)

        key_states = repeat_kv(key_states, num_key_value_groups)
    
        # Scale before multiplication to prevent overflow
        scale = 1.0 / math.sqrt(head_dim)
        scaled_queries = query_states * scale
        attn_weights = torch.matmul(scaled_queries, key_states.transpose(2,3))

        if attn_weights.size() != (bsz, num_heads, q_len, kv_seq_len):
            raise ValueError(f"Attention weights should be of size {(bsz, num_heads, q_len, kv_seq_len)}, but is {attn_weights.size()}")
        
        # make causal mask and add it to attention weights.
        causal_mask = self._get_causal_mask(attn_weights).to(attn_weights.device)
        attn_weights += causal_mask.unsqueeze(0)
        attn_lses = torch.logsumexp(attn_weights, dim=-1, keepdim=True) # Log-sum-exp of attention weights for numerical stability in softmax.
        attn_weights = torch.exp(attn_weights - attn_lses) # softmax
        return attn_weights
    
    def _get_causal_mask(self, attn_weights):
        query_len, seq_len = attn_weights.size(-2), attn_weights.size(-1)
        causal_mask = torch.ones_like(attn_weights.transpose(-1,-2).squeeze(0))
        causal_mask = torch.triu(causal_mask, diagonal=-(seq_len-query_len))
        causal_mask = causal_mask.transpose(-1,-2)
        causal_mask = (1-causal_mask) * torch.finfo(causal_mask.dtype).min
        return causal_mask


class FullHeadRetriever(AttnBasedRetriever):
    def __init__(self,
        config_or_config_path: Optional[Union[Dict, str]] = None,
        model_name_or_path: Optional[str] = None,
        model_base_class: Optional[str] = None,
        attn_head_set: Optional[str] = None,
        device: Optional[str] = None,
    ):
        super().__init__(config_or_config_path, model_name_or_path, model_base_class, attn_head_set, device)
        assert self.attn_head_set == SPEC_HEAD_SET.FULL_SET

    def setup_config(self,
        config_or_config_path: Optional[Union[Dict, str]] = None,
        model_name_or_path: Optional[str] = None,
        model_base_class: Optional[str] = None,
    ):
        if config_or_config_path is not None:
            assert isinstance(config_or_config_path, (str, Dict))
            if isinstance(config_or_config_path, str):
                config = load_config(config_or_config_path)
            else:
                config = config_or_config_path
        else:
            # infer from model information
            if model_base_class is not None:
                # infer config from model_base_class
                if model_base_class.lower() == 'llama-3.1-8b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.1-8B-Instruct_full_head.yaml')
                elif model_base_class.lower() == 'llama-3.1-70b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.1-70B-Instruct_full_head.yaml')
                elif model_base_class.lower() == 'llama-3.2-3b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.2-3B-Instruct_full_head.yaml')
                elif model_base_class.lower() == 'llama-3.2-1b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.2-1B-Instruct_full_head.yaml')
                elif model_base_class.lower() == 'mistral-7b-instruct':
                    config = load_config(CONFIG_DIR / 'Mistral-7B-Instruct_full_head.yaml')
                elif model_base_class.lower() == 'rankmistral-7b':
                    config = load_config(CONFIG_DIR / 'RankMistral-7B_full_head.yaml')
                elif model_base_class.lower() == 'qwen2.5-7b-instruct':
                    config = load_config(CONFIG_DIR / 'Qwen2.5-7B-Instruct_full_head.yaml')
                else:
                    raise NotImplementedError(f"Config inference for model_base_class {model_base_class} is not implemented.")
            elif model_name_or_path is not None:
                # infer config from model_name_or_path
                if 'llama-3.1-8b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.1-8B-Instruct_full_head.yaml')
                elif 'llama-3.1-70b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.1-70B-Instruct_full_head.yaml')
                elif 'llama-3.2-3b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.2-3B-Instruct_full_head.yaml')
                elif 'llama-3.2-1b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.2-1B-Instruct_full_head.yaml')
                elif 'mistral-7b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Mistral-7B-Instruct_full_head.yaml')
                elif 'rankmistral-7b' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'RankMistral-7B_full_head.yaml')
                elif 'qwen2.5-7b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Qwen2.5-7B-Instruct_full_head.yaml')
                else:
                    raise NotImplementedError(f"Config inference for model_name_or_path {model_name_or_path} is not implemented.")
            else:
                raise ValueError("model_name_or_path or model_base_class is required to use default config")
        return config






class QRRetriever(AttnBasedRetriever):
    def __init__(self,
        config_or_config_path: Optional[Union[Dict, str]] = None,
        model_name_or_path: Optional[str] = None,
        model_base_class: Optional[str] = None,
        attn_head_set: Optional[str] = None,
        device: Optional[str] = None,
    ):
        super().__init__(config_or_config_path, model_name_or_path, model_base_class, attn_head_set, device)

    def setup_config(self,
        config_or_config_path: Optional[Union[Dict, str]] = None,
        model_name_or_path: Optional[str] = None,
        model_base_class: Optional[str] = None,
    ):
        if config_or_config_path is not None:
            assert isinstance(config_or_config_path, (str, Dict))
            if isinstance(config_or_config_path, str):
                config = load_config(config_or_config_path)
            else:
                config = config_or_config_path
        else:
            print("config_or_config_path is not provided. Use default config: LME for qr-head.", flush=True)
            # infer from model information
            if model_base_class is not None:
                # infer config from model_base_class, default qr-head config is LME
                if model_base_class.lower() == 'llama-3.1-8b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.1-8B-Instruct_qr_head_LME.yaml')
                elif model_base_class.lower() == 'llama-3.1-70b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.1-70B-Instruct_qr_head_LME.yaml')
                elif model_base_class.lower() == 'llama-3.2-3b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.2-3B-Instruct_qr_head_LME.yaml')
                elif model_base_class.lower() == 'llama-3.2-1b-instruct':
                    config = load_config(CONFIG_DIR / 'Llama-3.2-1B-Instruct_qr_head_LME.yaml')
                elif model_base_class.lower() == 'qwen2.5-7b-instruct':
                    config = load_config(CONFIG_DIR / 'Qwen2.5-7B-Instruct_qr_head_LME.yaml')
                else:
                    raise NotImplementedError(f"Config inference for model_base_class {model_base_class} is not implemented.")
            elif model_name_or_path is not None:
                # infer config from model_name_or_path, default qr-head config is LME
                if 'llama-3.1-8b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.1-8B-Instruct_qr_head_LME.yaml')
                elif 'llama-3.1-70b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.1-70B-Instruct_qr_head_LME.yaml')
                elif 'llama-3.2-3b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.2-3B-Instruct_qr_head_LME.yaml')
                elif 'llama-3.2-1b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Llama-3.2-1B-Instruct_qr_head_LME.yaml')
                elif 'qwen2.5-7b-instruct' in model_name_or_path.lower():
                    config = load_config(CONFIG_DIR / 'Qwen2.5-7B-Instruct_qr_head_LME.yaml')
                else:
                    raise NotImplementedError(f"Config inference for model_name_or_path {model_name_or_path} is not implemented.")
            else:
                raise ValueError("model_name_or_path or model_base_class is required to use default config")
        return config
