from typing import Any, Dict, List, Optional, Tuple
import transformers.cache_utils as cache_utils
import torch

DynamicCache = cache_utils.DynamicCache


class _CompatDynamicLayer:
    def __init__(self) -> None:
        self.keys = None
        self.values = None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None):
        if self.keys is None:
            self.keys = key_states
            self.values = value_states
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)
        return self.keys, self.values


DynamicLayer = getattr(cache_utils, "DynamicLayer", _CompatDynamicLayer)

class DynamicCacheWithQuery(DynamicCache):
    '''
    Cache class used for QRRetriever
    '''
    def __init__(self, query_indices=[]) -> None:
        super().__init__()
        if not hasattr(self, "layers"):
            self.layers = []
        if not hasattr(self, "layer_class_to_replicate"):
            self.layer_class_to_replicate = DynamicLayer
        self._query_indices = query_indices # indices for query vectors to save
        self.query_cache: List[Optional[torch.Tensor]] = []
        self.key_cache: List[Optional[torch.Tensor]] = []
        self.value_cache: List[Optional[torch.Tensor]] = []
        self._seen_tokens = 0

    @staticmethod
    def _set_cache_entry(cache_list: List[Optional[torch.Tensor]], layer_idx: int, value: torch.Tensor) -> None:
        while len(cache_list) <= layer_idx:
            cache_list.append(None)
        cache_list[layer_idx] = value

    def update(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Updates the cache with the new `key_states` and `value_states` for `layer_idx`.

        Supports both call signatures below so the cache stays compatible with:
        1. transformers DynamicCache.update(key_states, value_states, layer_idx, cache_kwargs)
        2. QRRetriever DynamicCacheWithQuery.update(query_states, key_states, value_states, layer_idx, cache_kwargs)

        Parameters:
            query_states (`torch.Tensor`, optional):
                The new query states to cache.
            key_states (`torch.Tensor`):
                The new key states to cache.
            value_states (`torch.Tensor`):
                The new value states to cache.
            layer_idx (`int`):
                The index of the layer to cache the states for.
            cache_kwargs (`Dict[str, Any]`, `optional`):
                Additional arguments for the cache subclass. No additional arguments are used in `DynamicCache`.

        Return:
            A tuple containing the updated key and value states.
        """
        cache_kwargs = kwargs.pop("cache_kwargs", None)
        if kwargs:
            unexpected = ", ".join(sorted(kwargs.keys()))
            raise TypeError(f"Unexpected keyword arguments: {unexpected}")

        if len(args) == 5:
            query_states, key_states, value_states, layer_idx, cache_kwargs_arg = args
        elif len(args) == 4:
            query_states = None
            key_states, value_states, layer_idx, cache_kwargs_arg = args
        elif len(args) == 3:
            query_states = None
            key_states, value_states, layer_idx = args
            cache_kwargs_arg = None
        else:
            raise TypeError(
                "DynamicCacheWithQuery.update expects either "
                "(query_states, key_states, value_states, layer_idx, cache_kwargs) "
                "or (key_states, value_states, layer_idx, cache_kwargs)."
            )

        if cache_kwargs is None:
            cache_kwargs = cache_kwargs_arg

        if not isinstance(layer_idx, int):
            raise TypeError(f"layer_idx must be int, got {type(layer_idx).__name__}")

        # Update the number of seen tokens
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        keys, values = super().update(key_states, value_states, layer_idx, cache_kwargs)

        # Keep legacy-style cache lists in sync because the retriever code still reads them directly.
        self._set_cache_entry(self.key_cache, layer_idx, keys)
        self._set_cache_entry(self.value_cache, layer_idx, values)

        if query_states is not None:
            if len(self.query_cache) <= layer_idx or self.query_cache[layer_idx] is None:
                self._set_cache_entry(self.query_cache, layer_idx, query_states)
            else:
                self.query_cache[layer_idx] = torch.cat([self.query_cache[layer_idx], query_states], dim=-2)
        self.sync_layers_from_legacy_cache()
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def sync_layers_from_legacy_cache(self) -> None:
        """Mirror key/value tensors back into the new transformers cache layer objects."""
        layer_factory = getattr(self, "layer_class_to_replicate", DynamicLayer)
        if not hasattr(self, "layers"):
            self.layers = []
        if layer_factory is not None:
            while len(self.layers) < len(self.key_cache):
                self.layers.append(layer_factory())
        for layer_idx, (key_states, value_states) in enumerate(zip(self.key_cache, self.value_cache)):
            if key_states is None or value_states is None:
                continue
            self.layers[layer_idx].keys = key_states
            self.layers[layer_idx].values = value_states
    
    @classmethod
    def from_legacy_cache(cls, past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None) -> "DynamicCache":
        """Converts a cache in the legacy cache format into an equivalent `DynamicCache`."""
        cache = cls()
        if past_key_values is not None:
            for layer_idx in range(len(past_key_values)):
                key_states, value_states = past_key_values[layer_idx]
                cache.update(None, key_states, value_states, layer_idx)
        return cache
