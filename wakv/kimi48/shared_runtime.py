"""Shared A1 QDQ, native expert GMM and MoE/Linear graph replay."""
from collections import Counter
from contextlib import ExitStack
import inspect
import textwrap
from types import MethodType
from unittest.mock import patch

import torch
import torch_npu

from hif8_lab.models import grouped
from hif8_lab.quantization import formats
from ..fast_reference import fast_reference


class Runtime:
    def __init__(self, model, graph_class):
        self.model, self.graph = model, graph_class(model)
        self.graph.frozen = False
        self.mode, self.verify, self.in_segment = "bf16", False, False
        self.calls, self.memo = Counter(), {}

    def clear(self, *_):
        self.memo.clear()

    def qdq(self, value, kv=False):
        if self.mode == "bf16":
            return value
        key = id(value), kv
        if self.mode != "reference" and key in self.memo:
            original, result = self.memo[key]
            assert original is value
            self.calls["shared_hits"] += 1
            return result
        shape = value.shape
        rows = value.reshape(-1, shape[-1])
        args = rows, 1.0, 0.625 if kv else 1.0, 1.0 if kv else 0.0, "hif8", shape[-1] if kv else 128
        backend = "triton" if self.mode in {"kernel", "graph"} else "reference"
        with formats.hif8_backend(backend):
            result = formats.quantize_rows_rule(*args).reshape(shape)
        self.calls["kv_qdq" if kv else "activation_qdq"] += 1
        if self.verify:
            with formats.hif8_backend("reference"):
                expected = formats.quantize_rows_rule(*args).reshape(shape)
            assert torch.equal(result, expected), ("QDQ mismatch", tuple(shape), kv, self.mode)
            self.calls["kv_exact" if kv else "activation_exact"] += 1
        if self.mode != "reference":
            self.memo[key] = value, result
        return result

    def linear(self, name, original, value):
        def run(x):
            return original(self.qdq(x))
        if self.mode == "graph" and not self.in_segment and value.numel() // value.shape[-1] <= 16:
            result, = self.graph.replay(("linear", name), run, (value,))
            return result
        return run(value)

    def moe(self, name, original, value):
        if self.mode != "graph" or value.numel() // value.shape[-1] > 16:
            return original(value)

        def run(x):
            self.clear()
            self.in_segment = True
            try:
                return original(x)
            finally:
                self.in_segment = False
        result, = self.graph.replay(("moe", name), run, (value,))
        return result

    def __enter__(self):
        self.stack = ExitStack()
        self.stack.enter_context(fast_reference())
        self.backends = self.stack.enter_context(grouped.grouped_expert_eval(self.model, backend="npu"))
        assert len(self.backends) == 26
        gmm = torch_npu.npu_grouped_matmul
        expert_weights = {weight.data_ptr() for layer in self.model.model.layers
                          if hasattr(layer, "block_sparse_moe")
                          for weight in layer.block_sparse_moe.moe_infer.weights}

        def grouped_matmul(inputs, weights, *args, **kwargs):
            if weights[0].data_ptr() in expert_weights:
                inputs = [self.qdq(inputs[0])]
                self.calls["expert_gmm"] += 1
            return gmm(inputs, weights, *args, **kwargs)
        self.stack.enter_context(patch.object(torch_npu, "npu_grouped_matmul", grouped_matmul))
        targets = []
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Linear) and name.startswith("model.layers.") and ".gate." not in name:
                targets.append(name)
                if ".experts." not in name:
                    original = module.forward
                    def forward(owner, value, original=original, name=name):
                        return self.linear(name, original, value)
                    self.stack.enter_context(patch.object(module, "forward", MethodType(forward, module)))
            if type(module).__name__ in {"KimiDeltaAttention", "KimiMLAAttention", "KimiSparseMoeBlock", "KimiMLP"}:
                handle = module.register_forward_pre_hook(self.clear)
                self.stack.callback(handle.remove)
            if type(module).__name__ == "KimiSparseMoeBlock":
                original = module.forward
                def forward(owner, value, original=original, name=name):
                    return self.moe(name, original, value)
                self.stack.enter_context(patch.object(module, "forward", MethodType(forward, module)))
        assert len(targets) == 20257, len(targets)
        self.targets = targets
        mla = type(next(layer.self_attn for layer in self.model.model.layers if not layer.is_linear_attn))
        # The checkpoint exposes no K/V hook; inject the shared quantizer at its forward boundary.
        source = textwrap.dedent(inspect.getsource(mla.forward))
        anchor = "    if past_key_values is not None:\n"
        assert source.count(anchor) == 1
        source = source.replace(anchor, "    key_states = perf_kv(key_states)\n    value_states = perf_kv(value_states)\n\n" + anchor)
        namespace = dict(mla.forward.__globals__, perf_kv=lambda x: self.qdq(x, kv=True))
        exec(compile(source, inspect.getsourcefile(mla), "exec"), namespace)
        for layer in self.model.model.layers:
            module = layer.self_attn
            if isinstance(module, mla):
                method = "_old_forward" if hasattr(module, "_old_forward") else "forward"
                self.stack.enter_context(patch.object(module, method, MethodType(namespace["forward"], module)))
        cache_type = mla.forward.__globals__["KimiDynamicCache"]
        update = cache_type.update
        def cache_update(cache, key, value, layer_idx, cache_kwargs=None):
            before_k, before_v = cache.key_cache[layer_idx], cache.value_cache[layer_idx]
            result = update(cache, key, value, layer_idx, cache_kwargs)
            if self.verify:
                assert torch.equal(result[0][:, :, -key.shape[-2]:], key)
                assert torch.equal(result[1][:, :, -value.shape[-2]:], value)
                self.calls["cache_write_exact"] += 1
                if before_k is not None:
                    assert torch.equal(result[0][:, :, :before_k.shape[-2]], before_k)
                    assert torch.equal(result[1][:, :, :before_v.shape[-2]], before_v)
                    self.calls["cache_history_exact"] += 1
            return result
        self.stack.enter_context(patch.object(cache_type, "update", cache_update))
        self.stack.callback(self.clear)
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)
