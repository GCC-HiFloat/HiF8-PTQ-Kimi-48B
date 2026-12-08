"""Reuse Kimi's validated shared QDQ and MoE/Linear graphs with recipe-specific MLA rules."""
from contextlib import contextmanager
import inspect
import textwrap
import time
from types import MethodType
from unittest.mock import patch

import torch

from ..model import KIMI_MLA_LAYERS as MLA_LAYERS, memory, sync
from hif8_lab.quantization import formats

from .shared_runtime import Runtime as BaseRuntime


class GraphRuntime(BaseRuntime):
    def linear(self, name, original, value):
        if self.mode == "graph" and not self.in_segment and value.numel() // value.shape[-1] <= 16:
            def run(x):
                self.clear()
                return original(self.qdq(x))
            result, = self.graph.replay(("linear", name), run, (value,))
            return result
        return super().linear(name, original, value)


class HybridRuntime(GraphRuntime):
    hybrid = False
    long_prefill = False

    def qdq(self, value, kv=False):
        mode = self.mode
        if self.hybrid and self.long_prefill and not kv:
            self.mode = "shared"
        try:
            return super().qdq(value, kv)
        finally:
            self.mode = mode


class Runtime(HybridRuntime):
    def __init__(self, model, graph_class, rules=None):
        super().__init__(model, graph_class)
        self.rules, self.audit = rules, None
        self.hybrid = True
        self.kv_report = None
        self.warmed_batches = set()
        self.verify_graph = False
        self.graph.report.update(mode="kimi_moe_linear_graph", decode_batch_size=8,
                                 fallback="prefill or more than 16 rows stays eager")

    def qdq(self, value, kv=False):
        if self.rules is None:
            return value
        return super().qdq(value, kv)

    def heads(self, value, rule):
        shape = value.shape
        args = (value.reshape(-1, shape[-1]), float(rule["scaling"] == "std"), rule.get("alpha", 1.0),
                float(rule["center"] == "mean"), "hif8", shape[-1])
        options = {"amax_target": rule.get("amax_target")}
        with formats.hif8_backend("triton" if self.mode in {"kernel", "graph"} else "reference"):
            result = formats.quantize_rows_rule(*args, **options).reshape(shape)
        if self.verify:
            with formats.hif8_backend("reference"):
                expected = formats.quantize_rows_rule(*args, **options).reshape(shape)
            assert torch.equal(result, expected), ("MLA QDQ", shape, rule)
            self.calls["kv_exact"] += 1
        self.calls["kv_qdq"] += 1
        return result

    def kv(self, module, key, value, cache):
        layer = module.layer_idx
        assert layer in MLA_LAYERS and key.shape[-1] == 192 and value.shape[-1] == 128
        if self.rules is None:
            return key, value
        qk, qv = self.heads(key, self.rules[layer]["k"]), self.heads(value, self.rules[layer]["v"])
        if self.kv_report is not None:
            self.kv_report["cached_calls" if cache is not None else "proxy_calls"][MLA_LAYERS.index(layer)] += 1
        if self.audit is not None:
            self.audit(layer, key, value, qk, qv, cache)
        return qk, qv

    def __enter__(self):
        super().__enter__()
        mla = type(self.model.model.layers[MLA_LAYERS[0]].self_attn)
        # The checkpoint exposes no K/V hook; inject the calibrated rule at its forward boundary.
        source = textwrap.dedent(inspect.getsource(mla.forward))
        anchor = "    if past_key_values is not None:\n"
        assert source.count(anchor) == 1
        source = source.replace(anchor, "    key_states, value_states = campaign_kv(self, key_states, value_states, past_key_values)\n\n" + anchor)
        namespace = dict(mla.forward.__globals__, campaign_kv=self.kv)
        exec(compile(source, inspect.getsourcefile(mla), "exec"), namespace)
        for layer in MLA_LAYERS:
            module = self.model.model.layers[layer].self_attn
            method = "_old_forward" if hasattr(module, "_old_forward") else "forward"
            self.stack.enter_context(patch.object(module, method, MethodType(namespace["forward"], module)))

        def input_stage(_model, args, kwargs):
            values = kwargs.get("input_ids", args[0] if args else None)
            assert values is not None
            self.long_prefill = values.shape[1] > 1 and values.numel() >= 512

        handle = self.model.register_forward_pre_hook(input_stage, with_kwargs=True)
        self.stack.callback(handle.remove)
        replay = self.graph.replay

        def checked_replay(name, function, tensors, keepalive=()):
            result = replay(name, function, tensors, keepalive)
            if self.verify_graph:
                expected = function(*tensors)
                expected = expected if isinstance(expected, tuple) else (expected,)
                assert all(torch.equal(a, b) for a, b in zip(result, expected, strict=True)), name
                self.calls["graph_output_exact"] += 1
            return result

        self.graph.replay = checked_replay
        return self

    @contextmanager
    def execution(self, enabled, *, generation=False, audit=None):
        previous = self.mode, self.kv_report, self.audit
        self.mode = "graph" if enabled and generation else "kernel" if enabled else "reference"
        self.clear()
        self.audit = audit
        report = None if self.rules is None else {
            "layer_indices": list(MLA_LAYERS), "key_head_dim": 192, "value_head_dim": 128,
            "cached_calls": [0] * 7, "proxy_calls": [0] * 7,
            "q_quantized": False, "p_quantized": False, "KDA_state_quantized": False}
        self.kv_report = report
        try:
            yield report
        finally:
            self.clear()
            self.mode, self.kv_report, self.audit = previous

    def generate(self, lm, original, context, max_length, stop, **kwargs):
        forwards = []
        handle = self.model.register_forward_hook(lambda *_: forwards.append(1))
        warmup = 0
        try:
            batch = (context.shape[0], str(context.device), torch.npu.current_stream(context.device).npu_stream)
            if self.mode == "graph" and batch not in self.warmed_batches:
                self.graph.frozen = False
                options = dict(kwargs)
                options.pop("max_new_tokens", None)
                options["min_new_tokens"] = 3
                original(lm, context, context.shape[1] + 3, [], **options)
                sync()
                warmup = len(forwards)
                self.graph.report["warmup_forwards"] += warmup
                self.warmed_batches.add(batch)
            self.graph.frozen = True
            sync()
            begin = time.monotonic()
            result = original(lm, context, max_length, stop, **kwargs)
            sync()
            seconds = time.monotonic() - begin
        finally:
            handle.remove()
        row = {"shape": list(context.shape), "steps": result.shape[1] - context.shape[1],
               "capped": result.shape[1] >= max_length, "seconds": seconds,
               "warmup_forwards": warmup, "actual_forwards": len(forwards), "memory": memory()}
        assert row["actual_forwards"] == row["steps"] + warmup
        lm.generation_batches.append(row)
        print("GENERATION_BATCH", row, flush=True)
        return result
