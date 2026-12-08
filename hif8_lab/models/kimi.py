"""Compatibility for the local Kimi checkpoint's legacy FLA gate signature."""
def legacy_kda_gate(g, a_log, head_dim, g_bias=None):
    from fla.ops.kda.gate import fused_kda_gate
    return fused_kda_gate(g.unflatten(-1, (-1, head_dim)), a_log.flatten(), dt_bias=g_bias)
