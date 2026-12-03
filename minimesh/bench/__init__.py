"""Controlled inference workloads and trace-derived research metrics."""

DENSE_CASES = ("pp_blocking", "pp_overlap_bf16", "pp_adaptive_int8", "pp_adaptive", "speculative")
EP_CASES = ("ep_uniform", "ep_shadow")
CASES = DENSE_CASES + EP_CASES + ("ep_qwen35_moe", "qwen35_tp_ring")
