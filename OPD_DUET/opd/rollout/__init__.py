"""Rollout subpackage: rollout backends for student generation.

`HFGenerator` (the default) runs `model.generate(...)` in-process — simple
but suffers from per-rank straggler when batch contains long samples.

`VLLMClient` offloads generation to a remote vLLM OpenAI-compatible server,
which uses PagedAttention + continuous batching to eliminate the straggler
at the cost of running a separate `vllm serve` process.
"""
from opd.rollout.vllm_client import VLLMClient

__all__ = ["VLLMClient"]
