"""HTTP client for a remote vLLM OpenAI-compatible server.

Used by `OPDTrainer.training_step` (when `cfg.use_vllm=True`) to offload
student `generate(...)` to a process that does PagedAttention + continuous
batching. This eliminates the per-rank rollout straggler that plain HF
`model.generate` suffers from when batch samples have very different
generation lengths.

Endpoints assumed (vLLM 0.5+ OpenAI server):
  - POST {base}/v1/completions          → token-level generation
  - POST {base}/v1/load_lora_adapter    → hot-load a LoRA from a local path
  - POST {base}/v1/unload_lora_adapter  → unload a LoRA

LoRA hot-reload behaviour: vLLM caches by adapter name. If you call
load_lora_adapter with the same name pointing to a new path, the server
swaps the weights in place — that's how we keep the rollout policy in sync
with the trainer.
"""
from __future__ import annotations

import time
from typing import List, Optional

import requests
import torch


class VLLMClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout: float = 600.0,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # health
    # ------------------------------------------------------------------
    def health_check(self) -> None:
        """Raise if the server is not reachable / not healthy."""
        url = f"{self.base_url}/health"
        r = self._session.get(url, timeout=10.0)
        r.raise_for_status()

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt_token_ids: List[List[int]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        eos_token_ids: Optional[List[int]] = None,
        pad_token_id: int,
        lora_name: Optional[str] = None,
    ) -> torch.Tensor:
        """Send a batch of pre-tokenized prompts; return a left-aligned
        token-id tensor of generated continuations only (NOT including the
        prompt).

        Returns:
            generated_ids: [B, L_gen] long tensor, right-padded with
                           `pad_token_id`. L_gen ≤ max_new_tokens.
        """
        url = f"{self.base_url}/v1/completions"
        payload = {
            "model": lora_name or self.model_name,
            "prompt": prompt_token_ids,        # vLLM accepts list[list[int]]
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": 1,
            "stream": False,
            "return_tokens_as_token_ids": True,
            "logprobs": 1,
        }
        if eos_token_ids:
            payload["stop_token_ids"] = list(eos_token_ids)

        resp = self._post_with_retry(url, payload)
        data = resp.json()

        # `choices` is parallel to the input `prompt` list (one per prompt).
        # When `return_tokens_as_token_ids` is set, vLLM stuffs the int ids
        # into `text` as strings like "token_id:1234"; we prefer the
        # `token_ids` field directly when the server populates it.
        seqs: List[List[int]] = []
        for choice in data["choices"]:
            tok_ids = self._extract_token_ids(choice)
            seqs.append(tok_ids)

        # right-pad to common length
        max_len = max((len(s) for s in seqs), default=0)
        if max_len == 0:
            # vLLM returned nothing (shouldn't happen) — return single-pad column
            return torch.full((len(seqs), 1), pad_token_id, dtype=torch.long)
        out = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            if s:
                out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    @staticmethod
    def _extract_token_ids(choice: dict) -> List[int]:
        """Pull token ids out of a vLLM completion choice.

        Two paths depending on vLLM version / flag:
          1) choice["token_ids"] populated directly (newer vLLM)
          2) choice["logprobs"]["tokens"] are strings like "token_id:1234"
        """
        if "token_ids" in choice and choice["token_ids"]:
            return list(choice["token_ids"])
        lp = choice.get("logprobs") or {}
        toks = lp.get("tokens") or []
        ids = []
        for t in toks:
            if isinstance(t, str) and t.startswith("token_id:"):
                try:
                    ids.append(int(t.split(":", 1)[1]))
                except ValueError:
                    continue
        return ids

    # ------------------------------------------------------------------
    # LoRA hot reload
    # ------------------------------------------------------------------
    def load_lora(self, lora_name: str, lora_path: str) -> None:
        """(Re)load a LoRA adapter at `lora_path` under `lora_name`.

        vLLM swaps the cached adapter in place if the name already exists,
        which is how we keep the rollout policy synced with the trainer.
        Server must have been started with `--enable-lora`.
        """
        url = f"{self.base_url}/v1/load_lora_adapter"
        payload = {"lora_name": lora_name, "lora_path": lora_path}
        self._post_with_retry(url, payload)

    def unload_lora(self, lora_name: str) -> None:
        url = f"{self.base_url}/v1/unload_lora_adapter"
        payload = {"lora_name": lora_name}
        try:
            self._post_with_retry(url, payload)
        except Exception:
            # Best-effort: server may be down or adapter not loaded.
            pass

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _post_with_retry(self, url: str, payload: dict) -> requests.Response:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                r = self._session.post(url, json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                time.sleep(self.retry_backoff * (attempt + 1))
        raise RuntimeError(
            f"vLLM request failed after {self.max_retries} retries: "
            f"url={url} last_err={last_err!r}"
        )
