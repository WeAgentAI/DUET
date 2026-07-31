"""α/β warmup scheduler.

Three-phase ramp:
  step <= n1:           pure SFT
  n1 < step <= n2:      α linearly ramps from 0 -> target
  n2 < step <= n3:      β_rkld linearly ramps from 0 -> target
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


def _ramp(step: int, lo: int, hi: int) -> float:
    if step <= lo:
        return 0.0
    if step >= hi:
        return 1.0
    return (step - lo) / max(1, hi - lo)


@dataclass
class LossWeightScheduler:
    cfg: "object"   # OPDConfig

    def weights_at(self, step: int) -> Dict[str, float]:
        c = self.cfg
        s_ab   = _ramp(step, c.warmup_steps_n1, c.warmup_steps_n2)
        s_rkld = _ramp(step, c.warmup_steps_n2, c.warmup_steps_n3)
        return {
            "alpha":         c.alpha * s_ab,
            "beta_rkld":     c.beta_rkld * s_rkld,
            "beta_neg":      c.beta_neg * s_ab,
            "lambda_kd":     c.lambda_kd,
            "lambda_kd_reverse": c.lambda_kd_reverse,
            "lambda_normal_tk":  c.lambda_normal_tk,
            "lambda_aligndistil": c.lambda_aligndistil,
            "lambda_skl":    c.lambda_skl,
            "lambda_tip":    c.lambda_tip,
            "lambda_npo":    c.lambda_npo    * s_ab,
            "lambda_simnpo": c.lambda_simnpo * s_ab,
        }
