"""Điểm zero-shot của một lượt CERES trên val thích nghi của khối B (15 % cuối phần thích nghi) — mốc cho bảng CL.

    python tools/zeroshot_adapt_val.py --name reg_r1_wd
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.dataset import Normalizer, WindowData
from evaluation.runner import predict_part, quick_scores
from predict import load_model
from train_cl import apply_cl_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    name = ap.parse_args().name
    model, cfg = load_model(name, "cuda")
    norms = dict(norm_net=Normalizer(cfg["norm_net"]), norm_env=Normalizer(cfg["norm_env"]))
    dB = WindowData("B", model.receptive_field, C.OUT_STEPS, "cuda", **norms)
    apply_cl_split(dB)
    cw = torch.as_tensor(cfg["class_weights"], device="cuda")
    q = quick_scores(predict_part(model, dB, "adapt_val", cw, cfg["lambda_surv"], cfg["lambda_state"],
                                  keep_hazard=True), dB)
    (C.RESULTS_DIR / name / "zeroshot_adapt_val.json").write_text(json.dumps(q, indent=1))
    print(name, "zero-shot adapt_val:", {k: round(v, 4) for k, v in q.items()})


if __name__ == "__main__":
    main()
