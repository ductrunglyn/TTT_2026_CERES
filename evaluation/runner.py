"""Chạy mô hình dự đoán dày trên nguyên một phần (val / test / adapt) và chấm nhanh (dùng khi chọn epoch)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from evaluation.metrics import classification, survival
from models.losses import ceres_loss, survival_curve

CHUNK = 8192                       # bước dự đoán mỗi lượt; cắt dải dài để vừa bộ nhớ — kết quả không đổi (nhân quả)


@torch.no_grad()
def predict_part(model, data, part: str, cls_w: torch.Tensor | None = None, lambda_surv: float = 1.0,
                 lambda_state: float = 1.0, keep_hazard: bool = True) -> dict:
    """Mỗi dải liền của `part` chạy theo từng khúc ≤ CHUNK bước, mỗi khúc kèm đủ ngữ cảnh phía trước ⇒ mọi bước có
    đúng một dự đoán nhân quả. Trả t (S,), prob (S, N, 6), hazard (S, N, 5, K) float16 hoặc None, loss trung bình."""
    model.eval()
    spans = data.runs(part)
    ts, probs, hazs = [], [], []
    loss_sum, n_tok = 0.0, 0
    for s, e in spans:
        for a in range(s, e, CHUNK):
            b = data.batch([a], length=min(CHUNK, e - a))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b["x_net"].is_cuda):
                out = model(b["x_net"], b["x_env"], b["parent"])
            if cls_w is not None:
                loss, _ = ceres_loss(out, b, cls_w, lambda_surv, lambda_state)
                k = int((b["y"] != C.IGNORE).sum())
                loss_sum, n_tok = loss_sum + float(loss) * k, n_tok + k
            ts.append(b["t_index"][0].cpu().numpy())
            probs.append(torch.softmax(out["state"].float(), -1)[0].cpu().numpy())
            if keep_hazard and out.get("hazard") is not None:
                hazs.append(out["hazard"][0].to(torch.float16).cpu().numpy())
    return dict(spans=spans, t=np.concatenate(ts), prob=np.concatenate(probs),
                hazard=np.concatenate(hazs) if hazs else None, loss=loss_sum / max(n_tok, 1))


def surv_at_truth(hazard: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Đường sống sót của head ĐÚNG nguyên nhân tại các nút–bước bất thường thật. Trả (mặt nạ (S, N), surv (M, K))."""
    anom = y > 0
    h = hazard[anom][np.arange(int(anom.sum())), y[anom] - 1].astype(np.float32)
    return anom, survival_curve(torch.as_tensor(h)).numpy()


def quick_scores(pred: dict, data) -> dict:
    """Chấm nhanh khi chọn epoch: macro-F1, PR-AUC nhị phân, C-index (không giải mã đợt)."""
    t = pred["t"]
    y = data.y.cpu().numpy()[t]
    res = dict(loss=pred["loss"])
    cls = classification(y.reshape(-1), pred["prob"].reshape(-1, C.N_CLASSES))
    res.update(macro_f1=cls["macro_f1"], binary_pr_auc=cls["binary_pr_auc"])
    if pred["hazard"] is not None:
        anom, surv = surv_at_truth(pred["hazard"], y)
        res["c_index"] = survival(surv, data.t_rem.cpu().numpy()[t][anom],
                                  data.censored.cpu().numpy()[t][anom])["c_index"]
    return res
