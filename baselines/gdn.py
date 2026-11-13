"""Baseline đơn nhiệm (một phần đầu ra 1 — phát hiện nhị phân, KHÔNG giám sát): GDN (Deng & Hooi, AAAI 2021;
github.com/d-ailin/GDN commit 9853899, MIT). Viết lại `GDN` + `GraphLayer` ở dạng dày (không cần torch_geometric):
đồ thị top-k theo cosine của embedding cảm biến, chú ý kiểu GAT trên [W x ‖ v], BatchNorm + ReLU, nhân embedding,
OutLayer dự báo giá trị kế tiếp. Siêu tham số theo run.sh gốc: cửa sổ 5, dim 64, top-k 5, out_layer_inter_dim 128,
out_layer_num 1, lr 1e-3, decay 0.

Áp dụng: "cảm biến" = 58 biến của MỘT nút WSN, mô hình dùng chung cho 40 nút. Học dự báo x_t từ x_{t−5..t−1} trên
mọi bước train (không dùng nhãn). Điểm bất thường như gốc: |sai số| chuẩn hoá theo trung vị / IQR từng biến, lấy max
theo biến, làm mượt trung bình 4 bước gần nhất. Khác gốc: trung vị / IQR lấy trên sai số VAL (bản gốc lấy trên chính
tập test) để không dùng thông tin test.

    python baselines/gdn.py --name base_gdn
    python baselines/gdn.py --name base_gdn --predict-test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.dataset import Normalizer, WindowData

WIN, DIM, TOPK, INTER = 5, 64, 5, 128
BEFORE_NUM = 3                                       # làm mượt: trung bình [i − 3, i]


class GraphLayer(nn.Module):
    def __init__(self, in_channels, out_channels, negative_slope=0.2):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.att_i = nn.Parameter(torch.empty(1, out_channels))
        self.att_j = nn.Parameter(torch.empty(1, out_channels))
        self.att_em_i = nn.Parameter(torch.zeros(1, out_channels))
        self.att_em_j = nn.Parameter(torch.zeros(1, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_i)
        nn.init.xavier_uniform_(self.att_j)

    def forward(self, x, nbr, emb):
        """x (B, S, w) · nbr (S, k+1) chỉ số hàng xóm gồm chính nó · emb (S, d)."""
        h = self.lin(x)                                            # (B, S, d)
        hj = h[:, nbr]                                             # (B, S, k+1, d)
        ei, ej = emb.unsqueeze(1), emb[nbr]                        # (S, 1, d), (S, k+1, d)
        a_i = (h.unsqueeze(2) * self.att_i).sum(-1) + (ei * self.att_em_i).sum(-1)
        a_j = (hj * self.att_j).sum(-1) + (ej * self.att_em_j).sum(-1)
        alpha = torch.softmax(F.leaky_relu(a_i + a_j, self.negative_slope), dim=-1)
        return (alpha.unsqueeze(-1) * hj).sum(2) + self.bias


class GDN(nn.Module):
    def __init__(self, node_num: int, dim=DIM, input_dim=WIN, topk=TOPK, inter=INTER):
        super().__init__()
        self.embedding = nn.Embedding(node_num, dim)
        nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))
        self.gnn = GraphLayer(input_dim, dim)
        self.bn_gnn = nn.BatchNorm1d(dim)
        self.bn_outlayer_in = nn.BatchNorm1d(dim)
        self.dp = nn.Dropout(0.2)
        self.out_layer = nn.Linear(dim, 1)                         # out_layer_num = 1
        self.topk = topk

    def forward(self, x):                                          # (B, S, w)
        w = self.embedding.weight.detach()
        cos = (w @ w.T) / (w.norm(dim=-1).view(-1, 1) * w.norm(dim=-1).view(1, -1))
        # gốc: top-k gồm cả chính nó (cos = 1), rồi remove_self_loops + add_self_loops ⇒ k − 1 hàng xóm + chính nó
        eye = torch.eye(len(w), device=x.device)
        others = torch.topk(cos - 2 * eye, self.topk - 1, dim=-1)[1]
        nbr = torch.cat([torch.arange(len(w), device=x.device).view(-1, 1), others], 1)
        h = self.gnn(x, nbr, self.embedding.weight)
        h = F.relu(self.bn_gnn(h.transpose(1, 2)).transpose(1, 2))
        out = h * self.embedding.weight
        out = F.relu(self.bn_outlayer_in(out.transpose(1, 2)).transpose(1, 2))
        return self.out_layer(self.dp(out)).squeeze(-1)           # (B, S)


def windows(x: torch.Tensor, t: torch.Tensor):
    """x (T, N, S) → đầu vào (len(t)·N, S, WIN) từ các bước t − WIN … t − 1 và đích (len(t)·N, S) tại t."""
    idx = t.view(-1, 1) - WIN + torch.arange(WIN, device=x.device).view(1, -1)
    inp = x[idx].permute(0, 2, 3, 1).reshape(-1, x.shape[2], WIN)
    return inp, x[t].reshape(-1, x.shape[2])


@torch.no_grad()
def abs_errors(model, x, steps):
    model.eval()
    out = []
    for i in range(0, len(steps), 2048):
        t = torch.as_tensor(steps[i:i + 2048], device=x.device)
        inp, tgt = windows(x, t)
        out.append((model(inp) - tgt).abs().view(len(t), C.N_NODES, -1).cpu().numpy())
    return np.concatenate(out)                                     # (S, N, 58)


def scores(err, med, iqr, spans_len):
    s = ((err - med) / (np.abs(iqr) + 1e-2)).max(-1)               # (S, N)
    out = np.zeros_like(s)
    a = 0
    for L in spans_len:                                            # làm mượt nhân quả trong từng dải
        c = np.cumsum(np.concatenate([np.zeros((1, s.shape[1])), s[a:a + L]]), 0)
        i = np.arange(L)
        lo = np.maximum(i - BEFORE_NUM, 0)
        out[a:a + L] = (c[i + 1] - c[lo]) / (i + 1 - lo)[:, None]
        a += L
    return out


def all_steps(data, part):
    spans = data.runs(part)
    return spans, np.concatenate([np.arange(s, e) for s, e in spans]), [e - s for s, e in spans]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base_gdn")
    ap.add_argument("--predict-test", action="store_true")
    args = ap.parse_args()
    out = C.RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(C.SEED)
    S = sum(len(v) for v in C.VIEWS.values()) + len(C.ENV)
    model = GDN(S).to(dev)

    if args.predict_test:
        cfg = json.loads((out / "config.json").read_text())
        data = WindowData("B", C.LOOKBACK, 1, dev, Normalizer(cfg["norm_net"]), Normalizer(cfg["norm_env"]))
        x = torch.cat([data.x_net, data.x_env], -1)
        model.load_state_dict(torch.load(out / "model.pt"))
        spans, steps, lens = all_steps(data, "test")
        sc = scores(abs_errors(model, x, steps), np.asarray(cfg["median"]), np.asarray(cfg["iqr"]), lens)
        np.savez(out / "pred_test.npz", t=steps, score=sc.astype(np.float32), spans=np.asarray(spans))
        return

    data = WindowData("A", C.LOOKBACK, 1, dev)
    x = torch.cat([data.x_net, data.x_env], -1)                    # (T, N, 58)
    tr = data.window_starts("train")
    _, va, va_lens = all_steps(data, "val")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
    rng = np.random.default_rng(C.SEED)
    best, bad, hist = np.inf, 0, []
    for ep in range(C.TRAIN["epochs"]):
        model.train()
        tic = time.time()
        for _ in range(250):
            inp, tgt = windows(x, torch.as_tensor(rng.choice(tr, 32), device=dev))   # 32 bước × 40 nút
            loss = F.mse_loss(model(inp), tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vl = float((abs_errors(model, x, va[::4]) ** 2).mean())
        hist.append(dict(epoch=ep, train_mse=float(loss), val_mse=vl, sec=time.time() - tic))
        print(json.dumps(hist[-1]), flush=True)
        if vl < best:
            best, bad = vl, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= C.TRAIN["patience"]:
                break
    model.load_state_dict(torch.load(out / "model.pt"))
    err = abs_errors(model, x, va)
    med = np.median(err.reshape(-1, S), 0)
    iqr = np.subtract(*np.percentile(err.reshape(-1, S), [75, 25], 0))
    np.savez(out / "pred_val.npz", t=va, score=scores(err, med, iqr, va_lens).astype(np.float32),
             spans=np.asarray(data.runs("val")))
    (out / "config.json").write_text(json.dumps(dict(model="gdn", median=med.tolist(), iqr=iqr.tolist(),
                                                     norm_net=data.norm_net.stats, norm_env=data.norm_env.stats),
                                                indent=1))
    (out / "best.json").write_text(json.dumps(min(hist, key=lambda r: r["val_mse"])))


if __name__ == "__main__":
    main()
