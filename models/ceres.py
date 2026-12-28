"""CERES — nền Graph WaveNet (Wu et al., IJCAI 2019; code gốc github.com/nnzhan/Graph-WaveNet, giấy phép MIT,
commit 6b162e8). Phần giữ nguyên của GWNet: khối TCN giãn nở có cổng (tanh ⊙ sigmoid), kết nối skip/residual,
BatchNorm, tích chập đồ thị khuếch tán bậc 2, ma trận kề tự học softmax(ReLU(E₁E₂)).

Phần nâng cấp cho dữ liệu WSN (Paper_CERES_APIN/tai_lieu/1_nen_tang/KIEN_TRUC.md):
  1. Đa view: 4 view mạng (routing / link / traffic / energy) có stem riêng, gộp bằng chú ý theo view tại mỗi
     (nút, bước) — trọng số view trả ra để giải thích.
  2. Môi trường là biến ngoại sinh, vào qua FiLM có cổng g = tanh(a), a = 0 lúc khởi tạo (đóng góp 0 chính xác).
  3. Đồ thị: khoảng cách (tĩnh) + tự học (GWNet) + cây định tuyến động theo bước (con → cha, cha → con) với trọng số
     cạnh học từ view liên kết.
  4. Đa nhiệm: head trạng thái 6 lớp và head hazard rời rạc thời gian còn lại (5 nguyên nhân × K bin).
  5. Dự đoán dày theo bước: không gộp thời gian ở cuối như GWNet dự báo; mỗi bước đầu ra chỉ nhìn `receptive_field`
     bước trước nó (nhân quả).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config as C
from data.graph import routing_supports, static_parent, undirected_supports, undirected_supports2


def perturb_inputs(model: nn.Module, *xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Chống quá khớp phía đầu vào (chỉ khi train): nhiễu Gauss σ = model.input_noise, dropout đặc trưng
    p = model.feat_drop. Dùng chung cho CERES và mọi baseline học sâu (cùng công thức huấn luyện)."""
    if not model.training:
        return xs
    out = []
    for x in xs:
        if getattr(model, "input_noise", 0.0) > 0:
            x = x + model.input_noise * torch.randn_like(x)
        if getattr(model, "feat_drop", 0.0) > 0:
            x = F.dropout(x, model.feat_drop, training=True)
        out.append(x)
    return tuple(out)


class TreeSupport:
    """Phản biện M13 — cài đặt THƯA của một support định tuyến (cùng phép toán với `routing_supports`, O(N) mỗi bước
    thay vì ma trận dày N×N). col (B, T, N): chỉ số cha 0..N−1, N = sink / không tuyến; w (B, T, N) trọng số cạnh lên
    cha. up: x'_cha = Σ_{con} w_con x_con / (Σ w_con + 1); down: x'_con = x_cha · w_con / (w_con + 1)."""

    def __init__(self, col: torch.Tensor, w: torch.Tensor, direction: str):
        self.col, self.w, self.direction = col, w, direction

    def apply(self, x: torch.Tensor) -> torch.Tensor:             # x (B, C, N, T') căn theo bước cuối
        Bsz, Cc, N, T = x.shape
        col = self.col[:, -T:].transpose(1, 2)                     # (B, N, T')
        w = self.w[:, -T:].transpose(1, 2).to(x.dtype)
        if self.direction == "up":
            den = torch.zeros(Bsz, N + 1, T, device=x.device, dtype=x.dtype).scatter_add_(1, col, w) + 1.0
            num = torch.zeros(Bsz, Cc, N + 1, T, device=x.device, dtype=x.dtype)
            num.scatter_add_(2, col.unsqueeze(1).expand(-1, Cc, -1, -1), x * w.unsqueeze(1))
            return (num / den.unsqueeze(1))[:, :, :N].contiguous()
        xpad = torch.cat([x, x.new_zeros(Bsz, Cc, 1, T)], 2)
        xp = torch.gather(xpad, 2, col.unsqueeze(1).expand(-1, Cc, -1, -1))
        return (xp * (w / (w + 1.0)).unsqueeze(1)).contiguous()


def propagate(x: torch.Tensor, a) -> torch.Tensor:
    """nconv của GWNet mở rộng cho ma trận kề thay đổi theo bước. x (B, C, N, T); a (N, N) hoặc (B, T_a, N, N)
    căn theo bước CUỐI của x (TCN không đệm làm trục thời gian ngắn dần từ bên trái), hoặc TreeSupport (thưa)."""
    if isinstance(a, TreeSupport):
        return a.apply(x)
    if a.dim() == 2:
        return torch.einsum("bcvt,vw->bcwt", x, a).contiguous()
    return torch.einsum("bcvt,btvw->bcwt", x, a[:, -x.shape[-1]:]).contiguous()


class GraphConv(nn.Module):
    """`gcn` của GWNet: nối [x, A x, A² x, …] trên mọi ma trận kề rồi trộn bằng 1×1."""

    def __init__(self, c_in: int, c_out: int, dropout: float, n_supports: int, order: int = 2):
        super().__init__()
        self.mlp = nn.Conv2d((order * n_supports + 1) * c_in, c_out, kernel_size=(1, 1))
        self.dropout, self.order = dropout, order

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for a in supports:
            x1 = propagate(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = propagate(x1, a)
                out.append(x1)
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class CERES(nn.Module):
    def __init__(self, view_sizes: dict[str, int], n_env: int, static_adj: torch.Tensor | None,
                 use_env: bool = True, use_routing: bool = True, use_adaptive: bool = True,
                 fusion: str = "attention", cfg: dict | None = None, routing_mode: str = "dynamic",
                 env_mode: str = "film_gate", skip_mode: str = "gwnet", sparse_routing: bool = False):
        super().__init__()
        self.sparse_routing = sparse_routing                    # phản biện M13: support định tuyến dạng thưa
        cfg = {**C.MODEL, **(cfg or {})}
        d, R, Dc = cfg["d_view"], cfg["residual_channels"], cfg["dilation_channels"]
        S, E, k = cfg["skip_channels"], cfg["end_channels"], cfg["kernel_size"]
        self.dropout, self.blocks, self.layers = cfg["dropout"], cfg["blocks"], cfg["layers"]
        self.use_env, self.use_routing, self.use_adaptive = use_env, use_routing, use_adaptive

        # ---------------- 1. đa view
        self.view_names = list(view_sizes)
        edges = [0]
        for v in self.view_names:
            edges.append(edges[-1] + view_sizes[v])
        self.view_slices = {v: (edges[i], edges[i + 1]) for i, v in enumerate(self.view_names)}
        self.fusion = fusion
        # fusion: attention (mặc định) · mean = giữ bốn stem và nhánh trọng số cạnh, thay chú ý bằng trung bình đều
        # (nhận xét 6d) · concat = gộp sớm 48 kênh bằng một stem (thay cả stem lẫn nguồn trọng số cạnh)
        assert fusion in ("attention", "mean", "concat"), fusion
        if fusion in ("attention", "mean"):
            self.stems = nn.ModuleDict({v: nn.Sequential(nn.Conv2d(n, d, 1), nn.GELU(), nn.Conv2d(d, d, 1))
                                        for v, n in view_sizes.items()})
        if fusion == "attention":
            self.view_score = nn.Sequential(nn.Conv2d(d, d, 1), nn.Tanh(), nn.Conv2d(d, 1, 1))
        if fusion == "concat":                                  # ablation: gộp sớm như start_conv của GWNet gốc
            self.stem = nn.Sequential(nn.Conv2d(edges[-1], d, 1), nn.GELU(), nn.Conv2d(d, d, 1))

        # ---------------- 2. môi trường (FiLM có cổng)
        # env_mode (cắt bỏ cơ chế đưa môi trường vào, cùng vị trí sau gộp view):
        #   film_gate = FiLM có cổng tanh(a), a = 0 lúc khởi tạo (mặc định) · film = FiLM không cổng ·
        #   concat = nối [h ‖ e] rồi 1×1 · gated = h + σ(W[h ‖ e]) ⊙ e (cổng phụ thuộc đầu vào) ·
        #   view = môi trường là token thứ năm trong chú ý theo view
        assert env_mode in ("film_gate", "film", "concat", "gated", "view"), env_mode
        assert env_mode != "view" or fusion == "attention", "env_mode=view cần fusion=attention"
        self.env_mode = env_mode
        if use_env:
            if env_mode in ("film_gate", "film"):
                self.env_stem = nn.Sequential(nn.Conv2d(n_env, d, 1), nn.GELU(), nn.Conv2d(d, 2 * d, 1))
            else:
                self.env_enc = nn.Sequential(nn.Conv2d(n_env, d, 1), nn.GELU(), nn.Conv2d(d, d, 1))
            if env_mode == "film_gate":
                self.a_env = nn.Parameter(torch.zeros(1))
            elif env_mode == "concat":
                self.env_mix = nn.Conv2d(2 * d, d, 1)
            elif env_mode == "gated":
                self.env_gate_conv = nn.Conv2d(2 * d, d, 1)

        # ---------------- 3. đồ thị
        if static_adj is not None:
            self.register_buffer("static_adj", static_adj)
        else:
            self.static_adj = None
        # routing_mode (đối chứng TN2, cùng số support và số tham số): dynamic = cây có hướng theo từng bước (mặc định);
        # static = cây có hướng cố định (nút cha thường gặp nhất trên train A); undirected = cây động nhưng đối xứng,
        # cùng một ma trận ở hai ô; unweighted = cây động có hướng với trọng số cạnh ω = 1
        # undirected2 = cây động đối xứng với hai phép chuẩn hoá khác nhau ở hai ô (nhận xét 6c)
        assert routing_mode in ("dynamic", "static", "undirected", "undirected2", "unweighted"), routing_mode
        self.routing_mode = routing_mode
        if use_routing and routing_mode == "static":
            self.register_buffer("parent_static", torch.as_tensor(static_parent()))
        n_sup = int(static_adj is not None) + int(use_adaptive) + 2 * int(use_routing)
        if use_adaptive:
            n = static_adj.shape[0] if static_adj is not None else C.N_NODES
            self.nodevec1 = nn.Parameter(torch.randn(n, cfg["adaptive_dim"]))
            self.nodevec2 = nn.Parameter(torch.randn(cfg["adaptive_dim"], n))
        if use_routing:
            self.edge_gate = nn.Conv2d(d, 1, 1)                 # trọng số cạnh lên cha, từ view liên kết

        # ---------------- lõi Graph WaveNet
        self.start_conv = nn.Conv2d(d, R, kernel_size=(1, 1))
        self.filter_convs, self.gate_convs = nn.ModuleList(), nn.ModuleList()
        self.skip_convs, self.bn, self.gconv = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        receptive_field = 1
        for _ in range(self.blocks):
            additional_scope, dilation = k - 1, 1
            for _ in range(self.layers):
                self.filter_convs.append(nn.Conv2d(R, Dc, kernel_size=(1, k), dilation=dilation))
                self.gate_convs.append(nn.Conv2d(R, Dc, kernel_size=(1, k), dilation=dilation))
                self.skip_convs.append(nn.Conv2d(Dc, S, kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(R))
                self.gconv.append(GraphConv(Dc, R, self.dropout, n_sup, cfg["gcn_order"]))
                dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
        self.receptive_field = receptive_field
        # skip_mode (phản biện M13): gwnet = nhánh skip lấy TRƯỚC tích chập đồ thị như GWNet gốc (tích chập đồ thị của
        # lớp cuối không tới đầu ra); post = lấy SAU tích chập đồ thị + residual + BN, mọi lớp đều tới đầu ra.
        assert skip_mode in ("gwnet", "post"), skip_mode
        assert skip_mode == "gwnet" or R == Dc, "skip_mode=post cần residual_channels == dilation_channels"
        self.skip_mode = skip_mode
        self.end_conv_1 = nn.Conv2d(S, E, kernel_size=(1, 1))

        # ---------------- 4. hai head
        self.state_head = nn.Conv2d(E, C.N_CLASSES, kernel_size=(1, 1))
        self.hazard_head = nn.Conv2d(E, len(C.CAUSES) * C.N_BINS, kernel_size=(1, 1))

    # ------------------------------------------------------------------
    def env_gate(self) -> float:
        return float(torch.tanh(self.a_env)) if self.use_env and self.env_mode == "film_gate" else 0.0

    def forward(self, x_net: torch.Tensor, x_env: torch.Tensor, parent: torch.Tensor) -> dict:
        """x_net (B, W, N, F) · x_env (B, W, N, E) · parent (B, W, N) với W ≥ receptive_field.
        Trả về logit cho L = W − receptive_field + 1 bước CUỐI: state (B, L, N, 6), hazard (B, L, N, 5, K)."""
        Bsz, W, N, _ = x_net.shape
        assert W >= self.receptive_field, f"cửa sổ {W} < trường nhìn {self.receptive_field}"
        x_net, x_env = perturb_inputs(self, x_net, x_env)
        x = x_net.permute(0, 3, 2, 1)                                   # (B, F, N, W)
        V = len(self.view_names)
        xe = x_env.permute(0, 3, 2, 1)                                  # (B, E, N, W)
        if self.fusion == "attention":
            h_views = {v: self.stems[v](x[:, s:e]) for v, (s, e) in self.view_slices.items()}
            tokens = [h_views[v] for v in self.view_names]
            if self.use_env and self.env_mode == "view":
                tokens.append(self.env_enc(xe))
                V += 1
            hv = torch.stack(tokens, 1)                                 # (B, V, d, N, W)
            score = self.view_score(hv.flatten(0, 1)).view(Bsz, V, 1, N, W)
            alpha = torch.softmax(score, dim=1)
            h = (alpha * hv).sum(1)                                     # (B, d, N, W)
            h_link = h_views["link"]
        elif self.fusion == "mean":
            h_views = {v: self.stems[v](x[:, s:e]) for v, (s, e) in self.view_slices.items()}
            h = torch.stack([h_views[v] for v in self.view_names], 1).mean(1)
            h_link = h_views["link"]
            alpha = torch.full((Bsz, V, 1, N, W), 1.0 / V, device=x.device, dtype=h.dtype)
        else:
            h = self.stem(x)
            h_link = h
            alpha = torch.full((Bsz, V, 1, N, W), 1.0 / V, device=x.device, dtype=h.dtype)

        if self.use_env and self.env_mode in ("film_gate", "film"):
            g = torch.tanh(self.a_env) if self.env_mode == "film_gate" else 1.0
            gamma, beta = self.env_stem(xe).chunk(2, dim=1)
            h = h * (1 + g * gamma) + g * beta
        elif self.use_env and self.env_mode == "concat":
            h = self.env_mix(torch.cat([h, self.env_enc(xe)], 1))
        elif self.use_env and self.env_mode == "gated":
            e = self.env_enc(xe)
            h = h + torch.sigmoid(self.env_gate_conv(torch.cat([h, e], 1))) * e

        supports: list[torch.Tensor] = []
        if self.static_adj is not None:
            supports.append(self.static_adj)
        if self.use_adaptive:
            supports.append(F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1))
        if self.use_routing:
            w = torch.sigmoid(self.edge_gate(h_link))[:, 0].transpose(1, 2)            # (B, W, N)
            if self.routing_mode == "unweighted":
                w = torch.ones_like(w)
            if self.routing_mode == "static":
                parent = self.parent_static.view(1, 1, N).expand(Bsz, W, N)
            if self.routing_mode == "undirected":
                sym = undirected_supports(parent, w)
                supports += [sym, sym]
            elif self.routing_mode == "undirected2":
                supports += list(undirected_supports2(parent, w))
            elif self.sparse_routing:
                col = torch.where(parent >= 1, parent - 1, torch.full_like(parent, N)).long()
                supports += [TreeSupport(col, w, "up"), TreeSupport(col, w, "down")]
            else:
                up, down = routing_supports(parent, w)
                supports += [up, down]

        x = self.start_conv(h)
        skip = 0
        for i in range(self.blocks * self.layers):
            residual = x
            x = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))
            if self.skip_mode == "gwnet":
                s = self.skip_convs[i](x)
                skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)
            x = self.gconv[i](x, supports)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
            if self.skip_mode == "post":
                s = self.skip_convs[i](x)
                skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)

        z = F.relu(self.end_conv_1(F.relu(skip)))                     # (B, E, N, L)
        L = z.shape[-1]
        state = self.state_head(z).permute(0, 3, 2, 1)                  # (B, L, N, 6)
        hazard = self.hazard_head(z).view(Bsz, len(C.CAUSES), C.N_BINS, N, L).permute(0, 4, 3, 1, 2)
        return dict(state=state, hazard=hazard, view_weights=alpha[..., -L:].squeeze(2).permute(0, 3, 2, 1))
