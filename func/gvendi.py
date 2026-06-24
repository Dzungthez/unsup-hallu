"""G-Vendi: gradient-based diversity metric for hallucination detection.

Adapted from vendi-grpo/analysis/sem_entropy_vs_gvendi/03b_grad_ffn.py and 04_compute_scores.py.

For each response, we run 1 forward + 1 backward through the model's last FFN layer
(down_proj) to get a per-response gradient feature vector. G-Vendi then measures the
diversity of these gradient features across N responses via eigenvalue decomposition.

High G-Vendi = gradient directions are diverse = model is uncertain = likely hallucinating.
"""

import numpy as np
import torch
import torch.nn.functional as F


def rademacher_projection(d, H, seed, device, dtype=torch.float32):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    signs = torch.randint(0, 2, (d, H), generator=gen, dtype=torch.int8) * 2 - 1
    return signs.to(device=device, dtype=dtype) / (float(d) ** 0.5)


def get_gvendi_feature(model, input_ids, response_token_ids, P_o, P_i, device):
    """Compute a single G-Vendi gradient feature for one response.

    Runs 1 forward + 1 backward on the last FFN layer (down_proj).
    Uses Kronecker projection to compress the 50M-dim gradient to d=1024.

    Args:
        model: CausalLM with model.model.layers[-1].mlp.down_proj
        input_ids: (1, prompt_len) long tensor on device
        response_token_ids: list[int] of response token ids
        P_o: (d_o, H) Rademacher projection for hidden dim
        P_i: (d_i, I) Rademacher projection for intermediate dim
        device: torch device

    Returns:
        feature: (d,) float32 numpy array, unit-norm, or None if failed
    """
    if len(response_token_ids) == 0:
        return None

    resp_tensor = torch.tensor(response_token_ids, dtype=torch.long, device=device)
    full_ids = torch.cat([input_ids[0], resp_tensor]).unsqueeze(0)  # (1, P+T)
    P = input_ids.shape[1]
    L = full_ids.shape[1]
    T = L - P
    if T <= 0:
        return None

    last_layer = model.model.layers[-1]
    down_proj = last_layer.mlp.down_proj

    captured = {}

    def pre_hook(_m, args):
        captured["h_in"] = args[0].detach()

    def fwd_hook(_m, _inputs, output):
        captured["out_tensor"] = output
        def grad_hook(g):
            captured["delta_out"] = g.detach()
        output.register_hook(grad_hook)

    pre_handle = down_proj.register_forward_pre_hook(pre_hook)
    fwd_handle = down_proj.register_forward_hook(fwd_hook)

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=full_ids, use_cache=False)
        logits = out.logits[0].float()          # (L, V)
        labels = full_ids[0].roll(-1, dims=0)
        rs, re_ = P - 1, L - 1                 # response window
        log_probs = F.log_softmax(logits[rs:re_], dim=-1)
        labels_r = labels[rs:re_]
        loss = -log_probs.gather(1, labels_r.unsqueeze(1)).squeeze(1).sum()
        loss.backward()
    finally:
        pre_handle.remove()
        fwd_handle.remove()

    h_in_full = captured.get("h_in")
    delta_out_full = captured.get("delta_out")
    if h_in_full is None or delta_out_full is None:
        model.zero_grad(set_to_none=True)
        captured.clear()
        return None

    if h_in_full.dim() == 3:
        h_in_full = h_in_full[0]
        delta_out_full = delta_out_full[0]

    h_in_r = h_in_full[rs:re_].float()         # (T, I)
    delta_r = delta_out_full[rs:re_].float()    # (T, H)

    # Kronecker projection: sum over all response tokens
    U = delta_r @ P_o.t()   # (T, d_o)
    V = h_in_r @ P_i.t()    # (T, d_i)
    outer = U.t() @ V        # (d_o, d_i)
    feat = outer.reshape(-1).float()

    model.zero_grad(set_to_none=True)
    captured.clear()
    del out, logits, log_probs, loss, h_in_full, delta_out_full, h_in_r, delta_r, U, V
    torch.cuda.empty_cache()

    nrm = feat.norm()
    if nrm < 1e-8:
        return None
    return (feat / nrm).cpu().numpy()


@torch.no_grad()
def get_logit_grad_feature(model, input_ids, response_token_ids, P_o, P_i, device,
                           k=10):
    """Per-response gradient feature at the LOGIT (lm_head) layer.

    At the output layer the NLL gradient w.r.t. lm_head weights is exactly the rank-1
    outer product  delta_t outer h_t,  where
        delta_t = p_t - onehot(y_t)   (softmax probs minus the realized token)
        h_t     = pre-lm_head hidden state at position t.
    So NO backward pass is needed: a single forward gives both logits (-> p_t) and h_t.

    The vocab dimension V (~32k) is too large to project directly, so we keep only the
    top-k vocab coefficients per token (the dominant entries of delta_t), then Kronecker-
    project  c_t outer h_t  with P_o (over the k coefficients) and P_i (over hidden H):
        U = c @ P_o.T  (T, d_o),  V = h @ P_i.T  (T, d_i),  feature = vec(sum_t U_t outer V_t).
    Summed over all response tokens and L2-normalized -> (d=d_o*d_i,) feature.

    Mirrors get_gvendi_feature's interface so it is a drop-in alternative.
    """
    if len(response_token_ids) == 0:
        return None

    resp_tensor = torch.tensor(response_token_ids, dtype=torch.long, device=device)
    full_ids = torch.cat([input_ids[0], resp_tensor]).unsqueeze(0)  # (1, P+T)
    P = input_ids.shape[1]
    L = full_ids.shape[1]
    T = L - P
    if T <= 0:
        return None

    captured = {}

    def pre_hook(_m, args):
        captured["h"] = args[0].detach()  # input to lm_head = pre-lm_head hidden

    handle = model.lm_head.register_forward_pre_hook(pre_hook)
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=full_ids, use_cache=False)
    finally:
        handle.remove()

    h_all = captured.get("h")
    if h_all is None:
        return None
    if h_all.dim() == 3:
        h_all = h_all[0]
    h_all = h_all.float()
    logits = out.logits[0].float()
    labels = full_ids[0].roll(-1, dims=0)

    rs, re_ = P - 1, L - 1                  # response window
    logits_r = logits[rs:re_]               # (T, V)
    h_r = h_all[rs:re_]                     # (T, H)
    labels_r = labels[rs:re_]               # (T,)
    T = logits_r.size(0)
    if T == 0:
        return None

    # top-k vocab gradient coefficients c_t (the large entries of delta_t = p_t - e_y):
    #   c = -p_top for non-realized tokens; c[y_slot] = 1 - p_y for the realized token.
    lse = torch.logsumexp(logits_r, dim=-1, keepdim=True)
    topk_logits, topk_idx = torch.topk(logits_r, k=k, dim=-1)
    p_top = torch.exp(topk_logits - lse)                       # (T, k)
    y_logit = logits_r.gather(1, labels_r.unsqueeze(1))
    p_y = torch.exp(y_logit - lse).squeeze(1)                  # (T,)
    c = -p_top
    is_y = topk_idx == labels_r.unsqueeze(1)
    has_y = is_y.any(dim=1)
    rows = torch.arange(T, device=logits_r.device)
    last_col = torch.full((T,), k - 1, device=logits_r.device, dtype=torch.long)
    y_slot = torch.where(has_y, is_y.float().argmax(dim=1), last_col)
    c[rows, y_slot] = 1.0 - p_y                                # (T, k)

    # Kronecker projection: P_o projects the k coefficients, P_i projects hidden H.
    U = c @ P_o.t()      # (T, d_o)   (P_o: d_o x k)
    V = h_r @ P_i.t()    # (T, d_i)   (P_i: d_i x H)
    outer = U.t() @ V    # (d_o, d_i)
    feat = outer.reshape(-1).float()

    del out, logits, logits_r, h_all, h_r, U, V
    torch.cuda.empty_cache()

    nrm = feat.norm()
    if nrm < 1e-8:
        return None
    return (feat / nrm).cpu().numpy()


def compute_gvendi(features, ridge_eps=1e-6):
    """Compute G-Vendi order-1 and order-2 from a list of unit-norm feature vectors.

    Args:
        features: list of (d,) float32 numpy arrays (unit-norm rows)
        ridge_eps: regularization for covariance matrix

    Returns:
        (gv1, gv2): order-1 Shannon exp-entropy, order-2 inverse-Simpson
                    Returns (0.0, 0.0) if fewer than 2 valid features.
    """
    valid = [f for f in features if f is not None]
    if len(valid) < 2:
        return 0.0, 0.0

    G = torch.from_numpy(np.stack(valid)).float()
    n, d = G.shape
    M = G.t() @ G
    eye = torch.eye(d, dtype=G.dtype)
    K = (M + ridge_eps * eye) / (float(n) + ridge_eps * d)
    K = 0.5 * (K + K.t())
    lam = torch.linalg.eigvalsh(K).clamp_min(1e-12)
    lam = lam / lam.sum()
    gv1 = float(torch.exp(-(lam * torch.log(lam)).sum()).item())
    gv2 = float((1.0 / (lam * lam).sum()).item())
    return gv1, gv2


def compute_geigenscore(features, alpha=1e-3):
    """G-EigenScore: the EigenScore formula applied to gradient features.

    Mirrors getEigenIndicator_v0 in func/metric.py (mean of log10 eigenvalues of the
    n-by-n sample covariance = differential entropy in feature space), but the
    embeddings are the per-response FFN gradient features instead of hidden states.

    features: list of (d,) numpy arrays (one per response).
    Returns the scalar G-EigenScore, or 0.0 if fewer than 2 valid features.

    Higher = more dispersed gradients = more uncertain = likely hallucinate
    (same direction as EigenScore and G-Vendi)."""
    valid = [f for f in features if f is not None]
    if len(valid) < 2:
        return 0.0

    # Stack as (n, d); EigenScore uses the covariance ACROSS samples (n-by-n),
    # matching torch.cov on a (n, d) matrix (rows = variables = responses).
    G = torch.from_numpy(np.stack(valid)).float()
    CovMatrix = torch.cov(G).cpu().numpy().astype(np.float64)  # (n, n)
    _, s, _ = np.linalg.svd(CovMatrix + alpha * np.eye(CovMatrix.shape[0]))
    return float(np.mean(np.log10(s)))
