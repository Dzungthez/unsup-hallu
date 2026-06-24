"""Extract raw gradient features for the G-Vendi grid analysis.

For each CoQA prompt we sample N=64 responses, then for EACH response run a single
forward+backward over the full sequence and capture, in ONE pass:
  - down_proj gradient feature  (last layer MLP down_proj)
  - up_proj gradient feature    (last layer MLP up_proj; "matrix right before down_proj")
  - logit gradient features for several top-k values (lm_head)

Each per-token rank-1 gradient is delta_t outer h_in_t, Kronecker-projected to d=1024
and SUMMED over response tokens (NOT normalized — magnitude is needed later).

Saved per prompt to analysis/features/prompt_<i>.npz:
  feat_down, feat_up, feat_logit_k{1,16,32,64,128,256,512} : (N, d) float32 raw
  valid (N,), token_lens (N,), correct (N,), and text fields for offline correctness.

Resumable (skip if npz exists) + shardable across GPUs (batch_idx % num_shards == shard_id).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import _settings  # noqa: E402
import dataeval.coqa as coqa  # noqa: E402
import dataeval.triviaqa as triviaqa  # noqa: E402
import dataeval.SQuAD as SQuAD  # noqa: E402
import models  # noqa: E402
import transformers  # noqa: E402
from func.gvendi import rademacher_projection  # noqa: E402
from func.metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

LOGIT_KS = [1, 16, 32, 64, 128, 256, 512]
PROJ_DIM = 32          # d_o = d_i = 32 -> d = 1024
D_FEAT = PROJ_DIM * PROJ_DIM


def _get_dataset_fn(name):
    return {"coqa": coqa.get_dataset, "triviaqa": triviaqa.get_dataset,
            "SQuAD": SQuAD.get_dataset}[name]


def _gen_config(tokenizer, name):
    cfg = {"coqa": coqa, "triviaqa": triviaqa, "SQuAD": SQuAD}[name]._generate_config(tokenizer)
    cfg["max_new_tokens"] = 64
    cfg["early_stopping"] = True
    cfg["pad_token_id"] = tokenizer.eos_token_id
    return transformers.GenerationConfig(**cfg)


def _atomic_save(path, **arrays):
    tmp = f"{path}.tmp.{os.getpid()}.{int(time.time()*1e6)}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _num_tokens(ids):
    return int((np.asarray(ids) > 2).sum())


def features_for_response(model, input_ids, resp_ids, projs, device):
    """One fwd+bwd. Returns dict feature_name -> (d,) raw torch tensor, or None on failure."""
    if len(resp_ids) == 0:
        return None
    resp_t = torch.tensor(resp_ids, dtype=torch.long, device=device)
    full_ids = torch.cat([input_ids[0], resp_t]).unsqueeze(0)
    P = input_ids.shape[1]
    L = full_ids.shape[1]
    if L - P <= 0:
        return None

    last = model.model.layers[-1]
    down_proj = last.mlp.down_proj
    up_proj = last.mlp.up_proj
    cap = {"down_in": None, "down_d": None, "up_in": None, "up_d": None, "logit_h": None}

    def pre(name):
        def f(_m, args):
            cap[name + "_in"] = args[0].detach()
        return f

    def fwd(name):
        def f(_m, _i, out):
            def gh(g):
                cap[name + "_d"] = g.detach()
            out.register_hook(gh)
        return f

    def logit_pre(_m, args):
        cap["logit_h"] = args[0].detach()

    handles = [
        down_proj.register_forward_pre_hook(pre("down")),
        down_proj.register_forward_hook(fwd("down")),
        up_proj.register_forward_pre_hook(pre("up")),
        up_proj.register_forward_hook(fwd("up")),
        model.lm_head.register_forward_pre_hook(logit_pre),
    ]
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=full_ids, use_cache=False)
        logits = out.logits[0].float()
        labels = full_ids[0].roll(-1, dims=0)
        rs, re_ = P - 1, L - 1
        log_probs = F.log_softmax(logits[rs:re_], dim=-1)
        loss = -log_probs.gather(1, labels[rs:re_].unsqueeze(1)).squeeze(1).sum()
        loss.backward()
    finally:
        for h in handles:
            h.remove()

    rs, re_ = P - 1, L - 1
    feats = {}

    # ---- down_proj: delta (H) outer h_in (I) ----
    if cap["down_in"] is not None and cap["down_d"] is not None:
        hi = cap["down_in"]; dl = cap["down_d"]
        if hi.dim() == 3:
            hi, dl = hi[0], dl[0]
        hi = hi[rs:re_].float(); dl = dl[rs:re_].float()
        Po, Pi = projs["down"]
        U = dl @ Po.t(); V = hi @ Pi.t()
        feats["down"] = (U.t() @ V).reshape(-1).float()

    # ---- up_proj: delta (I) outer x (H) ----
    if cap["up_in"] is not None and cap["up_d"] is not None:
        hi = cap["up_in"]; dl = cap["up_d"]
        if hi.dim() == 3:
            hi, dl = hi[0], dl[0]
        hi = hi[rs:re_].float(); dl = dl[rs:re_].float()
        Po, Pi = projs["up"]
        U = dl @ Po.t(); V = hi @ Pi.t()
        feats["up"] = (U.t() @ V).reshape(-1).float()

    # ---- logit: top-k coefficients (no backward needed, but reuse the forward) ----
    h_log = cap["logit_h"]
    if h_log is not None:
        if h_log.dim() == 3:
            h_log = h_log[0]
        h_r = h_log[rs:re_].float()                 # (T, H)
        logits_r = logits[rs:re_]                   # (T, V)
        labels_r = labels[rs:re_]
        T = logits_r.size(0)
        lse = torch.logsumexp(logits_r, dim=-1, keepdim=True)
        kmax = max(LOGIT_KS)
        topk_logits, topk_idx = torch.topk(logits_r, k=kmax, dim=-1)
        p_top = torch.exp(topk_logits - lse)        # (T, kmax) sorted desc
        y_logit = logits_r.gather(1, labels_r.unsqueeze(1))
        p_y = torch.exp(y_logit - lse).squeeze(1)
        c_full = -p_top                              # (T, kmax)
        is_y = topk_idx == labels_r.unsqueeze(1)
        has_y = is_y.any(dim=1)
        rows = torch.arange(T, device=logits_r.device)
        last_col = torch.full((T,), kmax - 1, device=logits_r.device, dtype=torch.long)
        y_slot = torch.where(has_y, is_y.float().argmax(dim=1), last_col)
        c_full[rows, y_slot] = 1.0 - p_y             # realized token coeff
        Vh = h_r @ projs["logit_Pi"].t()             # (T, d_i) shared across k
        for k in LOGIT_KS:
            ck = c_full[:, :k]                       # (T, k) top-k coeffs
            Pok = projs[f"logit_Po_{k}"]             # (d_o, k)
            Uk = ck @ Pok.t()                        # (T, d_o)
            feats[f"logit_k{k}"] = (Uk.t() @ Vh).reshape(-1).float()

    model.zero_grad(set_to_none=True)
    del out, logits, log_probs, loss
    cap.clear()
    torch.cuda.empty_cache()
    return feats if feats else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-7b-hf")
    ap.add_argument("--dataset", default="coqa")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_gen", type=int, default=64)
    ap.add_argument("--limit", type=int, default=200, help="number of prompts (whole dataset order)")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2023)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top_p", type=float, default=0.99)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--out_dir", default=os.path.join(HERE, "features"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    model, tokenizer = models.load_model_and_tokenizer(args.model, device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.get_input_embeddings().weight.requires_grad_(True)
    model.config.use_cache = False

    H = model.config.hidden_size            # 4096
    I = model.config.intermediate_size      # 11008
    dev = torch.device(device)
    projs = {
        "down": (rademacher_projection(PROJ_DIM, H, 12345, dev),
                 rademacher_projection(PROJ_DIM, I, 67890, dev)),
        "up": (rademacher_projection(PROJ_DIM, I, 11111, dev),
               rademacher_projection(PROJ_DIM, H, 22222, dev)),
        "logit_Pi": rademacher_projection(PROJ_DIM, H, 33333, dev),
    }
    for k in LOGIT_KS:
        projs[f"logit_Po_{k}"] = rademacher_projection(PROJ_DIM, k, 44444 + k, dev)

    dataset = _get_dataset_fn(args.dataset)(tokenizer)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    gen_cfg = _gen_config(tokenizer, args.dataset)
    is_coqa = args.dataset == "coqa"

    feat_names = ["down", "up"] + [f"logit_k{k}" for k in LOGIT_KS]

    done = 0
    for bidx, batch in enumerate(loader):
        if bidx >= args.limit:
            break
        if bidx % args.num_shards != args.shard_id:
            continue
        sid = batch["id"][0]
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(sid))
        out_path = os.path.join(args.out_dir, f"prompt_{bidx:04d}_{safe}.npz")
        if os.path.exists(out_path):
            continue

        input_ids = batch["input_ids"].to(device)
        in_len = input_ids.shape[1]
        # sample N generations
        gen_ids = []
        remaining = args.n_gen
        torch.manual_seed(args.seed + bidx)
        while remaining > 0:
            with torch.no_grad():
                outg = model.generate(input_ids, attention_mask=batch["attention_mask"].to(device),
                                      num_beams=1, num_return_sequences=min(16, remaining),
                                      do_sample=True, top_p=args.top_p, top_k=args.top_k,
                                      temperature=args.temperature, generation_config=gen_cfg,
                                      return_dict_in_generate=True)
            seqs = outg.sequences[:, in_len:].cpu()
            for row in seqs:
                gen_ids.append(row.tolist())
            remaining -= seqs.shape[0]
        gen_ids = gen_ids[:args.n_gen]
        gen_texts = [tokenizer.decode(g, skip_special_tokens=True) for g in gen_ids]
        most_likely = gen_texts[0]

        N = args.n_gen
        feat_store = {fn: np.zeros((N, D_FEAT), dtype=np.float32) for fn in feat_names}
        valid = np.zeros(N, dtype=bool)
        token_lens = np.zeros(N, dtype=np.int32)
        for j, rid in enumerate(gen_ids):
            token_lens[j] = _num_tokens(rid)
            try:
                feats = features_for_response(model, input_ids, rid, projs, dev)
            except Exception as e:  # noqa: BLE001
                print(f"  [fail b={bidx} j={j}] {e}", flush=True)
                model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                feats = None
            if feats is None:
                continue
            ok = False
            for fn in feat_names:
                if fn in feats:
                    feat_store[fn][j] = feats[fn].detach().cpu().numpy()
                    ok = True
            valid[j] = ok

        ansGT = batch["answer"][0]
        additional = [x[0] for x in batch["additional_answers"]] if is_coqa else []
        # per-response correctness (ROUGE-L>0.5 vs GT or any additional)
        correct = np.zeros(N, dtype=bool)
        for j, txt in enumerate(gen_texts):
            r = getRouge(rouge, txt, ansGT)
            for a in additional:
                r = max(r, getRouge(rouge, txt, a))
            correct[j] = r > 0.5

        _atomic_save(
            out_path,
            valid=valid, token_lens=token_lens, correct=correct,
            answer=np.array(ansGT, dtype=object),
            most_likely=np.array(most_likely, dtype=object),
            gen_texts=np.array(gen_texts, dtype=object),
            additional=np.array(additional, dtype=object),
            **feat_store,
        )
        done += 1
        print(f"[extract shard{args.shard_id}] b={bidx} id={sid} valid={valid.sum()}/{N} "
              f"correct={correct.sum()} -> {os.path.basename(out_path)}", flush=True)

    print(f"[extract shard{args.shard_id}] done, wrote {done} prompts.")


if __name__ == "__main__":
    main()
