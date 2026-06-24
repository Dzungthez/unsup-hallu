"""Extract up_proj/down_proj gradient features across MULTIPLE layers (16..31).

One forward+backward per response populates gradients for ALL hooked layers at once.
For each layer L in LAYERS and each proj in {up, down}, we Kronecker-project the summed
per-token rank-1 gradient (delta_t outer h_in_t) to d=1024 and store the raw (N, d) matrix.

Saved per prompt to analysis/features_layers/prompt_<i>.npz:
  L{L}_up, L{L}_down : (N, d) float32 raw  (for L in 16..31)
  valid, token_lens, correct, answer, most_likely, gen_texts, additional

Resumable + shardable across GPUs. Mirrors 01_extract_features.py.
"""
import argparse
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

import _settings  # noqa: E402,F401
import dataeval.coqa as coqa  # noqa: E402
import dataeval.triviaqa as triviaqa  # noqa: E402
import dataeval.SQuAD as SQuAD  # noqa: E402
import models  # noqa: E402
import transformers  # noqa: E402
from func.gvendi import rademacher_projection  # noqa: E402
from func.metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

LAYERS = list(range(16, 32))      # 16..31
PROJ_DIM = 32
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
    """One fwd+bwd, all LAYERS. Returns {f'L{L}_up'/'L{L}_down': (d,) tensor} or None."""
    if len(resp_ids) == 0:
        return None
    resp_t = torch.tensor(resp_ids, dtype=torch.long, device=device)
    full_ids = torch.cat([input_ids[0], resp_t]).unsqueeze(0)
    P = input_ids.shape[1]
    L = full_ids.shape[1]
    if L - P <= 0:
        return None

    cap = {}  # key e.g. "16_down_in", "16_down_d", "16_up_in", "16_up_d"
    handles = []

    def mk_pre(key):
        def f(_m, args):
            cap[key + "_in"] = args[0].detach()
        return f

    def mk_fwd(key):
        def f(_m, _i, out):
            def gh(g):
                cap[key + "_d"] = g.detach()
            out.register_hook(gh)
        return f

    for layer in LAYERS:
        mlp = model.model.layers[layer].mlp
        for nm, mod in (("down", mlp.down_proj), ("up", mlp.up_proj)):
            key = f"{layer}_{nm}"
            handles.append(mod.register_forward_pre_hook(mk_pre(key)))
            handles.append(mod.register_forward_hook(mk_fwd(key)))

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
    for layer in LAYERS:
        for nm in ("down", "up"):
            key = f"{layer}_{nm}"
            hi = cap.get(key + "_in"); dl = cap.get(key + "_d")
            if hi is None or dl is None:
                continue
            if hi.dim() == 3:
                hi, dl = hi[0], dl[0]
            hi = hi[rs:re_].float(); dl = dl[rs:re_].float()
            Po, Pi = projs[nm]                  # shared per proj type (dims same across layers)
            U = dl @ Po.t(); V = hi @ Pi.t()
            feats[f"L{layer}_{nm}"] = (U.t() @ V).reshape(-1).float()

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
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2023)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top_p", type=float, default=0.99)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--out_dir", default=os.path.join(HERE, "features_layers"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    model, tokenizer = models.load_model_and_tokenizer(args.model, device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.get_input_embeddings().weight.requires_grad_(True)
    model.config.use_cache = False

    H = model.config.hidden_size
    I = model.config.intermediate_size
    dev = torch.device(device)
    # down_proj: in=I out=H  -> Po over H, Pi over I
    # up_proj:   in=H out=I  -> Po over I, Pi over H
    projs = {
        "down": (rademacher_projection(PROJ_DIM, H, 12345, dev),
                 rademacher_projection(PROJ_DIM, I, 67890, dev)),
        "up": (rademacher_projection(PROJ_DIM, I, 11111, dev),
               rademacher_projection(PROJ_DIM, H, 22222, dev)),
    }

    dataset = _get_dataset_fn(args.dataset)(tokenizer)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    gen_cfg = _gen_config(tokenizer, args.dataset)
    is_coqa = args.dataset == "coqa"
    feat_names = [f"L{L}_{nm}" for L in LAYERS for nm in ("down", "up")]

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
        store = {fn: np.zeros((N, D_FEAT), dtype=np.float32) for fn in feat_names}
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
                    store[fn][j] = feats[fn].detach().cpu().numpy()
                    ok = True
            valid[j] = ok

        ansGT = batch["answer"][0]
        additional = [x[0] for x in batch["additional_answers"]] if is_coqa else []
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
            **store,
        )
        done += 1
        print(f"[layers shard{args.shard_id}] b={bidx} valid={valid.sum()}/{N} "
              f"correct={correct.sum()} -> {os.path.basename(out_path)}", flush=True)

    print(f"[layers shard{args.shard_id}] done, wrote {done} prompts.")


if __name__ == "__main__":
    main()
