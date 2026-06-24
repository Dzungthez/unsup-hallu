"""Forward-only extractor for hidden states (true EigenScore baseline).

For every prompt already in analysis/features_layers/, re-runs each response through the
model and captures the LAST response-token hidden state at the middle layer (L/2 = 16 for
llama-7b). NO backward pass. Stored as analysis/features_hidden/prompt_*.npz with `h_mid
(N, H)` and `valid (N,)`.

Cheap relative to the gradient pass; resumable + shardable just like the others.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.utils.data

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import _settings  # noqa: E402,F401
import dataeval.coqa as coqa  # noqa: E402
import models  # noqa: E402


def _atomic_save(path, **arrays):
    tmp = f"{path}.tmp.{os.getpid()}.{int(time.time()*1e6)}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


@torch.no_grad()
def hidden_for_response(model, input_ids, resp_ids, layer_idx, device):
    """Forward pass; return hidden state at `layer_idx` for the LAST predicting position
    (= L-2), matching getEigenIndicator_v0's convention."""
    if len(resp_ids) == 0:
        return None
    resp = torch.tensor(resp_ids, dtype=torch.long, device=device)
    full = torch.cat([input_ids[0], resp]).unsqueeze(0)
    L = full.shape[1]
    if L - input_ids.shape[1] <= 0:
        return None
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(input_ids=full, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[layer_idx][0].float()        # (L, H)
    h = hs[L - 2].clone()
    del out, hs
    torch.cuda.empty_cache()
    return h.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-7b-hf")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layer", type=int, default=16,
                    help="hidden-state layer index; default L/2=16 for llama-7b (32 layers)")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--in_dir", default=os.path.join(HERE, "features_layers"))
    ap.add_argument("--out_dir", default=os.path.join(HERE, "features_hidden"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model, tokenizer = models.load_model_and_tokenizer(args.model, args.device)
    model.config.use_cache = False
    H = model.config.hidden_size

    # Map CoQA sample-id -> dataset index so we can rebuild input_ids deterministically.
    dataset = coqa.get_dataset(tokenizer)
    id2idx = {ex["id"]: i for i, ex in enumerate(dataset)}
    print(f"[hidden] {len(id2idx)} ids in CoQA; in_dir={args.in_dir}")

    in_files = sorted(glob.glob(os.path.join(args.in_dir, "*.npz")))
    done = 0
    for ix, fpath in enumerate(in_files):
        if ix % args.num_shards != args.shard_id:
            continue
        name = os.path.basename(fpath)
        out_path = os.path.join(args.out_dir, name)
        if os.path.exists(out_path):
            continue
        z = np.load(fpath, allow_pickle=True)
        # filename: "prompt_<bidx:04d>_<id>.npz"  -> sample_id = everything after first "_"
        rest = name[len("prompt_"):-len(".npz")]
        sample_id = rest.split("_", 1)[1]
        if sample_id not in id2idx:
            print(f"  [skip] {name}: id not in loader", flush=True); continue
        ex = dataset[id2idx[sample_id]]
        input_ids = ex["input_ids"].unsqueeze(0).to(args.device)
        gen_texts = [str(t) for t in z["gen_texts"]]
        valid = z["valid"]
        N = len(gen_texts)
        h_mat = np.zeros((N, H), dtype=np.float32)
        for j, txt in enumerate(gen_texts):
            if not valid[j] or not txt:
                continue
            resp_ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            try:
                h = hidden_for_response(model, input_ids, resp_ids, args.layer, args.device)
            except Exception as e:  # noqa: BLE001
                print(f"  [fail {name} j={j}] {e}", flush=True)
                h = None
            if h is not None:
                h_mat[j] = h
        _atomic_save(out_path, h_mid=h_mat, valid=valid, layer=np.int32(args.layer))
        done += 1
        if done % 20 == 0:
            print(f"[hidden shard{args.shard_id}] {done} prompts done", flush=True)
    print(f"[hidden shard{args.shard_id}] finished, wrote {done} new prompts.")


if __name__ == "__main__":
    main()
