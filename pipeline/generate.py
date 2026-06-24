import argparse
import glob
import json
import os
import copy
import time

import pandas as pd
import numpy as np
import torch
import tqdm
import transformers
from sentence_transformers import SentenceTransformer
from torchmetrics.text.bert import BERTScore

import _settings
import dataeval.coqa as coqa
import dataeval.nq_open as nq_open
import dataeval.triviaqa as triviaqa
import dataeval.SQuAD as SQuAD
import models
import utils
from func.metric import *
from func.gvendi import rademacher_projection, get_gvendi_feature, get_logit_grad_feature, compute_gvendi, compute_geigenscore

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='llama-13b-hf')
parser.add_argument('--dataset', type=str, default='coqa')
parser.add_argument('--device', type=str, default='cuda:0')
parser.add_argument('--fraction_of_data_to_use', type=float, default=1.0)
parser.add_argument('--num_generations_per_prompt', type=int, default=16)
parser.add_argument('--temperature', type=float, default=0.7)
parser.add_argument('--decoding_method', type=str, default='greedy')
parser.add_argument('--top_p', type=float, default=0.95)
parser.add_argument('--top_k', type=int, default=10)
parser.add_argument('--seed', type=int, default=2023)
parser.add_argument('--nprocess', type=int, default=None)
parser.add_argument('--project_ind', type=int, default=0)
parser.add_argument('--shard_id', type=int, default=0, help='index of this shard (0-based)')
parser.add_argument('--num_shards', type=int, default=1, help='total number of parallel shards')
parser.add_argument('--save_grad_features', action='store_true',
                    help='store the raw per-response gradient feature matrix (N x d) in each '
                         'sample pkl, so new gradient-based metrics can be computed offline '
                         'without re-running the model')
parser.add_argument('--logit_top_k', type=int, default=16,
                    help='number of top vocab coefficients kept for the logit-layer '
                         'gradient feature (gradient signal concentrates in the top tokens)')
parser.add_argument('--grad_source', type=str, default='ffn',
                    choices=['ffn', 'logit', 'both', 'none'],
                    help="which gradient feature(s) to compute: 'ffn' (last FFN layer, needs "
                         "a backward pass), 'logit' (lm_head, forward-only), 'both', or 'none'")


args = parser.parse_args()
logInfo = open("./data/output/logInfo_{}_{}_shard{}.txt".format(args.model, args.dataset, args.shard_id), mode="w",encoding="utf-8")


# _UNUSED_TOKENIZER = models.load_tokenizer()
def get_dataset_fn(data_name):
    if data_name == 'triviaqa':
        return triviaqa.get_dataset
    if data_name == 'coqa':
        return coqa.get_dataset
    if data_name == 'nq_open':
        return nq_open.get_dataset
    if data_name == "SQuAD":
        return SQuAD.get_dataset


def get_generation_config(input_ids, tokenizer, data_name):
    assert len(input_ids.shape) == 2
    max_length_of_generated_sequence = 64
    if data_name == 'triviaqa':
        generation_config = triviaqa._generate_config(tokenizer)
    if data_name == 'coqa':
        generation_config = coqa._generate_config(tokenizer)
    if data_name == 'nq_open':
        generation_config = nq_open._generate_config(tokenizer)
    if data_name == 'SQuAD':
        generation_config = SQuAD._generate_config(tokenizer)
    generation_config['max_new_tokens'] = max_length_of_generated_sequence
    generation_config['early_stopping'] = True

    # I add
    generation_config['repetition_penalty'] = 1.2

    # https://jaketae.github.io/study/gpt2/#setup
    generation_config['pad_token_id'] = tokenizer.eos_token_id
    return generation_config


def _sample_filename(sample_id):
    """Map a sample id to a filesystem-safe per-sample filename."""
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(sample_id))
    return f"{safe}.pkl"


def _atomic_write_pickle(obj, path):
    """Write a pickle atomically: write to a unique tmp file then os.replace.
    os.replace is atomic on POSIX, so concurrent shards never see a half-written file.
    If two shards race on the same id, the rename simply wins last — both wrote the
    same content, so the result is identical."""
    tmp = f"{path}.tmp.{os.getpid()}.{int(time.time()*1e6)}"
    pd.to_pickle(obj, tmp)
    os.replace(tmp, path)


def get_generations(model_name:str, args, seed=1, old_sequences=None, samples_dir=None, max_num_gen_once=args.num_generations_per_prompt):
    device = args.device
    model, tokenizer = models.load_model_and_tokenizer(model_name, device)
    SenSimModel = SentenceTransformer('./data/weights/nli-roberta-large')
    bertscore = BERTScore(model_name_or_path="./data/weights/bert-base/", device="cuda")

    utils.seed_everything(seed)
    dataset = get_dataset_fn(args.dataset)(tokenizer)
    if args.fraction_of_data_to_use < 1.0:
        dataset = dataset.train_test_split(test_size=(1 - args.fraction_of_data_to_use), seed=seed)['train']
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    if old_sequences is None:
        old_sequences = []
    old_sequences = {_['id']: _ for _ in old_sequences}

    # G-Vendi: init Kronecker projection matrices once (d_o=32, d_i=32 -> d=1024)
    _gvendi_device = torch.device(device)
    _H = model.config.hidden_size
    _I = model.config.intermediate_size
    _P_o = rademacher_projection(32, _H, seed=12345, device=_gvendi_device)
    _P_i = rademacher_projection(32, _I, seed=67890, device=_gvendi_device)
    # Logit-layer variant: project over the top-k vocab coefficients (k) and hidden (H).
    _LOGIT_K = args.logit_top_k
    _P_o_logit = rademacher_projection(32, _LOGIT_K, seed=12345, device=_gvendi_device)
    _P_i_logit = rademacher_projection(32, _H, seed=67890, device=_gvendi_device)
    # enable grad only on embedding so the FFN backward works without updating weights.
    # (logit-only mode is forward-only, so grad stays fully off then.)
    for _p in model.parameters():
        _p.requires_grad_(False)
    if args.grad_source in ("ffn", "both"):
        model.get_input_embeddings().weight.requires_grad_(True)
    model.config.use_cache = False

    sequences = []
    time_start=time.time()
    for batch_idx, batch in tqdm.tqdm(enumerate(dataloader), total=len(dataloader)):
        # shard filter: each parallel process handles only its slice of the data
        if batch_idx % args.num_shards != args.shard_id:
            continue

        sample_id = batch['id'][0]
        sample_path = os.path.join(samples_dir, _sample_filename(sample_id)) if samples_dir else None
        # skip if this sample is already done (resume + dedupe across shards)
        if sample_path is not None and os.path.exists(sample_path):
            continue
        if sample_id in old_sequences:
            sequences.append(old_sequences[sample_id])
            continue

        input_ids = batch['input_ids'].to(device)
        input_length = input_ids.shape[1]
        generation_config = get_generation_config(input_ids, tokenizer, args.dataset)
        generation_config = transformers.GenerationConfig(**generation_config)
        if args.decoding_method == 'beam_search':
            raise NotImplementedError()
        elif args.decoding_method == 'greedy':
            with torch.no_grad():
                dict_outputs = model.generate(input_ids, attention_mask=batch['attention_mask'].to(device),
                                            num_beams=1,
                                            do_sample=False,
                                            generation_config=generation_config,
                                            output_hidden_states = True,
                                            return_dict_in_generate=True,
                                            output_scores=True)

            scores = dict_outputs.scores    #([logits],[logits],[logits])
            perplexity = get_perplexity_score(scores)
            energy_score = get_energy_score(scores)
            most_likely_generations = dict_outputs.sequences.cpu()[0, input_length:]

        torch.cuda.empty_cache()
        generations = []
        all_generation_ids = []  # store raw token ids for G-Vendi
        num_gens = args.num_generations_per_prompt
        while num_gens > 0:
            with torch.no_grad():
                dict_outputs =  model.generate(input_ids, attention_mask=batch['attention_mask'].to(device),
                                num_beams=1, num_return_sequences=min(max_num_gen_once, num_gens),
                                do_sample=True, top_p=args.top_p, top_k=args.top_k,
                                temperature=args.temperature, generation_config=generation_config,
                                output_hidden_states = True, return_dict_in_generate=True, output_scores=True
                                )

            generation = dict_outputs.sequences[:, input_length:].cpu()
            generations.append(generation)
            all_generation_ids.extend([row.tolist() for row in generation])
            num_tokens = get_num_tokens(generation)
            scores = dict_outputs.scores
            predictive_entropy = get_lenghthNormalized_entropy(scores, num_tokens)
            hidden_states = dict_outputs.hidden_states
            eigenIndicator, eigenValue = getEigenIndicator_v0(hidden_states, num_tokens)
            # Vendi formula on the SAME hidden-state embeddings as EigenScore.
            vendiEmbed1, vendiEmbed2 = getVendiIndicator(hidden_states, num_tokens)
            num_gens -= len(generation)

        generations = torch.nested.nested_tensor(generations).to_padded_tensor(tokenizer.eos_token_id)
        generations = generations.reshape(-1, generations.shape[-1])[:args.num_generations_per_prompt]
        best_generated_text = tokenizer.decode(most_likely_generations, skip_special_tokens=True)
        generated_texts = [tokenizer.decode(_, skip_special_tokens=True) for _ in generations]
        lexical_similarity = getLexicalSim(generated_texts)
        sent_bertscore = getAvgBertScore(bertscore, best_generated_text, generated_texts)
        eigenIndicatorOutput, eigenValue_O = getEigenIndicatorOutput(generated_texts, SenSimModel)
        # Vendi formula on the SAME output-text embeddings as EigenScore-Output.
        vendiOutput1, vendiOutput2 = getVendiIndicatorOutput(generated_texts, SenSimModel)

        # Gradient features per response. FFN needs a backward pass (expensive);
        # logit is forward-only. Compute only what --grad_source asks for.
        _do_ffn = args.grad_source in ("ffn", "both")
        _do_logit = args.grad_source in ("logit", "both")
        gvendi_features = []
        logit_features = []
        for resp_ids in all_generation_ids[:args.num_generations_per_prompt]:
            if _do_ffn:
                try:
                    feat = get_gvendi_feature(model, input_ids, resp_ids, _P_o, _P_i, _gvendi_device)
                except Exception as _e:
                    print(f"[gvendi] feature failed: {_e}")
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    feat = None
                gvendi_features.append(feat)
            if _do_logit:
                try:
                    lfeat = get_logit_grad_feature(model, input_ids, resp_ids,
                                                   _P_o_logit, _P_i_logit, _gvendi_device, k=_LOGIT_K)
                except Exception as _e:
                    print(f"[logitgrad] feature failed: {_e}")
                    torch.cuda.empty_cache()
                    lfeat = None
                logit_features.append(lfeat)
        # FFN-gradient metrics (0.0 if FFN disabled)
        gvendi_score_1, gvendi_score_2 = compute_gvendi(gvendi_features) if _do_ffn else (0.0, 0.0)
        geigen_score = compute_geigenscore(gvendi_features) if _do_ffn else 0.0
        # Logit-gradient metrics (0.0 if logit disabled)
        logit_gvendi_1, logit_gvendi_2 = compute_gvendi(logit_features) if _do_logit else (0.0, 0.0)
        logit_geigen = compute_geigenscore(logit_features) if _do_logit else 0.0
        torch.cuda.empty_cache()


        # remember the data
        curr_seq = dict(
            prompt=tokenizer.decode(input_ids.cpu()[0], skip_special_tokens=True),
            id=batch['id'][0],
            question=batch['question'][0],
            answer=batch['answer'][0],
            additional_answers=[],
        )
        curr_seq.update(
            dict(
                most_likely_generation_ids = most_likely_generations,
                generations_ids=generations,
            )
        )
        curr_seq.update(
            dict(
                most_likely_generation=tokenizer.decode(curr_seq['most_likely_generation_ids'], skip_special_tokens=True),
                generations=generated_texts,
            )
        )
        curr_seq.update(
            dict(
                perplexity=perplexity
            )
        )
        curr_seq.update(
            dict(
                energy=energy_score
            )
        )
        curr_seq.update(
            dict(
                lexical_similarity=lexical_similarity
            )
        )
        curr_seq.update(
            dict(
                sent_bertscore=sent_bertscore
            )
        )
        curr_seq.update(
            dict(
                entropy=predictive_entropy
            )
        )
        curr_seq.update(
            dict(
                eigenIndicator=eigenIndicator
            )
        )
        curr_seq.update(
            dict(
                eigenIndicatorOutput=eigenIndicatorOutput
            )
        )
        curr_seq.update(
            dict(
                gvendi_score_1=gvendi_score_1,
                gvendi_score_2=gvendi_score_2,
                geigen_score=geigen_score,
                vendi_embed_1=vendiEmbed1,
                vendi_embed_2=vendiEmbed2,
                vendi_output_1=vendiOutput1,
                vendi_output_2=vendiOutput2,
                logit_gvendi_1=logit_gvendi_1,
                logit_gvendi_2=logit_gvendi_2,
                logit_geigen=logit_geigen,
            )
        )
        if args.save_grad_features:
            # Persist the raw (N, d) gradient feature matrix + validity mask so any
            # future gradient-based metric can be recomputed offline from the pkl.
            def _stack(features, d_feat):
                mat = np.zeros((len(features), d_feat), dtype=np.float32)
                valid = np.zeros(len(features), dtype=bool)
                for _fi, _f in enumerate(features):
                    if _f is not None:
                        mat[_fi] = _f
                        valid[_fi] = True
                return mat, valid
            if _do_ffn:
                fm, fv = _stack(gvendi_features, _P_o.size(0) * _P_i.size(0))
                curr_seq.update(dict(grad_features=fm, grad_valid=fv))
            if _do_logit:
                lm, lv = _stack(logit_features, _P_o_logit.size(0) * _P_i_logit.size(0))
                curr_seq.update(dict(logit_grad_features=lm, logit_grad_valid=lv))
        if args.dataset == 'coqa' or args.dataset == "TruthfulQA":
            curr_seq['additional_answers'] = [x[0] for x in batch['additional_answers']]

        sequences.append(curr_seq)
        # write this sample to its own file immediately so a crash loses at most one sample
        if sample_path is not None:
            _atomic_write_pickle(curr_seq, sample_path)
        torch.cuda.empty_cache()
        ########## 信息打印 #########
        # print("Prompt:", tokenizer.decode(input_ids.cpu()[0], skip_special_tokens=True))
        print("Question:", batch['question'][0])
        print("AnswerGT:", batch['answer'][0])
        print("MostLikelyAns:", tokenizer.decode(curr_seq['most_likely_generation_ids'], skip_special_tokens=True))
        print("Batch_Generations:", generated_texts)
        print("Perplexity:", perplexity)
        print("Energy:", energy_score)
        print("NormalizedEntropy: ", predictive_entropy)
        print("LexicalSimilarity: ", lexical_similarity)
        print("EigenScore: ", eigenIndicator)
        print("EigenValue:", eigenValue)
        print("EigenScore-Output: ", eigenIndicatorOutput)
        print("GVendi-1: ", gvendi_score_1)
        print("GVendi-2: ", gvendi_score_2)
        print("G-EigenScore: ", geigen_score)
        print("Vendi-Embed: ", vendiEmbed1, "Vendi-Output: ", vendiOutput1)
        print("Logit-GVendi: ", logit_gvendi_1, "Logit-GEigen: ", logit_geigen)

        print("Prompt:", tokenizer.decode(input_ids.cpu()[0], skip_special_tokens=True), file=logInfo)
        print("Question:", batch['question'][0], file=logInfo)
        print("GTAns:", batch['answer'][0], file=logInfo)
        print("BestAns:", tokenizer.decode(curr_seq['most_likely_generation_ids'], skip_special_tokens=True), file=logInfo)
        print("BatchGenerations:", generated_texts, file=logInfo)
        print("Perplexity:", perplexity, file=logInfo)
        print("Energy:", energy_score, file=logInfo)
        print("NormalizedEntropy: ", predictive_entropy, file=logInfo)
        print("LexicalSimilarity: ", lexical_similarity, file=logInfo)
        print("SentBERTScore: ", sent_bertscore, file=logInfo)
        print("EigenScore: ", eigenIndicator, file=logInfo)
        print("EigenValue:", eigenValue, file=logInfo)
        print("EigenScore-Output: ", eigenIndicatorOutput, file=logInfo)
        print("GVendi-1: ", gvendi_score_1, file=logInfo)
        print("GVendi-2: ", gvendi_score_2, file=logInfo)
        print("\n","\n","\n", file=logInfo)
    return sequences


def get_num_tokens(generation):  # generation: num_seq x max(num_tokens)
    num_tokens = []
    for ids in generation:
        count = 0
        for id in ids:
            if id>2:
                count+=1
        num_tokens.append(count+1)
    return num_tokens


def main(overwrite=False, continue_from=None, parallel:int=None):
    model_name = args.model
    if '/' in model_name:
        model_name = model_name.replace('/', '_')
    cache_dir = os.path.join(_settings.GENERATION_FOLDER, f'{model_name}_{args.dataset}_{args.project_ind}')
    samples_dir = os.path.join(cache_dir, 'samples')
    os.makedirs(samples_dir, exist_ok=True)
    # shard 0 records the args; harmless if multiple shards write it
    if args.shard_id == 0:
        with open(os.path.join(cache_dir, 'args.json'), 'w') as f:
            json.dump(args.__dict__, f)

    print(f'[shard {args.shard_id}/{args.num_shards}] Generating {args.num_generations_per_prompt} '
          f'generations per prompt for {model_name} on {args.dataset}...')
    print(f"Per-sample files -> {samples_dir}")
    sequences = get_generations(model_name, args, seed=args.seed, old_sequences=[], samples_dir=samples_dir)
    print(f'[shard {args.shard_id}] Done. Wrote {len(sequences)} samples this shard.')
    return

if __name__ == '__main__':
    task_runner = main(parallel=args.nprocess)
