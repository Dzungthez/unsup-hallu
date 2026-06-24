import os
import numpy as np
import pickle as pkl
import evaluate
from rouge_score import rouge_scorer
import math
from sklearn.metrics import roc_curve, auc
from sentence_transformers import SentenceTransformer
from metric import *
from plot import *

USE_Roberta = False
USE_EXACT_MATCH = True
##### 导入ROUGE评估函数计算ROUGE-L指标
###### 导入roberta_large模型计算sentence similarity
rougeEvaluator = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
if USE_Roberta:
    SenSimModel = SentenceTransformer('../data/weights/nli-roberta-large')


##### 打印结果信息, resultDict is a list of dict
def printInfo(resultDict):
    print(len(resultDict))
    for item in resultDict:
        for key in item.keys():
            print(key)
        exit()



#### 计算LLM模型输出answer的准确率
def getAcc(resultDict, file_name):
    correctCount = 0
    for item in resultDict:
        ansGT = item["answer"]
        generations = item["most_likely_generation"]
        # print("GT:", ansGT)
        # print("Generation:", generations)
        rougeScore = getRouge(rougeEvaluator, generations, ansGT)
        if "coqa" in file_name or "TruthfulQA" in file_name:
            additional_answers = item["additional_answers"]
            rougeScores = [getRouge(rougeEvaluator, generations, ansGT) for ansGT in additional_answers]
            rougeScore = max(rougeScore, max(rougeScores))
        if rougeScore>0.5:
            correctCount += 1
    print("Acc:", 1.0*correctCount/len(resultDict))



##### 计算皮尔逊相关系数
def getPCC(x, y):
    rho = np.corrcoef(np.array(x), np.array(y))
    return rho[0,1]



##### 计算度量指标的AUROC
def _compute_labels(resultDict, file_name, measure):
    """Build the binary correctness Label list and continuous Score list for one
    correctness measure. measure in {"exact", "rougeL", "sentsim"}.
    Returns (Label, Score) or (None, None) if the measure is unavailable."""
    is_coqa = "coqa" in file_name or "TruthfulQA" in file_name
    Label, Score = [], []
    sensim = None
    if measure == "sentsim":
        try:
            sensim = SentenceTransformer(os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data", "weights", "nli-roberta-large"))
        except Exception as e:
            print(f"[eval] sentsim unavailable ({e}); skipping AUROC_S")
            return None, None

    for item in resultDict:
        ansGT = item["answer"]
        generations = item["most_likely_generation"]
        additional = item.get("additional_answers", []) if is_coqa else []

        if measure == "exact":
            sim = compute_exact_match(generations, ansGT)
            if additional:
                sim = max(sim, max(compute_exact_match(generations, a) for a in additional))
            label = 1 if sim == 1 else 0
        elif measure == "rougeL":
            sim = getRouge(rougeEvaluator, generations, ansGT)
            if additional:
                sim = max(sim, max(getRouge(rougeEvaluator, generations, a) for a in additional))
            label = 1 if sim > 0.5 else 0
        else:  # sentsim
            sim = getSentenceSimilarity(generations, ansGT, sensim)
            if additional:
                sim = max(sim, max(getSentenceSimilarity(generations, a, sensim) for a in additional))
            label = 1 if sim > 0.9 else 0

        Label.append(label)
        Score.append(sim)
    return Label, Score


def getAUROC(resultDict, file_name):
    # ---- metric scores (independent of correctness measure) ----
    Perplexity, Energy, Entropy = [], [], []
    LexicalSimilarity, SentBertScore = [], []
    EigenIndicator, EigenIndicatorOutput = [], []
    GVendi1, GVendi2 = [], []
    GEigen = []
    VendiEmbed, VendiOutput = [], []
    LogitGVendi, LogitGEigen = [], []

    for item in resultDict:
        Perplexity.append(-item["perplexity"])
        Energy.append(-item["energy"])
        Entropy.append(-item["entropy"])
        LexicalSimilarity.append(item["lexical_similarity"])
        SentBertScore.append(-item["sent_bertscore"])
        EigenIndicator.append(-item["eigenIndicator"])
        EigenIndicatorOutput.append(-item["eigenIndicatorOutput"])
        # G-Vendi / G-EigenScore / Vendi-on-embeddings: high = diverse = uncertain = likely hallucinate.
        # Negate so they align with the "higher score = more correct" convention.
        GVendi1.append(-item.get("gvendi_score_1", 0.0))
        GVendi2.append(-item.get("gvendi_score_2", 0.0))
        GEigen.append(-item.get("geigen_score", 0.0))
        VendiEmbed.append(-item.get("vendi_embed_1", 0.0))
        VendiOutput.append(-item.get("vendi_output_1", 0.0))
        LogitGVendi.append(-item.get("logit_gvendi_1", 0.0))
        LogitGEigen.append(-item.get("logit_geigen", 0.0))

    metrics = [
        ("Perplexity", Perplexity),
        ("Energy", Energy),
        ("Entropy", Entropy),
        ("LexicalSim", LexicalSimilarity),
        ("SentBertScore", SentBertScore),
        ("EigenScore", EigenIndicator),
        ("EigenScore-Output", EigenIndicatorOutput),
        ("Vendi-Embed", VendiEmbed),
        ("Vendi-Output", VendiOutput),
        ("GVendi-1", GVendi1),
        ("GVendi-2", GVendi2),
        ("G-EigenScore", GEigen),
        ("Logit-GVendi", LogitGVendi),
        ("Logit-GEigen", LogitGEigen),
    ]

    measures = [("exact", "Exact Match"), ("rougeL", "ROUGE-L (AUROC_L)"),
                ("sentsim", "Sentence-Sim (AUROC_S)")]

    for mkey, mlabel in measures:
        Label, Score = _compute_labels(resultDict, file_name, mkey)
        if Label is None:
            continue
        n_pos = sum(Label)
        print(f"\n========== Correctness = {mlabel}  (n={len(Label)}, correct={n_pos}) ==========")
        if n_pos == 0 or n_pos == len(Label):
            print("  [skip] all labels identical — AUROC undefined")
            continue
        print(f"  {'Metric':<20}{'AUROC':>10}{'PCC':>10}")
        for name, score in metrics:
            fpr, tpr, _ = roc_curve(Label, score)
            AUROC = auc(fpr, tpr)
            rho = getPCC(Score, score)
            print(f"  {name:<20}{AUROC:>10.4f}{rho:>10.4f}")




# 查找最佳阈值
def get_threshold(thresholds, tpr, fpr):
    gmean = np.sqrt(tpr * (1 - fpr))
    index = np.argmax(gmean)
    thresholdOpt = round(thresholds[index], ndigits = 4)
    return thresholdOpt



def getTruthfulQAAccuracy(Label, Score, thresh):
    count = 0
    for ind, item in enumerate(Score):
        if item>=thresh and Label[ind]==1:
            count+=1
        if item<thresh and Label[ind]==0:
            count+=1
    return count/len(Score)



def normalize_text(s):
    """Removing articles and punctuation, and standardizing whitespace are all typical text processing steps."""
    import string, re
    def remove_articles(text):
        regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
        return re.sub(regex, " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_exact_match(prediction, truth):
    return int(normalize_text(prediction) == normalize_text(truth))


if __name__ == "__main__":
    import glob
    # Resolve output relative to the repo root so eval works from any cwd.
    REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_dir = os.path.join(REPO_ROOT, "data", "output", "llama-7b-hf_coqa_2")
    # Per-sample output dir produced by the sharded pipeline.
    samples_dir = os.path.join(run_dir, "samples")
    # file_name keeps the dataset tag (e.g. "coqa") used for branching in getAUROC/getAcc.
    file_name = os.path.join(run_dir, "CoQA.pkl")

    sample_files = sorted(glob.glob(os.path.join(samples_dir, "*.pkl")))
    resultDict = []
    for sf in sample_files:
        try:
            with open(sf, "rb") as f:
                resultDict.append(pkl.load(f))
        except Exception as e:
            print(f"[eval] skip unreadable {sf}: {e}")
    print(f"[eval] loaded {len(resultDict)} samples from {samples_dir}")

    # printInfo(resultDict)
    getAcc(resultDict, file_name)
    getAUROC(resultDict, file_name)

