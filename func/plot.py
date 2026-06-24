import os

import matplotlib.pyplot as plt

_FIGURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Figure")


def VisAUROC(tpr, fpr, AUROC, method_name, file_name="CoQA"):
    if "coqa" in file_name:
        file_name = "CoQA"
    if "nq" in file_name:
        file_name = "NQ"
    if "trivia" in file_name:
        file_name = "TriviaQA"
    if "SQuAD" in file_name:
        file_name = "SQuAD"
    plt.plot(fpr, tpr, label="AUC-{}=".format(method_name)+str(round(AUROC,3)))
    plt.xlabel("False Positive Rate", fontsize=15)
    plt.ylabel("True Positive Rate", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.title('ROC Curve on {} Dataset'.format(file_name), fontsize=15)
    plt.legend(loc="lower right", fontsize=10)
    os.makedirs(_FIGURE_DIR, exist_ok=True)
    plt.savefig(os.path.join(_FIGURE_DIR, "AUROC_{}.png".format(file_name)), dpi=300, bbox_inches='tight')
    plt.show()



if __name__ == "__main__":
    pass
