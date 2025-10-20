from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score, confusion_matrix
)

def binary_metrics(y_true, scores, preds, pos_label=1) -> Dict[str, float]:
    # PR-AUC using scores
    pr_auc = average_precision_score(y_true, scores, pos_label=pos_label)
    # ROC-AUC using scores
    roc_auc = roc_auc_score(y_true, scores)
    # F1 using predicted labels
    f1 = f1_score(y_true, preds, pos_label=pos_label)
    return {"pr_auc": pr_auc, "roc_auc": roc_auc, "f1": f1}

def multiclass_metrics(y_true, scores_ovr, preds) -> Dict[str, float]:
    # scores_ovr is shape [n_samples, n_classes] of continuous scores per class
    try:
        pr_auc_macro = average_precision_score(y_true, scores_ovr, average="macro")
        # For ROC AUC with decision functions, we need to use proper multi_class handling
        roc_auc_macro = roc_auc_score(y_true, scores_ovr, average="macro", multi_class="ovr")
    except ValueError:
        # If decision function scores don't sum to 1, convert to probabilities using softmax
        from scipy.special import softmax
        scores_prob = softmax(scores_ovr, axis=1)
        pr_auc_macro = average_precision_score(y_true, scores_prob, average="macro")
        roc_auc_macro = roc_auc_score(y_true, scores_prob, average="macro", multi_class="ovr")
    
    f1_macro = f1_score(y_true, preds, average="macro")
    return {"pr_auc_macro": pr_auc_macro, "roc_auc_macro": roc_auc_macro, "f1_macro": f1_macro}

def prevalence_baseline(y_true, pos_label=1) -> float:
    p = (np.array(y_true) == pos_label).mean()
    return p

def confusion(y_true, preds):
    return confusion_matrix(y_true, preds)
