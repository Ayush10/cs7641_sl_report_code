import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, ConfusionMatrixDisplay

def plot_learning_curve(out_path, train_sizes, train_scores, val_scores, title):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure()
    plt.plot(train_sizes, train_scores, marker="o", label="train")
    plt.plot(train_sizes, val_scores, marker="s", label="validation")
    plt.xlabel("Training size")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_model_complexity(out_path, param_values, val_scores, title, xlabel):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure()
    plt.plot(param_values, val_scores, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel("Validation score")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_pr_roc(out_dir, y_true, y_scores, y_pred, is_multiclass=False, classes=None, title_prefix=""):
    os.makedirs(out_dir, exist_ok=True)
    if is_multiclass:
        # macro PR uses one vs rest scores
        from sklearn.preprocessing import label_binarize
        n_classes = len(np.unique(y_true)) if classes is None else len(classes)
        Y = label_binarize(y_true, classes=sorted(np.unique(y_true)))
        # Macro PR
        plt.figure()
        PrecisionRecallDisplay.from_predictions(Y.ravel(), y_scores.ravel())
        plt.title(f"{title_prefix} PR curve macro one vs rest")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pr_curve_macro.png"))
        plt.close()

        # Macro ROC
        plt.figure()
        RocCurveDisplay.from_predictions(Y.ravel(), y_scores.ravel())
        plt.title(f"{title_prefix} ROC curve macro one vs rest")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "roc_curve_macro.png"))
        plt.close()
    else:
        plt.figure()
        PrecisionRecallDisplay.from_predictions(y_true, y_scores)
        plt.title(f"{title_prefix} PR curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pr_curve.png"))
        plt.close()

        plt.figure()
        RocCurveDisplay.from_predictions(y_true, y_scores)
        plt.title(f"{title_prefix} ROC curve")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "roc_curve.png"))
        plt.close()

    # Confusion matrix
    plt.figure()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title(f"{title_prefix} Confusion matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()
