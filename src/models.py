from typing import Dict, Tuple, List
import numpy as np
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

def make_dt(max_depth=10, min_samples_leaf=100, min_samples_split=200, max_features="sqrt", ccp_alpha=0.0, class_weight=None):
    return DecisionTreeClassifier(
        random_state=42,
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features,
        ccp_alpha=ccp_alpha,
        class_weight=class_weight
    )

def make_knn(k=11, metric="euclidean", n_jobs=-1):
    return KNeighborsClassifier(
        n_neighbors=k,
        metric=metric,
        n_jobs=n_jobs,
        algorithm="brute"
    )

def make_svm_linear(C=1.0, class_weight=None, max_iter=20000):
    return LinearSVC(
        C=C,
        class_weight=class_weight,
        max_iter=max_iter
    )

def make_svm_rbf(C=2.0, gamma="scale", class_weight=None):
    return SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        probability=False  # we use decision_function for curves
    )

def make_mlp(hidden_layer_sizes=(512, 512), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3):
    # Pure SGD with no momentum and no Nesterov
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="sgd",
        alpha=alpha,
        batch_size=batch_size,
        learning_rate_init=learning_rate_init,
        learning_rate="constant",
        max_iter=15,
        random_state=42,
        shuffle=True,
        momentum=0.0,
        nesterovs_momentum=False,
        early_stopping=True,
        n_iter_no_change=3,
        verbose=False
    )
