import argparse
import os
import yaml
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score
from sklearn.preprocessing import label_binarize

from .preprocess import TabularPreprocessor, load_hotel, load_us_accidents
from .models import make_dt, make_knn, make_svm_linear, make_svm_rbf, make_mlp
from .metrics import binary_metrics, multiclass_metrics, prevalence_baseline
from .plots import plot_learning_curve, plot_model_complexity, plot_pr_roc
from .utils import set_global_seed, save_json, train_val_split_idx

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hotel", "us_accidents"], required=True)
    ap.add_argument("--compute_mode", choices=["ultra_fast", "fast", "standard", "ultra"], default="standard")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml"))
    ap.add_argument("--encoding", choices=["frequency", "target"], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--hotel_path", default=None)
    ap.add_argument("--us_path", default=None)
    return ap.parse_args()

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def select_rows(X, y, n_rows, seed=42):
    if n_rows is None or n_rows >= len(X):
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=n_rows, replace=False)
    if isinstance(X, pd.DataFrame):
        return X.iloc[idx].reset_index(drop=True), y[idx]
    return X[idx], y[idx]

def run_hotel(cfg, mode, out_dir, encoding, seed, hotel_path):
    start_time = time.time()
    print(f"\n{'='*60}")
    print("🏨 HOTEL BOOKING DATASET EXPERIMENTS STARTING")
    print(f"{'='*60}")
    
    # Step 1: Data Loading and Preprocessing
    step_start = time.time()
    print(f"\n📊 Step 1: Loading dataset and preprocessing...")
    X, y = load_hotel(hotel_path or cfg["dataset_paths"]["hotel"])
    set_global_seed(seed or cfg["random_seed"])
    os.makedirs(out_dir, exist_ok=True)
    save_json(os.path.join(out_dir, "data_info.json"), {"rows": len(X), "positives": int((y==1).sum())})
    pre = TabularPreprocessor(encoding=encoding or cfg.get("encoding", "frequency"))
    
    # One train test split used once at the end
    sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg.get("test_size", 0.2), random_state=seed or cfg["random_seed"])
    train_idx, test_idx = next(sss.split(X, y))
    Xtr, ytr = X.iloc[train_idx], y[train_idx]
    Xte, yte = X.iloc[test_idx], y[test_idx]
    # Validation split within train using indices before any fitting
    tr_idx, val_idx = train_val_split_idx(len(Xtr), cfg.get("val_size", 0.2), seed or cfg["random_seed"])
    Xtr_tr_df, ytr_tr = Xtr.iloc[tr_idx], ytr[tr_idx]
    Xtr_val_df, ytr_val = Xtr.iloc[val_idx], ytr[val_idx]
    # Fit preprocessor only on inner training fold then transform all
    pre.fit(Xtr_tr_df, ytr_tr)
    Xtr_tr = pre.transform(Xtr_tr_df)
    Xtr_val = pre.transform(Xtr_val_df)
    Xtr_t = pre.transform(Xtr)
    Xte_t = pre.transform(Xte)
    
    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 1 completed ({step_time:.1f}s) | Dataset: {len(X)} rows, {X.shape[1]} features")
    print(f"   Train: {len(Xtr)} samples, Test: {len(Xte)} samples | Elapsed: {elapsed:.1f}s")

    # Step 2: Decision Tree Experiments
    step_start = time.time()
    print(f"\n🌳 Step 2: Decision Tree hyperparameter sweep...")
    dt_depths = [6, 10, 14, 18]
    dt_val_scores = []
    for i, d in enumerate(dt_depths, 1):
        print(f"   Testing depth={d} ({i}/{len(dt_depths)})", end=" ... ", flush=True)
        dt = make_dt(max_depth=d, min_samples_leaf=100, min_samples_split=200, max_features="sqrt", ccp_alpha=0.0, class_weight="balanced")
        dt.fit(Xtr_tr, ytr_tr)
        scores = dt.predict_proba(Xtr_val)[:,1] if hasattr(dt, "predict_proba") else dt.decision_function(Xtr_val)
        preds = dt.predict(Xtr_val)
        m = f1_score(ytr_val, preds)
        dt_val_scores.append(m)
        print(f"F1={m:.3f}")
    
    best_d = dt_depths[int(np.argmax(dt_val_scores))]
    print(f"   Best depth: {best_d} (F1={max(dt_val_scores):.3f})")
    
    os.makedirs(os.path.join(out_dir, "dt"), exist_ok=True)
    plot_model_complexity(os.path.join(out_dir, "dt", "mc_depth.png"), dt_depths, dt_val_scores, "DT model complexity", "max_depth")
    
    print(f"   Generating learning curves...")
    fracs = [0.2, 0.4, 0.6, 0.8, 1.0]
    tr_scores, val_scores = [], []
    for i, f in enumerate(fracs, 1):
        print(f"   Learning curve point {i}/{len(fracs)} ({f*100:.0f}% data)", end=" ... ", flush=True)
        nsub = max(1000, int(f * len(Xtr_tr)))
        Xs, ys = select_rows(pd.DataFrame(Xtr_tr), ytr_tr, nsub, seed or cfg["random_seed"])
        dt2 = make_dt(max_depth=best_d, min_samples_leaf=100, min_samples_split=200, max_features="sqrt", ccp_alpha=0.0, class_weight="balanced")
        dt2.fit(Xs.values, ys)
        tr_pred = dt2.predict(Xs.values)
        val_pred = dt2.predict(Xtr_val)
        tr_scores.append(f1_score(ys, tr_pred))
        val_scores.append(f1_score(ytr_val, val_pred))
        print(f"Done")
    
    plot_learning_curve(os.path.join(out_dir, "dt", "learning_curve.png"),
                        [int(f*len(Xtr_tr)) for f in fracs], tr_scores, val_scores, "DT learning curve")
    
    print(f"   Final DT training...")
    dt = make_dt(max_depth=best_d, min_samples_leaf=100, min_samples_split=200, max_features="sqrt", ccp_alpha=0.0, class_weight="balanced")
    dt.fit(Xtr_t, ytr)
    dt_scores = dt.predict_proba(Xte_t)[:,1] if hasattr(dt, "predict_proba") else dt.decision_function(Xte_t)
    dt_preds = dt.predict(Xte_t)
    
    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 2 completed ({step_time:.1f}s) | Estimated remaining: ~{15:.0f}-{20:.0f} min | Elapsed: {elapsed:.1f}s")

    # Step 3: kNN Experiments
    step_start = time.time()
    print(f"\n🔍 Step 3: kNN hyperparameter sweep...")
    from sklearn.metrics import pairwise_distances
    ks = [3, 5, 11, 21]
    knn_val_scores = []
    best_k = ks[0]
    best_f1 = -1
    for i, k in enumerate(ks, 1):
        print(f"   Testing k={k} ({i}/{len(ks)})", end=" ... ", flush=True)
        knn = make_knn(k=k, metric="euclidean", n_jobs=-1)
        knn.fit(Xtr_tr, ytr_tr)
        pred_val = knn.predict(Xtr_val)
        f1 = f1_score(ytr_val, pred_val)
        knn_val_scores.append(f1)
        if f1 > best_f1:
            best_f1 = f1
            best_k = k
        print(f"F1={f1:.3f}")
    
    print(f"   Best k: {best_k} (F1={best_f1:.3f})")
    os.makedirs(os.path.join(out_dir, "knn"), exist_ok=True)
    plot_model_complexity(os.path.join(out_dir, "knn", "mc_k.png"), ks, knn_val_scores, "kNN model complexity", "k")
    
    print(f"   Final kNN training...")
    knn = make_knn(k=best_k)
    knn.fit(Xtr_t, ytr)
    # For PR ROC we need scores; use predict_proba-like proxy via 1 - distance to nearest neighbor is not standard
    # Instead compute probabilities via uniform vote proportions
    knn_scores = knn.predict_proba(Xte_t)[:,1] if hasattr(knn, "predict_proba") else None
    if knn_scores is None:
        print(f"   Retraining with probability support...")
        # fallback: use distance-weighted votes by refitting with weights
        knn = make_knn(k=best_k)
        knn.fit(Xtr_t, ytr)
        knn_scores = knn.predict_proba(Xte_t)[:,1]
    knn_preds = knn.predict(Xte_t)
    
    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 3 completed ({step_time:.1f}s) | Estimated remaining: ~{12:.0f}-{17:.0f} min | Elapsed: {elapsed:.1f}s")

    # Step 4: Linear SVM Experiments
    step_start = time.time()
    print(f"\n📏 Step 4: Linear SVM hyperparameter sweep...")
    Cs = [0.1, 1.0, 10.0]
    best_C, best_f1_lin = Cs[0], -1
    svm_val_scores = []
    from sklearn.preprocessing import StandardScaler
    for i, C in enumerate(Cs, 1):
        print(f"   Testing C={C} ({i}/{len(Cs)})", end=" ... ", flush=True)
        svm = make_svm_linear(C=C, class_weight="balanced", max_iter=20000)
        svm.fit(Xtr_tr, ytr_tr)
        pred_val = svm.predict(Xtr_val)
        f1 = f1_score(ytr_val, pred_val)
        svm_val_scores.append(f1)
        if f1 > best_f1_lin:
            best_f1_lin = f1
            best_C = C
        print(f"F1={f1:.3f}")
    
    print(f"   Best C: {best_C} (F1={best_f1_lin:.3f})")
    os.makedirs(os.path.join(out_dir, "svm_linear"), exist_ok=True)
    plot_model_complexity(os.path.join(out_dir, "svm_linear", "mc_C.png"), Cs, svm_val_scores, "Linear SVM model complexity", "C")
    
    print(f"   Final Linear SVM training...")
    svm_lin = make_svm_linear(C=best_C, class_weight="balanced", max_iter=50000)
    svm_lin.fit(Xtr_t, ytr)
    svm_scores = svm_lin.decision_function(Xte_t)
    svm_preds = svm_lin.predict(Xte_t)
    
    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 4 completed ({step_time:.1f}s) | Estimated remaining: ~{8:.0f}-{12:.0f} min | Elapsed: {elapsed:.1f}s")

    # Step 5: RBF SVM Experiments (Most Time-Intensive)
    step_start = time.time()
    print(f"\n🔄 Step 5: RBF SVM hyperparameter sweep (3x3 grid - most intensive step)...")
    rb_Cs = [0.5, 2.0, 8.0]
    rb_gammas = ["scale", 1.0/Xtr_tr.shape[1], 2.0/Xtr_tr.shape[1]]
    best_pair, best_f1 = (rb_Cs[0], rb_gammas[0]), -1
    total_grid_points = len(rb_Cs) * len(rb_gammas)
    current_point = 0
    
    for C in rb_Cs:
        for g in rb_gammas:
            current_point += 1
            gamma_str = f"{g}" if isinstance(g, str) else f"{g:.4f}"
            print(f"   Testing C={C}, γ={gamma_str} ({current_point}/{total_grid_points})", end=" ... ", flush=True)
            rbf = make_svm_rbf(C=C, gamma=g, class_weight="balanced")
            rbf.fit(Xtr_tr, ytr_tr)
            pv = rbf.predict(Xtr_val)
            f1 = f1_score(ytr_val, pv)
            if f1 > best_f1:
                best_f1 = f1
                best_pair = (C, g)
            print(f"F1={f1:.3f}")
    
    print(f"   Best parameters: C={best_pair[0]}, γ={best_pair[1]} (F1={best_f1:.3f})")
    os.makedirs(os.path.join(out_dir, "svm_rbf"), exist_ok=True)
    
    print(f"   Final RBF SVM training...")
    svm_rbf = make_svm_rbf(C=best_pair[0], gamma=best_pair[1], class_weight="balanced")
    svm_rbf.fit(Xtr_t, ytr)
    rbf_scores = svm_rbf.decision_function(Xte_t)
    rbf_preds = svm_rbf.predict(Xte_t)
    
    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 5 completed ({step_time:.1f}s) | Estimated remaining: ~{3:.0f}-{6:.0f} min | Elapsed: {elapsed:.1f}s")

    # Step 6: MLP Training
    step_start = time.time()
    print(f"\n🧠 Step 6: MLP training (Neural Network)...")
    print(f"   Architecture: 2 hidden layers (512, 512), batch_size=1024")
    mlp = make_mlp(hidden_layer_sizes=(512, 512), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3)
    print(f"   Training MLP (this may take a few minutes)...", flush=True)
    mlp.fit(Xtr_t, ytr)  # early stopping on validation fold internal to MLP if enabled
    print(f"   MLP training completed")
    mlp_scores = mlp.predict_proba(Xte_t)[:,1]
    mlp_preds = mlp.predict(Xte_t)
    
    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 6 completed ({step_time:.1f}s) | Estimated remaining: ~{2:.0f}-{3:.0f} min | Elapsed: {elapsed:.1f}s")

    # Step 7: Final Metrics and Plotting
    step_start = time.time()
    print(f"\n📈 Step 7: Computing final metrics and generating plots...")
    
    from .metrics import binary_metrics
    print(f"   Computing test metrics for all models...")
    metrics = {
        "dt": binary_metrics(yte, dt_scores, dt_preds),
        "knn": binary_metrics(yte, knn_scores, knn_preds),
        "svm_linear": binary_metrics(yte, svm_scores, svm_preds),
        "svm_rbf": binary_metrics(yte, rbf_scores, rbf_preds),
        "mlp": binary_metrics(yte, mlp_scores, mlp_preds),
        "prevalence_baseline": prevalence_baseline(yte)
    }
    save_json(os.path.join(out_dir, "metrics_test.json"), metrics)

    print(f"   Generating PR/ROC curves for all models...")
    os.makedirs(os.path.join(out_dir, "mlp"), exist_ok=True)
    
    from .plots import plot_pr_roc
    for model_name, subdir in [("DT", "dt"), ("kNN", "knn"), ("SVM Linear", "svm_linear"), ("SVM RBF", "svm_rbf"), ("MLP", "mlp")]:
        print(f"   Creating plots for {model_name}...", end=" ", flush=True)
        scores_var = f"{subdir.replace('_', '')}_scores" if subdir != "dt" and subdir != "knn" else f"dt_scores" if subdir == "dt" else f"knn_scores"
        preds_var = f"{subdir.replace('_', '')}_preds" if subdir != "dt" and subdir != "knn" else f"dt_preds" if subdir == "dt" else f"knn_preds"
        scores = dt_scores if subdir == "dt" else knn_scores if subdir == "knn" else svm_scores if subdir == "svm_linear" else rbf_scores if subdir == "svm_rbf" else mlp_scores
        preds = dt_preds if subdir == "dt" else knn_preds if subdir == "knn" else svm_preds if subdir == "svm_linear" else rbf_preds if subdir == "svm_rbf" else mlp_preds
        plot_pr_roc(os.path.join(out_dir, subdir), yte, scores, preds, is_multiclass=False, title_prefix=model_name)
        print(f"Done")
    
    step_time = time.time() - step_start
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Total execution time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Results saved to: {out_dir}")
    print(f"Generated files:")
    print(f"  - metrics_test.json (final test metrics)")
    print(f"  - dt/ (Decision Tree plots)")
    print(f"  - knn/ (kNN plots)")
    print(f"  - svm_linear/ (Linear SVM plots)")
    print(f"  - svm_rbf/ (RBF SVM plots)")
    print(f"  - mlp/ (MLP plots)")
    print(f"{'='*60}")

def run_us(cfg, mode, out_dir, encoding, seed, us_path):
    start_time = time.time()
    print(f"\n{'='*60}")
    print("🚦 US ACCIDENTS DATASET EXPERIMENTS STARTING")
    print(f"{'='*60}")

    # Step 1: Load and preprocess
    step_start = time.time()
    print(f"\n📊 Step 1: Loading dataset and preprocessing...")
    X, y = load_us_accidents(us_path or cfg["dataset_paths"]["us_accidents"])
    set_global_seed(seed or cfg["random_seed"])
    caps = cfg["modes"][mode]["us_accidents"]
    os.makedirs(out_dir, exist_ok=True)
    save_json(os.path.join(out_dir, "data_info.json"), {"rows": len(X)})

    # Single train test split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg.get("test_size", 0.2), random_state=seed or cfg["random_seed"])
    train_idx, test_idx = next(sss.split(X, y))
    Xtr, ytr = X.iloc[train_idx], y[train_idx]
    Xte, yte = X.iloc[test_idx], y[test_idx]

    # Preprocess
    pre = TabularPreprocessor(encoding=encoding or cfg.get("encoding", "frequency"))
    # Validation split indices before fitting
    tr_idx, val_idx = train_val_split_idx(len(Xtr), cfg.get("val_size", 0.2), seed or cfg["random_seed"])
    Xtr_tr_df, ytr_tr = Xtr.iloc[tr_idx], ytr[tr_idx]
    Xtr_val_df, ytr_val = Xtr.iloc[val_idx], ytr[val_idx]
    # Fit encoder only on inner train fold
    pre.fit(Xtr_tr_df, ytr_tr)
    Xtr_tr = pre.transform(Xtr_tr_df)
    Xtr_val = pre.transform(Xtr_val_df)
    Xtr_t = pre.transform(Xtr)
    Xte_t = pre.transform(Xte)

    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 1 completed ({step_time:.1f}s) | Rows: {len(X)} | Elapsed: {elapsed:.1f}s")

    # Step 2: Decision Tree at capped rows
    step_start = time.time()
    print(f"\n🌳 Step 2: Training Decision Tree (cap={caps['dt_train_rows']})...")
    X_dt, y_dt = select_rows(pd.DataFrame(Xtr_tr), ytr_tr, caps["dt_train_rows"], seed or cfg["random_seed"])
    dt = make_dt(max_depth=14, min_samples_leaf=100, min_samples_split=200, max_features="sqrt", ccp_alpha=0.0, class_weight="balanced")
    dt.fit(X_dt.values, y_dt)
    dt_val_pred = dt.predict(Xtr_val)
    # Learning curve sizes
    fracs = [0.2, 0.4, 0.6, 0.8, 1.0]
    tr_scores, val_scores = [], []
    for f in fracs:
        nsub = max(20000, int(f * len(X_dt)))
        Xs, ys = select_rows(X_dt, y_dt, nsub, seed or cfg["random_seed"])
        dt2 = make_dt(max_depth=14, min_samples_leaf=100, min_samples_split=200, max_features="sqrt", ccp_alpha=0.0, class_weight="balanced")
        dt2.fit(Xs.values, ys)
        tr_scores.append(f1_score(ys, dt2.predict(Xs.values), average="macro"))
        val_scores.append(f1_score(ytr_val, dt2.predict(Xtr_val), average="macro"))
    plot_learning_curve(os.path.join(out_dir, "dt", "learning_curve.png"),
                        [int(f*len(X_dt)) for f in fracs], tr_scores, val_scores, "DT learning curve")

    # Test eval
    dt_pred_test = dt.predict(Xte_t)
    # build scores for PR/ROC as one vs rest using predict_proba if available else one hot predictions
    if hasattr(dt, "predict_proba"):
        dt_scores_test = dt.predict_proba(Xte_t)
    else:
        # fallback proxy: one hot predictions as scores
        n_classes = len(np.unique(y))
        pred = dt.predict(Xte_t)
        dt_scores_test = np.eye(n_classes)[pred]

    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 2 completed ({step_time:.1f}s) | Elapsed: {elapsed:.1f}s")

    # Step 3: Linear SVM at capped rows
    step_start = time.time()
    print(f"\n📏 Step 3: Training Linear SVM (cap={caps['svm_linear_train_rows']})...")
    X_svm, y_svm = select_rows(pd.DataFrame(Xtr_tr), ytr_tr, caps["svm_linear_train_rows"], seed or cfg["random_seed"])
    svm = make_svm_linear(C=1.0, class_weight="balanced", max_iter=50000)
    svm.fit(X_svm.values, y_svm)
    svm_pred_test = svm.predict(Xte_t)
    # decision function to ovr matrix
    n_classes = len(np.unique(y))
    decision = svm.decision_function(Xte_t)
    if decision.ndim == 1:
        # binary special case
        svm_scores_test = np.vstack([-decision, decision]).T
    else:
        svm_scores_test = decision

    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 3 completed ({step_time:.1f}s) | Elapsed: {elapsed:.1f}s")

    # Step 4: RBF SVM on capped rows
    step_start = time.time()
    print(f"\n🔄 Step 4: Training RBF SVM (cap={caps['rbf_svm_train_rows']})...")
    X_rbf, y_rbf = select_rows(pd.DataFrame(Xtr_tr), ytr_tr, caps["rbf_svm_train_rows"], seed or cfg["random_seed"])
    rbf = make_svm_rbf(C=2.0, gamma="scale", class_weight="balanced")
    rbf.fit(X_rbf.values, y_rbf)
    rbf_pred_test = rbf.predict(Xte_t)
    # decision to one vs rest proxy
    decision_rbf = rbf.decision_function(Xte_t)
    if decision_rbf.ndim == 1:
        rbf_scores_test = np.vstack([-decision_rbf, decision_rbf]).T
    else:
        rbf_scores_test = decision_rbf

    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 4 completed ({step_time:.1f}s) | Elapsed: {elapsed:.1f}s")

    # Step 5: kNN exact with caps
    step_start = time.time()
    print(f"\n🔍 Step 5: Training kNN (train cap={caps['knn_train_rows']}, test cap={caps.get('knn_test_rows', 'full')})...")
    X_knn, y_knn = select_rows(pd.DataFrame(Xtr_tr), ytr_tr, caps["knn_train_rows"], seed or cfg["random_seed"])
    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=11, algorithm="brute", n_jobs=-1)
    knn.fit(X_knn.values, y_knn)
    # batch prediction to limit RAM
    def batch_predict_proba(model, X, batch=5000):
        out = []
        for i in range(0, X.shape[0], batch):
            out.append(model.predict_proba(X[i:i+batch]))
        return np.vstack(out)
    # Apply test cap for kNN if present
    if "knn_test_rows" in caps and caps["knn_test_rows"] is not None:
        knn_test_n = min(caps["knn_test_rows"], Xte_t.shape[0])
        Xte_t_knn = Xte_t[:knn_test_n]
        yte_knn = yte[:knn_test_n]
    else:
        Xte_t_knn = Xte_t
        yte_knn = yte
    knn_scores_test = batch_predict_proba(knn, Xte_t_knn)
    knn_pred_test = knn.predict(Xte_t_knn)

    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 5 completed ({step_time:.1f}s) | Elapsed: {elapsed:.1f}s")

    # Step 6: MLP
    step_start = time.time()
    print(f"\n🧠 Step 6: Training MLP (cap={caps['nn_train_rows']})...")
    mlp = make_mlp(hidden_layer_sizes=(512, 512), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3)
    X_nn, y_nn = select_rows(pd.DataFrame(Xtr_tr), ytr_tr, caps["nn_train_rows"], seed or cfg["random_seed"])
    mlp.fit(X_nn.values, y_nn)
    mlp_scores_test = mlp.predict_proba(Xte_t)
    mlp_pred_test = mlp.predict(Xte_t)

    step_time = time.time() - step_start
    elapsed = time.time() - start_time
    print(f"✅ Step 6 completed ({step_time:.1f}s) | Elapsed: {elapsed:.1f}s")

    # Step 7: Metrics and plots
    step_start = time.time()
    print(f"\n📈 Step 7: Computing metrics and generating plots...")
    from .metrics import multiclass_metrics
    metrics = {
        "dt": multiclass_metrics(yte, dt_scores_test, dt_pred_test),
        "svm_linear": multiclass_metrics(yte, svm_scores_test, svm_pred_test),
        "svm_rbf": multiclass_metrics(yte, rbf_scores_test, rbf_pred_test),
        # Note: kNN evaluated on a capped test subset for speed
        "knn": multiclass_metrics(yte_knn, knn_scores_test, knn_pred_test),
        "mlp": multiclass_metrics(yte, mlp_scores_test, mlp_pred_test)
    }
    save_json(os.path.join(out_dir, "metrics_test.json"), metrics)
    # Curves
    plot_pr_roc(os.path.join(out_dir, "dt"), yte, dt_scores_test, dt_pred_test, is_multiclass=True, title_prefix="DT")
    plot_pr_roc(os.path.join(out_dir, "svm_linear"), yte, svm_scores_test, svm_pred_test, is_multiclass=True, title_prefix="SVM Linear")
    plot_pr_roc(os.path.join(out_dir, "svm_rbf"), yte, rbf_scores_test, rbf_pred_test, is_multiclass=True, title_prefix="SVM RBF")
    plot_pr_roc(os.path.join(out_dir, "knn"), yte_knn, knn_scores_test, knn_pred_test, is_multiclass=True, title_prefix="kNN")
    plot_pr_roc(os.path.join(out_dir, "mlp"), yte, mlp_scores_test, mlp_pred_test, is_multiclass=True, title_prefix="MLP")

    step_time = time.time() - step_start
    total_time = time.time() - start_time
    print(f"✅ Step 7 completed ({step_time:.1f}s)")
    print(f"\n{'='*60}")
    print("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print(f"Total execution time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Results saved to: {out_dir}")

def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.encoding is None:
        args.encoding = cfg.get("encoding", "frequency")
    if args.seed is None:
        args.seed = cfg.get("random_seed", 42)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dataset == "hotel":
        run_hotel(cfg, args.compute_mode, args.out_dir, args.encoding, args.seed, args.hotel_path)
    else:
        run_us(cfg, args.compute_mode, args.out_dir, args.encoding, args.seed, args.us_path)

if __name__ == "__main__":
    main()
