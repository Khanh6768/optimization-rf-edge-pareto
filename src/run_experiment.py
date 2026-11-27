"""
Multi-Objective Hyperparameter Optimization for Edge AI Deployment
Random Forest on UCI Breast Cancer Wisconsin (Diagnostic) Dataset
Author: Thuong Gia Khanh (MSSV: 2474802015105) - Van Lang University
"""
import os
import json
import time
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

SEEDS = [10, 20, 30, 40, 50]
BUDGET = 40
EDGE_MAX_NODES = 500
EDGE_MIN_F1 = 0.95

N_EST_CHOICES = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200]
MAX_DEPTH_CHOICES = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
MIN_SPLIT_CHOICES = [2, 4, 6, 8, 10, 15, 20]
MIN_LEAF_CHOICES = [1, 2, 3, 5, 8, 10]
MAX_FEAT_CHOICES = ["sqrt", "log2", 0.5]


def evaluate_config(params, X_tr, y_tr, X_ev, y_ev, model_seed=42):
    t0 = time.perf_counter()
    clf = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=model_seed,
        n_jobs=1,
    )
    clf.fit(X_tr, y_tr)
    train_time_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(20):
        y_pred = clf.predict(X_ev)
    infer_time_ms = ((time.perf_counter() - t1) / 20.0) * 1000.0

    return {
        "val_acc": float(accuracy_score(y_ev, y_pred)),
        "val_f1": float(f1_score(y_ev, y_pred)),
        "total_nodes": int(sum(est.tree_.node_count for est in clf.estimators_)),
        "train_time_ms": float(train_time_ms),
        "infer_time_ms": float(infer_time_ms),
    }


def sample_random_params(rng):
    return {
        "n_estimators": int(rng.choice(N_EST_CHOICES)),
        "max_depth": int(rng.choice(MAX_DEPTH_CHOICES)),
        "min_samples_split": int(rng.choice(MIN_SPLIT_CHOICES)),
        "min_samples_leaf": int(rng.choice(MIN_LEAF_CHOICES)),
        "max_features": MAX_FEAT_CHOICES[int(rng.integers(0, len(MAX_FEAT_CHOICES)))],
    }


def mutate_params(p, rng):
    child = p.copy()
    key = rng.choice(["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"])
    if key == "n_estimators":
        idx = int(np.clip(N_EST_CHOICES.index(child[key]) + rng.choice([-2, -1, 1, 2]), 0, len(N_EST_CHOICES) - 1))
        child[key] = N_EST_CHOICES[idx]
    elif key == "max_depth":
        idx = int(np.clip(MAX_DEPTH_CHOICES.index(child[key]) + rng.choice([-2, -1, 1, 2]), 0, len(MAX_DEPTH_CHOICES) - 1))
        child[key] = MAX_DEPTH_CHOICES[idx]
    elif key == "min_samples_split":
        idx = int(np.clip(MIN_SPLIT_CHOICES.index(child[key]) + rng.choice([-1, 1]), 0, len(MIN_SPLIT_CHOICES) - 1))
        child[key] = MIN_SPLIT_CHOICES[idx]
    elif key == "min_samples_leaf":
        idx = int(np.clip(MIN_LEAF_CHOICES.index(child[key]) + rng.choice([-1, 1]), 0, len(MIN_LEAF_CHOICES) - 1))
        child[key] = MIN_LEAF_CHOICES[idx]
    else:
        child[key] = MAX_FEAT_CHOICES[int(rng.integers(0, len(MAX_FEAT_CHOICES)))]
    return child


def crossover_params(p1, p2, rng):
    return {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in p1.keys()}


def get_pareto_mask(f1_arr, nodes_arr):
    n = len(f1_arr)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (f1_arr[j] >= f1_arr[i] and nodes_arr[j] <= nodes_arr[i]) and (
                f1_arr[j] > f1_arr[i] or nodes_arr[j] < nodes_arr[i]
            ):
                mask[i] = False
                break
    return mask


def composite_score(f1, nodes):
    return f1 - 0.03 * (nodes / 3000.0)


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    data = load_breast_cancer()
    X, y = data.data, data.target
    X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_trval, y_trval, test_size=0.25, random_state=42, stratify=y_trval)

    baseline_params = {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"}
    base_val = evaluate_config(baseline_params, X_train, y_train, X_val, y_val)
    print("Baseline Validation:", base_val)

    logs = []
    for seed in SEEDS:
        rng_rs = np.random.default_rng(seed)
        for trial in range(1, BUDGET + 1):
            p = sample_random_params(rng_rs)
            ev = evaluate_config(p, X_train, y_train, X_val, y_val)
            logs.append({"method": "RandomSearch", "seed": seed, "trial": trial, **p, **ev,
                         "edge_feasible": (ev["total_nodes"] <= EDGE_MAX_NODES) and (ev["val_f1"] >= EDGE_MIN_F1)})

        rng_ga = np.random.default_rng(seed + 1000)
        pop_size, pop, trial_cnt = 8, [], 0
        for g in range(BUDGET // pop_size):
            if g == 0:
                cands = [sample_random_params(rng_ga) for _ in range(pop_size)]
            else:
                f1s = np.array([ind["ev"]["val_f1"] for ind in pop])
                nds = np.array([ind["ev"]["total_nodes"] for ind in pop])
                pmask = get_pareto_mask(f1s, nds)
                pool = [pop[i] for i in range(len(pop)) if pmask[i]] + sorted(
                    pop, key=lambda ind: composite_score(ind["ev"]["val_f1"], ind["ev"]["total_nodes"]), reverse=True
                )[:4]
                cands = []
                for _ in range(pop_size):
                    child = crossover_params(pool[int(rng_ga.integers(0, len(pool)))]["params"],
                                             pool[int(rng_ga.integers(0, len(pool)))]["params"], rng_ga)
                    if rng_ga.random() < 0.85:
                        child = mutate_params(child, rng_ga)
                    cands.append(child)
            for p in cands:
                trial_cnt += 1
                ev = evaluate_config(p, X_train, y_train, X_val, y_val)
                pop.append({"params": p, "ev": ev})
                logs.append({"method": "ParetoGA", "seed": seed, "trial": trial_cnt, **p, **ev,
                             "edge_feasible": (ev["total_nodes"] <= EDGE_MAX_NODES) and (ev["val_f1"] >= EDGE_MIN_F1)})

    df = pd.DataFrame(logs)
    df.to_csv("results/trials_log.csv", index=False)
    print("Experiment complete! Logs saved to results/trials_log.csv")


if __name__ == "__main__":
    main()
