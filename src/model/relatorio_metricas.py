"""
relatorio_metricas.py

Mede o modelo final sob CV estratificada repetida e gera um relatório com várias métricas
(F1 ponderado/macro/por classe, precisão e recall por classe, acurácia, acurácia balanceada,
ROC-AUC, MCC), mais a matriz de confusão e as probabilidades fora-da-amostra (OOF).

Pré-requisito: rodar antes  src/model/modelo_final.py  (ele grava config_modelo_final.json,
com a lista de features e os hiperparâmetros usados aqui).

Uso:
    export FMAFM_DATA_DIR=/caminho/para/dados
    python src/model/relatorio_metricas.py                 # CV 5x10 (padrão)
    python src/model/relatorio_metricas.py --repeats 3     # mais rápido

Saídas (em FMAFM_DATA_DIR):
    relatorio_metricas.md      resumo em Markdown (cole em docs/05_resultados_e_validacao.md)
    relatorio_metricas.csv     métricas por fold (50 linhas no padrão)
    oof_predicoes.csv          ID, y_true, proba_AFM (1 predição por amostra, repetição 0)
                               -> use para o diagnóstico "erro x |ΔEf|"

ATENÇÃO: a lista de features em config_modelo_final.json foi escolhida com dados que entram
nos folds; o resultado é levemente otimista (ver docs/05, ameaça nº 1). Para o número sem
viés, use src/experiments/nested_cv_selecao_features.py.
"""

import os
import sys
import json
import datetime
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score,
                             balanced_accuracy_score, roc_auc_score, matthews_corrcoef,
                             confusion_matrix)
from xgboost import XGBClassifier

DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))
eps = 1e-6


def engenharia_features(df):
    """Manter em sincronia com src/model/modelo_final.py."""
    if 'Quadrupolo_YZ' in df.columns:
        df['Razao_Quad_YZ_Mag'] = df['Quadrupolo_YZ'] / (df['MAGMOM_Inicial_Media_Abs'] + eps)
    if 'Octopolo_YYY' in df.columns:
        df['Razao_Oct_YYY_Mag'] = df['Octopolo_YYY'] / (df['MAGMOM_Inicial_Media_Abs'] + eps)
    if 'Dipolo_Mag' in df.columns:
        df['Densidade_Dip_Mag'] = df['Dipolo_Mag'] * df['MAGMOM_Inicial_Soma_Abs']
    if 'Quadrupolo_Mag' in df.columns:
        df['Densidade_Quad_Mag'] = df['Quadrupolo_Mag'] * df['MAGMOM_Inicial_Soma_Abs']
    if 'Octopolo_Mag' in df.columns:
        df['Densidade_Oct_Mag'] = df['Octopolo_Mag'] * df['MAGMOM_Inicial_Soma_Abs']
    if 'Quadrupolo_Mag' in df.columns:
        df['Anisotropia_Relativa_Quad'] = df['Quadrupolo_Mag'] / (df['MAGMOM_Inicial_Soma_Abs'] + eps)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.environ.get(
        "FMAFM_DATASET", os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv")))
    ap.add_argument("--config", default=os.path.join(DATA_DIR, "config_modelo_final.json"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.exists(args.config):
        sys.exit(f"Não achei {args.config}. Rode antes: python src/model/modelo_final.py")
    cfg = json.load(open(args.config, encoding="utf-8"))
    features, params = cfg["features"], dict(cfg["hiperparametros"])
    params["n_jobs"] = 1

    df = engenharia_features(pd.read_csv(args.dataset, sep=";"))
    ignorar = [c for c in ['ID', 'ID_x', 'ID_y', 'Sistema', 'GS', 'Target_GS'] if c in df.columns]
    X_all = pd.get_dummies(df[[c for c in df.columns if c not in ignorar]], drop_first=True)
    ausentes = [f for f in features if f not in X_all.columns]
    if ausentes:
        sys.exit(f"{len(ausentes)} features do config não existem neste dataset (ex.: {ausentes[:3]}).")
    X, y = X_all[features], df["Target_GS"].astype(int).values
    ids = df["ID"].astype(str).values if "ID" in df.columns else np.arange(len(df)).astype(str)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    linhas, oof = [], np.full(len(y), np.nan)
    for i, (tr, te) in enumerate(cv.split(X, y)):
        rep, fold = divmod(i, 5)
        m = XGBClassifier(**params).fit(X.iloc[tr], y[tr])
        proba = m.predict_proba(X.iloc[te])[:, 1]
        pred = (proba >= 0.5).astype(int)
        yt = y[te]
        linhas.append(dict(
            rep=rep, fold=fold,
            f1_ponderado=f1_score(yt, pred, average="weighted"),
            f1_macro=f1_score(yt, pred, average="macro"),
            f1_FM=f1_score(yt, pred, pos_label=0), f1_AFM=f1_score(yt, pred, pos_label=1),
            precisao_FM=precision_score(yt, pred, pos_label=0), recall_FM=recall_score(yt, pred, pos_label=0),
            precisao_AFM=precision_score(yt, pred, pos_label=1), recall_AFM=recall_score(yt, pred, pos_label=1),
            acuracia=accuracy_score(yt, pred), acuracia_balanceada=balanced_accuracy_score(yt, pred),
            roc_auc=roc_auc_score(yt, proba), mcc=matthews_corrcoef(yt, pred)))
        if rep == 0:
            oof[te] = proba

    met = pd.DataFrame(linhas)
    met.to_csv(os.path.join(DATA_DIR, "relatorio_metricas.csv"), index=False)
    pd.DataFrame({"ID": ids, "y_true": y, "proba_AFM": oof}).to_csv(
        os.path.join(DATA_DIR, "oof_predicoes.csv"), index=False)

    cm = confusion_matrix(y, (oof >= 0.5).astype(int))
    nomes = {"f1_ponderado": "F1 ponderado (métrica oficial)", "f1_macro": "F1 macro", "f1_FM": "F1 — FM",
             "f1_AFM": "F1 — AFM", "precisao_FM": "Precisão — FM", "recall_FM": "Recall — FM",
             "precisao_AFM": "Precisão — AFM", "recall_AFM": "Recall — AFM", "acuracia": "Acurácia",
             "acuracia_balanceada": "Acurácia balanceada", "roc_auc": "ROC-AUC", "mcc": "MCC"}
    md = [f"# Relatório de métricas — modelo final ({datetime.date.today().isoformat()})", "",
          f"- Dataset: `{os.path.basename(args.dataset)}` — {len(y)} amostras "
          f"(FM={int((y == 0).sum())}, AFM={int((y == 1).sum())})",
          f"- Features: {len(features)} | Validação: CV estratificada 5 folds × {args.repeats} repetições "
          f"({len(met)} estimativas) | limiar 0,5", "",
          "| Métrica | Média ± desvio | Mín. | Máx. |", "|---|---|---|---|"]
    for col, nome in nomes.items():
        v = met[col]
        md.append(f"| {nome} | {v.mean():.4f} ± {v.std():.4f} | {v.min():.4f} | {v.max():.4f} |")
    md += ["", "## Matriz de confusão (predições fora-da-amostra, repetição 0)", "",
           "| | Previsto FM | Previsto AFM |", "|---|---|---|",
           f"| **Real FM** | {cm[0, 0]} | {cm[0, 1]} |", f"| **Real AFM** | {cm[1, 0]} | {cm[1, 1]} |", "",
           "Aviso: lista de features escolhida com dados que entram nos folds → resultado levemente otimista."]
    saida = os.path.join(DATA_DIR, "relatorio_metricas.md")
    open(saida, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nArquivos em {DATA_DIR}: relatorio_metricas.md / .csv, oof_predicoes.csv")


if __name__ == "__main__":
    main()
