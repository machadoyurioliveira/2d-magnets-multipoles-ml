"""
validar_dataset.py

Checa a integridade do dataset antes de treinar. Pensado para pegar, cedo,
os problemas que já apareceram neste projeto:

  - células numéricas convertidas em DATA (artefato do Excel/LibreOffice ao abrir/salvar .xlsx)
  - valores absurdos (ex.: 1e16), típicos de conversão de separador decimal/milhar
  - IDs duplicados e rótulos inconsistentes (GS x Target_GS)
  - blocos de features ausentes (estrutura, composição) e taxa de NaN por bloco

Uso:
    python src/utils/validar_dataset.py                       # usa $FMAFM_DATA_DIR/<dataset completo>
    python src/utils/validar_dataset.py caminho/para/arquivo.csv

Código de saída: 0 = sem erros (pode haver avisos) | 1 = erros encontrados.
"""

import os
import sys
import datetime

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))
CAMINHO_PADRAO = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv")

COLUNAS_OBRIGATORIAS = ["ID", "Sistema", "Layer_Group", "GS", "Target_GS",
                        "MAGMOM_Inicial_Soma_Abs", "MAGMOM_Inicial_Media_Abs"]
LIMITE_VALOR_ABSURDO = 1e6  # multipolos em e·Å^n e MAGMOM em µB ficam muito abaixo disso

erros, avisos = [], []


def erro(msg):
    erros.append(msg)
    print(f"[ERRO]  {msg}")


def aviso(msg):
    avisos.append(msg)
    print(f"[AVISO] {msg}")


def info(msg):
    print(f"[info]  {msg}")


def carregar(caminho):
    if caminho.lower().endswith((".xlsx", ".xls")):
        aviso("Arquivo Excel: prefira o CSV original (o Excel altera números e converte valores em datas).")
        return pd.read_excel(caminho)
    return pd.read_csv(caminho, sep=";")


def main():
    caminho = sys.argv[1] if len(sys.argv) > 1 else CAMINHO_PADRAO
    if not os.path.exists(caminho):
        print(f"Arquivo não encontrado: {caminho}")
        sys.exit(1)

    df = carregar(caminho)
    print(f"Arquivo : {caminho}")
    print(f"Shape   : {df.shape[0]} linhas x {df.shape[1]} colunas\n")

    # 1. colunas obrigatórias
    faltando = [c for c in COLUNAS_OBRIGATORIAS if c not in df.columns]
    if faltando:
        erro(f"Colunas obrigatórias ausentes: {faltando}")

    # 2. células convertidas em data
    por_coluna = {}
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            por_coluna[c] = int(df[c].notna().sum())
        elif df[c].dtype == object:
            n = int(df[c].map(lambda v: isinstance(v, (datetime.datetime, datetime.date))).sum())
            if n:
                por_coluna[c] = n
    if por_coluna:
        erro(f"{sum(por_coluna.values())} células convertidas em data em {len(por_coluna)} colunas "
             f"(ex.: {list(por_coluna.items())[:3]}). Provável passagem pelo Excel.")

    # 3. ID e rótulos
    if "ID" in df.columns and df["ID"].duplicated().any():
        erro(f"{int(df['ID'].duplicated().sum())} IDs duplicados.")
    if {"GS", "Target_GS"} <= set(df.columns):
        esperado = df["GS"].map({"FM": 0, "AFM": 1})
        if esperado.isna().any():
            erro(f"GS com valores fora de {{FM, AFM}}: {df.loc[esperado.isna(), 'GS'].unique()[:5]}")
        elif not (esperado.values == pd.to_numeric(df["Target_GS"], errors="coerce").values).all():
            erro("Target_GS inconsistente com GS (esperado FM=0, AFM=1).")
        else:
            vc = df["Target_GS"].value_counts()
            info(f"Classes: FM={int(vc.get(0, 0))} ({vc.get(0, 0) / len(df):.1%}) | "
                 f"AFM={int(vc.get(1, 0))} ({vc.get(1, 0) / len(df):.1%})")

    # 4. valores absurdos
    ignorar = {"ID", "Sistema", "Layer_Group", "GS", "Target_GS"}
    absurdos = {}
    for c in df.columns:
        if c in ignorar or c in por_coluna:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        n = int((v.abs() > LIMITE_VALOR_ABSURDO).sum())
        if n:
            absurdos[c] = n
    if absurdos:
        erro(f"Valores com |x| > {LIMITE_VALOR_ABSURDO:.0e} em {len(absurdos)} colunas "
             f"(ex.: {list(absurdos.items())[:4]}). Suspeita de conversão de separador decimal/milhar.")

    # 5. blocos de features
    blocos = {
        "Multipolos": [c for c in df.columns if c.startswith(("Dipolo_", "Quadrupolo_", "Octopolo_"))],
        "MAGMOM inicial": [c for c in df.columns if c.startswith("MAGMOM_Inicial_")],
        "ExchPath (POSCAR)": [c for c in df.columns if c.startswith("ExchPath_")],
        "CoordFP (POSCAR)": [c for c in df.columns if c.startswith("CoordFP_")],
        "Simetria (POSCAR)": [c for c in df.columns if c.startswith("Simetria_")],
        "Magpie (composição)": [c for c in df.columns if c.startswith("MagpieData")],
    }
    print()
    for nome, cols in blocos.items():
        if not cols:
            info(f"{nome:<22}: ausente")
            continue
        sub = df[cols].apply(pd.to_numeric, errors="coerce") if nome not in ("Simetria (POSCAR)",) else df[cols]
        frac_linhas_nan = float(sub.isna().any(axis=1).mean())
        info(f"{nome:<22}: {len(cols):>3} colunas | linhas com algum NaN: {frac_linhas_nan:.1%}")
    if not blocos["Magpie (composição)"]:
        aviso("Sem colunas MagpieData_*: este dataset não tem composição (F1 esperado ~70%, não ~75%).")
    if not blocos["ExchPath (POSCAR)"]:
        aviso("Sem colunas ExchPath_*: este dataset não tem os descritores estruturais.")
    if "ExchPath_NumPares" in df.columns:
        sem_par = float((pd.to_numeric(df["ExchPath_NumPares"], errors="coerce") == 0).mean())
        info(f"Amostras sem nenhum caminho de exchange M-X-M identificado (NumPares=0): {sem_par:.1%}")

    # 6. consistência das colunas de magnitude (informativo; confirme a definição no seu código)
    def checa_norma(prefixo, mag):
        comps = [c for c in df.columns if c.startswith(prefixo) and c != mag]
        if mag in df.columns and comps and not por_coluna:
            X = df[comps].apply(pd.to_numeric, errors="coerce").values
            alvo = pd.to_numeric(df[mag], errors="coerce").values
            dev = np.nanmax(np.abs(np.linalg.norm(X, axis=1) - alvo))
            info(f"{mag}: desvio máx. vs. norma L2/Frobenius das {len(comps)} componentes = {dev:.3g}")
    for pref, mag in [("Dipolo_", "Dipolo_Mag"), ("Quadrupolo_", "Quadrupolo_Mag"), ("Octopolo_", "Octopolo_Mag")]:
        checa_norma(pref, mag)

    print(f"\nResumo: {len(erros)} erro(s), {len(avisos)} aviso(s).")
    sys.exit(1 if erros else 0)


if __name__ == "__main__":
    main()
