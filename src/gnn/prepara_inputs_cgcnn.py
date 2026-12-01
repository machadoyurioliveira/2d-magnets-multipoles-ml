"""
prepara_inputs_cgcnn.py

Prepara a pasta de entrada do CGCNN (https://github.com/txie-93/cgcnn) a partir dos
POSCARs e do dataset de ML, para classificação FM (0) x AFM (1):

    <saida>/
      atom_init.json        <- copiar do repositório do CGCNN (ver abaixo)
      id_prop.csv           <- "ID,label" SEM cabeçalho (formato exigido pelo CGCNN)
      <ID>.cif              <- uma estrutura por material
      cv_folds.csv          <- atribuição de folds idêntica à da CV do XGBoost (comparação pareada)
      mag_features.json     <- [NOVO] features magnéticas por átomo (is_magnetic, magmom_media, magmom_soma)
                               para rodar o CGCNN tanto no modo padrão (standard) quanto enriquecido (mag)

Uso (a partir da raiz do repositório):
    export FMAFM_DATA_DIR=/caminho/para/dados
    python src/gnn/prepara_inputs_cgcnn.py
    python src/gnn/prepara_inputs_cgcnn.py --dataset X.csv --poscars pasta/ --out saida/ --repeats 10
"""

import os
import sys
import json
import argparse

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))

# Mesma lista de centros magnéticos usada em src/dataset/extrai_descritores_estruturais.py
ELEMENTOS_MAGNETICOS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura_e_composicao.csv"))
    ap.add_argument("--poscars", default=os.path.join(DATA_DIR, "poscars"))
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "cgcnn_root"))
    ap.add_argument("--repeats", type=int, default=10, help="repetições da CV 5-fold (padrão: 10, como no XGBoost)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Lê colunas necessárias (inclui MAGMOM inicial se disponível no CSV)
    df_full = pd.read_csv(args.dataset, sep=";")
    cols_necessarias = ["ID", "Target_GS"]
    for c in ["MAGMOM_Inicial_Media_Abs", "MAGMOM_Inicial_Soma_Abs"]:
        if c in df_full.columns:
            cols_necessarias.append(c)

    df = df_full[cols_necessarias].copy()
    df["ID"] = df["ID"].astype(str)
    df["Target_GS"] = df["Target_GS"].astype(int)
    if not set(df["Target_GS"].unique()) <= {0, 1}:
        sys.exit("Target_GS precisa ser 0 (FM) ou 1 (AFM).")
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(df)} materiais no dataset | POSCARs em {args.poscars} | saída em {args.out}")

    # Normalização global de MAGMOM (apenas escala estável; não usa Target_GS)
    mag_media_max = float(df["MAGMOM_Inicial_Media_Abs"].max()) if "MAGMOM_Inicial_Media_Abs" in df else 1.0
    mag_soma_max = float(df["MAGMOM_Inicial_Soma_Abs"].max()) if "MAGMOM_Inicial_Soma_Abs" in df else 1.0
    if mag_media_max <= 0:
        mag_media_max = 1.0
    if mag_soma_max <= 0:
        mag_soma_max = 1.0

    ok, falhas = [], []
    mag_features = {}

    for _, row in df.iterrows():
        _id = str(row["ID"])
        caminho = os.path.join(args.poscars, f"POSCAR_{_id}")
        try:
            estrutura = Structure.from_file(caminho)
            cif_path = os.path.join(args.out, f"{_id}.cif")
            CifWriter(estrutura).write_file(cif_path)

            # Re-lê a estrutura do CIF gravado para garantir exatamente a mesma ordem de sítios que o CGCNN lerá
            estrutura_cif = Structure.from_file(cif_path)
            mag_media = float(row.get("MAGMOM_Inicial_Media_Abs", 0.0)) / mag_media_max
            mag_soma = float(row.get("MAGMOM_Inicial_Soma_Abs", 0.0)) / mag_soma_max
            n_mag = sum(1 for s in estrutura_cif if s.specie.symbol in ELEMENTOS_MAGNETICOS)
            frac_mag = n_mag / max(len(estrutura_cif), 1)

            # Para cada átomo i na estrutura: [is_mag (0/1), mag_media_if_mag, mag_soma_norm, frac_mag]
            site_feats = []
            for site in estrutura_cif:
                is_mag = 1.0 if site.specie.symbol in ELEMENTOS_MAGNETICOS else 0.0
                site_feats.append([
                    is_mag,
                    is_mag * mag_media,
                    is_mag * mag_soma,
                    frac_mag,
                ])
            mag_features[_id] = site_feats
            ok.append(_id)
        except Exception as e:  # POSCAR ausente ou ilegível
            falhas.append((_id, f"{type(e).__name__}: {e}"[:120]))

    # id_prop.csv: SEM cabeçalho, apenas materiais convertidos com sucesso
    prop = df[df["ID"].isin(ok)][["ID", "Target_GS"]]
    prop.to_csv(os.path.join(args.out, "id_prop.csv"), header=False, index=False)

    # Salva mag_features.json para o modo --feature-mode mag
    with open(os.path.join(args.out, "mag_features.json"), "w") as f:
        json.dump(mag_features, f)

    # folds idênticos aos da CV do XGBoost (mesma ordem de linhas, mesma semente)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    folds = pd.DataFrame({"ID": df["ID"]})
    for i, (_, teste) in enumerate(cv.split(df, df["Target_GS"])):
        rep, fold = divmod(i, 5)
        col = f"r{rep}"
        if col not in folds:
            folds[col] = -1
        folds.loc[teste, col] = fold
    folds["convertido"] = folds["ID"].isin(ok).astype(int)
    folds.to_csv(os.path.join(args.out, "cv_folds.csv"), index=False)

    print(f"\nCIFs gerados       : {len(ok)}")
    print(f"mag_features.json  : {len(mag_features)} estruturas (4 features magnéticas por sítio)")
    print(f"Falhas             : {len(falhas)}")
    for _id, motivo in falhas[:10]:
        print(f"   {_id}: {motivo}")
    if len(falhas) > 10:
        print(f"   ... e mais {len(falhas) - 10}")
    vc = prop["Target_GS"].value_counts()
    print(f"Classes (id_prop.csv): FM={int(vc.get(0, 0))} | AFM={int(vc.get(1, 0))}")

    if not os.path.exists(os.path.join(args.out, "atom_init.json")):
        print("\n[PENDENTE] Falta atom_init.json. Copie do repositório do CGCNN:\n"
              "   cp <cgcnn>/data/sample-regression/atom_init.json " + args.out)
    if falhas:
        print("\n[AVISO] Há materiais sem CIF; para comparar com o XGBoost no mesmo conjunto, "
              "filtre cv_folds.csv por convertido == 1 nos dois lados.")


if __name__ == "__main__":
    main()
