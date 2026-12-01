"""
extrai_descritores_estruturais.py

Extrai descritores estruturais de arquivos POSCAR (pymatgen/matminer) e
funde com o dataset de multipolos já existente, para uso como features
adicionais no classificador FM/AFM.

Requer:
    pip install pymatgen matminer

ANTES DE RODAR, ajuste a seção CONFIGURAÇÃO abaixo para:
  - o caminho real da pasta com os POSCARs
  - o padrão de nome de arquivo (ex: POSCAR_<id>, <id>.vasp, etc.)
  - a lista de elementos considerados "centros magnéticos" no seu dataset
  - a coluna de junção do CSV de multipolos (ID vs Sistema)
"""

import os
import glob
from itertools import combinations

import numpy as np
import pandas as pd

from pymatgen.core import Structure
from pymatgen.analysis.local_env import CrystalNN

from matminer.featurizers.site import CrystalNNFingerprint
from matminer.featurizers.structure import SiteStatsFingerprint, GlobalSymmetryFeatures

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO — ajustar para sua estrutura de pastas real
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("FMAFM_DATA_DIR", os.path.join(os.getcwd(), "data"))  # pasta dos CSVs (defina FMAFM_DATA_DIR para mudar)
PASTA_POSCARS = os.path.join(DATA_DIR, "poscars")   # um POSCAR por sistema
CSV_MULTIPOLOS = os.path.join(DATA_DIR, "dataset_ml_multipolos_pronto.csv")
CSV_SAIDA = os.path.join(DATA_DIR, "dataset_ml_multipolos_com_estrutura.csv")

# Elementos considerados "centros magnéticos" — ajuste conforme seu dataset
# (tipicamente metais de transição 3d; adicione 4d/4f/lantanídeos se necessário)
ELEMENTOS_MAGNETICOS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
}

RAIO_CORTE_MM = 4.0  # Å — raio de corte para pares M-M candidatos a exchange path


# ---------------------------------------------------------------------------
# 1. Descritores de caminho de exchange (M-X-M): ângulos e distâncias
# ---------------------------------------------------------------------------
def sitios_magneticos(struct: Structure):
    return [i for i, site in enumerate(struct) if site.specie.symbol in ELEMENTOS_MAGNETICOS]


def descritores_exchange_path(struct: Structure, cnn: CrystalNN):
    """
    Para cada par de centros magnéticos dentro do raio de corte, identifica
    ligante(s) ponte compartilhado(s) (vizinhos comuns não-magnéticos) e
    calcula distância M-M e ângulo M-X-M (superexchange).
    Retorna estatísticas agregadas sobre todos os pares/pontes encontrados.
    """
    idx_mag = sitios_magneticos(struct)

    chaves = [
        "ExchPath_Angulo_Media", "ExchPath_Angulo_Min", "ExchPath_Angulo_Max",
        "ExchPath_Angulo_Std", "ExchPath_Dist_MM_Media", "ExchPath_Dist_MM_Min",
        "ExchPath_NumPares",
    ]
    vazio = {k: (np.nan if k != "ExchPath_NumPares" else 0) for k in chaves}

    if len(idx_mag) < 2:
        return vazio

    vizinhos_por_sitio = {}
    for i in idx_mag:
        try:
            vizinhos_por_sitio[i] = cnn.get_nn_info(struct, i)
        except Exception:
            vizinhos_por_sitio[i] = []

    angulos, distancias_mm = [], []

    for i, j in combinations(idx_mag, 2):
        dist_mm = struct.get_distance(i, j)
        if dist_mm > RAIO_CORTE_MM:
            continue

        viz_i = {v["site_index"] for v in vizinhos_por_sitio.get(i, [])
                  if struct[v["site_index"]].specie.symbol not in ELEMENTOS_MAGNETICOS}
        viz_j = {v["site_index"] for v in vizinhos_por_sitio.get(j, [])
                  if struct[v["site_index"]].specie.symbol not in ELEMENTOS_MAGNETICOS}
        pontes = viz_i & viz_j
        if not pontes:
            continue

        distancias_mm.append(dist_mm)
        for k in pontes:
            angulos.append(struct.get_angle(i, k, j))  # ângulo M-X-M em graus

    if not angulos:
        return vazio

    return {
        "ExchPath_Angulo_Media": float(np.mean(angulos)),
        "ExchPath_Angulo_Min": float(np.min(angulos)),
        "ExchPath_Angulo_Max": float(np.max(angulos)),
        "ExchPath_Angulo_Std": float(np.std(angulos)),
        "ExchPath_Dist_MM_Media": float(np.mean(distancias_mm)),
        "ExchPath_Dist_MM_Min": float(np.min(distancias_mm)),
        "ExchPath_NumPares": len(angulos),
    }


# ---------------------------------------------------------------------------
# 2. Fingerprint de coordenação local (matminer), agregado sobre sítios magnéticos
# ---------------------------------------------------------------------------
def construir_site_featurizer():
    return CrystalNNFingerprint.from_preset("ops")


def descritores_coordenacao(struct: Structure, site_fp: CrystalNNFingerprint, prefixo="CoordFP_"):
    idx_mag = sitios_magneticos(struct)
    if not idx_mag:
        return {}

    valores_por_sitio = []
    for i in idx_mag:
        try:
            valores_por_sitio.append(site_fp.featurize(struct, i))
        except Exception:
            continue

    if not valores_por_sitio:
        return {}

    arr = np.array(valores_por_sitio, dtype=float)
    labels = site_fp.feature_labels()

    saida = {}
    for stat_nome, stat_fn in [("Media", np.mean), ("Std", np.std),
                                ("Min", np.min), ("Max", np.max)]:
        vals = stat_fn(arr, axis=0)
        for lbl, v in zip(labels, vals):
            saida[f"{prefixo}{lbl}_{stat_nome}"] = float(v)
    return saida


# ---------------------------------------------------------------------------
# 3. Simetria global (matminer)
# ---------------------------------------------------------------------------
def descritores_simetria(struct: Structure):
    gsf = GlobalSymmetryFeatures()
    try:
        vals = gsf.featurize(struct)
        labels = gsf.feature_labels()
        return {f"Simetria_{l}": v for l, v in zip(labels, vals)}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# 4. Loop principal
# ---------------------------------------------------------------------------
def main():
    df_multipolos = pd.read_csv(CSV_MULTIPOLOS, sep=';')

    # ATENÇÃO: ajuste o padrão de busca conforme a extensão/nome real dos seus arquivos
    arquivos = sorted(
        glob.glob(os.path.join(PASTA_POSCARS, "*.vasp"))
        + glob.glob(os.path.join(PASTA_POSCARS, "POSCAR_*"))
    )
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum POSCAR encontrado em {PASTA_POSCARS}. "
            "Ajuste PASTA_POSCARS e o padrão de nome de arquivo."
        )

    cnn = CrystalNN()
    site_fp = construir_site_featurizer()
    linhas = []

    for caminho in arquivos:
        # ATENÇÃO: ajuste a extração do ID conforme sua convenção real de nomes
        sistema_id = os.path.splitext(os.path.basename(caminho))[0].replace("POSCAR_", "")

        try:
            struct = Structure.from_file(caminho)
        except Exception as e:
            print(f"[AVISO] Falha ao ler {caminho}: {e}")
            continue

        registro = {"ID": sistema_id}
        registro.update(descritores_exchange_path(struct, cnn))
        registro.update(descritores_coordenacao(struct, site_fp))
        registro.update(descritores_simetria(struct))
        linhas.append(registro)
        print(f"Processado: {sistema_id}")

    df_estrutural = pd.DataFrame(linhas)

    # ATENÇÃO: confirme se a chave de junção do seu CSV é 'ID' ou 'Sistema'
    chave = "ID" if "ID" in df_multipolos.columns else "Sistema"

    # garante que ambas as chaves de junção sejam string, evitando erro de
    # merge entre int64 (CSV de multipolos) e object (ID extraído do POSCAR)
    df_multipolos[chave] = df_multipolos[chave].astype(str)
    df_estrutural["ID"] = df_estrutural["ID"].astype(str)

    df_final = df_multipolos.merge(df_estrutural, left_on=chave, right_on="ID", how="left")

    n_sem_estrutura = df_final["ExchPath_NumPares"].isna().sum()
    if n_sem_estrutura:
        print(f"[AVISO] {n_sem_estrutura} sistemas sem descritores estruturais "
              "(POSCAR ausente, falha na leitura, ou <2 centros magnéticos) — "
              "verifique antes de treinar.")

    df_final.to_csv(CSV_SAIDA, sep=';', index=False)
    print(f"\nDataset combinado salvo em: {CSV_SAIDA}")
    print(f"Shape final: {df_final.shape}")


if __name__ == "__main__":
    main()
