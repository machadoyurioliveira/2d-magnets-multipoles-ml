"""
extrai_c2db_etapa0.py

Etapa 0 unificada: lê diretamente o banco ASE SQLite do C2DB (ex: c2db-2022-11-30.db),
aplica o filtro magnético, calcula o raio de platô (ou lê de arquivo de convergência),
extrai os tensores de Dipolo, Quadrupolo e Octopolo locais, exporta os POSCAR_<ID>
e gera o CSV base no formato exato esperado pela Etapa 1 (extrai_descritores_estruturais.py).

Uso:
    python src/dataset/extrai_c2db_etapa0.py --db "/caminho/para/c2db-2022-11-30.db"
    python src/dataset/extrai_c2db_etapa0.py --db "/caminho/para/c2db-2022-11-30.db" --ids 16 18 26 --out-csv data/teste_etapa0.csv
"""

import argparse
import os
import numpy as np
import pandas as pd
from ase.db import connect
from ase.io import write as ase_write


ELEMENTOS_MAGNETICOS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}

CARGAS_FORMAIS = {
    "Sc": 3.0, "Ti": 3.8, "V": 4.2, "Cr": 3.2, "Mn": 2.5, "Fe": 2.8, "Co": 2.4, "Ni": 2.2, "Cu": 1.8, "Zn": 2.0,
    "Y": 3.0, "Zr": 4.0, "Nb": 4.5, "Mo": 4.0, "Tc": 5.0, "Ru": 3.5, "Rh": 3.0, "Pd": 2.0, "Ag": 1.0, "Cd": 2.0,
    "Hf": 4.0, "Ta": 4.8, "W": 4.5, "Re": 5.0, "Os": 4.0, "Ir": 3.5, "Pt": 2.5, "Au": 2.0, "Hg": 1.8,
    "Al": 3.0, "Ga": 3.0, "In": 3.0, "Tl": 1.5, "Sn": 3.5, "Pb": 2.5, "Bi": 3.0,
    "H": 1.0, "Li": 1.0, "Be": 2.0, "B": 3.0, "C": 4.0, "N": -3.0, "O": -2.0, "F": -1.0,
    "Na": 1.0, "Mg": 2.0, "Si": 4.0, "P": -3.0, "S": -2.0, "Cl": -1.0,
    "K": 1.0, "Ca": 2.0, "Ge": 4.0, "As": -3.0, "Se": -2.0, "Br": -1.0,
    "Rb": 1.0, "Sr": 2.0, "Sb": -3.0, "Te": -2.0, "I": -1.0,
    "Cs": 1.0, "Ba": 2.0, "La": 3.0, "Ce": 3.5, "Gd": 3.0, "Dy": 3.0, "Yb": 2.5,
}

# Momentos magnéticos iniciais padrão por espécie (|MAGMOM| de entrada, sem vazamento)
MAGMOM_INICIAL_ESPECIE = {
    "Sc": 1.0, "Ti": 2.0, "V": 3.0, "Cr": 4.0, "Mn": 5.0, "Fe": 5.0, "Co": 3.0, "Ni": 2.0, "Cu": 1.0, "Zn": 0.0,
    "Y": 1.0, "Zr": 2.0, "Nb": 3.0, "Mo": 2.0, "Tc": 3.0, "Ru": 2.0, "Rh": 1.0, "Pd": 1.0, "Ag": 0.0, "Cd": 0.0,
    "Hf": 2.0, "Ta": 3.0, "W": 2.0, "Re": 3.0, "Os": 2.0, "Ir": 1.0, "Pt": 1.0, "Au": 0.0, "Hg": 0.0,
    "La": 1.0, "Ce": 1.0, "Pr": 2.0, "Nd": 3.0, "Sm": 5.0, "Eu": 7.0, "Gd": 7.0, "Tb": 6.0, "Dy": 5.0,
    "Ho": 4.0, "Er": 3.0, "Tm": 2.0, "Yb": 1.0, "Lu": 0.0,
}

EIXOS = ["X", "Y", "Z"]


def encontrar_melhor_cutoff(atoms, idx_centro, lattice, r_min=1.2, r_max=5.5, passo=0.1, tol=0.005):
    """Determina o raio de convergência (platô) do octopolo local para um centro magnético."""
    simbolos = atoms.get_chemical_symbols()
    posicoes = atoms.get_positions()
    pos_centro = posicoes[idx_centro]
    raios_teste = np.arange(r_min, r_max, passo)
    historico_norma = []

    for r_cut in raios_teste:
        s_octo = np.zeros((3, 3, 3))
        for n1 in range(-2, 3):
            for n2 in range(-2, 3):
                for n3 in (-1, 0, 1):
                    trans = n1 * lattice[0] + n2 * lattice[1] + n3 * lattice[2]
                    for i, pos_atom in enumerate(posicoes):
                        if n1 == 0 and n2 == 0 and n3 == 0 and i == idx_centro:
                            continue
                        r_vec = (pos_atom + trans) - pos_centro
                        dist = np.linalg.norm(r_vec)
                        if dist <= r_cut:
                            q = CARGAS_FORMAIS.get(simbolos[i], 0.0)
                            for x in range(3):
                                for y in range(3):
                                    for z in range(3):
                                        d_xy = 1 if x == y else 0
                                        d_xz = 1 if x == z else 0
                                        d_yz = 1 if y == z else 0
                                        term = 5 * r_vec[x] * r_vec[y] * r_vec[z] - (dist ** 2) * (
                                            r_vec[x] * d_yz + r_vec[y] * d_xz + r_vec[z] * d_xy
                                        )
                                        s_octo[x, y, z] += q * term
        norm_o = float(np.linalg.norm(s_octo))
        if historico_norma and norm_o > 0.1 and (abs(norm_o - historico_norma[-1]) / norm_o) < tol:
            return float(r_cut)
        historico_norma.append(norm_o)
    return float(raios_teste[-1])


def calcular_multipolos_sistema(atoms, indices_centros, raio_fixo=None):
    """Calcula a soma dos tensores de dipolo, quadrupolo e octopolo sobre os centros magnéticos."""
    lattice = atoms.get_cell()
    posicoes = atoms.get_positions()
    simbolos = atoms.get_chemical_symbols()
    s_dip = np.zeros(3)
    s_quad = np.zeros((3, 3))
    s_octo = np.zeros((3, 3, 3))

    for ref_idx in indices_centros:
        r_cut = raio_fixo if raio_fixo is not None else encontrar_melhor_cutoff(atoms, ref_idx, lattice)
        pos_centro = posicoes[ref_idx]
        d_loc = np.zeros(3)
        q_loc = np.zeros((3, 3))
        o_loc = np.zeros((3, 3, 3))

        for n1 in (-2, -1, 0, 1, 2):
            for n2 in (-2, -1, 0, 1, 2):
                for n3 in (-1, 0, 1):
                    trans = n1 * lattice[0] + n2 * lattice[1] + n3 * lattice[2]
                    for i, pos_atom in enumerate(posicoes):
                        if n1 == 0 and n2 == 0 and n3 == 0 and i == ref_idx:
                            continue
                        r_v = (pos_atom + trans) - pos_centro
                        dst = float(np.linalg.norm(r_v))
                        if dst <= r_cut:
                            q = CARGAS_FORMAIS.get(simbolos[i], 0.0)
                            d_loc += q * r_v
                            q_loc += q * (3 * np.outer(r_v, r_v) - np.eye(3) * (dst ** 2))
                            for x in range(3):
                                for y in range(3):
                                    for z in range(3):
                                        d_xy = 1 if x == y else 0
                                        d_xz = 1 if x == z else 0
                                        d_yz = 1 if y == z else 0
                                        term = 5 * r_v[x] * r_v[y] * r_v[z] - (dst ** 2) * (
                                            r_v[x] * d_yz + r_v[y] * d_xz + r_v[z] * d_xy
                                        )
                                        o_loc[x, y, z] += q * term
        s_dip += d_loc
        s_quad += q_loc
        s_octo += o_loc

    return s_dip, s_quad, s_octo


def carregar_raios_convergencia(conv_file):
    """Lê mapa ID -> raio de convergência de RELATORIO_CONVERGENCIA_TOTAL.txt."""
    raios = {}
    if not conv_file or not os.path.exists(conv_file):
        return raios
    with open(conv_file, "r", encoding="utf-8") as cf:
        for linha in cf:
            if "|" in linha and not linha.startswith(("ID", "=")):
                partes = linha.split("|")
                try:
                    raios[int(partes[0].strip())] = float(partes[2].strip())
                except (ValueError, IndexError):
                    continue
    return raios


def extrair_etapa0(db_path, out_csv, poscar_dir, conv_file=None, filtrar_nm=True, ids=None, limit=None):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    os.makedirs(poscar_dir, exist_ok=True)

    raios_por_id = carregar_raios_convergencia(conv_file)
    db = connect(db_path)

    rows_iter = [db.get(id=int(mid)) for mid in ids] if ids else db.select()
    registros = []
    removidos_nm = 0

    for idx_proc, row in enumerate(rows_iter):
        if limit is not None and len(registros) >= limit:
            break
        atoms = row.toatoms()
        simbolos = atoms.get_chemical_symbols()
        indices_centros = [i for i, s in enumerate(simbolos) if s in ELEMENTOS_MAGNETICOS]
        if not indices_centros:
            continue

        kvp = row.key_value_pairs
        magstate = str(kvp.get("magstate", "N/A")).strip()
        magmom_db = kvp.get("magmom", None)

        if filtrar_nm and magstate in {"NM", "N/A"} and magmom_db is not None and abs(float(magmom_db)) < 1e-5:
            removidos_nm += 1
            continue

        raio_fixo = raios_por_id.get(int(row.id), None)
        s_dip, s_quad, s_octo = calcular_multipolos_sistema(atoms, indices_centros, raio_fixo=raio_fixo)

        # Exporta POSCAR_<ID> para a Etapa 1
        poscar_path = os.path.join(poscar_dir, f"POSCAR_{row.id}")
        ase_write(poscar_path, atoms, format="vasp", direct=True)

        mags_especie = [abs(MAGMOM_INICIAL_ESPECIE.get(s, 0.0)) for s in simbolos]
        reg = {
            "ID": str(row.id),
            "Sistema": str(row.formula),
            "Layer_Group": str(kvp.get("layergroup", "N/A")),
            "Dipolo_X": float(s_dip[0]),
            "Dipolo_Y": float(s_dip[1]),
            "Dipolo_Z": float(s_dip[2]),
        }
        for i, ei in enumerate(EIXOS):
            for j, ej in enumerate(EIXOS):
                reg[f"Quadrupolo_{ei}{ej}"] = float(s_quad[i, j])
        for i, ei in enumerate(EIXOS):
            for j, ej in enumerate(EIXOS):
                for k, ek in enumerate(EIXOS):
                    reg[f"Octopolo_{ei}{ej}{ek}"] = float(s_octo[i, j, k])

        reg["Dipolo_Mag"] = float(np.linalg.norm(s_dip))
        reg["Quadrupolo_Mag"] = float(np.linalg.norm(s_quad))
        reg["Octopolo_Mag"] = float(np.linalg.norm(s_octo))
        reg["MAGMOM_Inicial_Soma_Abs"] = float(np.sum(mags_especie))
        reg["MAGMOM_Inicial_Media_Abs"] = float(np.mean(mags_especie))
        registros.append(reg)

    df = pd.DataFrame(registros)
    df["ID"] = df["ID"].astype(str)
    df.to_csv(out_csv, sep=";", index=False)
    print(f"Etapa 0 concluída: {len(df)} sistemas salvos em {out_csv} (filtrados NM: {removidos_nm}).")
    print(f"POSCARs exportados em: {poscar_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Etapa 0 unificada: C2DB .db -> POSCARs + CSV de multipolos")
    parser.add_argument("--db", required=True, help="Caminho para o arquivo c2db-*.db")
    parser.add_argument("--out-csv", default="data/dataset_ml_multipolos_pronto.csv", help="CSV de saída (sep=';')")
    parser.add_argument("--poscar-dir", default="data/poscars_c2db", help="Pasta para salvar os POSCAR_<ID>")
    parser.add_argument("--conv-file", default=None, help="Opcional: RELATORIO_CONVERGENCIA_TOTAL.txt")
    parser.add_argument("--no-filter", action="store_true", help="Não remover sistemas NM com MagMom == 0")
    parser.add_argument("--ids", nargs="+", type=int, default=None, help="Lista específica de IDs do C2DB")
    parser.add_argument("--limit", type=int, default=None, help="Limite máximo de materiais (para teste rápido)")
    args = parser.parse_args()

    extrair_etapa0(
        db_path=args.db,
        out_csv=args.out_csv,
        poscar_dir=args.poscar_dir,
        conv_file=args.conv_file,
        filtrar_nm=not args.no_filter,
        ids=args.ids,
        limit=args.limit,
    )
