import numpy as np
import os
from ase.db import connect

# =============================================================================
# CONFIGURAÇÕES GERAIS
# =============================================================================
DB_PATH = r'C:\Users\yurim\Downloads\c2db-2022-11-30.db'
PASTA_SAIDA_BASE = r'C:\Users\yurim\Desktop\pdpd2\Processamento_Completo'

# Parâmetros de análise
PASSO_RAIO = 0.1
RAIO_MIN = 1.2
RAIO_MAX = 5.5
TOLERANCIA_PLATO = 0.005

CENTROS_DE_INTERESSE = {
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Cd',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Hg',
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu'
}

CARGAS_FORMAIS = {
    'Sc': 3.0, 'Ti': 3.8, 'V': 4.2, 'Cr': 3.2, 'Mn': 2.5, 'Fe': 2.8, 'Co': 2.4, 'Ni': 2.2, 'Cu': 1.8, 'Zn': 2.0,
    'Y': 3.0, 'Zr': 4.0, 'Nb': 4.5, 'Mo': 4.0, 'Tc': 5.0, 'Ru': 3.5, 'Rh': 3.0, 'Pd': 2.0, 'Ag': 1.0, 'Cd': 2.0,
    'Hf': 4.0, 'Ta': 4.8, 'W': 4.5, 'Re': 5.0, 'Os': 4.0, 'Ir': 3.5, 'Pt': 2.5, 'Au': 2.0, 'Hg': 1.8,
    'Al': 3.0, 'Ga': 3.0, 'In': 3.0, 'Tl': 1.5, 'Sn': 3.5, 'Pb': 2.5, 'Bi': 3.0,
    'H': 1.0, 'Li': 1.0, 'Be': 2.0, 'B': 3.0, 'C': 4.0, 'N': -3.0, 'O': -2.0, 'F': -1.0,
    'Na': 1.0, 'Mg': 2.0, 'Si': 4.0, 'P': -3.0, 'S': -2.0, 'Cl': -1.0,
    'K': 1.0, 'Ca': 2.0, 'Ge': 4.0, 'As': -3.0, 'Se': -2.0, 'Br': -1.0,
    'Rb': 1.0, 'Sr': 2.0, 'Sb': -3.0, 'Te': -2.0, 'I': -1.0,
    'Cs': 1.0, 'Ba': 2.0, 'La': 3.0, 'Ce': 3.5, 'Gd': 3.0, 'Dy': 3.0, 'Yb': 2.5
}

def encontrar_melhor_cutoff(atoms, idx_centro, lattice):
    simbolos = atoms.get_chemical_symbols()
    pos_centro = atoms.get_positions()[idx_centro]
    raios_teste = np.arange(RAIO_MIN, RAIO_MAX, PASSO_RAIO)
    historico_norma = []
    
    for r_cut in raios_teste:
        s_octo = np.zeros((3, 3, 3))
        for n1 in range(-2, 3):
            for n2 in range(-2, 3):
                for n3 in [-1, 0, 1]:
                    trans = n1*lattice[0] + n2*lattice[1] + n3*lattice[2]
                    for i, pos_atom in enumerate(atoms.get_positions()):
                        if n1==0 and n2==0 and n3==0 and i==idx_centro: continue
                        r_vec = (pos_atom + trans) - pos_centro
                        dist = np.linalg.norm(r_vec)
                        if dist <= r_cut:
                            q = CARGAS_FORMAIS.get(simbolos[i], 0.0)
                            for x in range(3):
                                for y in range(3):
                                    for z in range(3):
                                        d_xy, d_xz, d_yz = (1 if x==y else 0), (1 if x==z else 0), (1 if y==z else 0)
                                        term = 5*r_vec[x]*r_vec[y]*r_vec[z] - (dist**2)*(r_vec[x]*d_yz + r_vec[y]*d_xz + r_vec[z]*d_xy)
                                        s_octo[x, y, z] += q * term
        
        norm_o = np.linalg.norm(s_octo)
        if len(historico_norma) > 0:
            if norm_o > 0.1 and (abs(norm_o - historico_norma[-1]) / norm_o) < TOLERANCIA_PLATO:
                return r_cut
        historico_norma.append(norm_o)
    return raios_teste[-1]

def processar_completo():
    if not os.path.exists(PASTA_SAIDA_BASE): os.makedirs(PASTA_SAIDA_BASE)
    db = connect(DB_PATH)
    
    thresholds = [1e-3, 1e-5]
    buffers = {t: {cat: [] for cat in ["iguais_par", "iguais_impar", "diferentes_par", "diferentes_impar"]} for t in thresholds}
    
    materiais = list(db.select())
    total_materiais = len(materiais)

    print(f"Iniciando processamento de {total_materiais} sistemas...")

    for i, row in enumerate(materiais):
        atoms = row.toatoms()
        simbolos = atoms.get_chemical_symbols()
        indices_centros = [idx for idx, s in enumerate(simbolos) if s in CENTROS_DE_INTERESSE]
        
        if not indices_centros: continue
        
        # Progressão no terminal
        if (i + 1) % 50 == 0 or (i + 1) == total_materiais:
            print(f"Progresso: {i+1}/{total_materiais} (ID: {row.id} | {row.formula})")
        
        lattice = atoms.get_cell()
        posicoes = atoms.get_positions()
        kvp = row.key_value_pairs
        magmom_val = getattr(row, 'magmom', kvp.get('magmom', 'N/A'))
        paridade_txt = "PAR" if len(indices_centros) % 2 == 0 else "ÍMPAR"
        paridade_key = "par" if len(indices_centros) % 2 == 0 else "impar"

        texto_centros = ""
        todos_dip, todos_quad, todos_octo = [], [], []
        s_dip, s_quad, s_octo = np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3, 3))

        for contador, idx in enumerate(indices_centros, 1):
            r_plato = encontrar_melhor_cutoff(atoms, idx, lattice)
            d_loc, q_loc, o_loc = np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3, 3))
            pos_centro = posicoes[idx]

            for n1 in range(-2, 3):
                for n2 in range(-2, 3):
                    for n3 in [-1, 0, 1]:
                        trans = n1*lattice[0] + n2*lattice[1] + n3*lattice[2]
                        for j, pos_atom in enumerate(posicoes):
                            if n1==0 and n2==0 and n3==0 and j==idx: continue
                            r_v = (pos_atom + trans) - pos_centro
                            dst = np.linalg.norm(r_v)
                            if dst <= r_plato:
                                q_at = CARGAS_FORMAIS.get(simbolos[j], 0.0)
                                d_loc += q_at * r_v
                                q_loc += q_at * (3 * np.outer(r_v, r_v) - np.eye(3) * dst**2)
                                for x in range(3):
                                    for y in range(3):
                                        for z in range(3):
                                            d_xy, d_xz, d_yz = (1 if x==y else 0), (1 if x==z else 0), (1 if y==z else 0)
                                            term = 5*r_v[x]*r_v[y]*r_v[z] - (dst**2)*(r_v[x]*d_yz + r_v[y]*d_xz + r_v[z]*d_xy)
                                            o_loc[x, y, z] += q_at * term

            todos_dip.append(d_loc); todos_quad.append(q_loc); todos_octo.append(o_loc)
            s_dip += d_loc; s_quad += q_loc; s_octo += o_loc

            texto_centros += f"\n>>> CENTRO {contador}: {simbolos[idx]} (Índice {idx}) | RAIO PLATÔ: {r_plato:.1f} Å\n"
            texto_centros += f"  DIPOLO LOCAL [e·Å]: {np.array2string(d_loc, precision=3, suppress_small=True)}\n"
            texto_centros += f"  QUADRUPOLO LOCAL [e·Å²]:\n  {np.array2string(q_loc, precision=3, suppress_small=True)}\n"
            texto_centros += f"  OCTOPOLO LOCAL [e·Å³] (fatias x, y, z):\n"
            for k in range(3):
                texto_centros += f"    Fatia {['x','y','z'][k]}:\n    {np.array2string(o_loc[:,:,k], precision=3, suppress_small=True)}\n"

        bloco_soma = f"\n{'-'*25} SOMA DOS CENTROS MAGNÉTICOS DO SISTEMA {'-'*25}\n"
        bloco_soma += f"TOTAL DIPOLO: {np.array2string(s_dip, precision=3, suppress_small=True)}\n"
        bloco_soma += f"TOTAL QUADRUPOLO:\n{np.array2string(s_quad, precision=3, suppress_small=True)}\n"
        bloco_soma += "TOTAL OCTOPOLO (3 fatias):\n"
        for k in range(3):
            bloco_soma += f"  Fatia {['x','y','z'][k]}:\n  {np.array2string(s_octo[:,:,k], precision=3, suppress_small=True)}\n"
        bloco_soma += "="*100 + "\n"

        for t in thresholds:
            divs = []
            if len(indices_centros) > 1:
                if not np.all(np.allclose(todos_dip, todos_dip[0], atol=t)): divs.append("DIPOLO")
                if not np.all(np.allclose(todos_quad, todos_quad[0], atol=t)): divs.append("QUADRUPOLO")
                if not np.all(np.allclose(todos_octo, todos_octo[0], atol=t)): divs.append("OCTOPOLO")

            bloco_header = f"\nSISTEMA: {row.formula} (ID: {row.id})\n"
            bloco_header += f"  Mag. State: {kvp.get('magstate', 'N/A')} | Centros: {len(indices_centros)} ({paridade_txt})\n"
            bloco_header += f"  Layer Group: {kvp.get('layergroup', 'N/A')} | Gap: {kvp.get('gap', 'N/A')} eV | MagMom: {magmom_val} mu_B\n"
            bloco_header += "-" * 95 + "\n"
            
            if divs:
                bloco_header += f"!!! DIVERGÊNCIA DETECTADA EM: {', '.join(divs)} (Tresh: {t}) !!!\n" + "-" * 95 + "\n"
            
            tipo_key = "diferentes" if divs else "iguais"
            buffers[t][f"{tipo_key}_{paridade_key}"].append(bloco_header + texto_centros + bloco_soma)

    for t in thresholds:
        t_label = "1e3" if t == 1e-3 else "1e5"
        for cat, blocos in buffers[t].items():
            if not blocos: continue
            with open(os.path.join(PASTA_SAIDA_BASE, f"multipolos_mag_{cat}_tresh_{t_label}.txt"), 'w', encoding='utf-8') as f:
                f.write(f"==========================================================\n")
                f.write(f"RELATÓRIO DE MULTIPOLOS: {cat.replace('_', ' ').upper()}\n")
                f.write(f"THRESHOLD DE COMPARAÇÃO: {t}\n")
                f.write(f"TOTAL DE SISTEMAS IDENTIFICADOS: {len(blocos)}\n")
                f.write(f"==========================================================\n\n" + "".join(blocos))
    
    print(f"\nSucesso! Arquivos gerados em: {PASTA_SAIDA_BASE}")

if __name__ == "__main__":
    processar_completo()