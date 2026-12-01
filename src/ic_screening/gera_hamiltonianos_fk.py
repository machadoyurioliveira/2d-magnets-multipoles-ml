"""
gera_hamiltonianos_fk.py

Gera hamiltonianos simbólicos f(k) para todos os sistemas do .txt de triagem
multipolar (Equação 1 do Relatório Final de IC), salvando em hamiltonianos_fk.txt.

Formato de saída por sistema:
  SISTEMA: Ta4V2O12 (ID: 6747)

  f(k) = σ · [
    1.000 · ( [Dipolo] ... [Quadrupolo] ... [Octopolo] ... )
    + 1.000 · ( ... )
  ]
"""

import os
import re
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIGURAÇÃO (ajuste via variáveis de ambiente ou caminhos locais)
# ─────────────────────────────────────────────

TXT_PATH    = Path(os.environ.get("IC_TXT_PATH", "multipolos_mag_diferentes_par_tresh_1e5.txt"))
POSCARS_DIR = Path(os.environ.get("IC_POSCARS_DIR", "data/vasp_poscars"))
OUTPUT_PATH = Path(os.environ.get("IC_HAMILTONIANOS_OUT", "results/hamiltonianos_fk.txt"))

INDICES = ['x', 'y', 'z']


# ─────────────────────────────────────────────
# 1. LEITURA DO POSCAR
# ─────────────────────────────────────────────

def read_poscar(poscar_path: Path) -> list[str]:
    lines = poscar_path.read_text().splitlines()
    elements = lines[5].split()
    counts   = list(map(int, lines[6].split()))
    atom_list = []
    for elem, count in zip(elements, counts):
        atom_list.extend([elem] * count)
    return atom_list


# ─────────────────────────────────────────────
# 2. LEITURA DO MAGMOM
# ─────────────────────────────────────────────

def read_magmom(magmom_path: Path) -> list[float]:
    text = magmom_path.read_text()
    return [float(x) for x in text.split()]


# ─────────────────────────────────────────────
# 3. LOCALIZA PASTA DO SISTEMA
# ─────────────────────────────────────────────

def find_system_dir(sys_id: int, formula: str, base_dir: Path) -> Path | None:
    candidates = list(base_dir.glob(f"ID_{sys_id}_*"))
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    for c in candidates:
        if formula.lower() in c.name.lower():
            return c
    return candidates[0]


# ─────────────────────────────────────────────
# 4. PARSER DO .TXT
# ─────────────────────────────────────────────

def _parse_matrix_3x3(lines: list[str], start: int) -> tuple[np.ndarray, int]:
    rows = []
    i = start
    while len(rows) < 3 and i < len(lines):
        nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', lines[i])
        if nums:
            rows.append([float(x) for x in nums])
        i += 1
    return np.array(rows), i


def _parse_octupole(lines: list[str], start: int) -> tuple[np.ndarray, int]:
    O = np.zeros((3, 3, 3))
    i = start
    for fatia in range(3):
        while i < len(lines) and 'Fatia' not in lines[i]:
            i += 1
        i += 1
        mat, i = _parse_matrix_3x3(lines, i)
        O[fatia] = mat
    return O, i


def _parse_block(block: str) -> dict | None:
    lines = block.splitlines()
    m = re.search(r'SISTEMA:\s*(\S+)\s*\(ID:\s*(\d+)\)', block)
    if not m:
        return None
    formula = m.group(1)
    sys_id  = int(m.group(2))

    centers = []
    i = 0
    while i < len(lines):
        cm = re.match(r'>>>\s*CENTRO\s+\d+:\s*(\w+)\s*\(Índice\s+(\d+)\)', lines[i])
        if cm:
            element      = cm.group(1)
            poscar_index = int(cm.group(2))
            center = {
                'element': element,
                'poscar_index': poscar_index,
                'dipole': None,
                'quadrupole': None,
                'octupole': None,
            }
            i += 1
            while i < len(lines):
                l = lines[i]
                if 'DIPOLO LOCAL' in l:
                    nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', l)
                    center['dipole'] = np.array([float(x) for x in nums])
                    i += 1
                elif 'QUADRUPOLO LOCAL' in l:
                    i += 1
                    center['quadrupole'], i = _parse_matrix_3x3(lines, i)
                elif 'OCTOPOLO LOCAL' in l:
                    i += 1
                    center['octupole'], i = _parse_octupole(lines, i)
                    centers.append(center)
                    break
                else:
                    i += 1
        else:
            i += 1

    return {'id': sys_id, 'formula': formula, 'centers': centers}


def parse_txt(filepath: Path) -> list[dict]:
    text = filepath.read_text(encoding='utf-8')
    blocks = re.split(r'(?=SISTEMA:)', text)
    systems = []
    for block in blocks:
        block = block.strip()
        if block:
            sys = _parse_block(block)
            if sys:
                systems.append(sys)
    return systems


# ─────────────────────────────────────────────
# 5. FORMATAÇÃO SIMBÓLICA
# ─────────────────────────────────────────────

def fmt(val: float) -> str:
    """Formata número com sinal, 6 casas decimais."""
    return f"{val:.6f}"


def fmt_term(val: float, k_str: str) -> str:
    """Retorna '+ val·k_str' ou '- val·k_str' formatado."""
    if val >= 0:
        return f"+ {fmt(val)}·{k_str}"
    else:
        return f"- {fmt(abs(val))}·{k_str}"


def dipole_terms(p: np.ndarray) -> list[str]:
    terms = []
    for i in range(3):
        ki = f"k{INDICES[i]}"
        terms.append(fmt_term(p[i], ki))
    return terms


def quadrupole_terms(Q: np.ndarray) -> list[str]:
    """Soma dupla explícita: todos os pares (i,j) incluindo i==j e i!=j."""
    terms = []
    for i in range(3):
        for j in range(3):
            ki = f"k{INDICES[i]}"
            kj = f"k{INDICES[j]}"
            k_str = f"{ki}·{kj}"
            terms.append(fmt_term(Q[i, j], k_str))
    return terms


def octupole_terms(O: np.ndarray) -> list[str]:
    """Soma tripla explícita: todos os trios (i,j,k)."""
    terms = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                ki = f"k{INDICES[i]}"
                kj = f"k{INDICES[j]}"
                kk = f"k{INDICES[k]}"
                k_str = f"{ki}·{kj}·{kk}"
                terms.append(fmt_term(O[i, j, k], k_str))
    return terms


def format_center(magmom: float, center: dict, center_num: int) -> str:
    """Formata a contribuição de um centro magnético."""
    p = center['dipole']
    Q = center['quadrupole']
    O = center['octupole']
    elem = center['element']

    indent = "      "

    d_terms = dipole_terms(p)
    q_terms = quadrupole_terms(Q)
    o_terms = octupole_terms(O)

    d_line = "  ".join(d_terms)
    q_lines = "  ".join(q_terms)
    o_lines = "  ".join(o_terms)

    prefix = "  + " if center_num > 1 else "    "

    lines = [
        f"{prefix}{fmt(magmom)} · (   [Centro {center_num}: {elem}]",
        f"{indent}[Dipolo]     {d_line}",
        f"{indent}[Quadrupolo] {q_lines}",
        f"{indent}[Octopolo]   {o_lines}",
        f"{indent})",
    ]
    return "\n".join(lines)


def format_system(sys: dict) -> str:
    """Formata o hamiltoniano completo de um sistema."""
    header = f"SISTEMA: {sys['formula']} (ID: {sys['id']})"
    sep    = "=" * len(header)

    center_blocks = []
    for n, (center, magmom) in enumerate(zip(sys['centers'], sys['magmoms']), start=1):
        center_blocks.append(format_center(magmom, center, n))

    body = "\n\n".join(center_blocks)

    return (
        f"{sep}\n"
        f"{header}\n"
        f"{sep}\n\n"
        f"f(k) = σ · [\n"
        f"{body}\n"
        f"]\n"
    )


# ─────────────────────────────────────────────
# 6. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────

def main():
    print("Lendo arquivo de sistemas...")
    raw_systems = parse_txt(TXT_PATH)
    print(f"  {len(raw_systems)} sistemas encontrados no .txt")

    loaded = []
    erros  = []

    for sys in raw_systems:
        sys_dir = find_system_dir(sys['id'], sys['formula'], POSCARS_DIR)
        if sys_dir is None:
            erros.append(f"ID {sys['id']} ({sys['formula']}): pasta não encontrada")
            continue

        poscar_path  = sys_dir / 'POSCAR'
        magmom_path  = sys_dir / 'MAGMOM'

        if not poscar_path.exists():
            erros.append(f"ID {sys['id']}: POSCAR ausente em {sys_dir}")
            continue
        if not magmom_path.exists():
            erros.append(f"ID {sys['id']}: MAGMOM ausente em {sys_dir}")
            continue

        try:
            atom_list   = read_poscar(poscar_path)
            magmoms_all = read_magmom(magmom_path)

            magmoms = []
            for center in sys['centers']:
                idx = center['poscar_index']
                if idx >= len(magmoms_all):
                    raise ValueError(f"poscar_index {idx} fora do range do MAGMOM (len={len(magmoms_all)})")
                magmoms.append(magmoms_all[idx])

            sys['magmoms'] = magmoms
            loaded.append(sys)

        except Exception as e:
            erros.append(f"ID {sys['id']}: {e}")

    print(f"  {len(loaded)} sistemas carregados com sucesso")
    if erros:
        print(f"  {len(erros)} erros:")
        for e in erros[:10]:
            print(f"    - {e}")
        if len(erros) > 10:
            print(f"    ... e mais {len(erros)-10}")

    print("\nGerando hamiltonianos...")
    output_lines = []
    output_lines.append("HAMILTONIANOS f(k) = σ · Σₙ mₙ [ Σᵢ pᵢ⁽ⁿ⁾kᵢ + Σᵢⱼ Qᵢⱼ⁽ⁿ⁾kᵢkⱼ + Σᵢⱼₖ Oᵢⱼₖ⁽ⁿ⁾kᵢkⱼkₖ ]")
    output_lines.append(f"Total de sistemas: {len(loaded)}")
    output_lines.append("")
    output_lines.append("Convenção de índices: i,j,k ∈ {x,y,z}")
    output_lines.append("Soma dupla/tripla explícita (todos os pares/trios, sem simetria assumida)")
    output_lines.append("")
    output_lines.append("=" * 80)
    output_lines.append("")

    for sys in loaded:
        output_lines.append(format_system(sys))
        output_lines.append("")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(output_lines), encoding='utf-8')
    print(f"Salvo em: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
