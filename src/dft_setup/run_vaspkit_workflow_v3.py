import os
import shutil
import subprocess
import numpy as np

VASP_CMD = "vasp_std"

# ================================================================
# FONTE DE VERDADE: MAGMOM inicial + DFT+U por elemento
# formato: elemento: (MAGMOM_inicial, LDAUL, U, J)
# ================================================================
element_data = {
    # ---- 3d ----
    "Sc": (1.0, 2, 3.0, 0.0),
    "Ti": (2.0, 2, 4.0, 0.0),
    "V":  (3.0, 2, 3.5, 0.0),
    "Cr": (4.0, 2, 3.5, 0.0),
    "Mn": (5.0, 2, 4.0, 0.0),
    "Fe": (5.0, 2, 4.0, 0.0),
    "Co": (3.0, 2, 3.3, 0.0),
    "Ni": (2.0, 2, 6.0, 0.0),
    "Cu": (1.0, 2, 4.0, 0.0),
    # ---- 4d ----
    "Y":  (1.0, 2, 2.0, 0.0),
    "Zr": (2.0, 2, 2.5, 0.0),
    "Nb": (3.0, 2, 2.5, 0.0),
    "Mo": (2.0, 2, 3.0, 0.0),
    "Tc": (3.0, 2, 3.0, 0.0),
    "Ru": (2.0, 2, 2.5, 0.0),
    "Rh": (1.0, 2, 2.0, 0.0),
    "Pd": (0.0, -1, 0.0, 0.0),
    "Ag": (0.0, -1, 0.0, 0.0),
    # ---- 5d ----
    "Hf": (2.0, 2, 2.0, 0.0),
    "Ta": (3.0, 2, 2.5, 0.0),
    "W":  (2.0, 2, 3.0, 0.0),
    "Re": (3.0, -1, 0.0, 0.0),
    "Os": (2.0, -1, 0.0, 0.0),
    "Ir": (1.0, -1, 0.0, 0.0),
    "Pt": (0.0, -1, 0.0, 0.0),
    "Au": (0.0, -1, 0.0, 0.0),
    # ---- f ----
    "Ce": (1.0, 3, 5.0, 0.0),
    "Pr": (2.0, 3, 5.0, 0.0),
    "Nd": (3.0, 3, 6.0, 0.0),
    "Sm": (5.0, 3, 6.0, 0.0),
    "Gd": (7.0, 3, 6.0, 0.0),
    # ---- não magnéticos ----
    "H":  (0.0, -1, 0.0, 0.0),
    "Ba": (0.0, -1, 0.0, 0.0),
    "O":  (0.0, -1, 0.0, 0.0),
    "S":  (0.0, -1, 0.0, 0.0),
    "Se": (0.0, -1, 0.0, 0.0),
    "Te": (0.0, -1, 0.0, 0.0),
    "N":  (0.0, -1, 0.0, 0.0),
    "P":  (0.0, -1, 0.0, 0.0),
    "As": (0.0, -1, 0.0, 0.0),
    "Sb": (0.0, -1, 0.0, 0.0),
    "F":  (0.0, -1, 0.0, 0.0),
    "Cl": (0.0, -1, 0.0, 0.0),
    "Br": (0.0, -1, 0.0, 0.0),
    "I":  (0.0, -1, 0.0, 0.0),
    "C":  (0.0, -1, 0.0, 0.0),
    "Si": (0.0, -1, 0.0, 0.0),
    "Ge": (0.0, -1, 0.0, 0.0),
    # ---- alcalinos ----
    "Li": (0.0, -1, 0.0, 0.0),
    "Na": (0.0, -1, 0.0, 0.0),
    "K":  (0.0, -1, 0.0, 0.0),
    "Rb": (0.0, -1, 0.0, 0.0),
    "Cs": (0.0, -1, 0.0, 0.0),
    # ---- alcalino-terrosos ----
    "Mg": (0.0, -1, 0.0, 0.0),
    "Ca": (0.0, -1, 0.0, 0.0),
    "Sr": (0.0, -1, 0.0, 0.0),
    "Ba": (0.0, -1, 0.0, 0.0),
}

# ================================================================
# BATCHES por número de átomos na célula
# ================================================================
def get_batch(natoms):
    if natoms <= 3:
        return "batch_1"
    elif natoms <= 6:
        return "batch_2"
    elif natoms <= 12:
        return "batch_3"
    elif natoms <= 20:
        return "batch_4"
    else:
        return "batch_5"

# ================================================================
# POTCAR map — pseudopotenciais específicos por elemento
# ================================================================
potcar_map = {
    "Zr": "Zr_sv",
    "Fe": "Fe_pv",
    "Mo": "Mo_pv",
    # adicione mais se necessário
}

POT_LIB_ROOT = "/home/myuri/Downloads/backup/DFT/potpaw_PBE.54"

# ================================================================
# FUNÇÕES DE APOIO
# ================================================================
def run(cmd, input_str=None):
    result = subprocess.run(
        cmd,
        input=input_str,
        text=True,
        shell=True,
        capture_output=True
    )
    if result.returncode != 0:
        print(f"Erro no comando: {cmd}\nSaída: {result.stderr}")
        return False
    return True

def get_encut():
    if not os.path.exists("POTCAR"):
        return 400
    enmax_values = []
    with open("POTCAR", "r") as f:
        for line in f:
            if "ENMAX" in line:
                val = float(line.split("=")[1].split(";")[0])
                enmax_values.append(val)
    # Fator 1.5 para convergência mais segura
    return int(max(enmax_values) * 1.5) + 1

# ================================================================
# POSCAR
# ================================================================
def parse_poscar(poscar_path="POSCAR"):
    with open(poscar_path, "r") as f:
        lines = f.readlines()
    elements = lines[5].split()
    counts = list(map(int, lines[6].split()))
    atom_list = []
    for el, num in zip(elements, counts):
        atom_list.extend([el] * num)
    return elements, counts, atom_list

# ================================================================
# MAGMOM
# ================================================================
def generate_magmom(atom_list, mode="FM"):
    mags = []
    for el in atom_list:
        if el in element_data:
            mags.append(element_data[el][0])
        else:
            print(f"[WARN] Elemento '{el}' não encontrado em element_data. "
                  f"Usando MAGMOM=0.0 como fallback.")
            mags.append(0.0)

    if mode == "FM":
        return " ".join(f"{abs(m):.3f}" for m in mags)

    elif mode == "AFM":
        new_mags = []
        flip = 1
        for m in mags:
            if abs(m) > 0.1:
                new_mags.append(f"{flip * abs(m):.3f}")
                flip *= -1
            else:
                new_mags.append(f"{m:.3f}")
        return " ".join(new_mags)

# ================================================================
# DFT+U
# ================================================================
def build_ldau(elements):
    ldaul, ldauu, ldauj = [], [], []
    has_ldau = False

    for el in elements:
        if el in element_data:
            _, L, U, J = element_data[el]
        else:
            print(f"[WARN] Elemento '{el}' não encontrado em element_data. "
                  f"Usando LDAUL=-1, U=0, J=0 como fallback.")
            L, U, J = -1, 0.0, 0.0

        ldaul.append(str(L))
        ldauu.append(f"{U:.2f}")
        ldauj.append(f"{J:.2f}")

        if L >= 0 and U > 0.0:
            has_ldau = True

    # LMAXMIX: 6 se qualquer elemento tiver orbital f (L=3), senão 4
    lmaxmix = 6 if any(l == "3" for l in ldaul) else 4

    return ldaul, ldauu, ldauj, has_ldau, lmaxmix

def format_ldau_block(elements):
    ldaul, ldauu, ldauj, has_ldau, lmaxmix = build_ldau(elements)
    if not has_ldau:
        return ""
    return f"""
# ---- DFT+U (Dudarev) ----
LDAU = .TRUE.
LDAUTYPE = 2
LDAUL = {" ".join(ldaul)}
LDAUU = {" ".join(ldauu)}
LDAUJ = {" ".join(ldauj)}
LDAUPRINT = 1
LMAXMIX = {lmaxmix}
"""

# ================================================================
# POTCAR
# ================================================================
def build_potcar(elements):
    with open("POTCAR", "wb") as outfile:
        for el in elements:
            # Se houver mapeamento explícito, usa direto
            if el in potcar_map:
                candidates = [potcar_map[el]]
            else:
                # Cascata: nome direto → _sv → _pv
                candidates = [el, f"{el}_sv", f"{el}_pv"]

            pot_file = None
            for candidate in candidates:
                path = os.path.join(POT_LIB_ROOT, candidate, "POTCAR")
                if os.path.exists(path):
                    pot_file = path
                    if candidate != el:
                        print(f"[INFO] POTCAR: usando '{candidate}' para '{el}'")
                    break

            if pot_file is None:
                tried = ", ".join(candidates)
                raise FileNotFoundError(
                    f"POTCAR não encontrado para '{el}'. "
                    f"Tentativas: {tried} em {POT_LIB_ROOT}"
                )

            with open(pot_file, "rb") as infile:
                shutil.copyfileobj(infile, outfile)

# ================================================================
# KPOINTS SCF
# ================================================================
def write_kpoints_scf():
    from ase.io import read

    atoms = read("POSCAR")
    cell = atoms.cell.lengths()

    kpts = []
    for i, L in enumerate(cell):
        # Direção z (vácuo): sempre 1 ponto — PDF seção 3.10
        if i == 2 or L < 1e-6:
            kpts.append(1)
        else:
            n = int(np.ceil((2 * np.pi) / (L * 0.25)))
            kpts.append(max(1, n))

    with open("KPOINTS", "w") as f:
        f.write("Automatic mesh\n")
        f.write("0\n")
        f.write("Gamma\n")
        f.write(f"{kpts[0]} {kpts[1]} {kpts[2]}\n")
        f.write("0 0 0\n")

    print(f"[INFO] SCF k-mesh: {kpts}")

# ================================================================
# KPOINTS BANDS
# ================================================================
def write_kpoints_bands():
    from ase.io import read
    from ase.dft.kpoints import bandpath

    atoms = read("POSCAR")
    path = bandpath(None, atoms.cell, npoints=40)
    path_str = path.path
    special_points = path.special_points

    NPOINTS_PER_SEGMENT = 60

    # Filtra apenas pontos com kz = 0 (2D)
    points_2d = {
        label: kpt for label, kpt in special_points.items()
        if abs(kpt[2]) < 1e-6
    }

    print(f"[INFO] BANDS k-path completo: {path_str}")
    print(f"[INFO] Pontos 2D (kz=0): {sorted(points_2d.keys())}")

    # Constrói segmentos usando apenas pontos 2D
    # Percorre o path_str e monta pares consecutivos válidos
    segments = []
    parts = path_str.replace(",", "|").split("|")
    for part in parts:
        part = part.strip()
        if len(part) < 2:
            continue
        labels = list(part)
        for i in range(len(labels) - 1):
            l1, l2 = labels[i], labels[i+1]
            if l1 in points_2d and l2 in points_2d:
                k1 = [points_2d[l1][0], points_2d[l1][1], 0.0]
                k2 = [points_2d[l2][0], points_2d[l2][1], 0.0]
                segments.append((l1, k1, l2, k2))

    # Remove segmentos duplicados consecutivos (ex: G->G)
    segments = [(l1, k1, l2, k2) for l1, k1, l2, k2 in segments
                if not (l1 == l2)]

    if not segments:
        print("[WARN] Nenhum segmento 2D encontrado. Usando fallback hexagonal.")
        segments = [
            ("G", [0.0, 0.0, 0.0], "M", [0.5, 0.0, 0.0]),
            ("M", [0.5, 0.0, 0.0], "K", [1/3, 1/3, 0.0]),
            ("K", [1/3, 1/3, 0.0], "G", [0.0, 0.0, 0.0]),
        ]

    path_used = " -> ".join([s[0] for s in segments] + [segments[-1][2]])
    print(f"[INFO] Caminho 2D final: {path_used}")

    with open("KPOINTS", "w") as f:
        f.write("K-Path high-symmetry 2D\n")
        f.write(f"{NPOINTS_PER_SEGMENT}\n")
        f.write("Line-mode\n")
        f.write("Reciprocal\n")
        for i, (l1, k1, l2, k2) in enumerate(segments):
            f.write(f"  {k1[0]:.6f}  {k1[1]:.6f}  {k1[2]:.6f}  ! {l1}\n")
            f.write(f"  {k2[0]:.6f}  {k2[1]:.6f}  {k2[2]:.6f}  ! {l2}\n")
            if i < len(segments) - 1:
                f.write("\n")

# ================================================================
# INCAR SCF — PDF seções 5, 9.1, 10.1
# ================================================================
def write_incar_scf(magmom, encut, elements, mode):
    ldau_block = format_ldau_block(elements)
    with open("INCAR", "w") as f:
        f.write(f"""SYSTEM = SCF_{mode}
PREC = Accurate
ENCUT = {encut}
EDIFF = 1E-6
NELM = 150
NELMIN = 5
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.

NSW = 0
IBRION = -1

ISPIN = 2
ISYM = 0
MAGMOM = {magmom}
{ldau_block}
ISTART = 0
ICHARG = 2

ISMEAR = 0
SIGMA = 0.05

LCHARG = .TRUE.
LWAVE = .TRUE.
LORBIT = 11
""")

# ================================================================
# INCAR BANDS — PDF seções 7, 9.2, 10.2
# ================================================================
def write_incar_bands(magmom, encut, elements, mode):
    ldau_block = format_ldau_block(elements)
    with open("INCAR", "w") as f:
        f.write(f"""SYSTEM = BANDS_{mode}
PREC = Accurate
ENCUT = {encut}
EDIFF = 1E-6
NELM = 150
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.

NSW = 0
IBRION = -1

ISPIN = 2
ISYM = 0
MAGMOM = {magmom}
{ldau_block}
ISTART = 0
ICHARG = 11

ISMEAR = 0
SIGMA = 0.05

LCHARG = .FALSE.
LWAVE = .FALSE.
LORBIT = 11
""")

# ================================================================
# WORKFLOW
# ================================================================
def process_calculation(mode, dest_dir, elements, atom_list, base_dir):
    magmom = generate_magmom(atom_list, mode)

    folder_scf   = os.path.join(dest_dir, f"SCF_{mode}_v2")
    folder_bands = os.path.join(dest_dir, f"BANDS_{mode}_v2")

    # Sobrescreve pastas antigas se existirem
    for folder in [folder_scf, folder_bands]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)

    # ---- SCF ----
    print(f"  ===> Configurando {os.path.basename(folder_scf)}")
    shutil.copy(os.path.join(base_dir, "POSCAR"), os.path.join(folder_scf, "POSCAR"))

    os.chdir(folder_scf)
    build_potcar(elements)
    encut = get_encut()
    write_kpoints_scf()
    write_incar_scf(magmom, encut, elements, mode)
    os.chdir(base_dir)

    # ---- BANDS ----
    print(f"  ===> Configurando {os.path.basename(folder_bands)}")
    shutil.copy(os.path.join(folder_scf, "POSCAR"), os.path.join(folder_bands, "POSCAR"))
    shutil.copy(os.path.join(folder_scf, "POTCAR"), os.path.join(folder_bands, "POTCAR"))

    os.chdir(folder_bands)
    write_kpoints_bands()
    write_incar_bands(magmom, encut, elements, mode)
    os.chdir(base_dir)


def main():
    base_dir = os.getcwd()
    material_name = os.path.basename(base_dir)

    print(f"===> Iniciando workflow v3 para {material_name}")

    if not os.path.exists("POSCAR"):
        print("[ERRO] POSCAR não encontrado!")
        return

    elements, counts, atom_list = parse_poscar("POSCAR")
    natoms = sum(counts)
    batch  = get_batch(natoms)

    print(f"[INFO] Átomos na célula: {natoms} → {batch}")

    # Caminho de destino: resultados_v3/batch_X/ID_xxx/
    # O script é chamado de dentro da pasta ID_xxx,
    # então sobe dois níveis para chegar na raiz do projeto
    project_root = os.path.dirname(os.path.dirname(base_dir))
    dest_dir = os.path.join(project_root, "resultados_v3", batch, material_name)
    os.makedirs(dest_dir, exist_ok=True)

    for mode in ["FM", "AFM"]:
        print(f"\n--- Modo: {mode} ---")
        process_calculation(mode, dest_dir, elements, atom_list, base_dir)

    print(f"\n[OK] {material_name} → resultados_v3/{batch}/{material_name}/")
    print("     Próximos passos após rodar o SCF:")
    print(f"       cp SCF_FM_v2/CHGCAR BANDS_FM_v2/")
    print(f"       cp SCF_FM_v2/CONTCAR BANDS_FM_v2/POSCAR")
    print(f"       cp SCF_AFM_v2/CHGCAR BANDS_AFM_v2/")
    print(f"       cp SCF_AFM_v2/CONTCAR BANDS_AFM_v2/POSCAR")


if __name__ == "__main__":
    main()
