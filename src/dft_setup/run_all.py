import os
import subprocess

BASE_DIR = "poscars_c2db_completo"
SCRIPT = "../../run_vaspkit_workflow_v3.py"

def run(cmd):
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Erro ao executar: {cmd}")

def main():
    base_path = os.path.join(os.getcwd(), BASE_DIR)

    for folder in sorted(os.listdir(base_path)):

        if not folder.startswith("ID_"):
            continue

        full_path = os.path.join(base_path, folder)

        if not os.path.isdir(full_path):
            continue

        print(f"\n===== Rodando {folder} =====")

        os.chdir(full_path)

        if not os.path.exists("POSCAR"):
            print("POSCAR não encontrado, pulando...")
            os.chdir(base_path)
            continue

        run(f"python3 {SCRIPT}")

        os.chdir(base_path)

    print("\n==== PROCESSAMENTO COMPLETO FINALIZADO ====")

if __name__ == "__main__":
    main()
