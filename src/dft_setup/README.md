# Execução DFT (VASP + SLURM)

Arquivos de referência para gerar os inputs e rodar os cálculos SCF FM/AFM no VASP em um cluster com **SLURM**:

- `run_vaspkit_workflow_v3.py` e `run_all.py`: geram as pastas `batch_1..batch_5` / `SCF_FM_v2` / `SCF_AFM_v2` com `INCAR` (incluindo `MAGMOM` e `LDAU` por espécie), `KPOINTS` e `POTCAR` via VASPKIT a partir dos `POSCAR`s.
- `submit_vasp_array.slurm`: modelo de Job Array SLURM lendo uma lista `materials.list` (um caminho de material por linha) e disparando `run_material.sh`.
- `run_material.sh`: executa `SCF_FM_v2`, `SCF_AFM_v2`, compara a energia de formação $E_f$ (via `get_formation_energy.py`, com fallback em `TOTEN`) e, opcionalmente, roda `BANDS_${GS}_v2`.

## Adaptação para o seu Cluster (RAM, Filas e OOM)

Os parâmetros de `#SBATCH` e `module load` dependem da arquitetura de cada cluster:

1. **Partição e Módulos:** ajuste `#SBATCH -p <sua_fila_cpu>`, `module load openmpi/...` e `module load vasp/...` para os nomes do seu ambiente.
2. **Estouro de Memória (OOM):** células 2D maiores ou com muitos elétrons podem estourar a RAM padrão do nó durante o SCF do VASP.
   - Use `--mem-per-cpu=4G` (ou superior, conforme os nós disponíveis).
   - Limite o paralelismo do Job Array (ex.: `--array=0-99%3`, rodando no máximo 3 materiais por vez) e reduza `--ntasks` / ajuste `NCORE`/`KPAR` no `INCAR` caso ocorram falhas por memória.
3. **Pseudopotenciais (`POTCAR`):** por questões de licença do VASP, os arquivos `POTCAR` (`potpaw_PBE.54`) não são versionados neste repositório.
