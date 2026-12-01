#!/bin/bash
export OMP_NUM_THREADS=1

material=$1
BATCHES_DFT="${BATCHES_DFT:-/home/<user>/batches_dft}"
REFS_DIR="$BATCHES_DFT/unique_atoms_dft"
GET_EF="$BATCHES_DFT/scripts/get_formation_energy.py"

run_vasp () {
    mpirun -np $SLURM_NTASKS \
      --bind-to core \
      --map-by ppr:$SLURM_NTASKS:node:PE=$SLURM_CPUS_PER_TASK \
      vasp_std
}

echo "======================================="
echo "Material: $material"
echo "======================================="

# =====================================
# SCF FM
# =====================================
cd "$material/SCF_FM_v2"
echo "Running SCF FM"
run_vasp
cd ../..

# =====================================
# SCF AFM
# =====================================
cd "$material/SCF_AFM_v2"
echo "Running SCF AFM"
run_vasp
cd ../..

# =====================================
# Calcular Ef FM e AFM
# =====================================
EF_FM=$(python3 "$GET_EF" "$material/SCF_FM_v2"  "$REFS_DIR")
EF_AFM=$(python3 "$GET_EF" "$material/SCF_AFM_v2" "$REFS_DIR")

echo "Ef_FM  = $EF_FM eV/atom"
echo "Ef_AFM = $EF_AFM eV/atom"

# =====================================
# Escolher estado fundamental via Ef
# =====================================
if [ "$EF_FM" = "N/A" ] || [ "$EF_AFM" = "N/A" ]; then
    echo "[WARN] Ef indisponível — usando TOTEN como fallback"
    EFM=$(grep "sigma->0" "$material/SCF_FM_v2/OUTCAR"  | tail -1 | awk '{print $7}')
    EAFM=$(grep "sigma->0" "$material/SCF_AFM_v2/OUTCAR" | tail -1 | awk '{print $7}')
    cmp=$(echo "$EFM < $EAFM" | bc -l)
    if [ "$cmp" -eq 1 ]; then
        GS="FM"
    else
        GS="AFM"
    fi
else
    cmp=$(echo "$EF_FM < $EF_AFM" | bc -l)
    if [ "$cmp" -eq 1 ]; then
        GS="FM"
    else
        GS="AFM"
    fi
fi

echo "Ground state = $GS"

# =====================================
# Bands
# =====================================
SCFDIR="$material/SCF_${GS}_v2"
BANDDIR="$material/BANDS_${GS}_v2"
cp "$SCFDIR/CHGCAR" "$BANDDIR/"
cp "$SCFDIR/WAVECAR" "$BANDDIR/"
cd "$BANDDIR"
echo "Running Bands $GS"
run_vasp
cd ../..
