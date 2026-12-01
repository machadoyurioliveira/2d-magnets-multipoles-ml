#!/bin/bash
# collect_poscars.sh
#
# Roda dentro de ~/batches_dft/ no carbono.
# Varre todas as batches, entra em cada ID_<num>_<formula>/, pega o POSCAR de
# SCF_FM_v2 (com fallback para SCF_AFM_v2 se o primeiro não existir), e
# copia para uma pasta plana ~/poscars_export/POSCAR_<id_numerico>.
#
# Também verifica se o POSCAR de SCF_FM_v2 e SCF_AFM_v2 são idênticos —
# se não forem, registra em divergentes.log (vale investigar esses casos,
# já que os descritores estruturais assumem uma geometria única por sistema).
#
# Uso:
#   cd ~/batches_dft
#   bash collect_poscars.sh

set -u

DESTINO=~/poscars_export
mkdir -p "$DESTINO"
> "${DESTINO}/faltantes.log"
> "${DESTINO}/duplicados.log"
> "${DESTINO}/divergentes.log"

BATCHES="batch_1 batch_2 batch_3 batch_3_307 batch_3_faltantes batch_4 batch_4_primeiros20 batch_5"

total=0
copiados=0

for batch in $BATCHES; do
    [ -d "$batch" ] || continue
    for sistema_dir in "$batch"/ID_*/; do
        [ -d "$sistema_dir" ] || continue
        total=$((total + 1))

        nome_sistema=$(basename "$sistema_dir")                       # ex: ID_14922_Sr3Fe2S5Cl2
        id_numerico=$(echo "$nome_sistema" | sed -E 's/^ID_([0-9]+)_.*/\1/')

        poscar_fm="${sistema_dir}SCF_FM_v2/POSCAR"
        poscar_afm="${sistema_dir}SCF_AFM_v2/POSCAR"

        # checa divergência entre FM e AFM quando ambos existem
        if [ -f "$poscar_fm" ] && [ -f "$poscar_afm" ]; then
            if ! diff -q "$poscar_fm" "$poscar_afm" > /dev/null 2>&1; then
                echo "$nome_sistema ($batch)" >> "${DESTINO}/divergentes.log"
            fi
        fi

        origem="$poscar_fm"
        [ -f "$origem" ] || origem="$poscar_afm"

        if [ -f "$origem" ]; then
            destino_arquivo="${DESTINO}/POSCAR_${id_numerico}"
            if [ -f "$destino_arquivo" ]; then
                echo "$nome_sistema ($batch) -- ID $id_numerico já existe, mantendo o primeiro" >> "${DESTINO}/duplicados.log"
            else
                cp "$origem" "$destino_arquivo"
                copiados=$((copiados + 1))
            fi
        else
            echo "$nome_sistema ($batch) -- sem POSCAR em SCF_FM_v2 nem SCF_AFM_v2" >> "${DESTINO}/faltantes.log"
        fi
    done
done

echo ""
echo "Sistemas encontrados : $total"
echo "POSCARs copiados     : $copiados"
echo "Faltantes            : $(wc -l < "${DESTINO}/faltantes.log")"
echo "Duplicados (IDs repetidos entre batches): $(wc -l < "${DESTINO}/duplicados.log")"
echo "Divergentes (FM != AFM POSCAR): $(wc -l < "${DESTINO}/divergentes.log")"
echo ""
echo "Pasta pronta para baixar: $DESTINO"
