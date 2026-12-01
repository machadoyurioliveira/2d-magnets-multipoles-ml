# 06 — Roadmap

Ordenado por **valor esperado / custo**. Status: ☐ a fazer · ◐ em andamento · ☑ feito.

## Curto prazo — fechar pendências e fortalecer a validação

- ☐ **Versionar o pipeline a montante** (multipolos, filtros, inputs VASP, SLURM, MAGMOM, ΔEf). Lista em [`02_construcao_dataset.md`](02_construcao_dataset.md#scripts-ainda-não-versionados).
- ☐ **Fechar a convenção do ΔEf** lendo a fórmula no código e documentar o destino dos pares degenerados (< 0,2 meV/átomo).
- ☐ **Confirmar as definições marcadas com ⚠️** no dicionário (`*_Mag`, agregação dos multipolos, MAGMOM inicial).
- ☐ **Validação com `GroupKFold`** (por elemento magnético e por protótipo/fórmula reduzida) para medir generalização a composições novas — a ameaça à validade mais importante hoje.
- ☐ **Registrar o holdout de 20 %** do `otimiza_hiperparametros_com_composicao.py` e a CV aninhada do modelo final no README.
- ☐ **Diagnóstico do teto físico**: erro do modelo × |ΔEf|. Se os erros se concentram em ΔEf pequeno, o teto de F1 é parcialmente físico.
- ☐ **Resolver os 20 IDs duplicados** entre batches (qual versão vale).

## Médio prazo — melhorar a informação das features

- ☐ **Estados de oxidação** (`BVAnalyzer`) antes do `CrystalNN`, para vizinhança/coordenação mais precisa (hoje o `CrystalNN` usa raios covalentes).
- ☐ **Magpie só dos elementos magnéticos** (e dos ligantes separadamente) para não diluir o sinal do metal.
- ☐ **Indicador de ausência** `ExchPath_Ausente` (≈ 42 % de `NaN`) e variar `RAIO_CORTE_MM` (3,5–5,0 Å).
- ☐ **Ablações**: remover blocos (multipolos / estrutura / composição) para quantificar a contribuição de cada um sob CV; testar o papel de `MeltingT`.
- ☐ **Propriedades eletrônicas já disponíveis** nos cálculos `BANDS_*_v2`: gap / caráter metálico (superexchange × double-exchange).
- ☐ **Incorporar os ~280 materiais fora do dataset** (2.430 pastas vs. 2.153 linhas) quando o motivo for corrigível.

## Longo prazo — grafos de cristal no cluster

- ◐ **CGCNN direto no cluster Carbono** (script de inputs pronto: `src/gnn/prepara_inputs_cgcnn.py`; plano em [`08_handoff_cluster.md`](08_handoff_cluster.md)) (em vez de apenas escalar o XGBoost): converter os POSCARs para `.cif`, montar `atom_init.json` e `id_prop.csv` (`ID,label`), treinar classificação FM × AFM.
- ☐ **Fusão**: extrair o *embedding* da penúltima camada do CGCNN e usá-lo como features adicionais no XGBoost, junto com multipolos/composição (com poucos rótulos costuma superar o GNN isolado).
- ☐ **Comparação honesta** com o baseline: mesma CV, mesmas amostras, teste t pareado.
- ☐ Verificar GPU/partições do cluster (`sinfo -o "%P %G"`, `nvidia-smi`); o CGCNN também roda em CPU para ~2.000 amostras.

## Extensões possíveis

- ☐ **Três classes (FM / AFM / NM)** ou **modelo em cascata** (magnético? → FM vs. AFM), alinhado ao uso real como triagem antes do DFT. Observação: acrescentar NM como rótulo "0 ou 1" no problema binário está **errado**; exige reformular o alvo.
- ☐ **Triagem de candidatos**: aplicar o modelo aos ~7.872 do funil antes do DFT e medir quantos cálculos poupa.
- ☐ **Materiais 3D** (MAGNDATA, Materials Project): o código de extração é independente da dimensionalidade, mas a fonte de rótulos muda e a frustração magnética pode exigir multiclasse.

## Como contribuir com este documento

Ao concluir um item, troque ☐ por ☑, registre o resultado em [`05_resultados_e_validacao.md`](05_resultados_e_validacao.md), acrescente uma ADR em [`04_decisoes_de_engenharia.md`](04_decisoes_de_engenharia.md) se houver decisão nova e uma entrada no [`CHANGELOG.md`](../CHANGELOG.md).
