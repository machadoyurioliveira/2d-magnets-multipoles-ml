import os
import re
import pandas as pd

lotes = [
    'batch_1', 'batch_2', 'batch_3',
    'batch_3_307', 'batch_3_faltantes',
    'batch_4', 'batch_5'
]


def processar_magmom_vasp(linha_magmom):
    if not linha_magmom:
        return None, None
    try:
        # Extrai o conteúdo após o '=' e limpa espaços
        conteudo = linha_magmom.split('=')[1].strip()
        elementos = conteudo.split()

        valores = []
        for elem in elementos:
            if '*' in elem:
                qtd, val = elem.split('*')
                valores.extend([float(val)] * int(qtd))
            else:
                valores.append(float(elem))

        soma_abs = sum(abs(v) for v in valores)
        media_abs = soma_abs / len(valores) if valores else 0
        return soma_abs, media_abs
    except Exception:
        return None, None


dados = []

print("Iniciando extração do MAGMOM (Soma e Média Absoluta da referência FM)...")

for lote in lotes:
    if not os.path.exists(lote):
        continue

    pastas = [p for p in os.listdir(lote) if p.startswith('ID_')]

    for pasta in pastas:
        partes = pasta.split('_')
        id_material = partes[0] + '_' + partes[1] if len(partes) > 1 else pasta

        # Busca no INCAR neutro (FM)
        caminho_incar = os.path.join(lote, pasta, 'SCF_FM_v2', 'INCAR')
        if not os.path.exists(caminho_incar):
            caminho_incar = os.path.join(lote, pasta, 'SCF_FM', 'INCAR')

        magmom_linha = None
        if os.path.exists(caminho_incar):
            with open(caminho_incar, 'r', errors='ignore') as f:
                for linha in f:
                    if re.search(r'^\s*MAGMOM\s*=', linha, re.IGNORECASE):
                        magmom_linha = linha
                        break

        soma_abs, media_abs = processar_magmom_vasp(magmom_linha)

        dados.append({
            'ID': id_material,
            'MAGMOM_Inicial_Soma_Abs': soma_abs,
            'MAGMOM_Inicial_Media_Abs': media_abs
        })

df = pd.DataFrame(dados)
df.to_csv('magmom_processado_cluster.csv', sep=';', index=False)

print(f"\nExtração concluída!")
print(f"Total de estruturas lidas: {len(df)}")
print(f"Sucesso na leitura do MAGMOM: {df['MAGMOM_Inicial_Soma_Abs'].notnull().sum()}")
print(f"Arquivo gerado: {os.path.abspath('magmom_processado_cluster.csv')}")
