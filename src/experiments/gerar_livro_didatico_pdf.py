"""
gerar_livro_didatico_pdf.py

Gera o livro didático em PDF com layout clean estilo LaTeX (fundo branco, tipografia
serifada, sumário com pontilhado, tabelas booktabs e caixas minimalistas), sem nome
de orientador ou laboratório, em nome de Yuri Machado de Oliveira.

Saída:
  docs/Livro_Didatico_Interpretabilidade_Fisica_2D_Yuri_Machado.pdf
"""
import os
import textwrap
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHAP_CSV = os.path.join(ROOT, "results", "shap_interpretabilidade_50folds.csv")
FIG1_PATH = os.path.join(ROOT, "docs", "figuras", "fig1_shap_beeswarm_top20.png")
FIG2_PATH = os.path.join(ROOT, "docs", "figuras", "fig2_fisica_gka_dependencia.png")
OUT_PDF = os.path.join(ROOT, "docs", "Livro_Didatico_Interpretabilidade_Fisica_2D_Yuri_Machado.pdf")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif", "Times New Roman", "serif"]

BLACK = "#111111"
GRAY_TEXT = "#333333"
GRAY_MUTED = "#555555"
GRAY_BOX = "#f2f2f2"
GRAY_HEADER = "#4a4a4a"
RULE = "#222222"

EXPLICACOES_TOP20 = {
    "MAGMOM_Inicial_Soma_Abs": (
        "Soma dos módulos dos momentos magnéticos iniciais (∑|m_0|) na célula unitária, atribuídos por espécie atômica antes de qualquer cálculo DFT.",
        "Mede a carga magnética total e a multiplicidade de sítios ativos na célula. Sistemas com maior ∑|m_0| (mais átomos magnéticos ou spins altos como Mn²⁺/Fe³⁺) oferecem mais canais de acoplamento antiparalelo entre sub-redes, empurrando fortemente a predição para AFM (ρ = +0,744)."
    ),
    "MagpieData_avg_dev_NpValence": (
        "Desvio médio absoluto do número de elétrons de valência p entre os átomos da fórmula química.",
        "Mede a heterogeneidade entre ligantes p (calcogênios/halogênios com np cheio/quase cheio) e metais de transição d (sem elétrons p de valência). Um desvio alto indica forte separação catiônico-aniônica típica de haletos/óxidos isolantes com ângulos próximos de 90°, favorecendo FM (ρ = -0,714)."
    ),
    "MagpieData_avg_dev_GSmagmom": (
        "Desvio médio absoluto do momento magnético elementar (no estado fundamental sólido puro, T=0 K) entre os elementos do composto.",
        "Quantifica o contraste entre elementos intrinsecamente magnéticos (Fe, Co, Ni, Cr, Mn) e ligantes não-magnéticos (S, Se, I, O). Contrastes maiores destacam sub-redes magnéticas bem localizadas separadas por pontes aniônicas, favorecendo supertroca AFM (ρ = +0,756)."
    ),
    "ExchPath_Angulo_Max": (
        "Maior ângulo de ponte Metal–Ligante–Metal (θ_M-X-M) encontrado no grafo de coordenação até 4,0 Å no POSCAR.",
        "É a assinatura direta das Regras de Goodenough–Kanamori–Anderson (GKA): na janela de 90°–100° há queda abrupta do SHAP para FM (superposição ortogonal d–p–d). Já ângulos agudos (< 85°, aproximação M–M com troca direta) puxam fortemente para AFM (ρ = -0,665)."
    ),
    "OXI_spin_hund_ion_M": (
        "Spin de Hund estimado (S_Hund) para o íon metálico magnético a partir do estado de oxidação formal inferido pela estequiometria.",
        "Captura o preenchimento da camada d/f. Valores baixos (S_Hund = 0–2) tendem a FM, enquanto valores altos (S_Hund = 3–5, camada semipreenchida d⁵ como Mn²⁺ e Fe³⁺) favorecem fortemente AFM pelo princípio de exclusão de Pauli na supertroca virtual (ρ = +0,696)."
    ),
    "MagpieData_avg_dev_SpaceGroupNumber": (
        "Desvio médio absoluto do número do grupo espacial cristalográfico dos elementos puros que compõem o material.",
        "Reflete a incompatibilidade de simetria estrutural entre os constituintes elementares (ex.: metais cúbicos/hexagonais combinados com calcogênios/pnictogênios moleculares ou em cadeia), correlacionando-se com distorções de sub-rede e ordenamento AFM (ρ = +0,314)."
    ),
    "GKA_delta_chi_MX": (
        "Diferença média de eletronegatividade de Pauling |χ_M − χ_X| entre os metais magnéticos (M) e seus ligantes vizinhos (X).",
        "Controla o balanço covalência vs. ionicidade na ponte M–X–M. Ligações mais covalentes (Δχ ≈ 0,5–1,0, como em calcogenetos e pnictetos) ampliam o hopping t_pd e estabilizam supertroca AFM; ligações mais iônicas (Δχ > 1,1, haletos/óxidos) deslocam o equilíbrio para FM (ρ = -0,524)."
    ),
    "MagpieData_mean_NdUnfilled": (
        "Número médio de estados d desocupados (buracos na banda d) ponderado pela fração atômica da fórmula.",
        "Determina quantos canais virtuais de salto eletrônico existem entre íons vizinhos. Metais de transição iniciais (Ti, V, Cr com muitos estados d vazios) permitem canais de dupla troca / troca ferromagnética distintos dos metais tardios, inclinando a média para FM (ρ = -0,196)."
    ),
    "MagpieData_minimum_GSvolume_pa": (
        "Menor volume atômico elementar (Å³/átomo) no estado fundamental entre todas as espécies presentes na composição.",
        "Indica a presença de ânions leves e compactos (como B, C, N, O, F) que comprimem as distâncias interatômicas na monocamada 2D. Volumes mínimos menores aumentam a hibridização e favorecem acoplamento FM em pontes curtas (ρ = -0,681)."
    ),
    "MagpieData_range_MeltingT": (
        "Amplitude térmica (T_fusão,max − T_fusão,min) entre os elementos puros do material.",
        "Reflete o contraste de energia coesiva entre metais refratários de camada d (alto ponto de fusão) e ligantes voláteis/calcogênios (baixo ponto de fusão). Contrastes elevados estão associados a redes iônico-covalentes estáveis com sub-redes AFM bem definidas (ρ = +0,492)."
    ),
    "MagpieData_mean_GSmagmom": (
        "Momento magnético elementar médio (no estado sólido puro) ponderado pela composição química.",
        "Mede a densidade composicional de espécies intrinsecamente magnéticas na fórmula. Valores mais altos implicam menor diluição por ânions não-magnéticos e maior proximidade entre centros de spin, favorecendo interações AFM (ρ = +0,663)."
    ),
    "MagpieData_avg_dev_MendeleevNumber": (
        "Desvio médio absoluto do número de Mendeleev (índice contínuo que ordena posição química na tabela periódica).",
        "Mede a polaridade química global entre cátions e ânions. É complementar ao Δχ de Pauling, capturando diferenças de caráter metálico vs. não-metálico que modulam o sinal da constante de troca efetiva J (ρ = -0,135, comportamento não-linear)."
    ),
    "MagpieData_mean_MendeleevNumber": (
        "Número de Mendeleev médio ponderado pela estequiometria do composto 2D.",
        "Distingue famílias químicas inteiras (ex.: ligantes dos grupos 15/16/17 têm números de Mendeleev elevados). Valores médios maiores indicam maior proporção de ânions eletronegativos que medeiam pontes de supertroca AFM (ρ = +0,695)."
    ),
    "MagpieData_avg_dev_Column": (
        "Desvio médio absoluto do número da coluna (grupo 1–18) na tabela periódica entre os átomos da fórmula.",
        "Representa a separação de valência formal entre doadores e aceptores de elétrons. Quanto maior a dispersão de grupos, mais marcada é a transferência de carga metal → ligante, afetando a ocupação efetiva dos orbitais d (ρ = +0,123)."
    ),
    "GKA2_ratio_d2_d1_MM": (
        "Razão entre a distância do 2º vizinho metálico e a do 1º vizinho metálico (d₂(M–M) / d₁(M–M)).",
        "Mede a hierarquia geométrica da rede magnética e a frustração entre J₁ e J₂. Quando d₂/d₁ cresce (1º vizinho muito mais próximo que o 2º), a troca direta/supertroca de curto alcance domina sem frustração, correlacionando fortemente com AFM (ρ = +0,911 — maior correlação monotônica do Top-20)."
    ),
    "ELEC_Zval_por_atomo": (
        "Número médio de elétrons de valência por átomo (∑Z_val / N_átomos) na célula unitária.",
        "Atua como proxy livre de DFT para metalicidade vs. caráter isolante e preenchimento de banda (regra de Stoner vs. superexchange). A curva SHAP mostra pico acentuado de AFM em torno de ~6,2 e⁻/átomo e queda para FM acima de ~7 e⁻/átomo (ρ = +0,147)."
    ),
    "MagpieData_avg_dev_NUnfilled": (
        "Desvio médio absoluto do número total de orbitais desocupados (s, p, d, f) entre os elementos da fórmula.",
        "Mede a assimetria de disponibilidade de estados vazios entre metal e ligante. Quando combinada com estados p/d semi-cheios, modula os caminhos virtuais de transferência de carga responsáveis pelo sinal de J (ρ = -0,604)."
    ),
    "GKA_d_MX_min": (
        "Menor distância Metal–Ligante (d_M-X,min em Å) na primeira esfera de coordenação extraída diretamente do POSCAR.",
        "Controla exponencialmente a integral de salto (hopping) t_pd entre o orbital d do metal e o orbital p do ligante, já que J_super ∝ t_pd⁴ / U. Pequenas variações de d_M-X alteram drasticamente a competição entre troca direta e supertroca (ρ = +0,195)."
    ),
    "GKA_d_MM_mean_6A": (
        "Distância média entre pares de átomos metálicos magnéticos (d_M-M) dentro de um raio de corte de 6,5 Å.",
        "Captura a escala espacial típica dos acoplamentos magnéticos de médio alcance na monocamada 2D. Valores maiores reduzem a sobreposição direta FM entre orbitais d adjacentes, deixando a supertroca AFM prevalecer (ρ = +0,422)."
    ),
    "GKA_ratio_dMM_dMX": (
        "Razão adimensional entre a distância Metal–Metal e a distância Metal–Ligante (d_M-M / d_M-X).",
        "Por trigonometria simples (lei dos cossenos no triângulo M–X–M), esta razão determina univocamente o ângulo de ligação θ_M-X-M mesmo quando o ligante é assimétrico. Valores próximos de √2 (≈1,41) correspondem a pontes de ~90° favoráveis ao FM (ρ = -0,311)."
    ),
}


def setup_a4_page():
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def add_header_footer(ax, page_num):
    ax.text(0.10, 0.945, "MATERIAIS 2D  |  INTERPRETABILIDADE FÍSICA & MODELOS ML", fontsize=7.8, color=GRAY_MUTED)
    ax.text(0.90, 0.945, "UFABC", fontsize=7.8, color=GRAY_MUTED, ha="right")
    ax.plot([0.10, 0.90], [0.937, 0.937], color=RULE, linewidth=0.6)
    ax.text(0.50, 0.045, f"{page_num}", fontsize=9.0, color=BLACK, ha="center")


def draw_cover(pdf):
    fig, ax = setup_a4_page()
    ax.text(0.50, 0.875, "UNIVERSIDADE FEDERAL DO ABC — UFABC", fontsize=11.5, color=BLACK, fontweight="bold", ha="center")
    ax.text(0.50, 0.848, "Centro de Ciências Naturais e Humanas (CCNH)", fontsize=10.0, color=GRAY_TEXT, ha="center")
    ax.text(0.50, 0.823, "Aprendizado de Máquina Aplicado a Materiais 2D", fontsize=9.5, color=GRAY_MUTED, ha="center")

    ax.text(
        0.50, 0.695,
        "FUNDAMENTOS FÍSICOS E\nINTERPRETABILIDADE SHAP",
        fontsize=20.0, color=BLACK, fontweight="bold", ha="center", va="center", linespacing=1.35,
    )
    ax.text(
        0.50, 0.605,
        "Classificação de Ordem Magnética (FM vs. AFM) em Materiais 2D:\nModelos Local e Cluster, Regras de Goodenough–Kanamori–Anderson\ne Dicionário das 20 Variáveis Dominantes",
        fontsize=10.5, color=BLACK, fontweight="bold", ha="center", va="center", linespacing=1.42,
    )

    ax.text(0.50, 0.485, "Autor:", fontsize=10.0, color=BLACK, fontweight="bold", ha="center")
    ax.text(0.50, 0.460, "Yuri Machado de Oliveira", fontsize=11.0, color=BLACK, ha="center")

    ax.text(0.50, 0.390, "Conteúdo Coberto:", fontsize=9.8, color=BLACK, fontweight="bold", ha="center")
    topics = [
        "Capítulo 1: Modelos Oficiais (PC Local F1 = 80,19 % e Cluster F1 = 80,26 %)",
        "Capítulo 2: Metodologia TreeSHAP Out-of-Fold e Visão Global",
        "Capítulo 3: Dicionário Físico das 20 Features Mais Importantes",
        "Capítulo 4: Curvas de Dependência Física e Guia de Reprodução",
    ]
    for i, t in enumerate(topics):
        ax.text(0.50, 0.362 - i * 0.025, t, fontsize=9.0, color=GRAY_TEXT, style="italic", ha="center")

    ax.text(0.50, 0.220, "Finalidade:", fontsize=9.8, color=BLACK, fontweight="bold", ha="center")
    fin = (
        "Material didático de referência física e computacional reunindo os dois modelos\n"
        "generalizados (local e cluster) e a interpretação física completa das variáveis\n"
        "aprendidas sem uso de DFT na inferência sobre 2.153 materiais do C2DB."
    )
    ax.text(0.50, 0.195, fin, fontsize=9.0, color=GRAY_TEXT, ha="center", va="top", linespacing=1.4)

    ax.text(0.50, 0.088, "Santo André – SP", fontsize=9.5, color=BLACK, ha="center")
    ax.text(0.50, 0.065, "2026", fontsize=9.5, color=BLACK, ha="center")

    pdf.savefig(fig)
    plt.close(fig)


def draw_contents(pdf):
    fig, ax = setup_a4_page()
    ax.text(0.50, 0.865, "Sumário", fontsize=20.0, color=BLACK, fontweight="bold", ha="center")

    entries = [
        ("1", "Modelos Oficiais e Arquitetura (Local vs. Cluster)", "1", True),
        ("1.1", "Comparação Direta dos Modelos com F1 no Nome", "1", False),
        ("1.2", "Auditoria DFT e Limite Físico de Degenerescência", "1", False),
        ("2", "Interpretabilidade Física via TreeSHAP Out-of-Fold", "2", True),
        ("2.1", "Ranking Global e Beeswarm dos 2.153 Materiais", "2", False),
        ("3", "Dicionário Físico das 20 Features Mais Importantes", "3", True),
        ("3.1", "Variáveis Dominantes — Ranks #1 a #4", "3", False),
        ("3.2", "Variáveis Dominantes — Ranks #5 a #8", "4", False),
        ("3.3", "Variáveis Dominantes — Ranks #9 a #12", "5", False),
        ("3.4", "Variáveis Dominantes — Ranks #13 a #16", "6", False),
        ("3.5", "Variáveis Dominantes — Ranks #17 a #20 (+ Multipolos)", "7", False),
        ("4", "Curvas de Dependência Física e Guia de Execução", "8", True),
        ("4.1", "Regras de Goodenough–Kanamori–Anderson Aprendidas", "8", False),
        ("4.2", "Comandos de Execução (PC Local e Cluster Carbono)", "8", False),
    ]

    y = 0.785
    for num, title, pg, is_main in entries:
        x_start = 0.10 if is_main else 0.145
        fw = "bold" if is_main else "normal"
        fs = 10.2 if is_main else 9.3
        ax.text(x_start, y, num, fontsize=fs, fontweight=fw, color=BLACK)
        title_x = x_start + (0.035 if is_main else 0.045)
        ax.text(title_x, y, title, fontsize=fs, fontweight=fw, color=BLACK)
        ax.text(0.90, y, pg, fontsize=fs, fontweight=fw, color=BLACK, ha="right")
        if not is_main:
            # Pontilhado sutil à direita
            ax.plot([0.66, 0.87], [y + 0.002, y + 0.002], color="#aaaaaa", linestyle=":", linewidth=0.9)
        y -= (0.036 if is_main else 0.028)
        if is_main:
            y -= 0.004

    pdf.savefig(fig)
    plt.close(fig)


def draw_chapter1(pdf):
    fig, ax = setup_a4_page()
    add_header_footer(ax, 1)

    ax.text(0.50, 0.875, "Chapter 1", fontsize=16, fontweight="bold", color=BLACK, ha="center")
    ax.text(0.50, 0.832, "Modelos Oficiais e Arquitetura\n(PC Local vs. Cluster)", fontsize=18, fontweight="bold", color=BLACK, ha="center", va="center", linespacing=1.25)

    intro = (
        "O pipeline classifica o estado fundamental magnético colinear (0 = FM, 1 = AFM) de 2.153 materiais "
        "bidimensionais do C2DB utilizando apenas estrutura cristalina (POSCAR/CIF), composição química e momentos "
        "magnéticos iniciais |MAGMOM|, sem executar DFT na inferência. Todas as métricas abaixo foram obtidas em "
        "validação cruzada aninhada 5×10 (50 folds) após correção dos 255 rótulos 'INVERTEU' para o estado convergido."
    )
    ax.text(0.10, 0.765, textwrap.fill(intro, 84), fontsize=9.6, color=BLACK, va="top", linespacing=1.42)

    ax.text(0.10, 0.655, "1.1 Comparação Direta dos Modelos com F1 no Nome", fontsize=12.0, fontweight="bold", color=BLACK)
    ax.text(0.50, 0.620, "Table 1.1: Desempenho oficial em 50 folds (2.153 materiais corrigidos) — pasta models/", fontsize=8.8, color=BLACK, ha="center")

    # Tabela estilo Booktabs
    ax.plot([0.10, 0.90], [0.605, 0.605], color=BLACK, linewidth=1.2)
    cols_x = [0.105, 0.23, 0.59, 0.74, 0.825]
    headers = ["Ambiente", "Arquivo (.py)", "F1 Ponderado", "AUC", "MCC"]
    for cx, h in zip(cols_x, headers):
        ax.text(cx, 0.585, h, fontsize=8.5, fontweight="bold", color=BLACK)
    ax.plot([0.10, 0.90], [0.575, 0.575], color=BLACK, linewidth=0.7)

    rows = [
        ("PC Local", "modelo_local_super_ensemble_F1_80.19.py", "80,19 % ± 1,54 %", "0,8849", "0,6002"),
        ("Cluster HPC", "modelo_cluster_fusao_cgcnn_F1_80.26.py", "80,26 % ± 1,58 %", "0,8858", "0,6018"),
    ]
    for i, r in enumerate(rows):
        ry = 0.550 - i * 0.032
        for cx, val in zip(cols_x, r):
            fw = "bold" if "80," in val else "normal"
            ax.text(cx, ry, val, fontsize=8.3, color=BLACK, fontweight=fw)
    ax.plot([0.10, 0.90], [0.500, 0.500], color=BLACK, linewidth=1.2)

    ax.text(0.10, 0.455, "1.2 Auditoria DFT e Limite Físico de Degenerescência", fontsize=12.0, fontweight="bold", color=BLACK)
    b1 = textwrap.fill(
        "• Modelo Local (F1 = 80,19 %): Super-Ensemble tabular multi-família (XGBoost Original + XGBoost GKA1 + "
        "XGBoost GKA1/8 Campeãs + HistGradientBoosting + ExtraTrees), executado inteiramente em CPU.", 84
    )
    b2 = textwrap.fill(
        "• Modelo Cluster (F1 = 80,26 %): Fusão tardia (0,80 × Super-Ensemble + 0,20 × CGCNN Tripla: standard, "
        "mag e mag_pool) utilizando embeddings Out-of-Fold treinados em GPU na Carbono.", 84
    )
    ax.text(0.10, 0.425, b1, fontsize=9.4, color=BLACK, va="top", linespacing=1.4)
    ax.text(0.10, 0.355, b2, fontsize=9.4, color=BLACK, va="top", linespacing=1.4)

    # Caixa estilo Exercício / Significado Físico do PDF modelo
    ax.add_patch(FancyBboxPatch((0.10, 0.115), 0.80, 0.165, boxstyle="round,pad=0.008", facecolor=GRAY_BOX, edgecolor=BLACK, linewidth=0.9))
    ax.add_patch(FancyBboxPatch((0.10, 0.252), 0.80, 0.028, boxstyle="round,pad=0.004", facecolor=GRAY_HEADER, edgecolor=BLACK, linewidth=0.8))
    ax.text(0.115, 0.261, "Significado Físico: Por que o teto global fica próximo de ~80 %?", fontsize=8.8, color="white", fontweight="bold")
    nota = textwrap.fill(
        "Em 36 % dos materiais (773 casos), a diferença de energia DFT entre FM e trial-AFM é |ΔEf| < 2 meV/átomo, "
        "da mesma ordem do critério numérico EDIFF = 10⁻⁵ eV do VASP. Quando avaliado apenas na região bem definida "
        "(|ΔEf| ≥ 2 meV/átomo), o modelo atinge 80,84 % de F1 e 0,8913 de ROC-AUC.", 84
    )
    ax.text(0.115, 0.232, nota, fontsize=9.0, color=BLACK, va="top", linespacing=1.38)

    pdf.savefig(fig)
    plt.close(fig)


def draw_chapter2(pdf):
    fig, ax = setup_a4_page()
    add_header_footer(ax, 2)

    ax.text(0.50, 0.875, "Chapter 2", fontsize=16, fontweight="bold", color=BLACK, ha="center")
    ax.text(0.50, 0.832, "Interpretabilidade Física via\nTreeSHAP Out-of-Fold", fontsize=18, fontweight="bold", color=BLACK, ha="center", va="center", linespacing=1.25)

    ax.text(0.10, 0.765, "2.1 Ranking Global e Beeswarm dos 2.153 Materiais", fontsize=12.0, fontweight="bold", color=BLACK)
    txt = textwrap.fill(
        "Os valores SHAP foram computados estritamente nas amostras de validação (Out-of-Fold) ao longo dos 50 folds "
        "do XGBoost + GKA1 + 8 Campeãs (F1 = 80,23 %, AUC = 0,8805). Valores SHAP negativos (< 0) favorecem FM (0), "
        "enquanto valores positivos (> 0) favorecem AFM (1).", 86
    )
    ax.text(0.10, 0.735, txt, fontsize=9.4, color=BLACK, va="top", linespacing=1.4)

    img_ax = fig.add_axes([0.08, 0.205, 0.84, 0.45])
    img_ax.imshow(mpimg.imread(FIG1_PATH))
    img_ax.axis("off")

    cap = textwrap.fill(
        "Figure 2.1: (a) Importância média |SHAP| OOF das 20 variáveis dominantes e frequência de seleção nos 50 folds. "
        "(b) Distribuição Beeswarm para os 2.153 materiais (azul = valor baixo, vermelho = valor alto).", 90
    )
    ax.text(0.10, 0.185, cap, fontsize=8.6, color=GRAY_TEXT, va="top", linespacing=1.35)

    pdf.savefig(fig)
    plt.close(fig)


def draw_features_pages(pdf, df_top20):
    per_page = 4
    total_pages = (len(df_top20) + per_page - 1) // per_page
    for p_idx in range(total_pages):
        page_num = 3 + p_idx
        start = p_idx * per_page
        end = min(start + per_page, len(df_top20))
        chunk = df_top20.iloc[start:end]

        fig, ax = setup_a4_page()
        add_header_footer(ax, page_num)

        if p_idx == 0:
            ax.text(0.50, 0.878, "Chapter 3", fontsize=15.5, fontweight="bold", color=BLACK, ha="center")
            ax.text(0.50, 0.845, "Dicionário Físico das 20 Features Dominantes", fontsize=16.0, fontweight="bold", color=BLACK, ha="center")
            ax.text(0.10, 0.812, f"3.{p_idx+1} Variáveis Dominantes — Ranks #{start+1} a #{end}", fontsize=11.5, fontweight="bold", color=BLACK)
            y_top = 0.790
            card_h = 0.165
            gap = 0.015
        else:
            ax.text(0.10, 0.895, f"3.{p_idx+1} Variáveis Dominantes — Ranks #{start+1} a #{end}", fontsize=11.5, fontweight="bold", color=BLACK)
            y_top = 0.872
            card_h = 0.175
            gap = 0.016

        for local_i, (_, row) in enumerate(chunk.iterrows()):
            y1 = y_top - local_i * (card_h + gap)
            y0 = y1 - card_h
            feat = row["feature"]
            rank = int(row["rank"])
            freq = int(row["freq_50_folds"])
            shap_m = float(row["mean_abs_shap_oof"])
            rho = float(row["spearman_val_vs_shap"])
            dir_curta = "→ AFM (+)" if rho > 0.05 else ("→ FM (-)" if rho < -0.05 else "Mista")

            # Caixa clean estilo apostila: fundo branco/cinza leve, cabeçalho cinza escuro
            ax.add_patch(FancyBboxPatch((0.10, y0), 0.80, card_h, boxstyle="round,pad=0.005", facecolor="white", edgecolor=BLACK, linewidth=0.8))
            ax.add_patch(FancyBboxPatch((0.10, y1 - 0.028), 0.80, 0.028, boxstyle="round,pad=0.003", facecolor=GRAY_HEADER, edgecolor=BLACK, linewidth=0.7))

            ax.text(0.112, y1 - 0.018, f"#{rank}  {feat}", fontsize=8.6, color="white", fontweight="bold")
            stats_txt = f"{freq}/50 folds  |  |SHAP|={shap_m:.3f}  |  ρ={rho:+.2f} ({dir_curta})"
            ax.text(0.888, y1 - 0.018, stats_txt, fontsize=7.0, color="white", ha="right")

            o_que, por_que = EXPLICACOES_TOP20[feat]
            t_def = textwrap.fill(f"Definição Física: {o_que}", 90)
            t_mec = textwrap.fill(f"Mecanismo FM vs. AFM: {por_que}", 90)

            ax.text(0.112, y1 - 0.039, t_def, fontsize=8.1, color=BLACK, va="top", linespacing=1.28)
            ax.text(0.112, y1 - 0.088, t_mec, fontsize=8.1, color=GRAY_TEXT, va="top", linespacing=1.28)

        if p_idx == total_pages - 1:
            ax.add_patch(FancyBboxPatch((0.10, 0.068), 0.80, 0.052, boxstyle="round,pad=0.005", facecolor=GRAY_BOX, edgecolor=BLACK, linewidth=0.7))
            nota_m = textwrap.fill(
                "Nota sobre Multipolos Elétricos (#21 e #22): Densidade_Quad_Mag (#21, 39/50, |SHAP|=0,080, ρ=+0,872 → AFM) "
                "e Anisotropia_Relativa_Quad (#22, 36/50, |SHAP|=0,080, ρ=-0,716 → FM) completam a transição física.", 92
            )
            ax.text(0.112, 0.112, nota_m, fontsize=7.8, color=BLACK, va="top", linespacing=1.25)

        pdf.savefig(fig)
        plt.close(fig)


def draw_chapter4(pdf):
    fig, ax = setup_a4_page()
    add_header_footer(ax, 8)

    ax.text(0.50, 0.875, "Chapter 4", fontsize=16, fontweight="bold", color=BLACK, ha="center")
    ax.text(0.50, 0.835, "Curvas de Dependência Física e\nGuia de Execução", fontsize=17.5, fontweight="bold", color=BLACK, ha="center", va="center", linespacing=1.25)

    ax.text(0.10, 0.772, "4.1 Regras de Goodenough–Kanamori–Anderson Aprendidas", fontsize=11.5, fontweight="bold", color=BLACK)
    img_ax = fig.add_axes([0.08, 0.315, 0.84, 0.435])
    img_ax.imshow(mpimg.imread(FIG2_PATH))
    img_ax.axis("off")

    cap = textwrap.fill(
        "Figure 4.1: Curvas de dependência SHAP OOF confirmando a regra de 90°–100° (FM) vs. < 85° (AFM), "
        "o crescimento monotônico com S_Hund (d⁵ → AFM) e a transição covalente-iônica em Δχ_MX.", 90
    )
    ax.text(0.10, 0.300, cap, fontsize=8.5, color=GRAY_TEXT, va="top", linespacing=1.32)

    ax.text(0.10, 0.240, "4.2 Comandos de Execução (PC Local e Cluster Carbono)", fontsize=11.5, fontweight="bold", color=BLACK)
    ax.add_patch(FancyBboxPatch((0.10, 0.080), 0.80, 0.140, boxstyle="round,pad=0.008", facecolor=GRAY_BOX, edgecolor=BLACK, linewidth=0.8))
    cmds = (
        "1) PC Local (CPU — F1 = 80,19 %, AUC = 0,8849):\n"
        "   cd C:\\Users\\yurim\\Downloads\\ML\\fm-afm-ml-2d\n"
        "   python models\\modelo_local_super_ensemble_F1_80.19.py\n\n"
        "2) Cluster Carbono (Super-Ensemble + CGCNN Tripla — F1 = 80,26 %, AUC = 0,8858):\n"
        "   conda activate cgcnn && cd /home/m.yuri/fm-afm-ml-2d/src/gnn\n"
        "   python ../../models/modelo_cluster_fusao_cgcnn_F1_80.26.py"
    )
    ax.text(0.115, 0.205, cmds, fontsize=8.0, family="monospace", color=BLACK, va="top", linespacing=1.32)

    pdf.savefig(fig)
    plt.close(fig)


def main():
    df = pd.read_csv(SHAP_CSV, sep=";")
    df_top20 = df.head(20).copy()
    with PdfPages(OUT_PDF) as pdf:
        draw_cover(pdf)
        draw_contents(pdf)
        draw_chapter1(pdf)
        draw_chapter2(pdf)
        draw_features_pages(pdf, df_top20)
        draw_chapter4(pdf)
    print(f"Livro didático clean gerado em: {OUT_PDF}")


if __name__ == "__main__":
    main()
