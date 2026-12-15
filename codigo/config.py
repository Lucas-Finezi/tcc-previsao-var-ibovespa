"""Parâmetros gerais do estudo. Altere aqui para refazer a análise com outro período."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS_BRUTOS = RAIZ / "dados" / "brutos"
DADOS_TRATADOS = RAIZ / "dados" / "tratados"
TABELAS = RAIZ / "resultados" / "tabelas"
FIGURAS = RAIZ / "resultados" / "figuras"
for p in (DADOS_BRUTOS, DADOS_TRATADOS, TABELAS, FIGURAS):
    p.mkdir(parents=True, exist_ok=True)

TICKER = "^BVSP"              # Ibovespa no Yahoo Finance
INICIO = "2010-01-01"
FIM = "2026-01-01"            # o yfinance não inclui a data final, então a série vai até 30/12/2025
INICIO_TESTE = "2020-01-01"   # treino: 2010-2019; teste fora da amostra: 2020-2025, inclui a crise da covid

NIVEIS_VAR = [0.05, 0.01]     # VaR de 95% e de 99%, horizonte de 1 dia
JANELA_HISTORICA = 252        # cerca de um ano de pregões, para VaR histórico e paramétrico
JANELA_VOL_HIST = 21          # cerca de um mês de pregões, para a volatilidade histórica
LAMBDA_EWMA = 0.94            # RiskMetrics (J.P. Morgan, 1996)
REESTIMAR_A_CADA = 21         # os modelos são reestimados a cada 21 pregões, em janela expansiva
SEMENTE = 42

# Rótulos de período usados em títulos e tabelas
ANO_INICIO = int(INICIO[:4])
ANO_FIM = int(FIM[:4]) - 1
ANO_TESTE = int(INICIO_TESTE[:4])
PERIODO_TOTAL = f"{ANO_INICIO} a {ANO_FIM}"
PERIODO_TREINO = f"{ANO_INICIO} a {ANO_TESTE - 1}"
PERIODO_TESTE = f"{ANO_TESTE} a {ANO_FIM}"
