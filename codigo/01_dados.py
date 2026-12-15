"""Etapa 1: download e tratamento da série do Ibovespa.

Saídas:
- dados/brutos/ibov_yahoo.csv: dados como vieram do Yahoo Finance.
- dados/tratados/ibov_tratado.csv: preços, retornos e medidas de variância diária.
- resultados/tabelas/tratamento_dados.csv: registro de cada passo do tratamento.
"""
import sys
import numpy as np
import pandas as pd
import config as cfg

ARQ_BRUTO = cfg.DADOS_BRUTOS / "ibov_yahoo.csv"


def baixar(forcar=False):
    """Baixa a série do Yahoo Finance. Se o arquivo bruto já existir, reaproveita-o,
    para que a análise seja reprodutível mesmo que o Yahoo revise os dados."""
    if ARQ_BRUTO.exists() and not forcar:
        return pd.read_csv(ARQ_BRUTO, index_col=0, parse_dates=True)
    import yfinance as yf
    d = yf.download(cfg.TICKER, start=cfg.INICIO, end=cfg.FIM, progress=False, auto_adjust=False)
    d.columns = d.columns.get_level_values(0)
    d.to_csv(ARQ_BRUTO)
    return d


def tratar(d):
    log = []
    log.append(("Observações baixadas", len(d)))
    d = d[["Open", "High", "Low", "Close", "Volume"]].copy()
    d = d[~d.index.duplicated()].sort_index()
    log.append(("Após remover datas duplicadas", len(d)))
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    log.append(("Após remover dias sem preço", len(d)))
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    log.append(("Após remover preços não positivos", len(d)))
    # Linha repetida em dia sem pregão: volume zero e fechamento igual ao do dia anterior.
    # Ocorre em 29/12/2017, último dia útil do ano, em que a B3 não abre.
    sem_pregao = (d["Volume"] == 0) & (d["Close"] == d["Close"].shift(1))
    log.append(("Dias sem pregão removidos (" + ", ".join(d.index[sem_pregao].strftime("%d/%m/%Y")) + ")",
                int(sem_pregao.sum())))
    d = d[~sem_pregao]
    log.append(("Dias com volume zero mantidos, pois os preços são válidos", int((d["Volume"] == 0).sum())))

    # Retorno logarítmico em %: r_t = 100 * ln(P_t / P_{t-1})
    d["retorno"] = 100 * np.log(d["Close"]).diff()
    d["retorno_quadrado"] = d["retorno"] ** 2
    # Variância de Parkinson (1980) em %², estimada pela amplitude máxima-mínima do dia
    d["var_parkinson"] = (100 * np.log(d["High"] / d["Low"])) ** 2 / (4 * np.log(2))
    d = d.dropna(subset=["retorno"])
    log.append(("Retornos diários na amostra final", len(d)))
    return d, pd.DataFrame(log, columns=["Etapa", "Quantidade"])


if __name__ == "__main__":
    bruto = baixar(forcar="--baixar" in sys.argv)
    tratado, log = tratar(bruto)
    tratado.to_csv(cfg.DADOS_TRATADOS / "ibov_tratado.csv")
    log.to_csv(cfg.TABELAS / "tratamento_dados.csv", index=False)
    print(log.to_string(index=False))
    print(f"Período: {tratado.index[0].date()} a {tratado.index[-1].date()}")
