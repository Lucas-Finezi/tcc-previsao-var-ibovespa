"""Etapa 2: análise exploratória e testes de estacionariedade.

Testes aplicados:
- ADF (Dickey; Fuller, 1979): H0 = a série tem raiz unitária (não estacionária).
- KPSS (Kwiatkowski et al., 1992): H0 = a série é estacionária.
- Jarque-Bera (1980): H0 = distribuição normal.
- Ljung-Box (1978): H0 = ausência de autocorrelação até a defasagem k.
- ARCH-LM de Engle (1982): H0 = ausência de heterocedasticidade condicional.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.graphics.tsaplots import plot_acf
import config as cfg
from graficos import plt, salvar, eixo_anos, CORES, TINTA_2

warnings.filterwarnings("ignore")
d = pd.read_csv(cfg.DADOS_TRATADOS / "ibov_tratado.csv", index_col=0, parse_dates=True)
r = d["retorno"]
log_preco = np.log(d["Close"])
treino = r[r.index < cfg.INICIO_TESTE]
teste = r[r.index >= cfg.INICIO_TESTE]


# Estatísticas descritivas
def descrever(x):
    jb = stats.jarque_bera(x)
    return {
        "Observações": len(x), "Média (%)": x.mean(), "Mediana (%)": x.median(),
        "Desvio-padrão (%)": x.std(), "Volatilidade anualizada (%)": x.std() * np.sqrt(252),
        "Mínimo (%)": x.min(), "Máximo (%)": x.max(),
        "Assimetria": stats.skew(x), "Curtose em excesso": stats.kurtosis(x),
        "Jarque-Bera": jb.statistic, "p-valor JB": jb.pvalue,
    }

desc = pd.DataFrame({"Amostra completa": descrever(r), f"Treino {cfg.PERIODO_TREINO}": descrever(treino),
                     f"Teste {cfg.PERIODO_TESTE}": descrever(teste)})
desc.to_csv(cfg.TABELAS / "estatisticas_descritivas.csv")

# Estacionariedade
linhas = []
for nome, serie in [("Log do preço", log_preco), ("Retorno logarítmico", r)]:
    adf = adfuller(serie, autolag="AIC", regression="c")
    kp = kpss(serie, regression="c", nlags="auto")
    linhas.append({"Série": nome, "ADF estatística": adf[0], "ADF p-valor": adf[1],
                   "ADF valor crítico 5%": adf[4]["5%"],
                   "KPSS estatística": kp[0], "KPSS p-valor": kp[1], "KPSS valor crítico 5%": kp[3]["5%"],
                   "Conclusão": "Estacionária" if (adf[1] < 0.05 and kp[1] > 0.05) else "Não estacionária"})
estac = pd.DataFrame(linhas)
estac.to_csv(cfg.TABELAS / "testes_estacionariedade.csv", index=False)

# Autocorrelação e efeito ARCH
lb_r = acorr_ljungbox(r, lags=[5, 10, 20])
lb_r2 = acorr_ljungbox(r ** 2, lags=[5, 10, 20])
dep = []
for k in [5, 10, 20]:
    dep.append({"Defasagens": k,
                "Ljung-Box retornos": lb_r.loc[k, "lb_stat"], "p-valor (retornos)": lb_r.loc[k, "lb_pvalue"],
                "Ljung-Box retornos²": lb_r2.loc[k, "lb_stat"], "p-valor (retornos²)": lb_r2.loc[k, "lb_pvalue"]})
for k in [5, 10]:
    lm, p_lm, _, _ = het_arch(r - r.mean(), nlags=k)
    dep[[5, 10, 20].index(k)].update({"ARCH-LM": lm, "p-valor ARCH-LM": p_lm})
dep = pd.DataFrame(dep)
dep.to_csv(cfg.TABELAS / "testes_autocorrelacao_arch.csv", index=False)

print(desc.round(4).to_string()); print(); print(estac.round(4).to_string()); print(); print(dep.round(4).to_string())

# Figuras
corte = pd.Timestamp(cfg.INICIO_TESTE)

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(d.index, d["Close"] / 1000, color=CORES[0])
ax.axvline(corte, color=TINTA_2, lw=0.8, ls="--")
ax.text(corte, ax.get_ylim()[1], "  início do teste", va="top", fontsize=8, color=TINTA_2)
ax.set_ylabel("Pontos (mil)")
ax.set_title(f"Ibovespa: fechamento diário, {cfg.PERIODO_TOTAL}")
eixo_anos(ax)
salvar(fig, cfg.FIGURAS / "01_preco_ibovespa.png")

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(r.index, r, color=CORES[0], lw=0.6)
ax.axvline(corte, color=TINTA_2, lw=0.8, ls="--")
ax.set_ylabel("Retorno logarítmico (%)")
ax.set_title(f"Ibovespa: retornos diários, {cfg.PERIODO_TOTAL}")
eixo_anos(ax)
salvar(fig, cfg.FIGURAS / "02_retornos_ibovespa.png")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.hist(r, bins=120, density=True, color=CORES[0], alpha=0.85, edgecolor="white", linewidth=0.3, label="Retornos observados")
x = np.linspace(r.min(), r.max(), 400)
ax.plot(x, stats.norm.pdf(x, r.mean(), r.std()), color=CORES[1], lw=1.8, label="Normal com mesma média e desvio")
ax.set_xlim(-8, 8)
ax.set_xlabel("Retorno logarítmico (%)"); ax.set_ylabel("Densidade")
ax.set_title("Distribuição dos retornos diários")
ax.legend(fontsize=8)
salvar(fig, cfg.FIGURAS / "03_histograma_retornos.png")

fig, ax = plt.subplots(figsize=(4.8, 4.4))
(osm, osr), (a, b, _) = stats.probplot((r - r.mean()) / r.std(), dist="norm")
ax.scatter(osm, osr, s=8, color=CORES[0], alpha=0.7, edgecolor="none")
ax.plot(osm, a * osm + b, color=CORES[1], lw=1.5)
ax.set_xlabel("Quantis teóricos da normal"); ax.set_ylabel("Quantis observados (padronizados)")
ax.set_title("Gráfico Q-Q dos retornos")
salvar(fig, cfg.FIGURAS / "04_qqplot_retornos.png")

fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
plot_acf(r, lags=30, ax=axs[0], zero=False, color=CORES[0], vlines_kwargs={"colors": CORES[0]})
axs[0].set_title("FAC dos retornos")
plot_acf(r ** 2, lags=30, ax=axs[1], zero=False, color=CORES[0], vlines_kwargs={"colors": CORES[0]})
axs[1].set_title("FAC dos retornos ao quadrado")
for a_ in axs:
    a_.set_xlabel("Defasagem (dias)")
salvar(fig, cfg.FIGURAS / "05_fac_retornos.png")
