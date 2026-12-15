"""Etapa 4: avaliação das previsões e backtesting do VaR.

- Retorno: RMSE, MAE, acerto de direção, R² fora da amostra (Campbell; Thompson, 2008)
  e teste de Diebold-Mariano (1995) contra o modelo ingênuo.
- Volatilidade: RMSE, MAE e QLIKE (Patton, 2011) contra duas medidas da variância
  realizada (retorno ao quadrado e Parkinson). Diebold-Mariano contra o ARIMA-GARCH(1,1) t.
- VaR: violações, teste de cobertura incondicional de Kupiec (1995), testes de
  independência e de cobertura condicional de Christoffersen (1998), perda quantílica
  e zona do semáforo de Basileia (BCBS, 1996) nos últimos 250 dias.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy
import config as cfg
from modelos import MODELOS_RETORNO, MODELOS_VOL, MODELOS_VAR, FAMILIA
from graficos import plt, salvar, eixo_anos, CORES, TINTA, TINTA_2

o = pd.read_csv(cfg.TABELAS / "previsoes_fora_da_amostra.csv", index_col=0, parse_dates=True)
r = o["retorno"].to_numpy()
T = len(r)


def diebold_mariano(perda1, perda2):
    """H0: os dois modelos têm a mesma acurácia. Estatística negativa: modelo 1 melhor.
    Variância de longo prazo de Newey-West e correção de Harvey, Leybourne e Newbold (1997)."""
    dlt = np.asarray(perda1) - np.asarray(perda2)
    n = len(dlt)
    L = int(np.floor(n ** (1 / 3)))
    dc = dlt - dlt.mean()
    lrv = dc @ dc / n
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (dc[k:] @ dc[:-k]) / n
    est = dlt.mean() / np.sqrt(lrv / n) * np.sqrt((n - 1) / n)
    return est, 2 * stats.t.sf(abs(est), df=n - 1)


# ---------------------------------------------------------------------------
# Retornos
# ---------------------------------------------------------------------------
linhas = []
erro_ing = (r - o["mu_ingenuo"]) ** 2
erro_media = (r - o["mu_media"]) ** 2
for k, nome in MODELOS_RETORNO.items():
    mu = o[f"mu_{k}"].to_numpy()
    e2 = (r - mu) ** 2
    dm, p = diebold_mariano(e2, erro_ing) if k != "ingenuo" else (np.nan, np.nan)
    linhas.append({
        "Modelo": nome, "Família": FAMILIA[k],
        "RMSE": np.sqrt(e2.mean()), "MAE": np.abs(r - mu).mean(),
        "Acerto de direção (%)": np.nan if k == "ingenuo" else 100 * np.mean(np.sign(mu) == np.sign(r)),
        "R² fora da amostra vs. média (%)": 100 * (1 - e2.sum() / erro_media.sum()),
        "DM vs. ingênuo": dm, "p-valor DM": p,
    })
tab_ret = pd.DataFrame(linhas)

# ---------------------------------------------------------------------------
# Volatilidade
# ---------------------------------------------------------------------------
linhas = []
proxies = {"r²": o["retorno_quadrado"].to_numpy(), "Parkinson": o["var_parkinson"].to_numpy()}
qlike = lambda prox, h: np.log(h) + prox / h
ref = o["sigma2_garch_t"].to_numpy()
for k, nome in MODELOS_VOL.items():
    h = o[f"sigma2_{k}"].to_numpy()
    lin = {"Modelo": nome, "Família": FAMILIA[k], "Variância média prevista": h.mean()}
    for pn, prox in proxies.items():
        lin[f"RMSE ({pn})"] = np.sqrt(np.mean((prox - h) ** 2))
        lin[f"MAE ({pn})"] = np.mean(np.abs(prox - h))
        lin[f"QLIKE ({pn})"] = np.mean(qlike(prox, h))
    if k != "garch_t":
        lin["DM QLIKE vs. GARCH-t"], lin["p-valor DM"] = diebold_mariano(qlike(proxies["r²"], h), qlike(proxies["r²"], ref))
    linhas.append(lin)
tab_vol = pd.DataFrame(linhas)
tab_vol.loc[:, "Variância realizada média (r²)"] = proxies["r²"].mean()

# ---------------------------------------------------------------------------
# VaR
# ---------------------------------------------------------------------------
def kupiec(viol, a):
    n1 = viol.sum(); n = len(viol); n0 = n - n1; pi = n1 / n
    lr = -2 * (xlogy(n0, 1 - a) + xlogy(n1, a) - xlogy(n0, 1 - pi) - xlogy(n1, pi))
    return lr, stats.chi2.sf(lr, 1)


def christoffersen(viol):
    v = viol.astype(int)
    a, b = v[:-1], v[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    p01 = n01 / (n00 + n01) if n00 + n01 else 0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    l0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    l1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr = -2 * (l0 - l1)
    return lr, stats.chi2.sf(lr, 1)


def zona_basileia(n_viol_250):
    return "Verde" if n_viol_250 <= 4 else ("Amarela" if n_viol_250 <= 9 else "Vermelha")


linhas = []
for a in cfg.NIVEIS_VAR:
    nv = int(round((1 - a) * 100))
    for k, nome in MODELOS_VAR.items():
        var = o[f"VaR{nv}_{k}"].to_numpy()
        viol = r < var
        lr_uc, p_uc = kupiec(viol, a)
        lr_ind, p_ind = christoffersen(viol)
        lr_cc = lr_uc + lr_ind
        p_cc = stats.chi2.sf(lr_cc, 2)
        perda_q = np.mean((a - viol) * (r - var))
        lin = {"Nível": f"{nv}%", "Modelo": nome, "Família": FAMILIA[k],
               "VaR médio (%)": var.mean(), "Violações": int(viol.sum()), "Esperadas": a * T,
               "Taxa de violação (%)": 100 * viol.mean(),
               "Kupiec LR": lr_uc, "p-valor Kupiec": p_uc,
               "Christoffersen ind. LR": lr_ind, "p-valor independência": p_ind,
               "Cobertura condicional LR": lr_cc, "p-valor cobertura condicional": p_cc,
               "Perda quantílica": perda_q,
               "Aprovado (5%)": "Sim" if (p_uc > 0.05 and p_cc > 0.05) else "Não"}
        if nv == 99:
            lin["Violações nos últimos 250 dias"] = int(viol[-250:].sum())
            lin["Zona de Basileia"] = zona_basileia(viol[-250:].sum())
        linhas.append(lin)
tab_var = pd.DataFrame(linhas)
tab_var["Posição pela perda quantílica"] = tab_var.groupby("Nível")["Perda quantílica"].rank().astype(int)

# ---------------------------------------------------------------------------
# Salvar tabelas
# ---------------------------------------------------------------------------
tab_ret.to_csv(cfg.TABELAS / "avaliacao_retornos.csv", index=False)
tab_vol.to_csv(cfg.TABELAS / "avaliacao_volatilidade.csv", index=False)
tab_var.to_csv(cfg.TABELAS / "backtest_var.csv", index=False)
anteriores = {
    "Tratamento dos dados": "tratamento_dados.csv",
    "Estatísticas descritivas": "estatisticas_descritivas.csv",
    "Estacionariedade": "testes_estacionariedade.csv",
    "Autocorrelação e ARCH": "testes_autocorrelacao_arch.csv",
    "Seleção ARIMA": "selecao_arima_aic.csv",
    "Parâmetros estatísticos": "parametros_modelos_estatisticos.csv",
    "Hiperparâmetros ML": "hiperparametros_ml.csv",
    "Importância atributos": "importancia_atributos_volatilidade.csv",
}
with pd.ExcelWriter(cfg.TABELAS / "tabelas_resultados.xlsx") as w:
    for aba, arq in anteriores.items():
        idx = arq in ("estatisticas_descritivas.csv", "importancia_atributos_volatilidade.csv")
        pd.read_csv(cfg.TABELAS / arq, index_col=0 if idx else None).to_excel(w, sheet_name=aba, index=idx)
    tab_ret.to_excel(w, sheet_name="Previsão de retornos", index=False)
    tab_vol.to_excel(w, sheet_name="Previsão de volatilidade", index=False)
    tab_var.to_excel(w, sheet_name="Backtest do VaR", index=False)

pd.set_option("display.width", 250)
print(tab_ret.round(4).to_string(index=False)); print()
print(tab_vol.round(4).to_string(index=False)); print()
print(tab_var.drop(columns=["Família"]).round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
datas = o.index
COR_FAMILIA = {"Estatístico": CORES[0], "Machine learning": CORES[1]}

# Volatilidade prevista: uma linha para cada família de modelos. À esquerda, o teste
# inteiro com o eixo limitado a 4%; à direita, o choque de 2020 com a escala completa.
import matplotlib.dates as mdates
fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), sharey="col", gridspec_kw={"width_ratios": [2.3, 1]})
zoom = (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-06-30"))
for linha, (grupo, titulo) in enumerate(zip([["ewma", "garch_t"], ["rf", "xgb"]], ["Modelos estatísticos", "Machine learning"])):
    for col, ax in enumerate(axs[linha]):
        sel = slice(None) if col == 0 else slice(*zoom)
        ax.plot(datas[sel] if col == 0 else o.loc[sel].index, np.sqrt(o["var_parkinson"].loc[sel] if col else o["var_parkinson"]),
                color="#b9b8b3", lw=0.7 if col == 0 else 1.0, label="Volatilidade realizada (Parkinson)")
        for i, k in enumerate(grupo):
            serie = np.sqrt(o[f"sigma2_{k}"]) if col == 0 else np.sqrt(o[f"sigma2_{k}"].loc[sel])
            ax.plot(serie.index, serie, color=CORES[i], lw=1.2 if col == 0 else 1.6, label=MODELOS_VOL[k])
        if col == 0:
            ax.set_ylabel("Volatilidade diária (%)")
            ax.set_ylim(0, 4)
            ax.set_title(f"{titulo}: 2020 a 2025 (eixo limitado a 4%)", fontsize=10)
            ax.legend(ncol=3, fontsize=8, loc="upper right")
            ax.axvspan(*zoom, color="#e9e6dc", zorder=0)
        else:
            ax.set_ylim(0, 14)
            ax.set_title(f"{titulo}: fev. a jun. de 2020", fontsize=10)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
            ax.tick_params(axis="x", labelsize=8)
eixo_anos(axs[1][0])
axs[0][0].tick_params(labelbottom=False)
axs[0][1].tick_params(labelbottom=False)
fig.suptitle(f"Volatilidade diária prevista e realizada, {cfg.PERIODO_TESTE}", fontweight="bold")
fig.tight_layout()
salvar(fig, cfg.FIGURAS / "06_volatilidade_prevista.png")

# Painéis de VaR
PAINEL = ["hs", "ewma", "gjr_t", "rf", "xgb", "qgb"]
for a in cfg.NIVEIS_VAR:
    nv = int(round((1 - a) * 100))
    fig, axs = plt.subplots(3, 2, figsize=(10, 8.5), sharex=True, sharey=True)
    for ax, k in zip(axs.flat, PAINEL):
        var = o[f"VaR{nv}_{k}"]
        viol = o["retorno"] < var
        ax.plot(datas, o["retorno"], color="#b9b8b3", lw=0.6, label="Retorno observado")
        ax.plot(datas, var, color=COR_FAMILIA[FAMILIA[k]], lw=1.2, label=f"VaR {nv}%")
        ax.scatter(datas[viol], o["retorno"][viol], s=14, color=TINTA, marker="x", lw=1, label="Violação", zorder=3)
        ax.set_title(f"{MODELOS_VAR[k]}: {viol.sum()} violações", fontsize=10)
        eixo_anos(ax)
    axs[0, 0].legend(fontsize=7, loc="lower left")
    for ax in axs[:, 0]:
        ax.set_ylabel("Retorno (%)")
    fig.suptitle(f"VaR de {nv}% de 1 dia e violações no período de teste "
                 f"(esperado: {a * T:.1f} violações)".replace(".", ","), fontweight="bold", y=1.0)
    fig.tight_layout()
    salvar(fig, cfg.FIGURAS / f"{'07' if nv == 95 else '08'}_var{nv}_painel.png")

# Taxa de violação por modelo
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
for ax, a in zip(axs, cfg.NIVEIS_VAR):
    nv = int(round((1 - a) * 100))
    t = tab_var[tab_var["Nível"] == f"{nv}%"].iloc[::-1]
    y = np.arange(len(t))
    ax.barh(y, t["Taxa de violação (%)"], color=[COR_FAMILIA[f] for f in t["Família"]], height=0.6)
    ax.set_xlim(0, max(t["Taxa de violação (%)"].max() * 1.45, 100 * a * 1.6))
    ax.axvline(100 * a, color=TINTA, lw=1, ls="--")
    ax.text(100 * a, len(t) - 0.35, f" esperado: {100 * a:.0f}%", fontsize=8, color=TINTA, va="bottom")
    for yi, v, ok in zip(y, t["Taxa de violação (%)"], t["Aprovado (5%)"]):
        rotulo = f"{v:.1f}%".replace(".", ",") + ("" if ok == "Sim" else " (rejeitado)")
        ax.text(v + 0.02 * ax.get_xlim()[1], yi, rotulo, va="center", fontsize=8, color=TINTA_2,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks(y, t["Modelo"], fontsize=8)
    ax.set_xlabel("Taxa de violação (%)")
    ax.set_title(f"VaR {nv}%", pad=16)
    ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COR_FAMILIA.values()]
fig.legend(handles, list(COR_FAMILIA.keys()), loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.suptitle(f"Taxa de violação do VaR no período de teste, {cfg.PERIODO_TESTE}", fontweight="bold")
fig.tight_layout()
salvar(fig, cfg.FIGURAS / "09_taxa_violacao_var.png")

# Erro quadrático acumulado em relação ao modelo ingênuo
fig, ax = plt.subplots(figsize=(9.5, 3.8))
for i, k in enumerate(["arima", "rf", "xgb"]):
    dif = np.cumsum(erro_ing - (r - o[f"mu_{k}"]) ** 2)
    ax.plot(datas, dif, color=CORES[i], label=MODELOS_RETORNO[k])
ax.axhline(0, color=TINTA_2, lw=0.8)
ax.set_ylabel("Diferença acumulada do erro²")
ax.set_title("Ganho acumulado sobre a previsão ingênua de retorno (acima de zero = melhor)")
ax.legend(ncol=3, fontsize=8)
eixo_anos(ax)
salvar(fig, cfg.FIGURAS / "10_ganho_acumulado_retornos.png")

# Importância dos atributos no Random Forest de volatilidade
imp = pd.read_csv(cfg.TABELAS / "importancia_atributos_volatilidade.csv", index_col=0)["rf"].sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.barh(imp.index, imp.values, color=CORES[1], height=0.6)
ax.set_xlabel("Importância (redução média de impureza)")
ax.set_title("Random Forest: importância dos atributos na volatilidade")
ax.grid(axis="y", visible=False)
salvar(fig, cfg.FIGURAS / "11_importancia_atributos.png")
print("Figuras salvas.")
