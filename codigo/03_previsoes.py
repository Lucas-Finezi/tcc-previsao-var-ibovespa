"""Etapa 3: previsões fora da amostra de retorno, volatilidade e VaR.

Desenho do experimento:
- Treino e teste definidos em config.py (2010 a 2019 e 2020 a 2025).
- Previsão de 1 dia à frente, usando só informação disponível até o dia anterior.
- Janela expansiva: a cada 21 pregões todos os modelos são reestimados com todos os
  dados até aquele ponto. Entre reestimações, os parâmetros ficam fixos e os modelos
  são atualizados com as novas observações.
- O VaR é o quantil da distribuição prevista do retorno. Uma violação ocorre quando
  o retorno observado fica abaixo do VaR.
"""
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
import config as cfg
import ml

warnings.filterwarnings("ignore")
np.random.seed(cfg.SEMENTE)
t_ini = time.time()

d = pd.read_csv(cfg.DADOS_TRATADOS / "ibov_tratado.csv", index_col=0, parse_dates=True)
r = d["retorno"].to_numpy()
datas = d.index
n = len(r)
i0 = int(np.argmax(datas >= pd.Timestamp(cfg.INICIO_TESTE)))
inicios = list(range(i0, n, cfg.REESTIMAR_A_CADA))
idx_teste = np.arange(i0, n)
z = {a: stats.norm.ppf(a) for a in cfg.NIVEIS_VAR}
out = pd.DataFrame(index=datas[i0:])
out["retorno"] = r[i0:]
out["retorno_quadrado"] = r[i0:] ** 2
out["var_parkinson"] = d["var_parkinson"].to_numpy()[i0:]
print(f"Treino: {i0} dias; teste: {n - i0} dias; reestimações: {len(inicios)}")

# ---------------------------------------------------------------------------
# 1. Referências simples: retorno zero, média histórica, VaR histórico, normal e EWMA
# ---------------------------------------------------------------------------
rs = pd.Series(r)
out["mu_ingenuo"] = 0.0
out["mu_media"] = rs.expanding().mean().shift(1).to_numpy()[i0:]
out["sigma2_hist"] = (rs.rolling(cfg.JANELA_VOL_HIST).std().shift(1) ** 2).to_numpy()[i0:]

s2 = ml.ewma_var(r)
out["sigma2_ewma"] = s2[i0:]

jan = rs.rolling(cfg.JANELA_HISTORICA)
media_jan = jan.mean().shift(1).to_numpy()[i0:]
desv_jan = jan.std().shift(1).to_numpy()[i0:]
for a in cfg.NIVEIS_VAR:
    nv = int(round((1 - a) * 100))
    out[f"VaR{nv}_hs"] = jan.quantile(a).shift(1).to_numpy()[i0:]
    out[f"VaR{nv}_normal"] = media_jan + desv_jan * z[a]
    out[f"VaR{nv}_ewma"] = np.sqrt(out["sigma2_ewma"]) * z[a]

# ---------------------------------------------------------------------------
# 2. ARIMA: escolha da ordem pelo AIC na amostra de treino
# ---------------------------------------------------------------------------
aic = []
for p in range(4):
    for q in range(4):
        try:
            res = ARIMA(r[:i0], order=(p, 0, q), trend="c").fit()
            aic.append({"p": p, "q": q, "AIC": res.aic, "BIC": res.bic})
        except Exception:
            pass
aic = pd.DataFrame(aic).sort_values("AIC")
aic.to_csv(cfg.TABELAS / "selecao_arima_aic.csv", index=False)
ordem = (int(aic.iloc[0]["p"]), 0, int(aic.iloc[0]["q"]))
print("Ordem ARIMA escolhida pelo AIC:", ordem)

GARCH = {
    "garch_n": dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),
    "garch_t": dict(vol="GARCH", p=1, o=0, q=1, dist="t"),
    "gjr_t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
}
for k in ["mu_arima"] + [f"sigma2_{g}" for g in GARCH] + [f"VaR{int(round((1-a)*100))}_{g}" for g in GARCH for a in cfg.NIVEIS_VAR]:
    out[k] = np.nan

parametros_treino = {}
for b, s in enumerate(inicios):
    e = min(s + cfg.REESTIMAR_A_CADA, n)
    fit_arima = ARIMA(r[:s], order=ordem, trend="c").fit()
    filtrado = fit_arima.apply(r[:e])
    mu = np.asarray(filtrado.fittedvalues)          # previsão 1 passo à frente de cada dia
    eps = r[:e] - mu
    out.iloc[s - i0:e - i0, out.columns.get_loc("mu_arima")] = mu[s:e]
    if b == 0:
        parametros_treino["ARIMA"] = pd.DataFrame({"coef": fit_arima.params, "erro_padrao": fit_arima.bse,
                                                    "p_valor": fit_arima.pvalues},
                                                   index=fit_arima.model.param_names)
    for g, spec in GARCH.items():
        am = arch_model(eps, mean="Zero", **spec)
        fit = am.fit(last_obs=s, disp="off")
        prev = fit.forecast(start=s - 1, horizon=1, reindex=False).variance.to_numpy()[: e - s, 0]
        out.iloc[s - i0:e - i0, out.columns.get_loc(f"sigma2_{g}")] = prev
        for a in cfg.NIVEIS_VAR:
            if spec["dist"] == "t":
                q = fit.model.distribution.ppf(a, fit.params[["nu"]].to_numpy())
            else:
                q = z[a]
            nv = int(round((1 - a) * 100))
            out.iloc[s - i0:e - i0, out.columns.get_loc(f"VaR{nv}_{g}")] = mu[s:e] + np.sqrt(prev) * q
        if b == 0:
            parametros_treino[g] = pd.DataFrame({"coef": fit.params, "erro_padrao": fit.std_err, "p_valor": fit.pvalues})
print(f"Modelos estatísticos concluídos em {time.time() - t_ini:.0f} s")

with pd.ExcelWriter(cfg.TABELAS / "parametros_modelos_estatisticos.xlsx") as w:
    for k, v in parametros_treino.items():
        v.to_excel(w, sheet_name=k)
pd.concat(parametros_treino, names=["Modelo", "Parâmetro"]).to_csv(cfg.TABELAS / "parametros_modelos_estatisticos.csv")

# ---------------------------------------------------------------------------
# 3. Machine learning (funções em ml.py)
# ---------------------------------------------------------------------------
Xdf = ml.atributos_base(d)
prev_ml, hiper, imp, n_piso = ml.rodar_ml(Xdf, r, i0, inicios)
out = out.join(prev_ml)
hiper.to_csv(cfg.TABELAS / "hiperparametros_ml.csv", index=False)
imp.sort_values("rf", ascending=False).to_csv(cfg.TABELAS / "importancia_atributos_volatilidade.csv")
print("Previsões de variância abaixo do piso (substituídas pelo piso):", n_piso)

out.index.name = "data"
out.to_csv(cfg.TABELAS / "previsoes_fora_da_amostra.csv")
print(f"Concluído em {time.time() - t_ini:.0f} s. Colunas com valores ausentes:",
      out.columns[out.isna().any()].tolist())
