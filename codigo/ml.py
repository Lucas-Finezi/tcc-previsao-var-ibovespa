"""Funções de machine learning usadas na etapa 3.

Reúne os atributos derivados do Ibovespa, os modelos, as grades de hiperparâmetros e o
esquema de reestimação em janela expansiva.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
import config as cfg

INICIO_VALIDO = 64      # primeiras linhas sem histórico suficiente para as janelas móveis


def ewma_var(r, lam=cfg.LAMBDA_EWMA):
    """Variância EWMA do RiskMetrics. O valor na posição t usa só retornos até t-1."""
    s2 = np.empty(len(r))
    s2[0] = r[:30].var()
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return s2


def atributos_base(d):
    """16 atributos derivados do próprio Ibovespa, todos defasados em 1 dia."""
    ret, pk = d["retorno"], d["var_parkinson"]
    X = pd.DataFrame(index=d.index)
    for L in range(1, 6):
        X[f"ret_lag{L}"] = ret.shift(L)
    X["abs_ret_lag1"] = ret.abs().shift(1)
    X["ret2_lag1"] = (ret ** 2).shift(1)
    for w in (5, 21):
        X[f"media_ret_{w}d"] = ret.rolling(w).mean().shift(1)
    for w in (5, 21, 63):
        X[f"desvio_ret_{w}d"] = ret.rolling(w).std().shift(1)
    X["parkinson_lag1"] = pk.shift(1)
    X["parkinson_media_5d"] = pk.rolling(5).mean().shift(1)
    X["parkinson_media_22d"] = pk.rolling(22).mean().shift(1)
    X["ewma_var"] = ewma_var(ret.to_numpy())
    return X


CANDIDATOS = {
    "rf": (RandomForestRegressor(n_estimators=300, random_state=cfg.SEMENTE, n_jobs=-1),
           {"max_depth": [3, 5, 8], "min_samples_leaf": [20, 50], "max_features": [0.5, 1.0]}),
    "xgb": (XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=cfg.SEMENTE, n_jobs=-1, verbosity=0),
            {"max_depth": [2, 3, 4], "learning_rate": [0.01, 0.05], "n_estimators": [200, 500]}),
}


def rodar_ml(Xdf, r, i0, inicios, sufixo=""):
    """Ajusta hiperparâmetros no treino e gera previsões fora da amostra em janela expansiva.

    - Retorno: alvo r_t.
    - Variância: alvo r_t², cuja esperança condicional é a variância condicional.
    - VaR: média prevista mais desvio previsto vezes o quantil da normal. O Gradient
      Boosting quantílico prevê o VaR diretamente.
    Devolve as previsões, os hiperparâmetros escolhidos, a importância dos atributos e o
    número de previsões de variância que precisaram do piso.
    """
    import time
    t0 = time.time()
    X = Xdf.to_numpy()
    n = len(r)
    y_ret, y_var = r, r ** 2
    iv = INICIO_VALIDO
    cv = TimeSeriesSplit(n_splits=5)
    z = {a: stats.norm.ppf(a) for a in cfg.NIVEIS_VAR}

    melhores, hiper = {}, []
    for alvo, y in (("retorno", y_ret), ("variancia", y_var)):
        for k, (modelo, grade) in CANDIDATOS.items():
            gs = GridSearchCV(modelo, grade, cv=cv, scoring="neg_mean_squared_error", n_jobs=1)
            gs.fit(X[iv:i0], y[iv:i0])
            melhores[(alvo, k)] = gs.best_estimator_
            hiper.append({"Alvo": alvo, "Modelo": k + sufixo, "Hiperparâmetros": json.dumps(gs.best_params_),
                          "MSE validação": -gs.best_score_})
            print(f"  ajuste de hiperparâmetros {alvo}/{k}{sufixo}: {time.time() - t0:.0f} s", flush=True)

    # Piso de segurança para a variância prevista: 1% da média de r² no treino
    piso_var = 0.01 * y_var[:i0].mean()
    out = pd.DataFrame(index=Xdf.index[i0:])
    for k in CANDIDATOS:
        out[f"mu_{k}{sufixo}"] = np.nan
        out[f"sigma2_{k}{sufixo}"] = np.nan
    for a in cfg.NIVEIS_VAR:
        out[f"VaR{int(round((1 - a) * 100))}_qgb{sufixo}"] = np.nan

    importancias, n_piso = {}, {}
    for b, s in enumerate(inicios):
        e = min(s + cfg.REESTIMAR_A_CADA, n)
        Xa, Xp = X[iv:s], X[s:e]
        for k in CANDIDATOS:
            m_ret = clone(melhores[("retorno", k)]).fit(Xa, y_ret[iv:s])
            m_var = clone(melhores[("variancia", k)]).fit(Xa, y_var[iv:s])
            out.iloc[s - i0:e - i0, out.columns.get_loc(f"mu_{k}{sufixo}")] = m_ret.predict(Xp)
            prev_var = m_var.predict(Xp)
            n_piso[k + sufixo] = n_piso.get(k + sufixo, 0) + int((prev_var < piso_var).sum())
            out.iloc[s - i0:e - i0, out.columns.get_loc(f"sigma2_{k}{sufixo}")] = np.maximum(prev_var, piso_var)
            if b == len(inicios) - 1:
                importancias[k + sufixo] = m_var.feature_importances_
        for a in cfg.NIVEIS_VAR:
            qgb = HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=300, learning_rate=0.05,
                                                max_depth=3, min_samples_leaf=50, random_state=cfg.SEMENTE)
            qgb.fit(Xa, y_ret[iv:s])
            out.iloc[s - i0:e - i0, out.columns.get_loc(f"VaR{int(round((1 - a) * 100))}_qgb{sufixo}")] = qgb.predict(Xp)
        if (b + 1) % 12 == 0 or b == len(inicios) - 1:
            print(f"  reestimação {b + 1}/{len(inicios)}{sufixo}: {time.time() - t0:.0f} s", flush=True)

    for k in CANDIDATOS:
        for a in cfg.NIVEIS_VAR:
            nv = int(round((1 - a) * 100))
            out[f"VaR{nv}_{k}{sufixo}"] = out[f"mu_{k}{sufixo}"] + np.sqrt(out[f"sigma2_{k}{sufixo}"]) * z[a]

    imp = pd.DataFrame(importancias, index=Xdf.columns)
    return out, pd.DataFrame(hiper), imp, n_piso
