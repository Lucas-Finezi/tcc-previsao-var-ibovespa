"""Nomes dos modelos usados nas tabelas e nos gráficos."""

MODELOS_RETORNO = {
    "ingenuo": "Ingênuo (retorno zero)",
    "media": "Média histórica",
    "arima": "ARIMA",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}

MODELOS_VOL = {
    "hist": "Histórica (21 dias)",
    "ewma": "EWMA (RiskMetrics)",
    "garch_n": "ARIMA-GARCH(1,1) normal",
    "garch_t": "ARIMA-GARCH(1,1) t",
    "gjr_t": "ARIMA-GJR-GARCH(1,1) t",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}

MODELOS_VAR = {
    "hs": "Simulação histórica",
    "normal": "Paramétrico normal",
    "ewma": "EWMA (RiskMetrics)",
    "garch_n": "ARIMA-GARCH(1,1) normal",
    "garch_t": "ARIMA-GARCH(1,1) t",
    "gjr_t": "ARIMA-GJR-GARCH(1,1) t",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "qgb": "Gradient Boosting quantílico",
}

FAMILIA = {k: "Estatístico" for k in ["ingenuo", "media", "arima", "hist", "ewma", "garch_n", "garch_t", "gjr_t",
                                       "hs", "normal"]}
FAMILIA.update({k: "Machine learning" for k in ["rf", "xgb", "qgb"]})
