# Previsão de retornos, volatilidade e VaR do Ibovespa

Código e dados do Trabalho de Conclusão de Curso **"Previsão de retornos, volatilidade e Value at Risk (VaR) do Ibovespa: comparação entre modelos estatísticos e machine learning"**.

- Autora: Marina Karoline Miranda de Freitas
- Orientador: Prof. Thales Sakamoto
- Curso: Engenharia de Produção, Faculdade ESEG (Escola Superior de Engenharia e Gestão), 2026

## O estudo

Série diária do Ibovespa de 2010 a 2025 (Yahoo Finance, código `^BVSP`). Os modelos são estimados com os dados de 2010 a 2019 e avaliados fora da amostra, um dia à frente, de 2020 a 2025, com reestimação a cada 21 pregões em janela expansiva.

- **Modelos estatísticos:** previsão ingênua, média histórica, ARIMA, volatilidade histórica, simulação histórica, VaR paramétrico normal, EWMA (RiskMetrics), GARCH(1,1) normal e t de Student e GJR-GARCH(1,1) t.
- **Machine learning:** Random Forest, XGBoost e gradient boosting quantílico, com 16 atributos do próprio índice.
- **Avaliação:** RMSE, MAE, R² fora da amostra, QLIKE, Diebold-Mariano, testes de Kupiec e Christoffersen, perda quantílica e semáforo de Basileia.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `codigo/` | Os quatro scripts do estudo e os módulos auxiliares (ver `codigo/README.md`) |
| `dados/brutos/` | Arquivo baixado do Yahoo Finance, guardado para que os resultados possam ser reproduzidos |
| `dados/tratados/` | Série tratada, com retornos e variância de Parkinson |
| `resultados/tabelas/` | Tabelas de resultados (CSV e Excel) e as previsões fora da amostra |
| `resultados/figuras/` | Gráficos usados no trabalho |

## Como reproduzir

Python 3.13. Dentro da pasta `codigo/`:

```bash
pip install -r requirements.txt
```

```bash
python 01_dados.py && python 02_analise_exploratoria.py && python 03_previsoes.py && python 04_avaliacao.py
```

O `01_dados.py` reaproveita o arquivo de `dados/brutos/`. Para baixar a série de novo, use `python 01_dados.py --baixar`; a fonte pode ter revisado os dados desde então.
