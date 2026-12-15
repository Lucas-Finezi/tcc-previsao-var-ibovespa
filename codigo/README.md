# Código do estudo

Os scripts rodam em sequência e cada um grava suas saídas em `dados/` ou `resultados/`.

| Script | O que faz | Tempo aproximado |
|---|---|---|
| `01_dados.py` | Baixa o Ibovespa do Yahoo Finance, trata os dados e calcula retornos | segundos |
| `02_analise_exploratoria.py` | Estatísticas descritivas, testes ADF, KPSS, Jarque-Bera, Ljung-Box e ARCH-LM, gráficos da série | segundos |
| `03_previsoes.py` | Previsões fora da amostra de retorno, volatilidade e VaR para todos os modelos | 4 minutos |
| `04_avaliacao.py` | Métricas de erro, Diebold-Mariano, backtests de Kupiec e Christoffersen, semáforo de Basileia e gráficos comparativos | segundos |

Módulos auxiliares: `ml.py`, com os modelos de machine learning; `modelos.py`, com os nomes dos modelos; e `graficos.py`, com o estilo dos gráficos.

Parâmetros como período, divisão treino e teste, níveis de VaR e janelas ficam em `config.py`. O desenho atual usa treino de 2010 a 2019 e teste de 2020 a 2025.

## Como rodar

Rode uma etapa de cada vez. Rodar duas etapas ao mesmo tempo faz os modelos disputarem o processador e deixa tudo muito mais lento.

```bash
pip install -r requirements.txt
```

```bash
python 01_dados.py && python 02_analise_exploratoria.py && python 03_previsoes.py && python 04_avaliacao.py
```

O arquivo bruto do Yahoo Finance fica salvo em `dados/brutos/` e é reaproveitado, para que os resultados sejam reprodutíveis. Para baixar de novo, rode `python 01_dados.py --baixar`.
