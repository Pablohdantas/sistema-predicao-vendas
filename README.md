# Sistema de Predição de Vendas

Aplicação web para previsão de vendas diárias por loja com AutoML e explicabilidade. O backend é FastAPI com FLAML, LightGBM, XGBoost e SHAP; o frontend é React com Vite. O repositório também contém os experimentos científicos do TCC, feitos sobre a base Rossmann com horizonte H7, e a revisão pedida pela banca.

- Documentação da API: [`documentacao/api_endpoints.md`](documentacao/api_endpoints.md)
- Diagramas PlantUML: [`documentacao/diagramas/`](documentacao/diagramas/)
- Resultados da revisão da banca: [`documentacao/experimentos/RESUMO_REVISAO_BANCA.md`](documentacao/experimentos/RESUMO_REVISAO_BANCA.md) e [`documentacao/experimentos/RESUMO_APP.md`](documentacao/experimentos/RESUMO_APP.md)

## Requisitos

- Python 3.12 e Node.js 20 ou mais recente (testado com 22.20).
- Cerca de 8 GB de RAM para os experimentos completos. A aplicação sozinha usa bem menos.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt          # versões fixadas
.venv/bin/pip install -r requirements-dev.txt      # opcional: pytest
(cd frontend && npm install)
```

## Subir a aplicação

Rode os dois processos a partir da raiz do repositório.

```bash
# 1) API (porta 8000; documentação interativa em http://127.0.0.1:8000/docs)
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 2) Frontend (porta 5173; o Vite repassa /api/* para http://127.0.0.1:8000)
cd frontend && npm run dev
```

Abra http://localhost:5173. O fluxo é este:
1. **Entrada:** enviar o CSV no template (`loja_id`, `data`, `vendas` + colunas opcionais). O guia do template aparece na própria tela.
2. **Treinamento:** AutoML multi-horizonte (H1–H7). O padrão é 3 tentativas e 30 s por algoritmo.
3. **Dashboard:** métricas do teste externo por horizonte.
4. **Previsões:** previsão dos próximos 7 dias por loja e explicação SHAP de cada dia.
5. **Histórico:** enviar as vendas reais da semana para avaliar a previsão e gerar a da semana seguinte, sem retreinar.

**Limitações da versão atual**
- Um treino por processo.
- No máximo 5.000 registros no pipeline multi-horizonte.
- Armazenamento local em `backend/execucoes/<id>/`.
- Para uma base de teste pequena: `.venv/bin/python dados/scripts/gerar_amostra_piloto_rossmann.py`, que gera as lojas 1–4 em `dados/processados/amostra_piloto_rossmann.csv`. Requer a etapa 1 abaixo.

## Testes

```bash
.venv/bin/python -m unittest discover -s tests -v                          # rápidos (validador e rotas)
RODAR_TESTES_LENTOS=1 .venv/bin/python -m unittest discover -s tests -v    # + fluxo upload→treino→previsão→SHAP
# com pytest instalado: pytest  |  RODAR_TESTES_LENTOS=1 pytest -m lento
```

Os testes usam dados sintéticos e um diretório temporário, sem tocar em `backend/execucoes/`.

## Reproduzir os experimentos

**Dados.** Coloque `train.csv` e `store.csv` da competição Kaggle "Rossmann Store Sales" em `dados/brutos/`. Os dados e todos os resultados ficam fora do git (`.gitignore`).

Rode todos os comandos na raiz do repositório, nesta ordem. Os tempos indicados foram medidos numa máquina com 16 núcleos e 7 GB de RAM.

### 1. Preparação dos dados

```bash
.venv/bin/python dados/scripts/gerar_template.py          # -> dados/processados/template_rossmann.csv (+ relatorio_qualidade.json)
.venv/bin/python dados/scripts/eda_completa.py            # EDA + amostra fixa de 63 lojas -> dados/processados/amostra_arima.csv
.venv/bin/python dados/scripts/engenharia_atributos.py    # -> dados/processados/atributos_h7.csv
.venv/bin/python dados/scripts/preparar_treinamento.py    # -> dados/processados/treinamento/{X,y,metadata}_*
.venv/bin/python dados/scripts/validacao_temporal.py      # -> treinamento/indices_validacao_temporal.npz
```

### 2. Experimento científico original (H7, corte em 2015-01-23)

```bash
.venv/bin/python -u dados/scripts/executar_automl_rossmann_h7_flaml.py --modo executar --tentativas 6 --tempo-algoritmo 900 --threads 2
.venv/bin/python dados/scripts/verificar_resultado_flaml_h7.py
.venv/bin/python -u dados/scripts/comparar_arima_h7_cientifico.py --modo executar
.venv/bin/python -u dados/scripts/comparar_sarimax_h7_cientifico_auto.py --modo executar
.venv/bin/python -u sarimax_h7_com_promocao.py --modo executar
.venv/bin/python dados/scripts/comparar_ingenuo_h7_cientifico.py
.venv/bin/python dados/scripts/teste_diebold_mariano_h7.py
.venv/bin/python -u dados/scripts/avaliar_shap_global_h7.py
.venv/bin/python resumo_experimento_cientifico_tg.py       # resumo impresso
```

Saída em `dados/processados/experimentos/{cientifico_h7_flaml,baselines_h7,shap_global_h7}/`.

### 3. Revisão da banca (não altera a etapa 2)

Saída em `dados/processados/experimentos/revisao_banca/`. Cada script recusa sobrescrever uma pasta que já tenha resultados; use `--retomar` para continuar.

```bash
S=dados/scripts/revisao_banca; E=dados/processados/experimentos
# Itens 1-2: reprodução, ablação e busca corrigida (50 configurações x LightGBM/XGBoost/RF; ~50 min cada busca)
.venv/bin/python -u $S/executar_h7_revisao.py --variante config_original --atributos completos
.venv/bin/python -u $S/executar_h7_revisao.py --variante config_original --atributos sem_indicadores
.venv/bin/python -u $S/executar_h7_revisao.py --variante busca --atributos sem_indicadores --tentativas 50 --threads 8
.venv/bin/python -u $S/executar_h7_revisao.py --variante busca --atributos completos --tentativas 50 --threads 8
.venv/bin/python $S/reajustar_melhor_algoritmo.py --busca $E/revisao_banca/h7_busca_completos --algoritmo xgboost
# Item 3: ARIMA/SARIMAX corrigidos (63 lojas; 1-5 min cada)
.venv/bin/python -u $S/comparar_arima_h7_revisao.py --variante dias_abertos
.venv/bin/python -u $S/comparar_arima_h7_revisao.py --variante sazonal_m7
.venv/bin/python -u $S/comparar_arima_h7_revisao.py --variante sazonal_m7_promocao
# Item 4: ingênuos e Diebold-Mariano (3 modelos x 7 referências, HLN + Holm)
.venv/bin/python $S/persistir_ingenuos_h7.py
.venv/bin/python $S/diebold_mariano_revisao.py
# Item 5: SHAP H2 (subamostras disjuntas + 10 retreinamentos)
.venv/bin/python -u $S/avaliar_shap_h2_revisao.py --modelo $E/revisao_banca/h7_busca_completos --nome lightgbm_final
.venv/bin/python -u $S/avaliar_shap_h2_revisao.py --modelo $E/cientifico_h7_flaml --nome xgboost_original
# Avaliação da aplicação (pipeline operacional, 5 lojas) e análise da ablação
.venv/bin/python -u $S/avaliar_aplicacao.py
.venv/bin/python $S/analisar_ablacao_validacao.py
```

Os scripts de ARIMA aceitam `--max-lojas 2` para um piloto rápido, que é gravado em `revisao_banca/_piloto/`.

## Estrutura

```
backend/app/        API FastAPI (main.py, routers/, services/, ml/ = scripts offline do protótipo)
backend/execucoes/  execuções criadas pela aplicação (fora do git)
frontend/           SPA React + Vite
dados/scripts/      preparação, experimentos H7 e revisao_banca/
dados/brutos/, dados/processados/   dados e resultados (fora do git)
documentacao/       API, diagramas e resumos dos experimentos
tests/              testes automatizados (unittest; compatíveis com pytest)
```
