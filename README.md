# Sistema de Predição de Vendas

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.148-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-EB5B00)
![SHAP](https://img.shields.io/badge/SHAP-0.54-FF0051)
![Testes](https://img.shields.io/badge/testes-55%20aprovados-brightgreen)

Aplicação web para **previsão de vendas diárias por loja** com **AutoML** (FLAML sobre LightGBM e XGBoost) e **explicabilidade** (SHAP). O usuário envia o histórico de vendas num CSV padronizado, treina os modelos pela interface, recebe a previsão dos próximos 7 dias de cada loja com a explicação de cada dia e, semana a semana, informa as vendas reais para avaliar a previsão e gerar a seguinte.

O repositório também contém os **experimentos científicos do Trabalho de Graduação (TCC)**, feitos sobre a base pública [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) com horizonte de 7 dias (H7), e a **revisão pedida pela banca**.

---

## Sumário

- [Funcionalidades](#funcionalidades)
- [Tecnologias](#tecnologias)
- [Arquitetura](#arquitetura)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Instalação](#instalação)
- [Como executar a aplicação](#como-executar-a-aplicação)
- [Formato dos dados (template CSV)](#formato-dos-dados-template-csv)
- [API](#api)
- [Testes](#testes)
- [Experimentos científicos (TCC)](#experimentos-científicos-tcc)
- [Reproduzir os experimentos](#reproduzir-os-experimentos)
- [Limitações conhecidas](#limitações-conhecidas)
- [Documentação complementar](#documentação-complementar)
- [Autor](#autor)

---

## Funcionalidades

- **Upload e validação do histórico** em CSV, com relatório de erros e avisos (colunas, tipos, datas, duplicatas, frequência diária, tamanho mínimo).
- **Treinamento AutoML multi-horizonte (H1–H7)** com FLAML, escolhendo entre LightGBM e XGBoost por validação temporal; o treino roda em segundo plano e o status é acompanhado pela interface.
- **Dashboard** com as métricas do teste externo (RMSE, MAE, R²) por horizonte.
- **Previsão semanal por loja**: os próximos 7 dias em gráfico e tabela, com total da semana. Cada previsão é registrada de forma imutável.
- **Dias de fechamento habitual**: o calendário de funcionamento de cada loja é inferido do histórico; dias em que a loja costuma fechar (ex.: domingos) são previstos como 0 e marcados como **"Fechado (habitual)"**.
- **Explicação SHAP de cada dia previsto**, mostrando quanto cada atributo (lags, médias móveis, promoção, dia da semana etc.) puxou a previsão para cima ou para baixo.
- **Atualização do histórico**: o usuário envia as vendas reais da semana, a aplicação avalia a previsão anterior e gera a da semana seguinte **sem retreinar**.
- **Template e guia de dados** disponíveis na própria tela de entrada.

---

## Tecnologias

| Camada | Tecnologias |
|---|---|
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic |
| **Machine learning** | FLAML (AutoML), LightGBM, XGBoost, scikit-learn, SHAP, pandas, NumPy |
| **Séries temporais (referências)** | statsmodels, pmdarima (ARIMA/SARIMAX) |
| **Frontend** | React 19, TypeScript, Vite, Material UI, Recharts, Axios, React Router |
| **Testes** | unittest (compatível com pytest), FastAPI TestClient |
| **Documentação** | Markdown, PlantUML |

As versões exatas estão em [`requirements.txt`](requirements.txt) e [`frontend/package.json`](frontend/package.json).

---

## Arquitetura

O frontend (SPA React) conversa com a API FastAPI; no desenvolvimento, o Vite repassa as chamadas `/api/*` para `http://127.0.0.1:8000`. Cada upload gera uma **execução** com identificador próprio, e todos os artefatos dela (dados, modelo, métricas, previsões registradas, avaliações) ficam em `backend/execucoes/<id>/`.

```
┌──────────────────────┐   HTTP /api/*   ┌───────────────────────────────────────┐
│ Frontend React+Vite  │ ──────────────▶ │ API FastAPI                           │
│ Entrada · Treino ·   │                 │  routers/  → services/                │
│ Dashboard · Previsões│ ◀────────────── │  validação · atributos · AutoML ·     │
│ · Histórico          │      JSON       │  previsão · SHAP · histórico          │
└──────────────────────┘                 └──────────────────┬────────────────────┘
                                                            │
                                               backend/execucoes/<id>/
                                       (CSV, modelo .joblib, métricas, previsões)
```

Diagramas UML (fonte PlantUML em [`documentacao/diagramas/`](documentacao/diagramas/)):

| Diagrama | Imagem |
|---|---|
| Casos de uso | [`casos_de_uso.png`](documentacao/figuras/casos_de_uso.png) |
| Componentes do backend | [`componentes_backend.png`](documentacao/figuras/componentes_backend.png) |
| Implantação | [`implantacao.png`](documentacao/figuras/implantacao.png) |
| Atividades do treinamento | [`atividades_treino.png`](documentacao/figuras/atividades_treino.png) |
| Sequência upload → previsão → SHAP | [`sequencia_upload_previsao_shap.png`](documentacao/figuras/sequencia_upload_previsao_shap.png) |

<p align="center">
  <img src="documentacao/figuras/componentes_backend.png" alt="Diagrama de componentes do backend" width="720">
</p>

---

## Estrutura do repositório

```
sistema-predicao-vendas/
├── backend/
│   ├── app/
│   │   ├── main.py              # aplicação FastAPI e registro das rotas
│   │   ├── routers/             # endpoints (datasets, treinamentos, previsões, histórico, execuções…)
│   │   ├── services/            # regras de negócio: validação, atributos, AutoML, previsão, SHAP, calendário
│   │   └── ml/                  # scripts offline do primeiro protótipo (horizonte único H7)
│   └── execucoes/               # execuções criadas pela aplicação (fora do git)
├── frontend/
│   └── src/
│       ├── pages/               # Entrada, Treinamento, Dashboard, Previsões, Histórico
│       ├── components/          # previsão semanal, treino, guia do template, atualização do histórico…
│       ├── services/api.ts      # cliente HTTP da API
│       └── theme/               # tema Material UI (modo escuro)
├── dados/
│   ├── scripts/                 # preparação dos dados e experimentos H7
│   │   └── revisao_banca/       # scripts da revisão da banca
│   ├── documentacao/            # dicionário do template
│   ├── brutos/                  # dados originais da Rossmann (fora do git)
│   └── processados/             # dados tratados e resultados pesados (fora do git)
├── documentacao/
│   ├── api_endpoints.md         # referência da API
│   ├── diagramas/               # fontes PlantUML
│   ├── figuras/                 # diagramas renderizados e figuras do TCC
│   └── experimentos/            # resumos e resultados versionados dos experimentos
├── tests/                       # testes automatizados
├── requirements.txt             # dependências Python (versões fixadas)
├── requirements-dev.txt         # dependências de desenvolvimento (pytest)
└── pytest.ini
```

---

## Instalação

**Pré-requisitos**
- Python 3.12
- Node.js 20 ou mais recente (testado com 22.20)
- Cerca de 8 GB de RAM para os experimentos completos; a aplicação sozinha usa bem menos.

```bash
git clone https://github.com/Pablohdantas/sistema-predicao-vendas.git
cd sistema-predicao-vendas

# Backend
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt          # versões fixadas
.venv/bin/pip install -r requirements-dev.txt      # opcional: pytest

# Frontend
(cd frontend && npm install)
```

> No Windows, troque `.venv/bin/` por `.venv\Scripts\`.

---

## Como executar a aplicação

Rode os dois processos a partir da raiz do repositório, em terminais separados.

```bash
# 1) API — porta 8000 (documentação interativa em http://127.0.0.1:8000/docs)
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 2) Frontend — porta 5173 (o Vite repassa /api/* para a API)
cd frontend && npm run dev
```

Abra **http://localhost:5173** e siga o fluxo:

1. **Entrada** — envie o CSV no formato do template. O guia aparece na própria tela.
2. **Treinamento** — rode o AutoML multi-horizonte (H1–H7). O padrão é 3 tentativas e 30 s por algoritmo.
3. **Dashboard** — confira as métricas do teste externo por horizonte.
4. **Previsões** — escolha a loja, veja a previsão dos próximos 7 dias e a explicação SHAP de cada dia.
5. **Histórico** — envie as vendas reais da semana para avaliar a previsão e gerar a da semana seguinte, sem retreinar.

**Base de exemplo.** Para testar com dados reais pequenos, gere um recorte da Rossmann (lojas 1–4) depois da [preparação dos dados](#1-preparação-dos-dados):

```bash
.venv/bin/python dados/scripts/gerar_amostra_piloto_rossmann.py   # -> dados/processados/amostra_piloto_rossmann.csv
```

**Build de produção do frontend**

```bash
cd frontend && npm run build    # saída em frontend/dist/
npm run lint                    # verificação ESLint
```

---

## Formato dos dados (template CSV)

Cada linha representa **uma loja em um dia em que ela operou** (dias de loja fechada não são enviados). Dicionário completo em [`dados/documentacao/dicionario_template.md`](dados/documentacao/dicionario_template.md).

| Coluna | Tipo | Obrigatória | Descrição |
|---|---|:---:|---|
| `loja_id` | identificador | ✅ | Identificador da loja |
| `data` | data `AAAA-MM-DD` | ✅ | Data do registro |
| `vendas` | número ≥ 0 | ✅ | Variável-alvo: vendas do dia |
| `promocao` | 0/1 | | Havia promoção no dia |
| `promocao_continua` | 0/1 | | A loja já aderiu à promoção contínua na data |
| `mes_renovacao_promocao` | 0/1 | | Mês de início de nova rodada da promoção contínua |
| `feriado` | 0/1 | | Feriado oficial |
| `feriado_escolar` | 0/1 | | Feriado escolar |
| `distancia_concorrente` | número | | Distância ao concorrente mais próximo (m); pode ficar vazio |
| `tipo_loja` | texto | | Tipo/formato da loja |
| `sortimento` | texto | | Nível de sortimento |

**Regras de aceitação:** frequência diária; no mínimo 1.000 linhas e 180 dias distintos; sem duplicatas de (`loja_id`, `data`); `vendas` não negativa; colunas binárias só com 0 ou 1. Colunas fora do template são ignoradas e lojas com menos de 56 dias de histórico geram aviso.

Exemplo:

```csv
loja_id,data,vendas,promocao,feriado,feriado_escolar,tipo_loja,sortimento
1,2015-07-27,6102,1,0,1,c,a
1,2015-07-28,5011,1,0,1,c,a
```

---

## API

Documentação interativa (Swagger) em `http://127.0.0.1:8000/docs` com a API no ar. Referência completa, com exemplos de requisição e resposta, em [`documentacao/api_endpoints.md`](documentacao/api_endpoints.md).

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/` | Mensagem de status do serviço |
| `GET` | `/health` | Verificação de saúde |
| `POST` | `/datasets/upload` | Envia e valida o CSV; cria uma execução |
| `GET` | `/execucoes/` | Lista as execuções |
| `POST` | `/treinamentos-semanais/{execucao_id}` | Inicia o treino multi-horizonte (assíncrono, 202) |
| `GET` | `/treinamentos-semanais/{execucao_id}` | Status e métricas do treino |
| `GET` | `/previsoes/execucoes/{execucao_id}/lojas` | Lojas disponíveis para previsão |
| `POST` | `/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal` | Previsão dos próximos 7 dias |
| `POST` | `/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal/explicacao/{dia}` | Explicação SHAP de um dia |
| `POST` | `/historico/execucoes/{execucao_id}/atualizar` | Envia vendas reais, avalia e gera a próxima previsão |
| `GET` | `/historico/execucoes/{execucao_id}/avaliacoes` | Avaliações semanais registradas |

As rotas legadas do primeiro protótipo (horizonte único H7) continuam disponíveis e estão descritas no mesmo documento.

**Desempenho medido** (5 lojas, 3.844 registros, máquina com 16 núcleos): treino multi-horizonte completo em **~9 s**; previsão semanal em **~21 ms** e explicação SHAP em **~24 ms** (medianas).

---

## Testes

```bash
# Testes rápidos (validador, rotas, fechamento habitual)
.venv/bin/python -m unittest discover -s tests -v

# Inclui o fluxo completo upload → treino → previsão → SHAP
RODAR_TESTES_LENTOS=1 .venv/bin/python -m unittest discover -s tests -v

# Com pytest instalado (requirements-dev.txt)
pytest
RODAR_TESTES_LENTOS=1 pytest -m lento
```

| Arquivo | O que cobre |
|---|---|
| `tests/test_validador.py` | Validação do template e do CSV (colunas, tipos, datas, duplicatas, frequência, BOM…) |
| `tests/test_rotas.py` | Rotas da API: upload, listagem, status, conflitos de treino, erros 404/422 |
| `tests/test_fechamento_habitual.py` | Inferência do calendário de funcionamento e previsão 0 em dias fechados |
| `tests/test_fluxo_e2e.py` | Fluxo ponta a ponta com treino real (teste lento) |

Os testes usam dados sintéticos e um diretório temporário, sem tocar em `backend/execucoes/`. **Situação atual: 55 testes aprovados.**

---

## Experimentos científicos (TCC)

### Protocolo

- **Base:** Rossmann Store Sales (1.115 lojas).
- **Tarefa:** prever as vendas do 7º dia à frente (H7) a partir de cada origem diária.
- **Corte temporal:** treino até 2015-01-23; teste externo de 23/01/2015 a 24/07/2015 (183 origens).
- **Validação:** 4 dobras temporais expansivas de 28 dias.
- **Amostra de comparação:** 63 lojas estratificadas, com **9.682 pares** de previsão (as referências estatísticas são ajustadas loja a loja); o teste com todas as lojas tem 169.494 pares.
- **Atributos:** lags (7, 14, 21, 28 dias), médias móveis, calendário (dia da semana, dia do mês, semana do ano), indicadores comerciais da data-alvo e características da loja.

### Hipóteses

- **H1 — desempenho:** o modelo AutoML reduz o RMSE em pelo menos 10% em relação ao ARIMA, com diferença significativa no teste de Diebold-Mariano.
- **H2 — explicabilidade:** os rankings de importância SHAP são estáveis (Spearman ≥ 0,8) e concordam com a importância por permutação (Spearman ≥ 0,7).

### Resultados principais (teste, 63 lojas)

| Modelo / referência | RMSE | MAE | R² |
|---|---:|---:|---:|
| XGBoost original (FLAML, 6 configurações) | 938,2 | 666,5 | 0,921 |
| **LightGBM final** (busca com 50 configurações) — **modelo adotado** | **954,6** | 679,5 | 0,918 |
| XGBoost sem os indicadores comerciais (ablação) | 1.056,8 | 769,0 | 0,900 |
| SARIMAX + promoção (m=7, D=1) | 1.374,5 | 944,0 | 0,831 |
| ARIMA sazonal (m=7, D=1) | 1.542,9 | 1.140,3 | 0,787 |
| Ingênuo sazonal t-14 | 2.103,4 | 1.314,3 | 0,604 |
| Ingênuo sazonal t-7 | 3.135,7 | 2.284,2 | 0,120 |

- **H1 atendida:** o RMSE do LightGBM final é 30,5% menor que o do SARIMAX com promoção, e o do XGBoost sem indicadores é 31,5% menor que o do ARIMA sazonal. Os 21 testes de Diebold-Mariano (3 modelos × 7 referências, correção HLN + Holm) rejeitam H0 com α = 0,05.
- **H2 atendida:** estabilidade SHAP com Spearman médio de 0,996 entre subamostras disjuntas e 0,995 entre 10 retreinamentos; concordância com a permutação de 0,764.
- **Atributos mais importantes (SHAP):** `promocao`, `lag_14`, `media_movel_28`, `lag_28`, `lag_7`, `dia_mes`, `lag_21`, `dia_semana`, `semana_ano`, `media_movel_7`.
- **Aplicação (5 lojas, H1–H7):** RMSE agregado de 1.082 contra 2.719 do ingênuo sazonal (redução de 60%), com significância em todos os horizontes.

<p align="center">
  <img src="documentacao/figuras/figura10_importancias_shap_h7_lightgbm.png" alt="Importâncias SHAP do LightGBM final (H7)" width="640">
</p>

Detalhes, tabelas completas e decisões metodológicas:
- [`documentacao/experimentos/marco_cientifico_h7_2026-10-24.md`](documentacao/experimentos/marco_cientifico_h7_2026-10-24.md) — experimento original
- [`documentacao/experimentos/RESUMO_REVISAO_BANCA.md`](documentacao/experimentos/RESUMO_REVISAO_BANCA.md) — revisão da banca (ablação, busca corrigida, ARIMA/SARIMAX corrigidos, Diebold-Mariano, SHAP, testes)
- [`documentacao/experimentos/RESUMO_APP.md`](documentacao/experimentos/RESUMO_APP.md) — avaliação da aplicação, tempos e correções

---

## Reproduzir os experimentos

**Dados.** Baixe `train.csv` e `store.csv` da competição Kaggle [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales/data) e coloque-os em `dados/brutos/`. Os dados e os resultados pesados ficam fora do git (ver `.gitignore`); os resumos pequenos estão versionados em `documentacao/experimentos/`.

Rode todos os comandos na raiz do repositório, nesta ordem. Os tempos foram medidos numa máquina com 16 núcleos e 7 GB de RAM.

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

# Avaliação da aplicação (pipeline operacional, 5 lojas), análise da ablação e figura SHAP
.venv/bin/python -u $S/avaliar_aplicacao.py
.venv/bin/python $S/analisar_ablacao_validacao.py
.venv/bin/python $S/gerar_figura10_shap_lightgbm.py
```

Os scripts de ARIMA aceitam `--max-lojas 2` para um piloto rápido, gravado em `revisao_banca/_piloto/`.

---

## Limitações conhecidas

- Um treino por vez em cada processo da API.
- No máximo 5.000 registros no pipeline multi-horizonte da aplicação.
- Armazenamento local em disco (`backend/execucoes/<id>/`), sem banco de dados nem autenticação.
- O modelo da aplicação usa só informação conhecida na origem da previsão (sem indicadores comerciais futuros); por isso seus números não se comparam diretamente com o RMSE do experimento H7.
- Os resultados científicos se restringem à base Rossmann e ao protocolo temporal descrito.

---

## Documentação complementar

| Documento | Conteúdo |
|---|---|
| [`documentacao/api_endpoints.md`](documentacao/api_endpoints.md) | Referência completa da API |
| [`documentacao/diagramas/`](documentacao/diagramas/) | Diagramas UML em PlantUML |
| [`documentacao/figuras/`](documentacao/figuras/) | Diagramas renderizados e figuras do TCC |
| [`dados/documentacao/dicionario_template.md`](dados/documentacao/dicionario_template.md) | Dicionário de dados do template CSV |
| [`documentacao/experimentos/`](documentacao/experimentos/) | Resumos e resultados versionados dos experimentos |

---

## Autor

**Pablo Henrique Dantas de Sá** — Trabalho de Graduação.
GitHub: [@Pablohdantas](https://github.com/Pablohdantas)
