# Revisão da banca, 2ª etapa: avaliação da aplicação, documentação e correções

Gerado em 2026-12-09, a partir do commit `5de20e8` (branch `feature/experimentos-cientificos`).

**Regras seguidas**
- Nenhum resultado original foi alterado: os 433 arquivos conferem com `hashes_resultados_originais.sha256`.
- Nenhum pacote foi instalado e não houve push.

**Onde ficam os arquivos**
- **Resultados pesados:** `dados/processados/experimentos/revisao_banca/app/`, que não é versionado.
- **Cópia versionada dos resultados pequenos:** `documentacao/experimentos/revisao_banca/{app,analise_ablacao_validacao}/`.

---

## 1. Caminhos do `RESUMO_REVISAO_BANCA.md`

Na cópia `documentacao/experimentos/RESUMO_REVISAO_BANCA.md`, as referências agora apontam para `documentacao/experimentos/revisao_banca/`. O texto também deixa claro que modelos, previsões, CSVs pareados, logs e pilotos ficam só em `dados/processados/`, que não é versionado.

---

## 2. Avaliação da aplicação

### 2a. Como foi gerada a Figura 5 (previsões da loja 1 na aplicação)

Existe **uma única execução** em `backend/execucoes/`: `eeebc41dcfce46f3b491a64b85e2521b`, criada em 2026-11-15 às 13:08.

**Dados:**
- Upload de `amostra_piloto_rossmann.csv`, gerado por `dados/scripts/gerar_amostra_piloto_rossmann.py` a partir do template.
- Lojas 1–4, 3.128 registros, de 2013-01-02 a 2015-07-31, 11 colunas.

**Treino** pela aplicação, com os padrões do frontend (3 tentativas, 30 s por algoritmo):
- Vencedor: XGBoost. A configuração escolhida foi o próprio ponto inicial do FLAML: 120 árvores, lr 0,05, profundidade 6.
- Divisão externa: 80/20, corte em 2015-01-23, com 14.492 exemplos de treino e 3.568 de teste.
- RMSE do teste externo: 874,5, indo de 784,5 em H1 a 947,3 em H7.
- Tempo: 10,1 s.

**Previsão da loja 1** (tela "Previsões", componente `frontend/src/components/PrevisaoSemanal.tsx`, com gráfico de linha Recharts, tabela e total):
- Feita pela rota `POST /previsoes/execucoes/{id}/lojas/1/semanal` em 2026-11-15 às 13:14, com origem 2015-07-31, o último dia da base.
- Registro em `previsoes_registradas/loja_1_2015-07-31.json`.

| Data | 01/08 (sáb) | 02/08 (dom) | 03/08 | 04/08 | 05/08 | 06/08 | 07/08 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previsto | 4852,74 | 4663,42 | 5066,74 | 4550,55 | 4534,63 | 4345,23 | 4331,79 | **32.345,10** |

**Atualização do histórico**, feita às 13:37 com `POST /historico/.../atualizar`:
- Registrou a avaliação em `avaliacoes_semanais/loja_1_2015-07-31.json`: MAE 1214,5, RMSE 1876,7, total real 30.542.
- Gerou a previsão seguinte, com origem 2015-08-07 e total de 31.311,36. Se a figura mostrar esse total, ela vem dessa segunda previsão.

**Pontos que o texto do TCC deve deixar claros**
1. **A semana avaliada não é real.** Os "valores reais" de 01–07/08/2015 não existem na Rossmann, que termina em 31/07/2015. São exatamente as vendas reais da loja 1 de 25–31/07/2015 deslocadas 7 dias (4364, 0, 6102, 5011, 4782, 5020, 5263), com a promoção zerada; na semana original houve promoção de 27 a 31/07. É uma demonstração do fluxo, não uma validação.
2. **Previsão em dia fechado.** A aplicação previu 4.663 vendas para o domingo 02/08, mas a loja 1 fecha aos domingos. O template só contém dias abertos e o pipeline gera os 7 dias do calendário, sem saber o calendário de funcionamento. Esse domingo responde pela maior parte do RMSE da semana: 1876,7 com o domingo e 696,0 sem ele.
3. **Modelo da aplicação ≠ modelo do H7.** A aplicação usa um único modelo para H1–H7, com atributos conhecidos na origem e sem variáveis comerciais futuras. É conceitualmente a versão "sem indicadores" da ablação, já com `subsample_freq=1` no LightGBM. Os números da Figura 5 não devem ser comparados diretamente com o RMSE de 938 do H7.

### 2b. Pipeline operacional num recorte da Rossmann (5 lojas)

Script: `dados/scripts/revisao_banca/avaliar_aplicacao.py`. Ele roda o fluxo completo pela **própria API** (TestClient), com o mesmo código da aplicação e as execuções isoladas em `revisao_banca/app/execucoes/`.

**Recorte:** 5 lojas estratificadas por tipo (1 de cada tipo a/b/c/d + 1 extra do tipo a), sorteadas com semente 42 entre as 63 lojas da amostra científica, excluindo as lojas 1–4 do piloto. Total de 3.844 registros, abaixo do limite de 5.000.

| Loja | Tipo | Sortimento | Registros | Venda média | Período |
|---:|---|---|---:|---:|---|
| 339 | a | c | 754 | 5147 | 2013-01-02 → 2015-07-31 |
| 502 | a | a | 774 | 10824 | 2013-01-02 → 2015-07-31 |
| 810 | d | c | 779 | 5930 | 2013-01-02 → 2015-07-31 |
| 1006 | c | c | 780 | 6372 | 2013-01-02 → 2015-07-31 |
| 1081 | b | a | 757 | 5925 | 2013-07-05 → 2015-07-31 |

**Treino** com os padrões do frontend (3 tentativas, 30 s por algoritmo):
- Vencedor: **LightGBM**, com 121 árvores, lr 0,051, profundidade 5, 40 folhas, subsample 0,93 e colsample 0,88.
- Divisão externa: corte em 2015-01-30, com 18.320 exemplos de treino e 4.665 de teste.

**Teste externo por horizonte, com comparação contra o ingênuo sazonal.**
- O ingênuo usa y(t−7), o mesmo dia da semana anterior, que é conhecido na origem para h ≤ 7. Fechamento vale 0, como na base bruta. Nenhum par ficou sem histórico.
- **Diebold-Mariano:**
  - perda quadrática; d_t médio por origem;
  - variância retangular até h−1, correção HLN e distribuição t(n−1);
  - Holm sobre os 7 horizontes;
  - de 176 a 182 origens consecutivas por horizonte.

| Horizonte | Pares | RMSE app | MAE app | RMSE ingênuo | MAE ingênuo | Redução de RMSE | t (HLN) | p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 664 | 969,8 | 735,7 | 2428,0 | 1796,0 | 60,1% | 7,50 | 5,7·10⁻¹² |
| H2 | 659 | 1082,0 | 815,4 | 2743,3 | 1991,2 | 60,6% | 5,99 | 5,5·10⁻⁹ |
| H3 | 661 | 1090,8 | 825,7 | 2881,8 | 2090,9 | 62,1% | 6,60 | 4,4·10⁻¹⁰ |
| H4 | 652 | 1089,5 | 821,0 | 2721,2 | 1995,0 | 60,0% | 6,89 | 1,4·10⁻¹⁰ |
| H5 | 648 | 1112,8 | 845,4 | 2836,7 | 2108,9 | 60,8% | 8,18 | 1,3·10⁻¹³ |
| H6 | 647 | 1107,8 | 860,0 | 2955,2 | 2222,5 | 62,5% | 9,92 | 3,1·10⁻¹⁸ |
| H7 | 734 | 1113,6 | 851,6 | 2459,1 | 1909,1 | 54,7% | 20,26 | 3,1·10⁻⁴⁷ |
| **Agregado** | 4665 | **1082,2** | 822,4 | 2719,3 | 2013,6 | 60,2% | — | — |

R² agregado: 0,817 para a aplicação e −0,154 para o ingênuo.

**Leitura**
- A aplicação supera o ingênuo sazonal em todos os horizontes, com significância depois de Holm.
- O erro cresce pouco com o horizonte: de 970 em H1 a cerca de 1.110 de H5 a H7.
- **Por que H7 tem mais pares:** os exemplos só existem quando a origem é um dia observado (aberto). Em H7, a origem cai no mesmo dia da semana do alvo, que quase sempre também está aberto.
- **Comparação com o H7 científico:** o RMSE da aplicação em H7 (1.114, em 5 lojas) fica perto do XGBoost sem indicadores do H7 científico (1.057, em 63 lojas). A comparação não é direta: as lojas, o corte (30/01 × 23/01) e os atributos são diferentes.

### 2c. Tempos

As medições foram feitas em processo, com FastAPI TestClient, sem rede e sem Uvicorn, numa máquina com 16 núcleos lógicos.

| Etapa (1ª execução, fria) | Tempo |
|---|---:|
| Upload e validação de 3.844 linhas | 0,09 s |
| **Treino multi-horizonte completo** (até status `concluido`) | **9,3 s** (o pipeline registrou 9,24 s) |
| Previsão semanal (carrega o modelo) | 0,03 s |
| Explicação SHAP (cria o TreeExplainer) | 0,08 s |

| Endpoint, 20 repetições | Mediana (ms) | p95 (ms) | Mín–máx (ms) |
|---|---:|---:|---:|
| `GET /health` | 2,1 | 2,7 | 1,8–2,9 |
| `GET /treinamentos-semanais/{id}` (status) | 2,7 | 3,1 | 2,4–3,2 |
| `POST /datasets/upload` (3.844 linhas) | 16,9 | 18,2 | 16,2–25,6 |
| `POST .../lojas/{loja}/semanal` (previsão) | 21,2 | 23,0 | 20,1–23,7 |
| `POST .../semanal/explicacao/{dia}` (SHAP, dia sorteado) | 24,1 | 28,7 | 21,4–34,8 |

Notas sobre a medição:
- A previsão repetida devolve o registro imutável da mesma origem, mas o modelo é executado a cada chamada.
- O explicador SHAP fica em cache depois da primeira chamada.
- Os uploads repetidos foram gravados num diretório temporário, que foi apagado em seguida.

**Arquivos:** `documentacao/experimentos/revisao_banca/app/` (`resumo_avaliacao_app.json`, `metricas_por_horizonte_app.csv`, `tempos_resposta_api.csv`).

---

## 3. Documentação da API

`documentacao/api_endpoints.md`: as 21 rotas, com método, entrada, saída, códigos de resposta e regras de negócio. Foi feita a partir do OpenAPI e conferida com o código.
- **Fluxo usado pelo frontend:** 11 rotas.
- **Rotas legadas do protótipo:** 10, que continuam registradas.
- O OpenAPI só declara os códigos 200, 202 e 422. Os códigos 404, 409 e 500 foram tirados dos `HTTPException` de cada router.

## 4. Diagramas PlantUML

Arquivos em `documentacao/diagramas/`, fiéis aos módulos e rotas reais:

| Arquivo | Conteúdo |
|---|---|
| `casos_de_uso.puml` | 9 casos de uso do gestor (UC1–UC9), com as inclusões (validação, FLAML, teste externo, registro imutável, avaliação semanal) |
| `componentes_backend.puml` | Frontend → proxy → `main.py` → 9 routers → 13 serviços → `template.py`, bibliotecas e o disco em `backend/execucoes/<id>/` |
| `sequencia_upload_previsao_shap.puml` | Upload → validação → gravação → treino em thread → polling → previsão (cache e registro) → SHAP (com checagem de aditividade) |
| `atividades_treino.puml` | Treino multi-horizonte: verificações (404/409), thread, exemplos H1–H7, divisão 80/20, dobras, FLAML LightGBM × XGBoost, modelo de avaliação, modelo operacional e persistência atômica |
| `implantacao.puml` | Navegador → Vite :5173 (proxy /api) → Uvicorn :8000 (um processo) → sistema de arquivos |

**Renderização:** a máquina tem Java e Graphviz, mas não tem PlantUML (nem o `.jar` nem o pacote Python). Como não é permitido instalar pacotes, foram gerados **só os `.puml`**. O servidor online do PlantUML não foi usado, para não enviar o conteúdo para fora. Para gerar os PNGs: `java -jar plantuml.jar -tpng documentacao/diagramas/*.puml`.

## 5. Correção do router duplicado

**Correção:** `backend/app/main.py` importava e registrava `treinamento_semanal_router` duas vezes. Removi o import repetido e o `include_router` repetido.

**Teste de regressão:** `tests/test_rotas.py::test_rotas_nao_duplicadas` falha se o OpenAPI emitir "Duplicate Operation ID". Confirmei que ele falha com o `main.py` antigo e passa com o corrigido. Nesta versão do FastAPI, os routers incluídos não aparecem achatados em `app.routes`; por isso o teste olha o OpenAPI.

**Resultado:** **44/44 testes aprovados** (os 43 anteriores mais o de regressão), inclusive o fluxo completo com `RODAR_TESTES_LENTOS=1`.

## 6. Por que a ablação piora +47–53% na validação e só +10–16% no teste?

Script: `dados/scripts/revisao_banca/analisar_ablacao_validacao.py`. É só análise, sem treino. Usa o XGBoost com a configuração original, com e sem os 5 indicadores.

| Conjunto | Período | Promoção | Feriado escolar | Dezembro | Promo(t) = promo(t−14) | Promo(t) = promo(t−7) | RMSE com indicadores | RMSE sem indicadores | Piora |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validação, dobra 1 | 04–31/10/2014 | 41,7% | **38,0%** | 0% | 58,3% | 38,1% | 794,7 | 1419,3 | +78,6% |
| Validação, dobra 2 | 01–28/11/2014 | **63,6%** | 0,5% | 0% | 57,9% | 36,7% | 932,9 | 1707,7 | +83,1% |
| Validação, dobra 3 | 29/11–26/12/2014 | 45,2% | 13,7% | 95,4% | 54,8% | 41,1% | 1425,0 | 1731,3 | +21,5% |
| Validação, dobra 4 | 27/12/2014–23/01/2015 | 43,9% | 24,5% | 15,2% | **17,4%** | 56,3% | 1400,2 | 1990,0 | +42,1% |
| **Teste (todas as lojas)** | 30/01–31/07/2015 | 44,9% | 16,8% | 0% | **87,5%** | 24,1% | 967,1 | 1103,4 | +14,1% |

**Explicação mais provável**
- **O calendário de promoções.** Na Rossmann, a promoção normalmente alterna semana sim, semana não. Nesse padrão, promo(t) = promo(t−14), e os lags `lag_14` e `lag_28` funcionam como substitutos da promoção quando o indicador é retirado.
  - No período de teste, a alternância é regular: 87,5% de coincidência com t−14.
  - Na validação (outubro de 2014 a janeiro de 2015), o calendário é irregular. Há semanas de promoção seguidas; na loja 1, por exemplo, 29/09–05/10 e 06–12/10, 03–09/11 e 10–16/11, 24–30/11 e 01–07/12, e 05–11/01 e 12–18/01. A coincidência com t−14 cai para 17–58%.
  - Sem o indicador, o modelo perde exatamente a informação que os lags não conseguem repor nesse período.
- **Fatores adicionais por dobra:**
  - a dobra 1 tem 38% de dias de feriado escolar (férias de outono);
  - a dobra 2 tem 64% de dias com promoção.
- **Dobra 3 (dezembro):** tem a menor piora relativa (+21,5%), porque o pico de Natal já é difícil para os dois modelos (RMSE de 1.425 mesmo com os indicadores).

**Ressalvas**
- Com só 4 dobras, a correlação entre a coincidência promo(t)/promo(t−14) e a piora, dentro da validação, é fraca (0,39).
- A evidência forte é o contraste entre validação e teste (17–58% × 87,5%). É uma explicação consistente, não uma prova causal.

**Implicação para o TCC:** a ablação no teste (+10–16%) provavelmente subestima o valor dos indicadores em períodos de calendário promocional irregular.

**Arquivos:** `documentacao/experimentos/revisao_banca/analise_ablacao_validacao/`.

## 7. README

`README.md` na raiz. Antes só existia `frontend/README.md`. O novo arquivo cobre:
- requisitos e instalação;
- como subir a aplicação: Uvicorn :8000 + Vite :5173, com o proxy `/api` (a subida do Uvicorn e as respostas de `/health` e `/docs` foram conferidas);
- o fluxo da interface e as limitações;
- como rodar os testes;
- como reproduzir os experimentos, na ordem: preparação dos dados → experimento original → revisão da banca, com os comandos e o tempo estimado de cada etapa.

---

## Achados que exigem atenção (não alterados)

1. **Previsão em dias fechados:** corrigido depois desta etapa; ver a seção 8.
2. **Figura 5:** a "semana real" usada na demonstração é a semana anterior copiada. Isso precisa ser dito na legenda ou no texto.
3. **Rotas legadas ainda registradas:** 10 rotas do protótipo continuam ativas, e uma delas depende de `backend/modelos/modelo_global.joblib` (o modelo do RMSE de 977,34). Vale avaliar se devem ser removidas ou ao menos marcadas como obsoletas.
4. **Erro 500 em falha interna:** em `atualizacao_historico_service`, um `RuntimeError` ("Não foi possível gerar a próxima previsão...") não é tratado pelo router e vira HTTP 500.

## Arquivos desta etapa

| Arquivo | Situação |
|---|---|
| `dados/scripts/revisao_banca/avaliar_aplicacao.py` | novo |
| `dados/scripts/revisao_banca/analisar_ablacao_validacao.py` | novo |
| `documentacao/api_endpoints.md` | novo |
| `documentacao/diagramas/*.puml` (5) | novos |
| `documentacao/experimentos/RESUMO_APP.md` | novo (também copiado para `dados/processados/experimentos/revisao_banca/app/`) |
| `documentacao/experimentos/revisao_banca/app/*` | novos (3 arquivos) |
| `documentacao/experimentos/revisao_banca/analise_ablacao_validacao/*` | novos (2 arquivos) |
| `documentacao/experimentos/RESUMO_REVISAO_BANCA.md` | caminhos ajustados |
| `backend/app/main.py` | router duplicado removido |
| `tests/test_rotas.py` | teste de regressão |
| `README.md` | novo |

---

## 8. Correção: previsão em dias de fechamento habitual

A aplicação previa vendas para os sete dias do calendário, inclusive dias em que a loja não abre, como os domingos da loja 1 (4.663 vendas previstas para 02/08/2015 na Figura 5). A correção, em `backend/app/services/calendario_funcionamento_service.py`, infere o calendário de cada loja do próprio histórico, sem mudar o template CSV: um dia da semana é **fechado habitualmente** quando a loja operou (registro com vendas > 0) em menos de 10% das ocorrências desse dia da semana entre a primeira e a última data do histórico. Nesses dias, a previsão semanal devolve 0 com `"fechado_previsto": true` e o total semanal desconsidera o dia; a explicação SHAP desse dia devolve uma mensagem (“A loja 1 costuma fechar aos domingos...”) em vez das contribuições; e a próxima previsão gerada pela atualização do histórico usa a mesma regra. No frontend, o dia aparece como **“Fechado (habitual)”** na tabela, no gráfico e no seletor do SHAP, com uma dica curta explicando a regra. O modelo e a avaliação do teste externo não mudaram (continuam só com dias abertos), assim como as métricas das seções 2b e 2c. Registros de previsão já gravados são imutáveis e não foram reescritos. Testes: `tests/test_fechamento_habitual.py` cobre loja que fecha aos domingos, loja que abre todos os dias, loja com poucos domingos abertos (3 de 40, abaixo de 10%), o limite exato de 10%, registros com venda 0 e as duas rotas; a suíte completa tem 55 testes aprovados. Para refazer a Figura 5 sem alterar a execução piloto, foi criada a cópia `backend/execucoes/817f57eccb4d46848c01e6c6b03453fa` (mesmo modelo, histórico do upload até 31/07/2015): a previsão da loja 1 mantém os seis dias abertos idênticos aos da figura original e passa a ter o domingo 02/08 como fechado, com total semanal de **27.681,68** (antes 32.345,10).
