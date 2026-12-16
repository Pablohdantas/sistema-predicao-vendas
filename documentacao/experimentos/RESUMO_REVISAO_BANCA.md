# Revisão da banca: resumo dos 6 itens

Gerado em 2026-12-09, a partir do commit `943f695` (branch `feature/experimentos-cientificos`).

**Escopo.** Os resultados resumidos (relatórios, resumos `.json` e tabelas de métricas, Diebold-Mariano e SHAP) estão versionados em `documentacao/experimentos/revisao_banca/`; os scripts, em `dados/scripts/revisao_banca/`. Os artefatos pesados (modelos `.joblib`, CSVs de previsões e pareados, logs e pilotos) ficam só na máquina do experimento, em `dados/processados/experimentos/revisao_banca/`, que não é versionada, e podem ser regenerados pelos scripts. Nenhum script ou resultado original foi alterado. Os 433 arquivos de `cientifico_h7_flaml/`, `cientifico_h7/`, `baselines_h7/` e `shap_global_h7/` foram conferidos por SHA-256 antes e depois (`hashes_resultados_originais.sha256`).

**Avaliação comum.** Exceto quando indicado, todas as métricas de teste usam os mesmos 9.682 pares (63 lojas × 183 origens diárias, H7), com corte em 2015-01-23. A validação usa as mesmas 4 dobras expansivas de 28 dias do experimento original.

---

## Visão geral: RMSE de teste nas 63 lojas

| Modelo / referência | RMSE | MAE | R² | Observação |
|---|---:|---:|---:|---|
| XGBoost original (FLAML, 6 configurações) | 938,2 | 666,5 | 0,921 | Resultado do TCC |
| **LightGBM final** (nova busca, 50 configurações por algoritmo) | **954,6** | 679,5 | 0,918 | **Modelo final adotado** |
| XGBoost, melhor da nova busca | 955,4 | 675,3 | 0,918 | 2º colocado na validação |
| XGBoost sem os 5 indicadores (nova busca) | 1056,8 | 769,0 | 0,900 | Ablação |
| SARIMAX + promoção, **corrigido** (m=7, D=1) | 1374,5 | 944,0 | 0,831 | Referência mais forte |
| ARIMA sazonal m=7, D=1 | 1542,9 | 1140,3 | 0,787 | Novo |
| ARIMA só em dias abertos | 1975,9 | 1483,8 | 0,651 | Novo |
| SARIMAX + promoção, original | 2007,0 | 1394,3 | 0,640 | D=0 (ver item 3) |
| Ingênuo t-14 | 2103,4 | 1314,3 | 0,604 | |
| ARIMA original | 2576,3 | — | — | Viés médio de +1054 |
| Ingênuo t-7 | 3135,7 | 2284,2 | 0,120 | |

---

## Item 1: ablação dos indicadores comerciais da data-alvo

**Atributos removidos:** `promocao`, `feriado`, `feriado_escolar`, `promocao_continua`, `mes_renovacao_promocao`. Restam 11 atributos numéricos e 7 colunas one-hot de tipo de loja e sortimento. Lags e médias móveis foram mantidos.

**Reprodução.** O script novo reajusta a configuração vencedora original com todos os atributos e chega a RMSE de 938,1865, igual ao original até a 7ª casa decimal. Isso confirma que a ablação compara exatamente o mesmo procedimento.

| Variante | Validação | Teste, 63 lojas | Teste, todas as lojas (169.494) |
|---|---:|---:|---:|
| Configuração original, com indicadores | 1173,8 | 938,2 | 967,1 |
| Configuração original, **sem** indicadores | 1731,3 (+47%) | 1089,5 (+16%) | 1103,4 (+14%) |
| Nova busca, com indicadores (melhor XGBoost) | 1100,6 | 955,4 | 981,4 |
| Nova busca, **sem** indicadores (vencedor XGBoost) | 1679,0 (+53%) | 1056,8 (+11%) | 1077,6 (+10%) |

**RMSE de teste nas 63 lojas, por subgrupo**

| Subgrupo | n | Original, com indicadores | Configuração original, sem indicadores | Nova busca, sem indicadores | LightGBM final |
|---|---:|---:|---:|---:|---:|
| promocao = 0 | 5370 | 846,3 | 977,6 | 960,1 | 838,1 |
| promocao = 1 | 4312 | 1041,4 | 1214,4 | 1166,1 | 1082,4 |
| feriado_escolar = 1 | 1675 | 1174,3 | 1271,5 | 1246,9 | 1185,3 |
| feriado = 1 | 29 | 1723,2 | 1387,2 | 1581,7 | 1672,1 |

**Leitura**
- **Custo dos indicadores.** Retirá-los custa cerca de 10–16% de RMSE no teste, e a perda se concentra nos dias com promoção.
- **Mesmo sem eles**, o modelo supera todas as referências, inclusive o SARIMAX corrigido, que ainda usa a promoção futura (1057 × 1374). O DM do item 4 confirma isso.
- **Validação × teste.** A piora é bem maior na validação (+47 a +53%) que no teste (+10 a +16%). A causa não foi investigada. A hipótese é que as dobras de validação concentram mais semanas de promoção e feriados (inclui dezembro).
- **Feriados.** A queda de RMSE nos 29 dias de feriado não tem poder estatístico.

**Arquivos:** `documentacao/experimentos/revisao_banca/h7_config_original_completos/`, `documentacao/experimentos/revisao_banca/h7_config_original_sem_indicadores/` e `documentacao/experimentos/revisao_banca/h7_busca_sem_indicadores/` (relatório e tentativas).

---

## Item 2: LightGBM corrigido, busca ampliada e Random Forest

**Correção.** `subsample_freq=1` fixo no LightGBM. No original o padrão era 0, e com isso o `subsample` era ignorado.

**Busca.** 50 configurações por algoritmo (LightGBM, XGBoost e Random Forest) com FLAML `tune.run`, semente 42, partindo da configuração inicial original. O limite efetivo foi o número de configurações: o teto de tempo era 6 h por algoritmo e não foi atingido. As faixas são as mesmas nas variantes com e sem indicadores.

| Hiperparâmetro | Faixa |
|---|---|
| `n_estimators` (LightGBM / XGBoost) | 80–600 (o original ia até 300) |
| `learning_rate` | 0,015–0,15 |
| `max_depth` | 3–9 |
| `subsample`, `colsample_bytree` | 0,75–1 |
| `reg_lambda` (LightGBM / XGBoost) | 0,1–10 |
| `num_leaves` (LightGBM) | 15–63 |
| `min_child_samples` (LightGBM) | 10–200 |
| `min_child_weight` (XGBoost) | 1–50 |
| Random Forest | `n_estimators` 50–150, `max_depth` 8–20, `min_samples_leaf` 10–100, `max_features` 0,3–1, `max_samples` 0,05–0,25 |

As faixas do Random Forest foram limitadas por memória: a máquina tem cerca de 7 GB de RAM.

**Validação, com todos os atributos (50 configurações por algoritmo, sem falhas)**

| Algoritmo | Melhor RMSE de validação | Original (6 configurações) |
|---|---:|---:|
| **LightGBM (vencedor)** | **1096,4** | 1182,5, com subsample inativo |
| XGBoost | 1100,6 | 1173,8 |
| Random Forest | 1266,2 | — |

**Configuração do LightGBM final:** `n_estimators` 500, `learning_rate` 0,1298, `max_depth` 6, `num_leaves` 18, `min_child_samples` 21, `subsample` 0,950 (com `subsample_freq` 1), `colsample_bytree` 0,992, `reg_lambda` 0,285.

**Teste:** LightGBM final com RMSE 954,6 (63 lojas) e 985,8 (todas as lojas).

**Leitura**
- A busca ampliada melhorou a validação em 6,6% (1174 → 1096), mas o teste ficou 1,8% pior que o original (938 → 955). O original teve vantagem casual no teste, e a conclusão do TCC não muda.
- LightGBM e XGBoost empatam na prática (0,4% na validação, 0,1% no teste). O Random Forest fica claramente atrás.
- Nos retreinamentos com 10 sementes (item 5), o RMSE de teste do LightGBM final variou entre 944,8 e 967,5 (média 960,1, desvio-padrão 6,7). Para o XGBoost original, ficou entre 929,9 e 943,1 (936,0 ± 4,6). A diferença de teste entre os dois é pequena diante dessa variação.
- **Limitação:** na busca sem indicadores, o `reg_lambda` vencedor ficou no teto da faixa (10), e o RF ficou perto do piso de `min_samples_leaf`. As faixas foram mantidas por decisão do autor, para preservar a comparabilidade.

**Decisão do autor:** o modelo final do TCC passa a ser o LightGBM vencedor da nova busca, escolhido pela validação.

**Arquivos:** `documentacao/experimentos/revisao_banca/h7_busca_completos/` (relatório e `tentativas_<algoritmo>.csv`) e `documentacao/experimentos/revisao_banca/h7_busca_completos_xgboost_melhor/relatorio_h7.json`. Previsões e modelos ficam só em `dados/processados/`.

---

## Item 3: ARIMA corrigido (63 lojas, mesmos 9.682 pares)

| Variante | RMSE | MAE | R² | Viés médio | Lojas que melhoram vs original | Tempo |
|---|---:|---:|---:|---:|---:|---:|
| ARIMA original (calendário completo, fechado = 0) | 2576,3 | — | — | +1054 | — | — |
| **Só dias abertos** (não sazonal) | 1975,9 | 1483,8 | 0,651 | +12 | 58/63 | 1 min |
| **Sazonal m=7, D=1** (calendário completo) | 1542,9 | 1140,3 | 0,787 | +85 | 63/63 | 4,5 min |
| **SARIMAX + promoção corrigido** (m=7, D=1) | 1374,5 | 944,0 | 0,831 | +236 | — | 5 min |
| SARIMAX + promoção original (D=0) | 2007,0 | 1394,3 | 0,640 | +584 | — | — |

**Procedimento comum às variantes**
- Ordens escolhidas por AIC (`pmdarima.auto_arima`, p,q ≤ 2, d ≤ 1, ordem ≤ 4), usando apenas dados até 2015-01-23.
- No teste, os estados são atualizados até cada origem com `update(maxiter=0)`, sem reestimar coeficientes.
- Previsões truncadas em 0.

**Só dias abertos**
- A série tem apenas os dias abertos com venda > 0, o mesmo universo do AutoML.
- O passo h é o número de dias abertos entre a origem e o alvo: 6 em 76% dos pares, e entre 4 e 7 nos demais.
- O calendário de funcionamento foi tratado como conhecido na origem.

**Sazonal m=7 — decisão metodológica: D=1 fixo**
- A escolha automática pelo teste OCSB dava D=0 e gerava viés forte no piloto. Na loja 18, o RMSE era 4149 com viés de +2942; com D=1, caiu para 1285, com viés de +33.
- O mesmo defeito está no SARIMAX original: todas as 63 lojas tinham D=0, e 30 delas nenhum componente sazonal.

**SARIMAX + promoção corrigido**
- Exógena `promocao`; nas 10 lojas com lacunas no treino, também `promocao_desconhecida`.
- Ordens selecionadas já com a exógena e D=1. Os termos de dia da semana foram omitidos, porque D=1 os anula.
- A promoção futura vem do registro retrospectivo, como no original: a disponibilidade ex ante não foi comprovada.
- O coeficiente da promoção ficou positivo em todas as lojas, com mediana de 2349 de vendas por dia (faixa de 436 a 5016).

**Arquivos:** `documentacao/experimentos/revisao_banca/arima_dias_abertos/`, `documentacao/experimentos/revisao_banca/arima_sazonal_m7/` e `documentacao/experimentos/revisao_banca/arima_sazonal_m7_promocao/`, cada um com o resumo `.json` (inclui os ajustes por loja). Os CSVs pareados e os pilotos com 2 lojas ficam só em `dados/processados/`.

---

## Item 4: Diebold-Mariano (3 modelos × 7 referências, com Holm)

**Método**
- d_t = média entre as lojas de L(erro da referência) − L(erro do modelo), em cada uma das 183 origens diárias consecutivas.
- Hipótese alternativa unilateral: o modelo tem perda esperada menor.
- Variância de longo prazo retangular até a defasagem h−1 = 6, com correção de Harvey, Leybourne & Newbold (1997) e distribuição t com 182 g.l.
- Correção de Holm sobre a família de 21 testes. A perda quadrática é a análise principal; a perda absoluta é sensibilidade, com Holm próprio.
- **Checagem:** o script reproduz exatamente o teste original, com z = 6,9805 e p = 1,47·10⁻¹² (procedimento Bartlett/normal, XGBoost original × ARIMA original).

**Perda quadrática: estatística t (HLN)**

| Referência | LightGBM final | XGBoost sem indicadores | XGBoost original |
|---|---:|---:|---:|
| SARIMAX + promoção corrigido | 6,44 | 4,09 | 5,86 |
| ARIMA sazonal m=7 | 7,72 | 6,80 | 8,56 |
| ARIMA só dias abertos | 10,20 | 9,78 | 10,71 |
| SARIMAX + promoção original | 14,32 | 11,24 | 12,50 |
| ARIMA original | 8,61 | 8,17 | 8,53 |
| Ingênuo t-14 | 3,84 | 3,63 | 3,78 |
| Ingênuo t-7 | 12,11 | 11,13 | 11,43 |

**Redução de RMSE do modelo em relação à referência**

| Referência | LightGBM final | XGBoost sem indicadores | XGBoost original |
|---|---:|---:|---:|
| SARIMAX + promoção corrigido | 30,5% | 23,1% | 31,7% |
| ARIMA sazonal m=7 | 38,1% | 31,5% | 39,2% |
| Ingênuo t-14 | 54,6% | 49,8% | 55,4% |

**Resultado**
- **Os 21 testes rejeitam H0 depois de Holm, com α = 0,05, tanto na perda quadrática quanto na absoluta.**
- O maior p ajustado é 2,5·10⁻⁴ na perda quadrática, sempre contra o ingênuo t-14, cujo diferencial diário é muito variável. Na perda absoluta, o maior p ajustado é 3,8·10⁻⁵.
- O H1 (RMSE ≤ 0,9 × ARIMA) também é atendido contra o ARIMA mais forte (m=7): o limite é 1389; o LightGBM final dá 955 e o XGBoost sem indicadores dá 1057.
- Em 2 dos 42 testes (perda absoluta contra o ingênuo t-7), a variância retangular não foi positiva e foi usada a de Newey-West/Bartlett. Isso fica registrado em `variancia_usada`.

**Nota de interpretação.** O SARIMAX com promoção e os modelos com indicadores usam a promoção da data-alvo. A comparação sem essa informação futura é a do XGBoost sem indicadores contra os ARIMAs e o ingênuo t-14, e ele vence todas.

**Arquivos:** `documentacao/experimentos/revisao_banca/diebold_mariano/diebold_mariano_h7_revisao.{csv,json}` e `documentacao/experimentos/revisao_banca/ingenuos_h7/resumo_ingenuos_h7.json` (os valores de t-7 e t-14 batem com `auditar_baselines_h7.py`).

---

## Item 5: H2, estabilidade SHAP

**Método**
- **Subamostras disjuntas:** as linhas de cada loja são embaralhadas (semente 42) e divididas em 10 blocos que formam uma partição, de 959 a 1022 linhas cada.
- **Retreinamentos:** a configuração vencedora é reajustada 10 vezes no treino completo, com sementes de 42 a 51, que mudam o bagging e a amostragem de colunas. A média de |SHAP| é calculada nos 9.682 pares.
- **Valores SHAP:** TreeSHAP exato, com checagem de aditividade.
- **Concordância com a permutação:** igual ao original (32 linhas por loja, semente 2026, 3 repetições).

| Métrica | LightGBM final | XGBoost original (comparação) | H2 original (subamostras sobrepostas) |
|---|---:|---:|---:|
| Disjuntas: Spearman médio (mínimo) | **0,996** (0,989) | 0,996 (0,990) | 0,991 |
| Disjuntas: Kendall τ-b médio | 0,975 | 0,973 | — |
| Disjuntas: sobreposição do top-5 / top-10 | 1,00 / 1,00 | 0,89 / 1,00 | — |
| Retreinos: Spearman médio (mínimo) | **0,995** (0,988) | 0,993 (0,982) | — |
| Retreinos: Kendall τ-b médio | 0,965 | 0,962 | — |
| Retreinos: sobreposição do top-5 / top-10 | 1,00 / 1,00 | 0,96 / 1,00 | — |
| RMSE de teste nos retreinos (média ± dp) | 960,1 ± 6,7 | 936,0 ± 4,6 | — |
| Spearman SHAP × permutação | **0,764** | 0,846 | 0,846 |
| Atende H2 (≥ 0,8 estabilidade; ≥ 0,7 concordância) | **sim** | sim | sim |

**Top-10 por média de |SHAP| (LightGBM final):** promocao, lag_14, media_movel_28, lag_28, lag_7, dia_mes, lag_21, dia_semana, semana_ano, media_movel_7. Os demais indicadores ficam bem abaixo: `mes_renovacao_promocao` em 12º, `feriado_escolar` em 14º, `promocao_continua` em 15º e `feriado` em 23º.

**Leitura**
- A estabilidade se mantém com subamostras disjuntas e entre retreinamentos, com Spearman de 0,99 ou mais.
- No LightGBM final, a concordância com a permutação caiu para 0,764. Continua acima do limiar de 0,7, mas com folga menor; a permutação marginal é sensível a atributos correlacionados, como lags e médias móveis.
- Para o XGBoost original, a análise reproduz o valor do TCC (0,8458).

**Arquivos:** `documentacao/experimentos/revisao_banca/shap_h2/{lightgbm_final,xgboost_original}/`, com `importancias_shap.csv`, `concordancia_*.csv`, `metricas_retreinamentos.csv` e `resumo_h2_shap.json`.

---

## Item 6: testes automatizados

**Arquivos (na raiz do repositório)**
- `tests/apoio.py`: dados sintéticos determinísticos (2 lojas) e isolamento das pastas de execução num diretório temporário. Faz `mock.patch` de `PASTA_EXECUCOES` em 5 módulos, zera `EXECUCAO_ATIVA` e limpa os `lru_cache`.
- `tests/test_validador.py` (24 testes):
  - `validar_template`: válido; só colunas obrigatórias; vazio; coluna ausente; coluna extra gera aviso; `loja_id` inválido; data inválida; vendas negativas, não numéricas ou infinitas; binária fora de 0/1; vazio só onde permitido; distância negativa; duplicata (loja, data); poucas linhas; poucos dias; dados não diários; aviso de histórico curto; o DataFrame não é modificado.
  - `validar_csv`: extensão; maiúsculas; arquivo vazio; BOM; relatório de rejeição.
- `tests/test_rotas.py` (18 testes): `/` e `/health`; OpenAPI; upload válido, rejeitado, com extensão errada, vazio e sem arquivo; listagem; ID inválido (422) e inexistente (404); status `nao_iniciado`; limites de configuração; 202 e 409 (treino concorrente, repetido e com artefatos existentes); `em_andamento` sem processo vira `interrompido`; previsão sem modelo (404); parâmetros inválidos (422); listagem de lojas.
- `tests/test_fluxo_e2e.py` (1 teste, lento): upload → treino multihorizonte real (FLAML com 1 tentativa e 1 s) → polling até `concluido` → 7 previsões ≥ 0 → registro imutável → SHAP dos dias 1 e 7, com reconstrução < 0,1. Leva cerca de 5 s.

**Resultado: 43/43 aprovados.**

**Como rodar**
```bash
.venv/bin/python -m unittest discover -s tests -v                          # rápidos
RODAR_TESTES_LENTOS=1 .venv/bin/python -m unittest discover -s tests -v    # inclui o fluxo completo
```
Também criei `pytest.ini` (marcador `lento`) e `requirements-dev.txt` (`pytest>=8`). Com o pytest instalado, basta rodar `pytest`.

**Decisão.** O pytest não está instalado e a instrução era não instalar pacotes. Por isso os testes foram escritos com `unittest`, que roda agora com a biblioteca padrão e é coletado pelo pytest sem alteração.

**Achados no backend (não alterados)**
- `main.py:71-72` registra `treinamento_semanal_router` duas vezes, e o import está duplicado (linhas 31-36). Isso gera o aviso "Duplicate Operation ID" no OpenAPI; é inofensivo, mas convém corrigir.
- O número 977,34 citado no TCC (todas as lojas) vem de `backend/modelos/modelo_global.joblib`, outro XGBoost (130 árvores, lr 0,171). Não vem do experimento FLAML, que deu 967,15. Os dois foram avaliados nos mesmos 169.494 pares. O texto precisa usar números de um único modelo.

---

## Decisões tomadas sem consulta (opção conservadora, conforme instrução)

1. **Testes em `unittest` em vez de pytest**, porque o pytest não está instalado e a instrução era não instalar pacotes.
2. **SARIMAX + promoção corrigido:**
   - ordens reselecionadas já com a exógena;
   - termos de dia da semana omitidos, porque D=1 os anula;
   - `promocao_desconhecida` só nas lojas com lacunas no treino.
3. **Diebold-Mariano:**
   - variância retangular com HLN e t(n−1) como procedimento principal, que é o mais conservador entre as opções usuais;
   - Newey-West apenas quando a retangular não for positiva (2 casos, registrados);
   - Holm em toda a família de 21 testes;
   - a estatística do procedimento original também é reportada.
4. **Lacunas no ARIMA só em dias abertos:** os dias ausentes são simplesmente pulados (sem imputação), e o calendário de abertura é tratado como conhecido.
5. **Origem das previsões:** o "XGBoost sem indicadores" usado no DM é o vencedor da busca ampliada sem indicadores (`h7_busca_sem_indicadores`). Não foi usada a configuração original reajustada.

## Pontos para o texto do TCC
- Atualizar o modelo final para o LightGBM: 954,6 (63 lojas) e 985,8 (todas as lojas).
- Explicar que a busca maior melhorou a validação, mas não o teste.
- Substituir as referências ARIMA e SARIMAX pelas versões corrigidas e explicar o problema de D=0 e dos zeros de fechamento.
- Incluir a ablação: os indicadores valem cerca de 10% de RMSE, e mesmo sem eles o modelo vence todas as referências com significância.
- Explicar que o H2 foi reforçado com subamostras disjuntas e retreinamentos; registrar que a concordância com a permutação caiu para 0,764.
- Unificar o número de todas as lojas (977,34 × 967,15).

## Estrutura de `documentacao/experimentos/revisao_banca/`
```
h7_config_original_{completos,sem_indicadores}/   item 1 (reprodução e ablação direta)
h7_busca_sem_indicadores/                          item 1 (ablação com busca)
h7_busca_completos/  h7_busca_completos_xgboost_melhor/   item 2
arima_{dias_abertos,sazonal_m7,sazonal_m7_promocao}/      item 3
ingenuos_h7/  diebold_mariano/                     item 4
shap_h2/{lightgbm_final,xgboost_original}/         item 5
```
Só em `dados/processados/experimentos/revisao_banca/` (não versionado): modelos, previsões, CSVs pareados, `_piloto/`, `logs/` e `hashes_resultados_originais.sha256`.
**Scripts** (`dados/scripts/revisao_banca/`): `comum.py`, `executar_h7_revisao.py`, `reajustar_melhor_algoritmo.py`, `comparar_arima_h7_revisao.py`, `persistir_ingenuos_h7.py`, `diebold_mariano_revisao.py`, `avaliar_shap_h2_revisao.py`.

**Versionamento:** scripts, testes, `pytest.ini`, `requirements-dev.txt`, este resumo e os resultados resumidos foram commitados em `5de20e8` (sem push). Os `.csv` desta pasta foram adicionados com `git add -f`, porque o `.gitignore` ignora `*.csv`.
