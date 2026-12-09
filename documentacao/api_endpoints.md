# API do Sistema de Predição de Vendas: endpoints

Aplicação FastAPI `backend/app/main.py`, título "Sistema de Predição de Vendas", versão 1.4.0. Esta documentação foi feita a partir do OpenAPI gerado (`GET /openapi.json`, com Swagger em `/docs`) e conferida com o código dos routers e serviços.

**Convenções**
- **Identificador de execução (`execucao_id`):** 32 caracteres hexadecimais (UUID4 sem hífens), conferidos por regex em `previsao_service.validar_execucao_id`. Um ID fora do formato devolve **422**; um ID válido sem pasta correspondente devolve **404**.
- **Erros:** o corpo é `{"detail": "<mensagem>"}`. Erros de validação de parâmetros e do corpo da requisição (Pydantic) também devolvem 422, com `detail` em lista.
- **Armazenamento:** em disco, `backend/execucoes/<execucao_id>/`, sem banco de dados.
- **Treinos:** um único treino por processo (thread local). Um segundo pedido simultâneo recebe **409**.
- **Fluxo usado pelo frontend:** `/datasets/upload` → `/treinamentos-semanais/{id}` → `/previsoes/execucoes/{id}/lojas...` (semanal e explicação) → `/historico/execucoes/{id}/...`.
- **Rotas legadas:** as do primeiro protótipo (`/treinamentos/{id}`, `/avaliacoes/...`, `/previsoes/`, `.../automatica`) continuam registradas, e estão marcadas como **[legado]**.

Resumo:

| # | Método | Rota | Finalidade | Códigos |
|---|---|---|---|---|
| 1 | GET | `/` | Mensagem de status | 200 |
| 2 | GET | `/health` | Verificação de saúde | 200 |
| 3 | POST | `/datasets/upload` | Envia e valida o CSV; cria uma execução | 200, 422 |
| 4 | GET | `/execucoes/` | Lista as execuções | 200 |
| 5 | POST | `/treinamentos-semanais/{execucao_id}` | Inicia o AutoML multi-horizonte (H1–H7) | 202, 404, 409, 422 |
| 6 | GET | `/treinamentos-semanais/{execucao_id}` | Status do treino multi-horizonte | 200, 404, 422 |
| 7 | GET | `/previsoes/execucoes/{execucao_id}/lojas` | Lista as lojas do histórico | 200, 404, 422 |
| 8 | POST | `/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal` | Previsão dos próximos 7 dias | 200, 404, 422 |
| 9 | POST | `/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal/explicacao/{dia}` | SHAP de um dia da previsão semanal | 200, 404, 422 |
| 10 | POST | `/historico/execucoes/{execucao_id}/atualizar` | Insere as vendas reais de uma semana e avalia | 200, 404, 422, 500 |
| 11 | GET | `/historico/execucoes/{execucao_id}/avaliacoes` | Lista as avaliações semanais | 200, 404, 422, 500 |
| 12 | POST | `/treinamentos/{execucao_id}` | [legado] AutoML de horizonte único | 202, 404, 409, 422 |
| 13 | GET | `/treinamentos/{execucao_id}` | [legado] Status do treino de horizonte único | 200, 404, 422 |
| 14 | GET | `/avaliacoes/{execucao_id}` | [legado] Métricas do teste externo | 200, 404, 422, 500 |
| 15 | GET | `/avaliacoes/{execucao_id}/previsoes` | [legado] Previsões do teste externo | 200, 404, 422, 500 |
| 16 | POST | `/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/automatica` | [legado] Previsão H7 a partir do histórico | 200, 404, 422 |
| 17 | POST | `/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/automatica/explicacao` | [legado] Previsão H7 com SHAP | 200, 404, 422 |
| 18 | POST | `/previsoes/` | [legado] Previsão com o modelo experimental global | 200, 404, 422 |
| 19 | POST | `/previsoes/explicacao` | [legado] Idem, com SHAP | 200, 404, 422 |
| 20 | POST | `/previsoes/execucoes/{execucao_id}` | [legado] Previsão com atributos informados | 200, 404, 422 |
| 21 | POST | `/previsoes/execucoes/{execucao_id}/explicacao` | [legado] Idem, com SHAP | 200, 404, 422 |

---

## 1–2. Estado do serviço

### `GET /`
- **Saída 200:** `{"mensagem": "API de previsão de vendas funcionando!", "status": "online"}`

### `GET /health`
- **Saída 200:** `{"status": "ok"}`

---

## 3. `POST /datasets/upload`

Router `routers/datasets.py`, serviços `validacao_csv_service.validar_csv`, `dados/scripts/template.validar_template` e `execucoes_service.salvar_execucao`.

**Entrada:** `multipart/form-data` com o campo **`arquivo`**, um CSV em UTF-8 (BOM aceito).

| Coluna | Obrigatória | Regra |
|---|---|---|
| `loja_id` | sim | Inteiro positivo |
| `data` | sim | `AAAA-MM-DD`, data real |
| `vendas` | sim | Número finito ≥ 0 |
| `promocao`, `feriado`, `feriado_escolar` | não | 0 ou 1, sem vazios |
| `promocao_continua`, `mes_renovacao_promocao` | não | 0 ou 1, vazio permitido |
| `distancia_concorrente` | não | ≥ 0 e finito |
| `tipo_loja`, `sortimento` | não | Categoria (texto) |

Limites:
- arquivo de até 100 MB;
- no mínimo 90 linhas e 90 datas distintas;
- nenhuma duplicata de (`loja_id`, `data`);
- mediana do intervalo entre datas ≤ 3 dias, ou seja, dados diários.

Avisos, que não impedem o envio:
- colunas fora do contrato;
- lojas com menos de 56 dias;
- histórico com menos de 180 dias.

**Saída 200, CSV válido** (cria `backend/execucoes/<id>/dataset.csv` e `validacao.json`):
```json
{"nome_arquivo": "base.csv", "valido": true, "quantidade_linhas": 3128, "quantidade_colunas": 11,
 "colunas_recebidas": [...], "colunas_obrigatorias": ["loja_id","data","vendas"], "colunas_opcionais": [...],
 "erros": [], "avisos": [...], "quantidade_lojas": 4, "quantidade_dias": 942,
 "periodo": {"inicio": "2013-01-02", "fim": "2015-07-31"},
 "execucao_id": "<32 hex>", "status": "aguardando_treinamento"}
```

**Saída 200, conteúdo inválido:** os mesmos campos, com `"valido": false`, `"erros": [...]`, `"execucao_id": null` e `"status": "rejeitado"`. Nada é gravado.

**Saída 422:** extensão diferente de `.csv`, arquivo vazio, maior que 100 MB, ilegível, ou campo `arquivo` ausente.

---

## 4. `GET /execucoes/`

**Saída 200:** `{"quantidade": n, "execucoes": [...]}`, da mais recente para a mais antiga. Cada item contém:
- `execucao_id`, `nome_arquivo`;
- `quantidade_linhas`, `quantidade_lojas`, `quantidade_dias`, `periodo`;
- `status`, `etapa`: estado do treino semanal (`aguardando_treinamento`, `em_andamento`, `concluido`, `falhou`, ...);
- `modo`: `"multihorizonte"`;
- `algoritmo_vencedor`, `criado_em` (epoch);
- `iniciado_em`, `finalizado_em`: sempre `null`.

---

## 5. `POST /treinamentos-semanais/{execucao_id}`

Router `routers/treinamento_semanal.py`, serviço `pipeline_multihorizonte_service.executar_pipeline_multihorizonte`.

**Entrada (JSON):**

| Campo | Tipo | Padrão | Limites |
|---|---|---|---|
| `tentativas` | inteiro | 3 | 1–30 configurações FLAML por algoritmo |
| `tempo_por_algoritmo` | inteiro | 30 | 1–1800 segundos |

**Saída 202:** registro de status com `"status": "em_andamento"`, `tentativas`, `tempo_por_algoritmo`, `iniciado_em` e `atualizado_em`. O treino roda numa thread:
1. FLAML com LightGBM e XGBoost;
2. validação temporal;
3. teste externo com os 20% finais;
4. modelo operacional reajustado com todo o histórico.

Artefatos gerados em `<id>/multihorizonte/`:
- `modelo_multihorizonte.joblib`
- `modelo_avaliacao_externa.joblib`
- `relatorio.json`
- `previsoes_teste.csv`
- `previsoes_futuras.json`

**Códigos de erro:**
- **404:** execução inexistente.
- **409:** há outro treino em andamento no processo, `multihorizonte/` já existe (não sobrescreve), ou a execução já foi iniciada ou concluída.
- **422:** ID inválido ou configuração fora dos limites.
- **Falha durante o treino:** não gera código HTTP, porque o treino roda em segundo plano. O status passa a `falhou`. O pipeline aceita até 5.000 linhas e exige 90 datas distintas.

## 6. `GET /treinamentos-semanais/{execucao_id}`

**Saída 200:**
```json
{"execucao_id": "...", "status": "em_andamento|concluido|falhou|interrompido|nao_iniciado",
 "tipo": "multihorizonte", "algoritmo_vencedor": "lgbm|xgboost",
 "otimizacao_flaml": true,
 "avaliacao_externa": {"agregado": {"rmse": 0, "mae": 0, "quantidade": 0},
                       "por_horizonte": {"1": {"rmse": 0, "mae": 0, "quantidade": 0}, "...": {}}},
 "tentativas": 3, "tempo_por_algoritmo": 30, "atualizado_em": "...", "erro": null}
```

Regras de estado:
- Um status `em_andamento` sem thread ativa vira `interrompido`.
- Um status `concluido` com artefatos ausentes vira `falhou`.
- Uma execução sem status e sem artefatos é `nao_iniciado`.

**Códigos:** 404 (execução inexistente), 422 (ID inválido).

---

## 7. `GET /previsoes/execucoes/{execucao_id}/lojas`

**Saída 200:** `{"execucao_id": "...", "quantidade_lojas": n, "lojas": [...]}`. As lojas vêm do `historico_atualizado.csv` ou, se ele não existir, do `dataset.csv`.

**Códigos:**
- **422:** ID inválido ou histórico ilegível.
- **404:** execução ou histórico inexistente.

## 8. `POST /previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal`

**Entrada:** só parâmetros de caminho; `loja_id` > 0.

**Processamento:** os atributos das 7 datas seguintes à última venda observada da loja são calculados apenas com informação conhecida até a origem. As variáveis comerciais futuras não são usadas. As previsões são truncadas em 0.

**Fechamento habitual** (`services/calendario_funcionamento_service.py`): um dia da semana é "fechado habitualmente" para a loja quando ela operou (registro com vendas > 0) em menos de 10% das ocorrências desse dia da semana entre a primeira e a última data do histórico. Nesses dias a previsão é 0, com `"fechado_previsto": true`, e o total semanal desconsidera o dia. A mesma regra vale para a próxima previsão gerada por `/historico/.../atualizar`.

**Registro imutável:** a previsão é gravada em `<id>/previsoes_registradas/loja_<loja>_<origem>.json`. Novas chamadas para a mesma origem devolvem o registro, sem gerar uma previsão nova.

**Saída 200:**
```json
{"execucao_id": "...", "loja_id": 1, "data_origem": "2015-07-31", "algoritmo": "xgboost",
 "tipo_modelo": "multihorizonte", "horizonte_dias": 7,
 "previsoes": [{"horizonte_dias": 1, "data_prevista": "2015-08-01", "vendas_previstas": 4852.74, "fechado_previsto": false},
               {"horizonte_dias": 2, "data_prevista": "2015-08-02", "vendas_previstas": 0.0, "fechado_previsto": true}, "... até 7"],
 "total_semanal_previsto": 27681.68, "dias_fechados_habituais": ["domingo"],
 "regra_fechamento_habitual": "...", "observacao": "...", "registrado_em": "..."}
```

**Códigos:**
- **404:** execução inexistente, modelo semanal não treinado, ou loja sem histórico.
- **422:** ID inválido, `loja_id` ≤ 0, artefato incompatível ou previsões inválidas.

## 9. `POST /previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal/explicacao/{dia}`

**Entrada:** `dia` de 1 a 7.

**Processamento:** SHAP `TreeExplainer` (`model_output="raw"`) sobre a linha do dia pedido. Confere a aditividade: `valor_base + Σ contribuições` tem de reproduzir a saída bruta, com tolerância de 0,1.

**Saída 200:**
```json
{"execucao_id": "...", "loja_id": 1, "data_origem": "...", "data_prevista": "...", "horizonte_dias": 1,
 "algoritmo": "...", "vendas_previstas": 4852.74, "fechado_previsto": false,
 "explicabilidade": {"metodo": "SHAP", "valor_base": 0.0, "previsao_bruta": 0.0, "diferenca_reconstrucao": 0.0,
                     "principais_contribuicoes": [{"atributo": "lag_7", "contribuicao": 0.0}, "... (10, por |valor|)"],
                     "observacao": "SHAP mostra contribuições à saída do modelo, não causalidade. ..."}}
```

Em dia de **fechamento habitual**, não há SHAP: a resposta é 200 com `"vendas_previstas": 0.0`, `"fechado_previsto": true`, `"explicabilidade": null` e `"mensagem": "A loja 1 costuma fechar aos domingos; por isso a previsão deste dia é 0 e não há explicação SHAP. ..."`.

**Códigos:**
- **404:** como na rota 8.
- **422:** `dia` fora de 1–7, ou o SHAP não reconstruiu a saída do modelo.

---

## 10. `POST /historico/execucoes/{execucao_id}/atualizar`

**Entrada:** `multipart/form-data` com o campo **`arquivo`**, um CSV de até 10 MB.
- **Colunas obrigatórias:** `loja_id`, `data`, `vendas`.
- **Colunas opcionais:** as do template que já existirem no histórico original.
- **Conteúdo:** exatamente os 7 dias previstos e registrados de cada loja enviada.

**Processamento:**
1. Valida o histórico combinado.
2. Compara as vendas reais com a previsão registrada e grava `avaliacoes_semanais/loja_<id>_<origem>.json`.
3. Grava `historico_atualizado.csv`.
4. Gera e registra a previsão da semana seguinte, **sem retreinar**.

**Saída 200:**
```json
{"execucao_id": "...", "status": "historico_atualizado", "registros_adicionados": 7, "registros_totais": 3135,
 "quantidade_lojas": 4, "ultimas_datas_por_loja": {"1": "2015-08-07"}, "modelo_retreinado": false,
 "avaliacao_externa_preservada": true,
 "avaliacoes_semanais": [{"loja_id": 1, "data_origem": "...", "inicio": "...", "fim": "...", "mae": 0, "rmse": 0,
                          "total_previsto": 0, "total_real": 0, "diferenca_total": 0,
                          "dias": [{"data": "...", "previsto": 0, "real": 0, "erro": 0}]}],
 "proximas_previsoes": ["<mesmo formato da rota 8>"]}
```

**Códigos:**
- **404:** execução inexistente.
- **422:** treino semanal não concluído; CSV inválido, vazio ou maior que 10 MB; colunas ausentes ou desconhecidas; loja desconhecida; semana diferente dos 7 dias previstos; ou semana já avaliada.
- **500:** falha interna não tratada, por exemplo um `RuntimeError` ao gerar as próximas previsões.

## 11. `GET /historico/execucoes/{execucao_id}/avaliacoes`

**Saída 200:** `{"execucao_id": "...", "avaliacoes": [<objeto da rota 10>, ...]}`

**Códigos:** 404, 422, 500 (avaliação gravada ilegível).

---

## Rotas legadas (primeiro protótipo, horizonte único H7)

Continuam registradas e funcionais, mas o frontend atual não as usa.

| Rota | Entrada | Saída 200 | Erros |
|---|---|---|---|
| `POST /treinamentos/{id}` | JSON `{"modo_teste": true, "tentativas": 2 (1–30), "tempo_por_algoritmo": 60 (1–1800)}` | 202, status em `status_treinamento.json` (com `etapa`) | 404, 409 (treino ativo ou repetido), 422 |
| `GET /treinamentos/{id}` | — | Status do treino de horizonte único | 404, 422 |
| `GET /avaliacoes/{id}` | — | Conteúdo de `avaliacao_externa.json` | 404 (ainda indisponível), 422, 500 (arquivo ilegível) |
| `GET /avaliacoes/{id}/previsoes` | query `loja_id` (opcional), `limite` 1–1000 (padrão 100) | `{"execucao_id", "loja_id", "limite", "quantidade_retornada", "previsoes": [...]}` de `previsoes_teste_externo.csv` | 404, 422, 500 |
| `POST /previsoes/execucoes/{id}/lojas/{loja}/automatica` | — | Previsão H7 da loja a partir do histórico | 404, 422 |
| `POST /previsoes/execucoes/{id}/lojas/{loja}/automatica/explicacao` | — | Idem, com `explicabilidade` (SHAP: `valor_base`, `principais_contribuicoes`) | 404, 422 |
| `POST /previsoes/` | JSON `SolicitacaoPrevisao`: `loja_id` > 0, `data_origem`, `data` (= origem + 7 dias) e `atributos` (os 16 atributos numéricos do H7 mais `tipo_loja` e `sortimento`) | Previsão com o modelo experimental global (`backend/modelos/modelo_global.joblib`) | 404 (modelo ausente), 422 (`data` ≠ origem + 7 ou atributos inválidos) |
| `POST /previsoes/explicacao` | Idem | Idem, com SHAP | 404, 422 |
| `POST /previsoes/execucoes/{id}` | JSON `SolicitacaoPrevisaoExecucao`: `atributos` é um objeto livre com as variáveis da execução | Previsão com o `modelo_vencedor.joblib` da execução | 404, 422 |
| `POST /previsoes/execucoes/{id}/explicacao` | Idem | Idem, com SHAP | 404, 422 |

---

## Tempos de resposta medidos

Medição feita em 2026-12-09 na máquina do experimento (16 núcleos lógicos), em processo via TestClient, sem rede. Recorte da Rossmann com 5 lojas e 3.844 linhas. 20 repetições.

| Endpoint | Mediana (ms) | p95 (ms) |
|---|---:|---:|
| `GET /health` | 2,1 | 2,7 |
| `GET /treinamentos-semanais/{id}` | 2,7 | 3,1 |
| `POST /datasets/upload` (3.844 linhas) | 16,9 | 18,2 |
| `POST .../semanal` (previsão) | 21,2 | 23,0 |
| `POST .../semanal/explicacao/{dia}` (SHAP) | 24,1 | 28,7 |

Treino multi-horizonte completo (3 tentativas, 30 s por algoritmo): 9,3 s. Os detalhes estão em `documentacao/experimentos/revisao_banca/app/`.

**Observação:** o `treinamento_semanal_router` era registrado duas vezes em `main.py`, o que gerava "Duplicate Operation ID" no OpenAPI. Isso foi corrigido nesta revisão.
