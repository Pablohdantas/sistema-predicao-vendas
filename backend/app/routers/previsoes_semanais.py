"""Previsões de sete dias e SHAP, com registro imutável por origem."""

from functools import lru_cache

import joblib
import numpy as np
import shap
from fastapi import APIRouter, HTTPException, Path

from backend.app.services.treinamento_service import pasta_da_execucao
from backend.app.services.atualizacao_historico_service import ler_historico
from backend.app.services.atributos_multihorizonte_service import gerar_entradas_futuras_loja
from backend.app.services.calendario_funcionamento_service import (
    DESCRICAO_REGRA,
    NOS_DIAS,
    aplicar_fechamento_habitual,
    dias_fechados_habituais,
)
from backend.app.services.preprocessamento_service import transformar_atributos
from backend.app.services.registro_previsoes_service import (
    registrar_previsao,
    consultar_previsao_registrada,
)

router = APIRouter(prefix="/previsoes/execucoes", tags=["Previsões semanais"])


@lru_cache(maxsize=3)
def carregar_modelo_semanal(execucao_id: str):
    pasta = pasta_da_execucao(execucao_id)
    caminho = pasta / "multihorizonte" / "modelo_multihorizonte.joblib"
    if not caminho.is_file():
        raise FileNotFoundError("Esta execução não possui modelo semanal treinado.")
    # Somente artefatos gerados pelo backend podem chegar a este caminho.
    artefato = joblib.load(caminho)
    obrigatorios = {"tipo", "horizontes", "algoritmo", "modelo", "preprocessamento"}
    if not isinstance(artefato, dict) or not obrigatorios.issubset(artefato):
        raise ValueError("Artefato semanal incompleto ou inválido.")
    if (artefato["tipo"] != "multihorizonte" or
            artefato["horizontes"] != list(range(1, 8)) or
            artefato["algoritmo"] not in ("lgbm", "xgboost")):
        raise ValueError("Artefato semanal incompatível.")
    return artefato


def preparar_previsoes(execucao_id: str, loja_id: int):
    pasta = pasta_da_execucao(execucao_id)
    artefato = carregar_modelo_semanal(pasta.name)
    historico = ler_historico(pasta)
    entradas = gerar_entradas_futuras_loja(historico, loja_id)
    x = transformar_atributos(entradas, artefato["preprocessamento"])
    if len(x) != 7:
        raise ValueError("Foram geradas menos de sete entradas.")
    brutas = np.asarray(artefato["modelo"].predict(x), dtype=float).reshape(-1)
    if len(brutas) != 7 or not np.isfinite(brutas).all():
        raise ValueError("O modelo retornou previsões inválidas.")
    # Dias em que a loja fecha habitualmente (ex.: domingos) são previstos como 0.
    fechados = dias_fechados_habituais(historico, loja_id)
    return artefato, entradas, x, brutas, np.maximum(brutas, 0), fechados


def traduzir_erro(erro: Exception):
    if isinstance(erro, (FileNotFoundError, LookupError)):
        raise HTTPException(status_code=404, detail=str(erro)) from erro
    if isinstance(erro, (ValueError, KeyError, TypeError)):
        raise HTTPException(status_code=422, detail=str(erro)) from erro
    raise erro


@router.post("/{execucao_id}/lojas/{loja_id}/semanal")
def criar_previsao_semanal(execucao_id: str, loja_id: int = Path(gt=0)):
    try:
        artefato, entradas, _, _, valores, fechados = preparar_previsoes(execucao_id, loja_id)
        origem = entradas["data_origem"].iloc[0].strftime("%Y-%m-%d")
        existente = consultar_previsao_registrada(execucao_id, loja_id, origem)
        if existente is not None:
            return existente
        previsoes = [
            {"horizonte_dias": int(linha["horizonte_dias"]),
             "data_prevista": linha["data"].strftime("%Y-%m-%d"),
             "vendas_previstas": round(float(valores[indice]), 2)}
            for indice, (_, linha) in enumerate(entradas.iterrows())
        ]
        if [item["horizonte_dias"] for item in previsoes] != list(range(1, 8)):
            raise ValueError("Horizontes inconsistentes.")
        resposta = aplicar_fechamento_habitual({
            "execucao_id": execucao_id,
            "loja_id": loja_id,
            "data_origem": origem,
            "algoritmo": artefato["algoritmo"],
            "tipo_modelo": "multihorizonte",
            "horizonte_dias": 7,
            "previsoes": previsoes,
            "total_semanal_previsto": round(sum(p["vendas_previstas"] for p in previsoes), 2),
            "observacao": (
                "As sete previsões utilizam apenas informações conhecidas "
                "até a data de origem. Variáveis comerciais futuras "
                "desconhecidas não são utilizadas nesta versão."
            ),
        }, fechados)
        return registrar_previsao(execucao_id, resposta)
    except Exception as erro:
        traduzir_erro(erro)


@lru_cache(maxsize=3)
def carregar_explicador_semanal(execucao_id: str):
    return shap.TreeExplainer(
        carregar_modelo_semanal(execucao_id)["modelo"], model_output="raw"
    )


@router.post("/{execucao_id}/lojas/{loja_id}/semanal/explicacao/{dia}")
def explicar_previsao_semanal(
    execucao_id: str,
    loja_id: int = Path(gt=0),
    dia: int = Path(ge=1, le=7),
):
    try:
        artefato, entradas, x, valores_brutos, valores, fechados = preparar_previsoes(execucao_id, loja_id)
        indice = dia - 1
        linha = entradas.iloc[indice]
        dia_semana = int(linha["data"].dayofweek)
        if dia_semana in fechados:
            # Sem gráfico SHAP: a previsão do dia é 0 por regra, não pela saída do modelo.
            return {
                "execucao_id": execucao_id,
                "loja_id": loja_id,
                "data_origem": linha["data_origem"].strftime("%Y-%m-%d"),
                "data_prevista": linha["data"].strftime("%Y-%m-%d"),
                "horizonte_dias": dia,
                "algoritmo": artefato["algoritmo"],
                "vendas_previstas": 0.0,
                "fechado_previsto": True,
                "explicabilidade": None,
                "mensagem": (
                    f"A loja {loja_id} costuma fechar {NOS_DIAS[dia_semana]}; "
                    "por isso a previsão deste dia é 0 e não há explicação SHAP. "
                    + DESCRICAO_REGRA
                ),
            }
        x_dia = x.iloc[[indice]]
        explicacao = carregar_explicador_semanal(execucao_id)(x_dia)
        contribuicoes = np.asarray(explicacao.values, dtype=float)
        if contribuicoes.shape != (1, x_dia.shape[1]):
            raise ValueError("Formato SHAP incompatível.")
        contribuicoes = contribuicoes[0]
        bases = np.asarray(explicacao.base_values, dtype=float).reshape(-1)
        if len(bases) != 1:
            raise ValueError("Valor-base SHAP inválido.")
        valor_base = float(bases[0])
        bruto = float(valores_brutos[indice])
        reconstruida = valor_base + float(contribuicoes.sum())
        diferenca = abs(bruto - reconstruida)
        if not np.isfinite([valor_base, bruto, reconstruida, diferenca]).all() or not np.isfinite(contribuicoes).all():
            raise ValueError("Valores SHAP inválidos.")
        if not np.isclose(bruto, reconstruida, atol=0.1, rtol=1e-4):
            raise ValueError("SHAP não reconstruiu a saída do modelo.")
        itens = [
            {"atributo": str(coluna), "contribuicao": round(float(valor), 4)}
            for coluna, valor in zip(x_dia.columns, contribuicoes)
        ]
        itens.sort(key=lambda item: abs(item["contribuicao"]), reverse=True)
        return {
            "execucao_id": execucao_id,
            "loja_id": loja_id,
            "data_origem": linha["data_origem"].strftime("%Y-%m-%d"),
            "data_prevista": linha["data"].strftime("%Y-%m-%d"),
            "horizonte_dias": dia,
            "algoritmo": artefato["algoritmo"],
            "vendas_previstas": round(float(valores[indice]), 2),
            "fechado_previsto": False,
            "explicabilidade": {
                "metodo": "SHAP",
                "valor_base": round(valor_base, 2),
                "previsao_bruta": round(bruto, 2),
                "diferenca_reconstrucao": diferenca,
                "principais_contribuicoes": itens[:10],
                "observacao": (
                    "SHAP mostra contribuições à saída do modelo, não causalidade. "
                    "Se a saída for negativa, a previsão exibida é limitada a zero."
                ),
            },
        }
    except Exception as erro:
        traduzir_erro(erro)
