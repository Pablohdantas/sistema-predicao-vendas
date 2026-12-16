"""Calendário habitual de funcionamento por loja, inferido do próprio histórico.

O template CSV traz uma linha por loja e dia operado; dias de fechamento
simplesmente não aparecem (ou aparecem com vendas = 0). O modelo
multihorizonte, porém, prevê os sete dias do calendário. Esta regra evita
prever vendas em dias da semana em que a loja costuma fechar (ex.: domingos).

Regra: para cada loja, um dia da semana é "fechado habitualmente" quando a
loja teve dia operado (registro com vendas > 0) em menos de 10% das
ocorrências desse dia da semana entre a primeira e a última data do seu
histórico. Nesses dias a previsão operacional é 0 e marcada com
``fechado_previsto: true``. A regra só afeta a previsão servida/registrada;
a avaliação do teste externo (só dias abertos) não é alterada.
"""
from __future__ import annotations

import pandas as pd

LIMIAR_FECHAMENTO_HABITUAL = 0.10
NOMES_DIAS = ("segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
              "sexta-feira", "sábado", "domingo")
NOS_DIAS = ("às segundas-feiras", "às terças-feiras", "às quartas-feiras", "às quintas-feiras",
            "às sextas-feiras", "aos sábados", "aos domingos")
DESCRICAO_REGRA = (
    "Dia da semana em que a loja operou em menos de 10% das semanas do "
    "histórico; a previsão é 0."
)


def frequencia_abertura(dados: pd.DataFrame, loja_id: int) -> dict[int, float]:
    """Fração de ocorrências de cada dia da semana (0=segunda) com dia operado."""
    ids = pd.to_numeric(dados["loja_id"], errors="coerce")
    loja = dados.loc[ids == loja_id, ["data", "vendas"]]
    if loja.empty:
        return {}
    datas = pd.to_datetime(loja["data"], format="%Y-%m-%d", errors="coerce")
    vendas = pd.to_numeric(loja["vendas"], errors="coerce")
    validas = datas.notna()
    if not validas.any():
        return {}
    calendario = pd.date_range(datas[validas].min(), datas[validas].max(), freq="D")
    ocorrencias = pd.Series(calendario.dayofweek).value_counts()
    abertos = pd.DatetimeIndex(datas[validas & (vendas > 0)].unique())
    operados = pd.Series(abertos.dayofweek).value_counts()
    return {
        int(dia): float(operados.get(dia, 0) / total)
        for dia, total in ocorrencias.items()
        if total > 0
    }


def dias_fechados_habituais(
    dados: pd.DataFrame,
    loja_id: int,
    limiar: float = LIMIAR_FECHAMENTO_HABITUAL,
) -> set[int]:
    """Dias da semana (0=segunda ... 6=domingo) em que a loja fecha habitualmente."""
    return {dia for dia, fracao in frequencia_abertura(dados, loja_id).items() if fracao < limiar}


def aplicar_fechamento_habitual(previsao: dict, fechados: set[int]) -> dict:
    """Zera e marca os dias fechados habitualmente numa previsão semanal.

    Aceita itens com ``data`` (formato interno do pipeline) ou ``data_prevista``
    (contrato público). Recalcula o total semanal.
    """
    itens = []
    for item in previsao["previsoes"]:
        data = pd.Timestamp(item.get("data_prevista", item.get("data")))
        fechado = int(data.dayofweek) in fechados
        novo = dict(item)
        novo["fechado_previsto"] = fechado
        if fechado:
            novo["vendas_previstas"] = 0.0
        itens.append(novo)
    resultado = dict(previsao)
    resultado["previsoes"] = itens
    resultado["total_semanal_previsto"] = round(sum(float(i["vendas_previstas"]) for i in itens), 2)
    resultado["dias_fechados_habituais"] = [NOMES_DIAS[d] for d in sorted(fechados)]
    resultado["regra_fechamento_habitual"] = DESCRICAO_REGRA
    return resultado
