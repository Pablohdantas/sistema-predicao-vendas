#!/usr/bin/env python3
"""Auditoria M11: lacuna de registros de 2014 na base bruta Rossmann.

Uso, a partir da raiz do repositório:
    python dados/scripts/auditar_lacuna_rossmann_2014.py dados/brutos/train.csv

Este script não altera dados, treina modelos, nem reexecuta os experimentos.
Ele mede ausência de LINHAS no arquivo bruto, não fechamento de lojas.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

INICIO_LACUNA = pd.Timestamp("2014-07-01")
FIM_LACUNA = pd.Timestamp("2014-12-31")
FIM_TREINO = pd.Timestamp("2015-01-23")


def fmt_pct(numerador: int, denominador: int) -> str:
    return f"{100 * numerador / denominador:.2f}%" if denominador else "N/A"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Caminho do train.csv ORIGINAL da Rossmann")
    args = parser.parse_args()

    if not args.csv.is_file():
        parser.error(f"Arquivo não encontrado: {args.csv}")

    try:
        dados = pd.read_csv(
            args.csv,
            usecols=["Store", "Date", "Open", "Sales"],
            parse_dates=["Date"],
            dtype={"Store": "int32", "Open": "float32", "Sales": "float32"},
        )
    except (ValueError, KeyError) as erro:
        parser.error(f"Esperadas as colunas Store, Date, Open e Sales no CSV bruto: {erro}")

    if dados["Date"].isna().any() or dados["Store"].isna().any():
        parser.error("O CSV contém Store ou Date ausentes/inválidos")
    duplicados = dados.duplicated(["Store", "Date"]).sum()
    if duplicados:
        parser.error(f"Foram encontrados {duplicados} pares Store/Date duplicados; auditar antes")

    intervalo = pd.date_range(INICIO_LACUNA, FIM_LACUNA, freq="D")
    intervalo_dias = len(intervalo)
    lojas = set(dados["Store"].unique())

    antes = set(dados.loc[dados["Date"] < INICIO_LACUNA, "Store"])
    depois = set(dados.loc[dados["Date"] > FIM_LACUNA, "Store"])
    durante = set(
        dados.loc[dados["Date"].between(INICIO_LACUNA, FIM_LACUNA), "Store"]
    )
    elegiveis = antes & depois
    sem_linhas = sorted(elegiveis - durante)
    outras_sem_linhas = sorted(lojas - durante - set(sem_linhas))

    dados_lacuna = dados.loc[
        dados["Date"].between(INICIO_LACUNA, FIM_LACUNA)
    ].copy()
    fechados = int((dados_lacuna["Open"] == 0).sum())
    abertos = int((dados_lacuna["Open"] == 1).sum())

    print("=" * 72)
    print("M11 | AUDITORIA DA LACUNA JULHO–DEZEMBRO/2014 | ROSSMANN")
    print("=" * 72)
    print(f"Arquivo: {args.csv.resolve()}")
    print(f"Linhas brutas: {len(dados):,} | Lojas: {len(lojas):,}")
    print(f"Período da base: {dados['Date'].min().date()} a {dados['Date'].max().date()}")
    print(f"Intervalo examinado: {INICIO_LACUNA.date()} a {FIM_LACUNA.date()} ({intervalo_dias} dias)")
    print(f"Lojas com registros antes E depois do intervalo: {len(elegiveis)}")
    print(f"Lojas SEM NENHUMA linha nesse intervalo, com registros antes/depois: {len(sem_linhas)}")
    print(f"Lojas também sem linhas, sem histórico em ambos os lados: {len(outras_sem_linhas)}")
    print(f"Linhas presentes no intervalo (outras lojas): {len(dados_lacuna):,}")
    print(f"  - linhas com Open=0 (fechamento EXPLÍCITO): {fechados:,}")
    print(f"  - linhas com Open=1: {abertos:,}")
    print(f"  - ausência de linha NÃO equivale a Open=0: são conceitos diferentes")
    print(f"Total de dias-loja sem registro para o grupo identificado: {len(sem_linhas) * intervalo_dias:,}")
    print("IDs de lojas com ausência integral (lista completa):")
    print(", ".join(map(str, sem_linhas)) if sem_linhas else "Nenhuma")

    print("\n--- CHECAGEM DE COBERTURA MENSAL DO GRUPO ---")
    if sem_linhas:
        grupo = dados[dados["Store"].isin(sem_linhas)].copy()
        meses = pd.period_range("2014-06", "2015-02", freq="M")
        grupo["mes"] = grupo["Date"].dt.to_period("M")
        cont = grupo.groupby("mes").agg(lojas_com_linhas=("Store", "nunique"), linhas=("Store", "size"))
        for mes in meses:
            if mes in cont.index:
                print(f"{mes}: lojas={int(cont.loc[mes, 'lojas_com_linhas'])}, linhas={int(cont.loc[mes, 'linhas'])}")
            else:
                print(f"{mes}: lojas=0, linhas=0")
    else:
        print("Grupo não encontrado; conferir origem e intervalo do arquivo")

    # Verifica disponibilidade CALENDÁRICA de observações, não os atributos
    # efetivamente calculados no pipeline científico (não reproduz o pipeline).
    print("\n--- DISPONIBILIDADE DE HISTÓRICO NO TREINO DE JANEIRO/2015 ---")
    janeiro = dados.loc[
        dados["Date"].between(pd.Timestamp("2015-01-01"), FIM_TREINO),
        ["Store", "Date"],
    ].copy()
    janeiro["grupo"] = janeiro["Store"].isin(sem_linhas).map({True: "lojas_com_lacuna", False: "demais_lojas"})
    indice = pd.MultiIndex.from_frame(dados[["Store", "Date"]])
    for atraso in [7, 14, 21, 28]:
        procurar = janeiro[["Store", "Date"]].copy()
        procurar["Date"] -= pd.Timedelta(days=atraso)
        janeiro[f"presente_{atraso}"] = pd.MultiIndex.from_frame(procurar).isin(indice)

    for grupo, sub in janeiro.groupby("grupo", sort=True):
        print(f"{grupo}: {len(sub):,} linhas de jan/2015 até o corte {FIM_TREINO.date()}")
        for atraso in [7, 14, 21, 28]:
            acertos = int(sub[f"presente_{atraso}"].sum())
            print(f"   data - {atraso:2d} dias com linha bruta: {acertos:,}/{len(sub):,} ({fmt_pct(acertos, len(sub))})")

    print("\nINTERPRETAÇÃO: ausência prolongada pode reduzir histórico disponível")
    print("para defasagens/médias móveis após a retomada. As porcentagens acima")
    print("medem apenas a existência da linha na data de defasagem; NÃO são")
    print("taxas de valores ausentes reais do arquivo atributos_h7.csv e NÃO")
    print("demonstram impacto causal sobre RMSE, SHAP ou teste ADF.")
    print("A causa da lacuna (ex.: fechamento/reforma) NÃO é inferível só do CSV.")


if __name__ == "__main__":
    main()
