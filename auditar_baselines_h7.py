#!/usr/bin/env python3
"""Auditoria somente de leitura de baselines sazonais H7 da base Rossmann.

Coloque na raiz de sistema-predicao-vendas e execute:
    python auditar_baselines_h7.py

Não altera dados, código, modelos, resultados ou checkpoints.
Compara t-7 e t-14 nos MESMOS pares elegíveis do experimento H7.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
PROCESSADOS = RAIZ / "dados" / "processados"
ATRIBUTOS = PROCESSADOS / "atributos_h7.csv"
AMOSTRA = PROCESSADOS / "amostra_arima.csv"
BRUTOS = RAIZ / "dados" / "brutos" / "train.csv"
CORTE = pd.Timestamp("2015-01-23")
RMSE_T7_RELATADO = 3135.73


def metricas(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if not len(y):
        return None
    erros = y - p
    denominador = np.sum((y - np.mean(y)) ** 2)
    validos_rmspe = y > 0
    return {
        "n": len(y),
        "RMSE": np.sqrt(np.mean(erros ** 2)),
        "MAE": np.mean(np.abs(erros)),
        "R2": 1.0 - np.sum(erros ** 2) / denominador if denominador > 0 else np.nan,
        "RMSPE_%": 100.0 * np.sqrt(np.mean((erros[validos_rmspe] / y[validos_rmspe]) ** 2)) if np.any(validos_rmspe) else np.nan,
    }


def imprimir_metricas(titulo, dados, coluna):
    m = metricas(dados["vendas"], dados[coluna])
    if m is None:
        print(f"{titulo}: nenhum par comparavel")
        return
    print(f"{titulo:35} n={m['n']:5d}  RMSE={m['RMSE']:9.2f}  MAE={m['MAE']:9.2f}  R2={m['R2']:7.4f}  RMSPE={m['RMSPE_%']:7.2f}%")


def main():
    print("=== P03/P05 - AUDITORIA SAZONAL H7 (SOMENTE LEITURA) ===")
    faltantes = [str(p) for p in (ATRIBUTOS, AMOSTRA, BRUTOS) if not p.is_file()]
    if faltantes:
        raise SystemExit("Arquivos ausentes:\n" + "\n".join(faltantes))

    amostra = pd.read_csv(AMOSTRA, usecols=["loja_id"])
    lojas = set(pd.to_numeric(amostra["loja_id"], errors="raise").astype(int))
    print(f"Lojas da amostra fixa: {len(lojas)} (esperado: 63)")
    if len(lojas) != 63:
        print("ATENCAO: amostra diferente de 63 lojas; nao interpretar como reproducao do resultado publicado.")

    colunas = ["loja_id", "data", "data_origem", "vendas", "promocao"]
    atributos = pd.read_csv(
        ATRIBUTOS,
        usecols=colunas,
        parse_dates=["data", "data_origem"],
        low_memory=False,
    )
    atributos["loja_id"] = pd.to_numeric(atributos["loja_id"], errors="raise").astype(int)
    teste = atributos.loc[
        atributos["loja_id"].isin(lojas) & (atributos["data_origem"] >= CORTE),
        colunas,
    ].copy()
    del atributos
    teste["vendas"] = pd.to_numeric(teste["vendas"], errors="raise")
    teste["promocao"] = pd.to_numeric(teste["promocao"], errors="coerce")
    if teste.duplicated(["loja_id", "data_origem", "data"]).any():
        raise ValueError("Existem pares H7 duplicados: interrompendo a auditoria.")
    if not (teste["data"] - teste["data_origem"]).eq(pd.Timedelta(days=7)).all():
        raise ValueError("Há previsoes com horizonte diferente de sete dias.")
    print(f"Pares H7 amostrados: {len(teste)} (esperado: 9.682)")
    print(f"Origens distintas: {teste['data_origem'].nunique()} (esperado: 183)")
    print(f"Lojas presentes: {teste['loja_id'].nunique()} (esperado: 63)")
    if len(teste) != 9682 or teste["data_origem"].nunique() != 183:
        print("ATENCAO: contagens diferentes do texto. Conferir alinhamento dos pares antes de interpretar comparacoes.")

    raw = pd.read_csv(
        BRUTOS,
        usecols=["Store", "Date", "Sales", "Open", "Promo"],
        parse_dates=["Date"],
        low_memory=False,
    ).rename(columns={"Store": "loja_id", "Date": "data", "Sales": "venda_raw", "Open": "aberta", "Promo": "promo_raw"})
    raw = raw.loc[raw["loja_id"].isin(lojas) & raw["data"].between("2015-01-01", "2015-07-31")].copy()
    if raw.duplicated(["loja_id", "data"]).any():
        raise ValueError("Historico bruto possui duplicatas por loja/data.")
    # Fechamentos explicitamente identificados = zero; dias sem registro permanecem ausentes.
    raw.loc[raw["aberta"] == 0, "venda_raw"] = 0.0

    alvo = raw[["loja_id", "data", "venda_raw", "promo_raw", "aberta"]].rename(
        columns={"venda_raw": "vendas_alvo_raw", "promo_raw": "promo_alvo", "aberta": "aberta_alvo"}
    )
    pares = teste.merge(alvo, on=["loja_id", "data"], how="left", validate="many_to_one")
    confere_alvo = pares["vendas_alvo_raw"].notna()
    diferencas_vendas = (pares.loc[confere_alvo, "vendas"] - pares.loc[confere_alvo, "vendas_alvo_raw"]).abs().gt(1e-6).sum()
    print(f"Vendas-alvo divergentes do train.csv: {diferencas_vendas} / {confere_alvo.sum()}")

    hist7 = raw[["loja_id", "data", "venda_raw", "promo_raw"]].rename(
        columns={"data": "data_origem", "venda_raw": "prev_t7", "promo_raw": "promo_t7"}
    )
    pares = pares.merge(hist7, on=["loja_id", "data_origem"], how="left", validate="many_to_one")
    pares["data_t14"] = pares["data"] - pd.Timedelta(days=14)
    hist14 = raw[["loja_id", "data", "venda_raw", "promo_raw"]].rename(
        columns={"data": "data_t14", "venda_raw": "prev_t14", "promo_raw": "promo_t14"}
    )
    pares = pares.merge(hist14, on=["loja_id", "data_t14"], how="left", validate="many_to_one")

    validos7 = pares["vendas"].notna() & pares["prev_t7"].notna()
    validos14 = pares["vendas"].notna() & pares["prev_t14"].notna()
    comuns = pares.loc[validos7 & validos14].copy()
    print(f"Dias sem historico t-7: {(~validos7).sum()}")
    print(f"Dias sem historico t-14: {(~validos14).sum()}")
    print(f"Pares comuns t-7 / t-14: {len(comuns)}")
    print("\n=== METRICAS SAZONAIS ===")
    imprimir_metricas("Ingenuo t-7 - todos disponiveis", pares.loc[validos7], "prev_t7")
    imprimir_metricas("Ingenuo t-14 - todos disponiveis", pares.loc[validos14], "prev_t14")
    imprimir_metricas("Ingenuo t-7 - mesmos pares", comuns, "prev_t7")
    imprimir_metricas("Ingenuo t-14 - mesmos pares", comuns, "prev_t14")
    if len(comuns) == 9682:
        m7 = metricas(comuns["vendas"], comuns["prev_t7"])
        print(f"Diferenca absoluta RMSE t-7 x valor relatado ({RMSE_T7_RELATADO:.2f}): {abs(m7['RMSE']-RMSE_T7_RELATADO):.2f}")
    else:
        print("ATENCAO: amostras incompletas; o RMSE daqui pode nao corresponder ao benchmark publicado.")

    print("\n=== PROMOCOES NAS DATAS ===")
    c = comuns.dropna(subset=["promo_alvo", "promo_t7", "promo_t14"])
    if len(c):
        acerto_h7 = (c["promocao"] == c["promo_alvo"]).mean()
        muda7 = c["promo_alvo"].ne(c["promo_t7"])
        muda14 = c["promo_alvo"].ne(c["promo_t14"])
        print(f"Indicador H7 igual ao dia-alvo: {acerto_h7:.1%} em {len(c)} pares")
        print(f"Promocao diferente da data t-7: {muda7.mean():.1%} dos pares")
        print(f"Promocao diferente da data t-14: {muda14.mean():.1%} dos pares")
        imprimir_metricas("t-7 quando promocao mudou", c.loc[muda7], "prev_t7")
        imprimir_metricas("t-7 quando promocao nao mudou", c.loc[~muda7], "prev_t7")
        imprimir_metricas("t-14 quando promocao mudou", c.loc[muda14], "prev_t14")
        imprimir_metricas("t-14 quando promocao nao mudou", c.loc[~muda14], "prev_t14")
    else:
        print("Sem pares com os indicadores promocionais disponiveis.")

    print("\nCONCLUSAO DO SCRIPT: diagnostico descritivo dos baselines t-7/t-14.")
    print("Nao testa causalidade; nao retreina SARIMAX/XGBoost; nao altera o experimento original.")


if __name__ == "__main__":
    main()
