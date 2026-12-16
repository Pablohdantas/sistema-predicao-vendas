"""Persiste os baselines ingênuos sazonais t-7 e t-14 nos 9682 pares H7 (63 lojas).

Mesma regra de auditar_baselines_h7.py (raiz, não alterado): fechamento
explícito (Open=0) vale zero; dia sem registro fica ausente (e aborta, pois o
teste exige 100% de cobertura). t-7 = venda na data de origem; t-14 = venda em
data-alvo - 14 dias (= origem - 7), ambos conhecidos na origem.

  .venv/bin/python dados/scripts/revisao_banca/persistir_ingenuos_h7.py
"""
import argparse
from pathlib import Path

import pandas as pd

import comum as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--saida', type=Path, default=C.REVISAO / 'ingenuos_h7')
    ap.add_argument('--retomar', action='store_true')
    a = ap.parse_args()
    saida = C.preparar_saida(a.saida, a.retomar)
    p = pd.read_csv(C.ORIGINAL_H7 / 'previsoes_teste_h7_63_lojas.csv', parse_dates=['data_origem', 'data'])
    raw = pd.read_csv(C.DADOS / 'brutos' / 'train.csv', usecols=['Store', 'Date', 'Sales', 'Open'],
                      parse_dates=['Date'])
    raw = raw.loc[raw.Store.isin(p.loja_id.unique())].copy()
    raw.loc[raw.Open == 0, 'Sales'] = 0.0
    hist = raw.rename(columns={'Store': 'loja_id', 'Date': 'ref', 'Sales': 'v'})[['loja_id', 'ref', 'v']]
    out = p[['loja_id', 'data_origem', 'data', 'vendas']].copy()
    for lag, col in ((7, 'previsao_ingenuo_t7'), (14, 'previsao_ingenuo_t14')):
        out['ref'] = out['data'] - pd.Timedelta(days=lag)
        out = out.merge(hist.rename(columns={'v': col}), on=['loja_id', 'ref'], how='left',
                        validate='many_to_one').drop(columns='ref')
        if out[col].isna().any():
            raise ValueError(f'{col}: {int(out[col].isna().sum())} pares sem histórico.')
    if len(out) != 9682:
        raise ValueError('Esperados 9682 pares.')
    C.gravar_csv(out, saida / 'previsoes_ingenuos_h7_63_lojas.csv')
    resumo = {'tipo': 'REVISAO_BANCA_INGENUOS_H7', 'pares': len(out),
              'ingenuo_t7': C.metricas(out.vendas, out.previsao_ingenuo_t7),
              'ingenuo_t14': C.metricas(out.vendas, out.previsao_ingenuo_t14),
              'regra': 'Open=0 -> 0; t-7 = venda na origem; t-14 = venda em alvo-14 (origem-7).',
              'ambiente': C.ambiente()}
    C.gravar_json(resumo, saida / 'resumo_ingenuos_h7.json')
    print({k: round(resumo[k]['rmse'], 2) for k in ('ingenuo_t7', 'ingenuo_t14')})


if __name__ == '__main__':
    main()
