"""Diebold-Mariano H7 revisado: 3 modelos x todas as referências, com HLN e Holm.

Modelos (previsões nos mesmos 9682 pares das 63 lojas):
  lightgbm_final            revisao_banca/h7_busca_completos (modelo final do TCC)
  xgboost_sem_indicadores   revisao_banca/h7_busca_sem_indicadores (ablação)
  xgboost_original          cientifico_h7_flaml (experimento original)
Referências:
  arima_original, arima_dias_abertos, arima_sazonal_m7,
  sarimax_promocao_original, sarimax_promocao_m7 (corrigido, D=1),
  ingenuo_t7, ingenuo_t14

Para cada (modelo, referência):
  d_i = L(erro_ref) - L(erro_modelo) por par; d_t = média entre lojas por
  origem diária (183 origens consecutivas), como no teste original.
  H1 unilateral: o modelo tem perda esperada menor (E[d_t] > 0).
  Principal: DM com variância de longo prazo retangular até h-1 = 6
  (Diebold & Mariano, 1995) + correção de Harvey, Leybourne & Newbold (1997)
  e distribuição t com n-1 g.l. Se a variância retangular não for positiva,
  usa Newey-West/Bartlett (registrado em 'variancia_usada').
  Também reporta a estatística do teste original (Bartlett, normal) para continuidade.
  Correção de Holm sobre a família de 21 testes (perda quadrática = principal);
  perda absoluta reportada como análise de sensibilidade, com Holm próprio.

  .venv/bin/python dados/scripts/revisao_banca/diebold_mariano_revisao.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import comum as C

R = C.REVISAO
E = C.EXPERIMENTOS
CHAVES = ['loja_id', 'data_origem', 'data']
H = 7

MODELOS = {
    'lightgbm_final': (R / 'h7_busca_completos' / 'previsoes_teste_h7_63_lojas.csv', 'vendas_previstas'),
    'xgboost_sem_indicadores': (R / 'h7_busca_sem_indicadores' / 'previsoes_teste_h7_63_lojas.csv', 'vendas_previstas'),
    'xgboost_original': (E / 'cientifico_h7_flaml' / 'previsoes_teste_h7_63_lojas.csv', 'vendas_previstas'),
}
REFERENCIAS = {
    'arima_original': (E / 'baselines_h7' / 'arima' / 'comparacao_arima_h7_63_lojas.csv', 'previsao_arima'),
    'arima_dias_abertos': (R / 'arima_dias_abertos' / 'comparacao_arima_dias_abertos_h7.csv', 'previsao_arima'),
    'arima_sazonal_m7': (R / 'arima_sazonal_m7' / 'comparacao_arima_sazonal_m7_h7.csv', 'previsao_arima'),
    'sarimax_promocao_original': (E / 'baselines_h7' / 'sarimax_promocao_complementar' / 'completo'
                                  / 'comparacao_sarimax_h7_promocao.csv', 'previsao_sarimax_promocao'),
    'sarimax_promocao_m7': (R / 'arima_sazonal_m7_promocao' / 'comparacao_arima_sazonal_m7_promocao_h7.csv',
                            'previsao_arima'),
    'ingenuo_t7': (R / 'ingenuos_h7' / 'previsoes_ingenuos_h7_63_lojas.csv', 'previsao_ingenuo_t7'),
    'ingenuo_t14': (R / 'ingenuos_h7' / 'previsoes_ingenuos_h7_63_lojas.csv', 'previsao_ingenuo_t14'),
}


def carregar() -> pd.DataFrame:
    base = None
    for nome, (arq, col) in {**MODELOS, **REFERENCIAS}.items():
        df = pd.read_csv(arq, parse_dates=['data_origem', 'data'])[CHAVES + ['vendas', col]]
        df = df.rename(columns={col: nome, 'vendas': f'vendas_{nome}'})
        if len(df) != 9682 or df.duplicated(CHAVES).any() or not np.isfinite(df[nome]).all():
            raise ValueError(f'{nome}: arquivo não tem 9682 pares únicos e finitos ({arq}).')
        base = df if base is None else base.merge(df, on=CHAVES, how='inner', validate='1:1')
    if len(base) != 9682:
        raise ValueError('Pareamento entre modelos e referências perdeu observações.')
    vcols = [c for c in base.columns if c.startswith('vendas_')]
    if not np.allclose(base[vcols].to_numpy(), base[[vcols[0]]].to_numpy(), atol=1e-6):
        raise ValueError('Vendas reais divergentes entre arquivos.')
    base['vendas'] = base[vcols[0]]
    return base.drop(columns=vcols)


def autocov(x, lag):
    c = x - x.mean()
    return float(np.dot(c[lag:], c[:len(c) - lag]) / len(c))


def dm(base: pd.DataFrame, modelo: str, ref: str, perda: str) -> dict:
    y = base['vendas'].to_numpy(float)
    em, er = y - base[modelo].to_numpy(float), y - base[ref].to_numpy(float)
    L = (lambda e: e ** 2) if perda == 'quadratica' else np.abs
    serie = pd.Series(L(er) - L(em)).groupby(base['data_origem'].to_numpy()).mean().sort_index()
    datas = pd.date_range(serie.index.min(), serie.index.max(), freq='D')
    if not pd.DatetimeIndex(serie.index).equals(datas):
        raise ValueError('Origens não formam sequência diária contínua.')
    d = serie.to_numpy(float)
    n = len(d)
    g = [autocov(d, k) for k in range(H)]
    lrv_ret = g[0] + 2 * sum(g[1:])
    lrv_bart = g[0] + 2 * sum((1 - k / H) * g[k] for k in range(1, H))
    if lrv_ret > 0:
        lrv, usada = lrv_ret, 'retangular_lag_6'
    else:
        lrv, usada = lrv_bart, 'newey_west_bartlett_lag_6 (retangular não positiva)'
    dm_stat = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * H + H * (H - 1) / n) / n)
    t_hln = float(dm_stat * hln)
    z_orig = float(d.mean() / np.sqrt(lrv_bart / n))
    return {'modelo': modelo, 'referencia': ref, 'perda': perda, 'origens': n, 'pares': int(len(base)),
            'rmse_modelo': float(np.sqrt(np.mean(em ** 2))), 'rmse_referencia': float(np.sqrt(np.mean(er ** 2))),
            'mae_modelo': float(np.mean(np.abs(em))), 'mae_referencia': float(np.mean(np.abs(er))),
            'reducao_rmse_pct': float(100 * (1 - np.sqrt(np.mean(em ** 2)) / np.sqrt(np.mean(er ** 2)))),
            'media_diferencial': float(d.mean()), 'variancia_usada': usada,
            'estatistica_hln_t': t_hln, 'gl': n - 1,
            'p_unilateral': float(stats.t.sf(t_hln, n - 1)),
            'p_bilateral': float(2 * stats.t.sf(abs(t_hln), n - 1)),
            'z_bartlett_normal_como_original': z_orig,
            'p_unilateral_como_original': float(stats.norm.sf(z_orig))}


def holm(p: np.ndarray) -> np.ndarray:
    ordem = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    corrente = 0.0
    for i, idx in enumerate(ordem):
        corrente = max(corrente, min(1.0, (m - i) * p[idx]))
        ajust[idx] = corrente
    return ajust


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--saida', type=Path, default=R / 'diebold_mariano')
    ap.add_argument('--retomar', action='store_true')
    ap.add_argument('--alfa', type=float, default=0.05)
    a = ap.parse_args()
    saida = C.preparar_saida(a.saida, a.retomar)
    base = carregar()
    linhas = []
    for perda in ('quadratica', 'absoluta'):
        fam = [dm(base, m, r, perda) for m in MODELOS for r in REFERENCIAS]
        adj = holm(np.array([x['p_unilateral'] for x in fam]))
        for x, pa in zip(fam, adj):
            x['p_holm'] = float(pa)
            x['rejeita_h0_holm'] = bool(pa < a.alfa)
        linhas += fam
    tab = pd.DataFrame(linhas)
    C.gravar_csv(tab, saida / 'diebold_mariano_h7_revisao.csv')
    C.gravar_json({
        'tipo': 'REVISAO_BANCA_DIEBOLD_MARIANO_H7', 'alfa': a.alfa, 'horizonte': H,
        'pares': int(len(base)), 'origens': int(base.data_origem.nunique()),
        'modelos': {k: str(v[0].relative_to(C.ROOT)) for k, v in MODELOS.items()},
        'referencias': {k: str(v[0].relative_to(C.ROOT)) for k, v in REFERENCIAS.items()},
        'metodo': ['d_t = média entre lojas de L(ref) - L(modelo) por origem diária (183 origens).',
                   'H1 unilateral: modelo com menor perda esperada.',
                   'Variância de longo prazo retangular até lag h-1=6; correção HLN (1997); t com n-1 g.l.',
                   'Holm sobre a família de 21 testes por função de perda; quadrática = principal.',
                   'z_bartlett_normal_como_original reproduz o procedimento do teste original para continuidade.'],
        'familia_quadratica_rejeita_todas': bool(tab.loc[tab.perda == 'quadratica', 'rejeita_h0_holm'].all()),
        'familia_absoluta_rejeita_todas': bool(tab.loc[tab.perda == 'absoluta', 'rejeita_h0_holm'].all()),
        'resultados': linhas, 'ambiente': C.ambiente()}, saida / 'diebold_mariano_h7_revisao.json')
    pd.set_option('display.width', 220)
    print(tab[['perda', 'modelo', 'referencia', 'rmse_modelo', 'rmse_referencia', 'reducao_rmse_pct',
               'estatistica_hln_t', 'p_unilateral', 'p_holm', 'rejeita_h0_holm']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
