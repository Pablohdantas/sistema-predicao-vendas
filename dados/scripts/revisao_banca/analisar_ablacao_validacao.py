"""Por que a ablação piora +47-53% na validação e só +10-16% no teste? (só análise, sem treino)

Compara o perfil de cada dobra de validação com o do teste externo:
proporção de dias com promoção, feriado escolar, feriado, dezembro e semana de
Natal; nível e dispersão das vendas; concordância entre a promoção em t e em
t-7/t-14/t-28 (os lags de vendas só "carregam" a informação de promoção quando
o calendário promocional se repete); e o RMSE por dobra dos modelos com e sem
indicadores, lido dos relatórios já gravados.

  .venv/bin/python dados/scripts/revisao_banca/analisar_ablacao_validacao.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import comum as C


def main():
    saida = C.preparar_saida(C.REVISAO / 'analise_ablacao_validacao', retomar=True)
    treino, teste, dobras, amostra = C.carregar()
    raw = (pd.read_csv(C.DADOS / 'brutos' / 'train.csv', usecols=['Store', 'Date', 'Promo'], parse_dates=['Date'])
           .rename(columns={'Store': 'loja_id', 'Date': 'ref', 'Promo': 'p'}))

    def perfil(df, nome):
        d = df['data']
        out = {'conjunto': nome, 'linhas': len(df), 'inicio': str(d.min().date()), 'fim': str(d.max().date()),
               'promocao_pct': 100 * df.promocao.mean(), 'feriado_escolar_pct': 100 * df.feriado_escolar.mean(),
               'feriado_pct': 100 * df.feriado.mean(), 'dezembro_pct': 100 * (d.dt.month == 12).mean(),
               'semana_natal_pct': 100 * ((d.dt.month == 12) & d.dt.day.between(18, 31)).mean(),
               'vendas_media': df.vendas.mean(), 'vendas_dp': df.vendas.std()}
        for lag in (7, 14, 28):
            x = df[['loja_id', 'data', 'promocao']].assign(ref=df['data'] - pd.Timedelta(days=lag)).merge(
                raw, on=['loja_id', 'ref'], how='left')
            ok = x.p.notna()
            out[f'promo_igual_t_menos_{lag}_pct'] = 100 * (x.loc[ok, 'promocao'] == x.loc[ok, 'p']).mean()
        return out

    linhas = [perfil(treino.iloc[vi], f'validacao_dobra_{i}') for i, (_, vi) in enumerate(dobras, 1)]
    linhas += [perfil(teste, 'teste_todas_lojas'), perfil(teste[teste.loja_id.isin(amostra)], 'teste_63_lojas')]
    tab = pd.DataFrame(linhas)

    def rmse_dobras(rel_path: Path, algoritmo='xgboost'):
        r = json.loads(rel_path.read_text(encoding='utf-8'))
        res = [x for x in r['resultados_validacao'] if x['algoritmo'] == algoritmo][0]
        return [x['rmse'] for x in res['melhor']['dobras']], r['teste_todas_lojas']['rmse'], r['teste_63_lojas']['rmse']

    com, com_t, com_63 = rmse_dobras(C.REVISAO / 'h7_config_original_completos' / 'relatorio_h7.json')
    sem, sem_t, sem_63 = rmse_dobras(C.REVISAO / 'h7_config_original_sem_indicadores' / 'relatorio_h7.json')
    tab['rmse_com_indicadores'] = com + [com_t, com_63]
    tab['rmse_sem_indicadores'] = sem + [sem_t, sem_63]
    tab['piora_pct'] = 100 * (tab.rmse_sem_indicadores / tab.rmse_com_indicadores - 1)
    corr = float(np.corrcoef(tab.promo_igual_t_menos_14_pct[:4], tab.piora_pct[:4])[0, 1])
    C.gravar_csv(tab, saida / 'perfil_dobras_vs_teste.csv')
    C.gravar_json({'tipo': 'REVISAO_BANCA_ANALISE_ABLACAO_VALIDACAO', 'tabela': tab.to_dict(orient='records'),
                   'modelos': 'XGBoost com a configuração vencedora original, com e sem os 5 indicadores (sem busca)',
                   'correlacao_dobras_concordancia_t14_vs_piora': corr,
                   'ambiente': C.ambiente()}, saida / 'analise_ablacao_validacao.json')
    pd.set_option('display.width', 250)
    print(tab.round(1).to_string(index=False))
    print(f'Correlação (4 dobras) entre concordância promo t/t-14 e piora: {corr:.2f}')


if __name__ == '__main__':
    main()
