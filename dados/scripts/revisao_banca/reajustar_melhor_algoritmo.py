"""Reajusta no treino completo a melhor configuração de UM algoritmo de uma busca
já concluída (ex.: o melhor XGBoost quando o vencedor geral foi outro) e grava
previsões/relatório numa pasta própria sob revisao_banca.

  .venv/bin/python dados/scripts/revisao_banca/reajustar_melhor_algoritmo.py \
      --busca dados/processados/experimentos/revisao_banca/h7_busca_completos --algoritmo xgboost
"""
import argparse
import json
from pathlib import Path

import numpy as np

import comum as C
from executar_h7_revisao import modelo, recortes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--busca', type=Path, required=True)
    p.add_argument('--algoritmo', required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--retomar', action='store_true')
    a = p.parse_args()
    rel = json.loads((a.busca / 'relatorio_h7.json').read_text(encoding='utf-8'))
    busca = json.loads((a.busca / f'busca_{a.algoritmo}.json').read_text(encoding='utf-8'))
    config, numericas = busca['melhor']['configuracao'], rel['atributos_numericos']
    saida = C.preparar_saida(a.busca.parent / f'{a.busca.name}_{a.algoritmo}_melhor', a.retomar)
    treino, teste, _, amostra = C.carregar()
    x_tr, x_te = C.preparar(treino, teste, numericas)
    m = modelo(a.algoritmo, config, a.threads)
    m.fit(x_tr, treino['vendas'].to_numpy())
    df = teste[C.META + ['vendas', 'promocao', 'feriado', 'feriado_escolar']].copy()
    df['horizonte_dias'] = 7
    df['vendas_previstas'] = np.asarray(m.predict(x_te), dtype=float)
    df_63 = df.loc[df.loja_id.isin(amostra)]
    cols = ['loja_id', 'data_origem', 'data', 'horizonte_dias', 'vendas', 'vendas_previstas']
    relatorio = {'tipo': 'REVISAO_BANCA_H7_REAJUSTE_MELHOR_ALGORITMO', 'busca_origem': a.busca.name,
                 'algoritmo': a.algoritmo, 'configuracao': config, 'atributos_numericos': numericas,
                 'rmse_validacao': busca['melhor']['rmse'],
                 'teste_todas_lojas': C.metricas(df.vendas, df.vendas_previstas),
                 'teste_63_lojas': C.metricas(df_63.vendas, df_63.vendas_previstas),
                 'teste_63_lojas_por_subgrupo': recortes(df_63), 'ambiente': C.ambiente()}
    import joblib
    joblib.dump({'modelo': m, 'algoritmo': a.algoritmo, 'configuracao': config,
                 'colunas_features': x_tr.columns.tolist(), 'atributos_numericos': numericas},
                saida / 'modelo_avaliacao_externa_h7.joblib')
    C.gravar_csv(df[cols], saida / 'previsoes_teste_h7_todas_lojas.csv')
    C.gravar_csv(df_63[cols], saida / 'previsoes_teste_h7_63_lojas.csv')
    C.gravar_json(relatorio, saida / 'relatorio_h7.json')
    print(json.dumps({k: relatorio[k] for k in ('rmse_validacao', 'teste_63_lojas', 'teste_todas_lojas')}, indent=2))


if __name__ == '__main__':
    main()
