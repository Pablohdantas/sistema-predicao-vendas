"""H2 revisado: estabilidade SHAP com subamostras DISJUNTAS e entre RETREINAMENTOS.

  .venv/bin/python -u dados/scripts/revisao_banca/avaliar_shap_h2_revisao.py \
      --modelo dados/processados/experimentos/revisao_banca/h7_busca_completos --nome lightgbm_final

Etapas (todas sobre os 9682 pares de teste das 63 lojas):
 1. Reconstrói as matrizes com o mesmo preparo do treino e confere que o modelo
    salvo reproduz as previsões gravadas.
 2. Subamostras disjuntas: as linhas de cada loja são embaralhadas (semente 42)
    e repartidas em K=10 blocos (np.array_split), de modo que cada linha
    pertence a exatamente um bloco e todo bloco tem ~1/10 de cada loja.
    Para cada bloco: média de |SHAP| (TreeSHAP exato, checagem de aditividade).
    Estabilidade: Spearman, Kendall tau-b e sobreposição top-5/top-10 em
    todos os 45 pares de blocos.
 3. Retreinamentos: a configuração vencedora é reajustada no treino completo
    com 10 sementes (42..51); a semente altera o bagging de linhas e a
    amostragem de colunas. Média de |SHAP| em todos os 9682 pares para cada
    modelo; mesmas métricas de concordância nos 45 pares de modelos, além da
    dispersão do RMSE de teste.
 4. Concordância SHAP x importância por permutação (como no original:
    32 linhas por loja, semente 2026, 3 repetições, Δ MSE).
Limiares do TCC: estabilidade >= 0,8; concordância >= 0,7.
"""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.inspection import permutation_importance

import comum as C
from executar_h7_revisao import modelo as construir_modelo

K = 10
SEMENTES_RETREINO = list(range(42, 52))
LIMIAR_ESTAB, LIMIAR_CONC = 0.8, 0.7


def contribuicoes(modelo, X: pd.DataFrame) -> np.ndarray:
    nome = type(modelo).__name__
    if nome == 'XGBRegressor':
        import xgboost as xgb
        c = modelo.get_booster().predict(xgb.DMatrix(X, feature_names=list(X.columns)), pred_contribs=True)
    elif nome == 'LGBMRegressor':
        c = np.asarray(modelo.predict(X, pred_contrib=True))
    else:
        import shap
        ex = shap.TreeExplainer(modelo)
        c = np.column_stack([ex.shap_values(X), np.full(len(X), ex.expected_value)])
    pred = np.asarray(modelo.predict(X), dtype=float)
    if c.shape != (len(X), X.shape[1] + 1) or not np.allclose(c.sum(1), pred, atol=0.5, rtol=1e-5):
        raise ValueError('Contribuições SHAP não reproduzem as previsões (aditividade).')
    return c[:, :-1]


def concordancia(vetores: list[np.ndarray], rotulo: str) -> pd.DataFrame:
    linhas = []
    for i, j in combinations(range(len(vetores)), 2):
        a, b = vetores[i], vetores[j]
        top = {}
        for k in (5, 10):
            ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
            top[f'top{k}_sobreposicao'] = len(ta & tb) / k
        linhas.append({f'{rotulo}_a': i + 1, f'{rotulo}_b': j + 1,
                       'spearman': float(spearmanr(a, b).statistic),
                       'kendall_tau_b': float(kendalltau(a, b).statistic), **top})
    df = pd.DataFrame(linhas)
    if not np.isfinite(df[['spearman', 'kendall_tau_b']].to_numpy()).all():
        raise ValueError('Correlação indefinida.')
    return df


def resumo_conc(df: pd.DataFrame) -> dict:
    return {'pares': int(len(df)),
            'spearman_medio': float(df.spearman.mean()), 'spearman_min': float(df.spearman.min()),
            'kendall_medio': float(df.kendall_tau_b.mean()), 'kendall_min': float(df.kendall_tau_b.min()),
            'top5_sobreposicao_media': float(df.top5_sobreposicao.mean()),
            'top10_sobreposicao_media': float(df.top10_sobreposicao.mean()),
            'atende_limiar_0_8': bool(df.spearman.mean() >= LIMIAR_ESTAB)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--modelo', type=Path, required=True, help='Pasta com modelo_avaliacao_externa_h7.joblib')
    ap.add_argument('--nome', required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--saida', type=Path)
    ap.add_argument('--retomar', action='store_true')
    a = ap.parse_args()
    saida = C.preparar_saida(a.saida or C.REVISAO / 'shap_h2' / a.nome, a.retomar)
    inicio = time.monotonic()

    art = joblib.load(a.modelo / 'modelo_avaliacao_externa_h7.joblib')
    modelo, nomes = art['modelo'], list(art['colunas_features'])
    algoritmo, config = art['algoritmo'], art['configuracao']
    numericas = art.get('atributos_numericos', C.NUMERICAS)

    treino, teste, _, amostra = C.carregar()
    x_tr, x_te = C.preparar(treino, teste, numericas)
    if list(x_tr.columns) != nomes:
        raise ValueError('Colunas reconstruídas diferem das do modelo.')
    sel = teste.loja_id.isin(amostra).to_numpy()
    meta = teste.loc[sel, C.META + ['vendas']].reset_index(drop=True)
    X = x_te.loc[sel].reset_index(drop=True)
    y = meta.vendas.to_numpy(float)
    gravadas = pd.read_csv(a.modelo / 'previsoes_teste_h7_63_lojas.csv', parse_dates=['data_origem', 'data'])
    chk = meta.merge(gravadas, on=['loja_id', 'data_origem', 'data'], how='left', validate='1:1')
    dif = float(np.max(np.abs(np.asarray(modelo.predict(X), float) - chk.vendas_previstas.to_numpy())))
    if len(X) != 9682 or not np.isfinite(dif) or dif > 0.5:
        raise ValueError(f'Modelo salvo não reproduz as previsões gravadas (dif. máx. {dif}).')
    print(f'{a.nome}: {algoritmo}, {len(nomes)} atributos, {len(X)} pares; dif. máx. {dif:.2e}', flush=True)

    # 2. subamostras disjuntas
    rng = np.random.default_rng(42)
    bloco = np.empty(len(X), dtype=int)
    for _, idx in meta.groupby('loja_id').indices.items():
        for b, parte in enumerate(np.array_split(rng.permutation(idx), K)):
            bloco[parte] = b
    assert np.bincount(bloco, minlength=K).sum() == len(X)
    shap_todos = np.abs(contribuicoes(modelo, X))
    imp_blocos = [shap_todos[bloco == b].mean(0) for b in range(K)]
    conc_blocos = concordancia(imp_blocos, 'bloco')
    tamanhos = np.bincount(bloco, minlength=K).tolist()
    print(f'Disjuntas: Spearman médio {conc_blocos.spearman.mean():.4f} (blocos de {min(tamanhos)}-{max(tamanhos)} linhas)', flush=True)

    # 3. retreinamentos
    imp_ret, rmse_ret = [], []
    for s in SEMENTES_RETREINO:
        m = construir_modelo(algoritmo, config, a.threads, semente=s)
        m.fit(x_tr, treino['vendas'].to_numpy())
        p = np.asarray(m.predict(X), float)
        rmse_ret.append({'semente': s, **C.metricas(y, p)})
        imp_ret.append(np.abs(contribuicoes(m, X)).mean(0))
        print(f'  retreino semente {s}: RMSE 63 lojas {rmse_ret[-1]["rmse"]:.2f}', flush=True)
        del m
    conc_ret = concordancia(imp_ret, 'retreino')
    rmses = np.array([r['rmse'] for r in rmse_ret])

    # 4. permutação (igual ao original)
    amostra_perm = np.concatenate([np.random.RandomState(2026).choice(idx, min(32, len(idx)), replace=False)
                                   for _, idx in sorted(meta.groupby('loja_id').indices.items())])
    amostra_perm.sort()
    Xp, yp = X.iloc[amostra_perm], y[amostra_perm]
    shap_p = np.abs(contribuicoes(modelo, Xp)).mean(0)
    perm = permutation_importance(modelo, Xp, yp, scoring='neg_mean_squared_error',
                                  n_repeats=3, random_state=42, n_jobs=1)
    rho_perm = float(spearmanr(shap_p, perm.importances_mean).statistic)

    tabela = pd.DataFrame({
        'atributo': nomes,
        'shap_abs_medio_9682': shap_todos.mean(0),
        'shap_abs_medio_blocos_dp': np.std(imp_blocos, axis=0, ddof=1),
        'shap_abs_medio_retreinos': np.mean(imp_ret, axis=0),
        'shap_abs_medio_retreinos_dp': np.std(imp_ret, axis=0, ddof=1),
        'shap_abs_medio_amostra_permutacao': shap_p,
        'importancia_permutacao_delta_mse': perm.importances_mean,
        'desvio_permutacao': perm.importances_std,
    }).sort_values('shap_abs_medio_9682', ascending=False)
    tabela['posicao'] = np.arange(1, len(tabela) + 1)

    est_disj, est_ret = resumo_conc(conc_blocos), resumo_conc(conc_ret)
    resumo = {
        'tipo': 'REVISAO_BANCA_H2_SHAP', 'nome': a.nome, 'modelo': str(a.modelo.resolve().relative_to(C.ROOT)),
        'algoritmo': algoritmo, 'configuracao': config, 'atributos': len(nomes), 'pares': len(X),
        'max_divergencia_previsoes_gravadas': dif,
        'subamostras_disjuntas': {'k': K, 'tamanhos': tamanhos, 'semente': 42,
                                  'esquema': 'embaralhamento por loja + np.array_split (partição)', **est_disj},
        'retreinamentos': {'sementes': SEMENTES_RETREINO, 'conjunto_avaliacao': 'todos os 9682 pares', **est_ret,
                           'rmse_teste_63_medio': float(rmses.mean()), 'rmse_teste_63_dp': float(rmses.std(ddof=1)),
                           'rmse_teste_63_min': float(rmses.min()), 'rmse_teste_63_max': float(rmses.max())},
        'permutacao': {'observacoes': int(len(Xp)), 'repeticoes': 3, 'spearman_shap_permutacao': rho_perm,
                       'atende_limiar_0_7': bool(rho_perm >= LIMIAR_CONC)},
        'top10_shap': tabela.atributo.head(10).tolist(),
        'h2_atende': bool(est_disj['atende_limiar_0_8'] and est_ret['atende_limiar_0_8'] and rho_perm >= LIMIAR_CONC),
        'tempo_total_segundos': round(time.monotonic() - inicio, 1),
        'ambiente': C.ambiente(),
    }
    C.gravar_csv(tabela, saida / 'importancias_shap.csv')
    C.gravar_csv(conc_blocos, saida / 'concordancia_subamostras_disjuntas.csv')
    C.gravar_csv(conc_ret, saida / 'concordancia_retreinamentos.csv')
    C.gravar_csv(pd.DataFrame(rmse_ret), saida / 'metricas_retreinamentos.csv')
    C.gravar_json(resumo, saida / 'resumo_h2_shap.json')
    print(json.dumps({k: resumo[k] for k in ('subamostras_disjuntas', 'retreinamentos', 'permutacao',
                                              'top10_shap', 'h2_atende')}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
