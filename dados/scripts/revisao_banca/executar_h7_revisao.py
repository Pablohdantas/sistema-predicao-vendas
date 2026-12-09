"""H7 revisado para a banca: ablação dos indicadores da data-alvo e busca corrigida.

Variantes:
  config_original  Reajusta o XGBoost com os hiperparâmetros vencedores do
                   experimento original (relatorio_h7.json), sem busca. Serve
                   para a ablação direta (--atributos sem_indicadores) e para a
                   checagem de reprodução (--atributos completos ≈ 938,19).
  busca            FLAML Tune com LightGBM (subsample_freq=1), XGBoost e
                   Random Forest, mesmo número de configurações por algoritmo.

Uso na raiz do repositório:
  .venv/bin/python -u dados/scripts/revisao_banca/executar_h7_revisao.py \
      --variante config_original --atributos sem_indicadores
  .venv/bin/python -u dados/scripts/revisao_banca/executar_h7_revisao.py \
      --variante busca --atributos sem_indicadores --tentativas 50 --threads 8

Resultados em dados/processados/experimentos/revisao_banca/h7_<variante>_<atributos>/
(o experimento original em cientifico_h7_flaml/ nunca é escrito).
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import comum as C

ALGORITMOS = ('lightgbm', 'xgboost', 'random_forest')
INTEIROS = {'n_estimators', 'max_depth', 'num_leaves', 'min_child_samples', 'min_samples_leaf'}
SEMENTE = 42


def modelo(nome, cfg, threads, semente=SEMENTE):
    cfg = {k: int(round(v)) if k in INTEIROS else float(v) for k, v in cfg.items()}
    if nome == 'lightgbm':
        from lightgbm import LGBMRegressor
        # Correção pedida pela banca: sem subsample_freq>=1 o LightGBM ignora 'subsample'.
        return LGBMRegressor(random_state=semente, n_jobs=threads, verbosity=-1,
                             subsample_freq=1, **cfg)
    if nome == 'xgboost':
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=semente, n_jobs=threads, tree_method='hist',
                            objective='reg:squarederror', **cfg)
    if nome == 'random_forest':
        from sklearn.ensemble import RandomForestRegressor
        # scikit-learn >= 1.4 trata NaN nativamente (lags iniciais ausentes).
        return RandomForestRegressor(random_state=semente, n_jobs=threads, bootstrap=True, **cfg)
    raise ValueError(nome)


def espaco(nome, tune):
    if nome == 'random_forest':
        # Limites conservadores por memória (~7 GB de RAM na máquina do experimento).
        return {'n_estimators': tune.randint(50, 151),
                'max_depth': tune.randint(8, 21),
                'min_samples_leaf': tune.lograndint(10, 101),
                'max_features': tune.uniform(0.3, 1.0),
                'max_samples': tune.uniform(0.05, 0.25)}
    # Faixas originais preservadas; n_estimators ampliado e regularização acrescentada.
    esp = {'n_estimators': tune.randint(80, 601),
           'learning_rate': tune.loguniform(0.015, 0.15),
           'max_depth': tune.randint(3, 10),
           'subsample': tune.uniform(0.75, 1.0),
           'colsample_bytree': tune.uniform(0.75, 1.0),
           'reg_lambda': tune.loguniform(0.1, 10.0)}
    if nome == 'lightgbm':
        esp['num_leaves'] = tune.randint(15, 64)
        esp['min_child_samples'] = tune.lograndint(10, 201)
    else:
        esp['min_child_weight'] = tune.loguniform(1.0, 50.0)
    return esp


def inicial(nome):
    if nome == 'random_forest':
        return {'n_estimators': 100, 'max_depth': 16, 'min_samples_leaf': 20,
                'max_features': 0.6, 'max_samples': 0.15}
    cfg = {'n_estimators': 120, 'learning_rate': .05, 'max_depth': 6,
           'subsample': .9, 'colsample_bytree': .9, 'reg_lambda': 1.0}
    if nome == 'lightgbm':
        cfg.update(num_leaves=31, min_child_samples=20)
    else:
        cfg['min_child_weight'] = 1.0
    return cfg


def avaliar(nome, cfg, treino, dobras, numericas, threads):
    resultados, sq, ab, total = [], 0.0, 0.0, 0
    for numero, (ti, vi) in enumerate(dobras, 1):
        a, b = treino.iloc[ti], treino.iloc[vi]
        x_a, x_b = C.preparar(a, b, numericas)
        m = modelo(nome, cfg, threads)
        m.fit(x_a, a['vendas'].to_numpy())
        pred = np.asarray(m.predict(x_b), dtype=float)
        real = b['vendas'].to_numpy(dtype=float)
        diff = real - pred
        sq += float(diff @ diff)
        ab += float(np.abs(diff).sum())
        total += len(real)
        resultados.append({'dobra': numero, **C.metricas(real, pred)})
        del a, b, x_a, x_b, m, pred, real, diff
        gc.collect()
    return {'rmse': float(np.sqrt(sq / total)), 'mae': float(ab / total),
            'quantidade': total, 'dobras': resultados}


def buscar(nome, treino, dobras, numericas, args, saida):
    arquivo = saida / f'busca_{nome}.json'
    if arquivo.exists():
        print(f'{nome}: busca já concluída, reaproveitando {arquivo.name}', flush=True)
        return json.loads(arquivo.read_text(encoding='utf-8'))
    from flaml import tune
    tentativas = []

    def objetivo(cfg):
        numero = len(tentativas) + 1
        parametros = dict(cfg)
        inicio = time.monotonic()
        try:
            r = avaliar(nome, parametros, treino, dobras, numericas, args.threads)
        except MemoryError:
            gc.collect()
            r = {'rmse': float('inf'), 'mae': float('inf'), 'quantidade': 0,
                 'dobras': [], 'erro': 'MemoryError'}
        registro = {'numero': numero, 'configuracao': parametros, **r,
                    'tempo_segundos': round(time.monotonic() - inicio, 2)}
        tentativas.append(registro)
        C.gravar_json(tentativas, saida / f'busca_{nome}_parcial.json')
        print(f'{nome} {numero}/{args.tentativas}: RMSE={r["rmse"]:.2f} '
              f'({registro["tempo_segundos"]:.0f}s) {parametros}', flush=True)
        return {'rmse': r['rmse'], 'mae': r['mae']}

    tune.run(objetivo, config=espaco(nome, tune), points_to_evaluate=[inicial(nome)],
             metric='rmse', mode='min', num_samples=args.tentativas,
             time_budget_s=args.tempo_algoritmo, use_ray=False, verbose=0)
    if not tentativas:
        raise RuntimeError(f'Nenhum candidato avaliado para {nome}.')
    validas = [t for t in tentativas if np.isfinite(t['rmse'])]
    resultado = {'algoritmo': nome, 'melhor': min(validas, key=lambda t: t['rmse']),
                 'tentativas_executadas': len(tentativas),
                 'tentativas_falhas': len(tentativas) - len(validas),
                 'tentativas': tentativas}
    C.gravar_json(resultado, arquivo)
    (saida / f'busca_{nome}_parcial.json').unlink(missing_ok=True)
    C.gravar_csv(pd.DataFrame([{'numero': t['numero'], 'rmse_validacao': t['rmse'],
                                'mae_validacao': t['mae'], 'tempo_segundos': t['tempo_segundos'],
                                **t['configuracao']} for t in tentativas]),
                 saida / f'tentativas_{nome}.csv')
    return resultado


def recortes(df):
    """Erro de teste por subgrupo dos indicadores (diagnóstico da ablação)."""
    out = {}
    for col in ('promocao', 'feriado', 'feriado_escolar'):
        for v in (0, 1):
            sel = df[col] == v
            if sel.any():
                out[f'{col}={v}'] = C.metricas(df.loc[sel, 'vendas'], df.loc[sel, 'vendas_previstas'])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--variante', choices=['config_original', 'busca'], required=True)
    p.add_argument('--atributos', choices=['completos', 'sem_indicadores'], required=True)
    p.add_argument('--algoritmos', default=','.join(ALGORITMOS))
    p.add_argument('--tentativas', type=int, default=50)
    p.add_argument('--tempo-algoritmo', type=int, default=6 * 3600,
                   help='Teto de segurança por algoritmo (s); o limite efetivo é --tentativas.')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--saida', type=Path)
    p.add_argument('--retomar', action='store_true')
    args = p.parse_args()
    algoritmos = [a.strip() for a in args.algoritmos.split(',') if a.strip()]
    if not set(algoritmos) <= set(ALGORITMOS):
        p.error(f'Algoritmos válidos: {ALGORITMOS}')
    saida = C.preparar_saida(args.saida or C.REVISAO / f'h7_{args.variante}_{args.atributos}', args.retomar)
    numericas = C.NUMERICAS if args.atributos == 'completos' else C.NUMERICAS_SEM_INDICADORES

    inicio = time.monotonic()
    treino, teste, dobras, amostra = C.carregar()
    print(f'treino={len(treino)} teste={len(teste)} atributos_numericos={len(numericas)}', flush=True)

    if args.variante == 'config_original':
        original = json.loads((C.ORIGINAL_H7 / 'relatorio_h7.json').read_text(encoding='utf-8'))
        nome, config = original['vencedor']['algoritmo'], original['vencedor']['configuracao']
        validacao = avaliar(nome, config, treino, dobras, numericas, args.threads)
        print(f'{nome} config original: RMSE validação={validacao["rmse"]:.2f}', flush=True)
        resultados = [{'algoritmo': nome, 'melhor': {'configuracao': config, **validacao}}]
        selecionado = resultados[0]
    else:
        resultados = [buscar(a, treino, dobras, numericas, args, saida) for a in algoritmos]
        selecionado = min(resultados, key=lambda r: r['melhor']['rmse'])
        nome, config = selecionado['algoritmo'], selecionado['melhor']['configuracao']
        print(f'Vencedor: {nome}; RMSE validação={selecionado["melhor"]["rmse"]:.2f}', flush=True)

    x_tr, x_te = C.preparar(treino, teste, numericas)
    m = modelo(nome, config, args.threads)
    m.fit(x_tr, treino['vendas'].to_numpy())
    df = teste[C.META + ['vendas', 'promocao', 'feriado', 'feriado_escolar']].copy()
    df['horizonte_dias'] = 7
    df['vendas_previstas'] = np.asarray(m.predict(x_te), dtype=float)
    df_63 = df.loc[df.loja_id.isin(amostra)].copy()
    if len(df_63) != 9682:
        raise RuntimeError(f'Recorte das 63 lojas tem {len(df_63)} pares (esperado 9682).')
    colunas = ['loja_id', 'data_origem', 'data', 'horizonte_dias', 'vendas', 'vendas_previstas']

    # Comparação pareada com o XGBoost original nos mesmos 9682 pares.
    orig = pd.read_csv(C.ORIGINAL_H7 / 'previsoes_teste_h7_63_lojas.csv', parse_dates=['data', 'data_origem'])
    par = df_63.merge(orig[['loja_id', 'data', 'vendas_previstas']].rename(
        columns={'vendas_previstas': 'previsao_original'}), on=['loja_id', 'data'], validate='1:1')
    if len(par) != 9682:
        raise RuntimeError('Pareamento com as previsões originais falhou.')

    relatorio = {
        'tipo': 'REVISAO_BANCA_H7', 'variante': args.variante, 'atributos': args.atributos,
        'atributos_numericos': numericas, 'atributos_removidos':
            [] if args.atributos == 'completos' else C.INDICADORES_DATA_ALVO,
        'colunas_modelo': x_tr.columns.tolist(), 'corte': str(C.CORTE.date()), 'horizonte': 7,
        'otimizacao': None if args.variante == 'config_original' else {
            'biblioteca': 'flaml.tune', 'algoritmos': algoritmos,
            'tentativas_por_algoritmo': args.tentativas,
            'teto_tempo_segundos_por_algoritmo': args.tempo_algoritmo,
            'lightgbm_subsample_freq': 1, 'semente': SEMENTE, 'threads': args.threads},
        'resultados_validacao': [{k: v for k, v in r.items() if k != 'tentativas'} for r in resultados],
        'vencedor': {'algoritmo': nome, 'configuracao': config,
                     'rmse_validacao': selecionado['melhor']['rmse']},
        'teste_todas_lojas': C.metricas(df.vendas, df.vendas_previstas),
        'teste_63_lojas': C.metricas(df_63.vendas, df_63.vendas_previstas),
        'teste_63_lojas_por_subgrupo': recortes(df_63),
        'xgboost_original_63_lojas': C.metricas(par.vendas, par.previsao_original),
        'tempo_total_segundos': round(time.monotonic() - inicio, 2),
        'ambiente': C.ambiente(),
    }
    import joblib
    joblib.dump({'modelo': m, 'algoritmo': nome, 'configuracao': config,
                 'colunas_features': x_tr.columns.tolist(), 'atributos_numericos': numericas,
                 'origem': f'revisao_banca_h7_{args.variante}_{args.atributos}'},
                saida / 'modelo_avaliacao_externa_h7.joblib')
    C.gravar_csv(df[colunas], saida / 'previsoes_teste_h7_todas_lojas.csv')
    C.gravar_csv(df_63[colunas], saida / 'previsoes_teste_h7_63_lojas.csv')
    C.gravar_json(relatorio, saida / 'relatorio_h7.json')
    print(json.dumps({'vencedor': relatorio['vencedor'],
                      'teste_63_lojas': relatorio['teste_63_lojas'],
                      'teste_todas_lojas': relatorio['teste_todas_lojas']}, indent=2), flush=True)
    print('Artefatos:', saida, flush=True)


if __name__ == '__main__':
    main()
