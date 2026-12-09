"""Avaliação da APLICAÇÃO (pipeline operacional multihorizonte), pedida pela banca.

Usa a própria API (FastAPI TestClient) com o mesmo código da aplicação: upload ->
validação -> treino multihorizonte (FLAML, padrões do frontend: 3 tentativas,
30 s por algoritmo) -> previsão semanal -> explicação SHAP. As execuções ficam
em revisao_banca/app/execucoes/ (as de backend/execucoes/ não são tocadas).

Etapas:
  1. Recorte da Rossmann: 5 lojas estratificadas por tipo (1 por tipo a/b/c/d
     + 1 extra do tipo a, o mais frequente), sorteadas (semente 42) entre as
     63 lojas da amostra científica, excluindo as lojas 1-4 da amostra piloto.
     Respeita o limite de 5.000 registros do pipeline.
  2. Teste externo do próprio pipeline (previsoes_teste.csv): RMSE/MAE por
     horizonte H1..H7, ingênuo sazonal y(t-7) (mesmo dia da semana anterior,
     conhecido na origem para h<=7; fechamento = 0 pela base bruta) nos mesmos
     pares, e Diebold-Mariano por horizonte (perda quadrática, d_t médio por
     origem, variância retangular até h-1, correção HLN, t com n-1 g.l.) com
     Holm sobre os 7 horizontes.
  3. Tempos: treino, previsão semanal e SHAP (primeira chamada) e tempo de
     resposta (mediana e p95, 20 repetições) de /health, upload, status,
     previsão semanal e explicação.

  .venv/bin/python -u dados/scripts/revisao_banca/avaliar_aplicacao.py
"""
import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy import stats

import comum as C

sys.path.insert(0, str(C.ROOT))
REPETICOES = 20


def escolher_lojas() -> list[int]:
    amostra = pd.read_csv(C.PROCESSADOS / 'amostra_arima.csv')
    amostra = amostra.loc[~amostra.loja_id.isin([1, 2, 3, 4])]
    rng = np.random.RandomState(42)
    escolhidas = []
    for tipo in ('a', 'b', 'c', 'd'):
        g = amostra.loc[amostra.tipo == tipo].sort_values('loja_id')
        escolhidas.append(int(g.loja_id.iloc[rng.randint(len(g))]))
    resto = amostra.loc[(amostra.tipo == 'a') & ~amostra.loja_id.isin(escolhidas)].sort_values('loja_id')
    escolhidas.append(int(resto.loja_id.iloc[rng.randint(len(resto))]))
    return sorted(escolhidas)


def isolar(pasta: Path):
    """Aponta todos os módulos da API para `pasta` (mesmo esquema dos testes)."""
    from backend.app.routers import execucoes as r_exec
    from backend.app.routers import previsoes_automaticas as r_auto
    from backend.app.services import execucoes_service, previsao_service, treinamento_service
    return [mock.patch.object(m, 'PASTA_EXECUCOES', pasta)
            for m in (execucoes_service, treinamento_service, r_exec, previsao_service, r_auto)]


def cronometrar(func, n=REPETICOES):
    tempos, ultima = [], None
    for _ in range(n):
        t = time.perf_counter()
        ultima = func()
        tempos.append((time.perf_counter() - t) * 1000)
        if ultima.status_code >= 400:
            raise RuntimeError(f'{ultima.status_code}: {ultima.text[:300]}')
    a = np.array(tempos)
    return {'repeticoes': n, 'mediana_ms': float(np.median(a)), 'p95_ms': float(np.percentile(a, 95)),
            'min_ms': float(a.min()), 'max_ms': float(a.max()), 'status': ultima.status_code}


def dm_horizonte(df: pd.DataFrame, h: int) -> dict:
    d = ((df.vendas - df.ingenuo) ** 2 - (df.vendas - df.vendas_previstas) ** 2)
    serie = d.groupby(df.data_origem).mean().sort_index()
    x = serie.to_numpy(float)
    n = len(x)
    c = x - x.mean()
    g = [float(c[k:] @ c[:n - k] / n) for k in range(h)]
    lrv = g[0] + 2 * sum(g[1:])
    usada = f'retangular_lag_{h - 1}'
    if lrv <= 0:
        lrv = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
        usada = f'newey_west_bartlett_lag_{h - 1} (retangular não positiva)'
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t = float(x.mean() / np.sqrt(lrv / n) * hln)
    datas = pd.DatetimeIndex(serie.index)
    return {'origens': n, 'origens_consecutivas': bool((datas.to_series().diff().dropna() == pd.Timedelta(days=1)).all()),
            'media_diferencial': float(x.mean()), 'variancia_usada': usada, 'estatistica_hln_t': t,
            'p_unilateral': float(stats.t.sf(t, n - 1)), 'p_bilateral': float(2 * stats.t.sf(abs(t), n - 1))}


def holm(p):
    p = np.asarray(p)
    ordem, m, cor = np.argsort(p), len(p), 0.0
    out = np.empty(m)
    for i, k in enumerate(ordem):
        cor = max(cor, min(1.0, (m - i) * p[k]))
        out[k] = cor
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tentativas', type=int, default=3)
    ap.add_argument('--tempo-por-algoritmo', type=int, default=30)
    ap.add_argument('--saida', type=Path, default=C.REVISAO / 'app')
    ap.add_argument('--retomar', action='store_true')
    a = ap.parse_args()
    saida = C.preparar_saida(a.saida, a.retomar)
    pasta_exec = saida / 'execucoes'
    pasta_exec.mkdir(exist_ok=True)

    # 1. recorte
    lojas = escolher_lojas()
    tpl = pd.read_csv(C.PROCESSADOS / 'template_rossmann.csv', dtype={'data': str})
    recorte = tpl.loc[tpl.loja_id.isin(lojas)].sort_values(['loja_id', 'data']).reset_index(drop=True)
    if len(recorte) > 5000:
        raise SystemExit(f'Recorte com {len(recorte)} linhas excede o limite de 5000 do pipeline.')
    arq_recorte = saida / 'recorte_rossmann_5_lojas.csv'
    recorte.to_csv(arq_recorte, index=False)
    conteudo = arq_recorte.read_bytes()
    info_lojas = recorte.groupby('loja_id').agg(tipo_loja=('tipo_loja', 'first'), sortimento=('sortimento', 'first'),
                                                registros=('vendas', 'size'), venda_media=('vendas', 'mean'),
                                                inicio=('data', 'min'), fim=('data', 'max')).reset_index()
    print(info_lojas.to_string(index=False), flush=True)

    from fastapi.testclient import TestClient

    from backend.app import main as app_main
    from backend.app.routers import treinamento_semanal as r_ts
    patches = isolar(pasta_exec)
    for p in patches:
        p.start()
    try:
        client = TestClient(app_main.app)
        arquivos = {'arquivo': ('recorte_rossmann_5_lojas.csv', conteudo, 'text/csv')}

        # 2. fluxo completo cronometrado
        t0 = time.perf_counter()
        r = client.post('/datasets/upload', files=arquivos)
        t_upload = time.perf_counter() - t0
        corpo = r.json()
        if r.status_code != 200 or not corpo.get('valido'):
            raise RuntimeError(f'Upload rejeitado: {r.text[:500]}')
        execucao = corpo['execucao_id']
        t0 = time.perf_counter()
        r = client.post(f'/treinamentos-semanais/{execucao}',
                        json={'tentativas': a.tentativas, 'tempo_por_algoritmo': a.tempo_por_algoritmo})
        if r.status_code != 202:
            raise RuntimeError(r.text)
        while True:
            st = client.get(f'/treinamentos-semanais/{execucao}').json()
            if st['status'] != 'em_andamento':
                break
            time.sleep(0.5)
        t_treino = time.perf_counter() - t0
        if st['status'] != 'concluido':
            raise RuntimeError(f'Treino terminou com status {st}')
        print(f'Treino concluído em {t_treino:.1f}s; vencedor {st["algoritmo_vencedor"]}', flush=True)

        loja = lojas[0]
        url_prev = f'/previsoes/execucoes/{execucao}/lojas/{loja}/semanal'
        url_shap = f'/previsoes/execucoes/{execucao}/lojas/{loja}/semanal/explicacao/1'
        t0 = time.perf_counter()
        r_prev = client.post(url_prev)
        t_prev_fria = time.perf_counter() - t0
        t0 = time.perf_counter()
        r_shap = client.post(url_shap)
        t_shap_frio = time.perf_counter() - t0
        if r_prev.status_code != 200 or r_shap.status_code != 200:
            raise RuntimeError(f'{r_prev.text[:300]} {r_shap.text[:300]}')

        # 3. tempos de resposta (20 repetições)
        resposta = {
            'GET /health': cronometrar(lambda: client.get('/health')),
            'GET /treinamentos-semanais/{id} (status)': cronometrar(lambda: client.get(f'/treinamentos-semanais/{execucao}')),
            'POST .../lojas/{loja}/semanal (previsão)': cronometrar(lambda: client.post(url_prev)),
            'POST .../semanal/explicacao/{dia} (SHAP)': cronometrar(
                lambda: client.post(f'/previsoes/execucoes/{execucao}/lojas/{loja}/semanal/explicacao/{np.random.randint(1, 8)}')),
        }
        # Upload repetido gera execuções descartáveis: diretório temporário próprio.
        tmp = Path(tempfile.mkdtemp(prefix='uploads_tempo_'))
        try:
            ps = isolar(tmp)
            for p in ps:
                p.start()
            try:
                resposta['POST /datasets/upload (5 lojas, %d linhas)' % len(recorte)] = cronometrar(
                    lambda: client.post('/datasets/upload', files=arquivos))
            finally:
                for p in ps:
                    p.stop()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    finally:
        for p in patches:
            p.stop()
        r_ts.EXECUCAO_ATIVA = None

    # 2b. avaliação por horizonte
    pasta = pasta_exec / execucao / 'multihorizonte'
    rel = __import__('json').loads((pasta / 'relatorio.json').read_text(encoding='utf-8'))
    prev = pd.read_csv(pasta / 'previsoes_teste.csv', parse_dates=['data_origem', 'data'])
    raw = pd.read_csv(C.DADOS / 'brutos' / 'train.csv', usecols=['Store', 'Date', 'Sales', 'Open'], parse_dates=['Date'])
    raw = raw.loc[raw.Store.isin(lojas)].copy()
    raw.loc[raw.Open == 0, 'Sales'] = 0.0
    prev['ref'] = prev['data'] - pd.Timedelta(days=7)
    prev = prev.merge(raw.rename(columns={'Store': 'loja_id', 'Date': 'ref', 'Sales': 'ingenuo'})[['loja_id', 'ref', 'ingenuo']],
                      on=['loja_id', 'ref'], how='left', validate='many_to_one')
    sem_hist = int(prev.ingenuo.isna().sum())
    pares = prev.dropna(subset=['ingenuo']).copy()
    if not (pares['ref'] <= pares['data_origem']).all():
        raise RuntimeError('Ingênuo usaria informação posterior à origem.')
    linhas = []
    for h in range(1, 8):
        g = pares.loc[pares.horizonte_dias == h]
        mm, mi = C.metricas(g.vendas, g.vendas_previstas), C.metricas(g.vendas, g.ingenuo)
        linhas.append({'horizonte': h, 'pares': len(g), 'rmse_app': mm['rmse'], 'mae_app': mm['mae'], 'r2_app': mm['r2'],
                       'rmse_ingenuo_t7': mi['rmse'], 'mae_ingenuo_t7': mi['mae'],
                       'reducao_rmse_pct': 100 * (1 - mm['rmse'] / mi['rmse']), **dm_horizonte(g, h)})
    tab = pd.DataFrame(linhas)
    tab['p_holm'] = holm(tab.p_unilateral)
    tab['rejeita_h0_holm'] = tab.p_holm < 0.05
    agregado = {'app': C.metricas(pares.vendas, pares.vendas_previstas), 'ingenuo_t7': C.metricas(pares.vendas, pares.ingenuo)}

    tempos = pd.DataFrame([{'endpoint': k, **v} for k, v in resposta.items()])
    resumo = {
        'tipo': 'REVISAO_BANCA_AVALIACAO_APLICACAO', 'execucao_id': execucao,
        'lojas': info_lojas.to_dict(orient='records'), 'registros': len(recorte),
        'configuracao_automl': {'tentativas': a.tentativas, 'tempo_por_algoritmo_s': a.tempo_por_algoritmo,
                                'origem': 'padrões do frontend (Treinamento.tsx)'},
        'algoritmo_vencedor': rel['algoritmo_vencedor'], 'configuracao_vencedora': rel.get('configuracao'),
        'divisao_externa': rel['divisao_externa'],
        'avaliacao_externa_relatorio_app': rel['avaliacao_externa'].get('agregado'),
        'pares_sem_historico_t7_descartados': sem_hist,
        'agregado_mesmos_pares': agregado, 'por_horizonte': tab.to_dict(orient='records'),
        'tempos_segundos': {'upload_primeira_chamada': t_upload, 'treino_ate_concluido': t_treino,
                            'tempo_total_relatorio_pipeline': rel.get('tempo_total_segundos'),
                            'previsao_semanal_primeira_chamada': t_prev_fria,
                            'explicacao_shap_primeira_chamada': t_shap_frio},
        'tempo_resposta_20_repeticoes': resposta,
        'notas': ['Medições em processo (TestClient), sem rede/uvicorn; refletem o custo do código da API.',
                  'Previsões semanais repetidas devolvem o registro imutável da mesma origem, mas o modelo é executado a cada chamada (preparar_previsoes).',
                  'Explicação: dia sorteado de 1 a 7 a cada repetição; o explicador SHAP fica em cache após a 1ª chamada.',
                  f'Máquina: {__import__("os").cpu_count()} núcleos lógicos.'],
        'ambiente': C.ambiente(),
    }
    C.gravar_csv(tab, saida / 'metricas_por_horizonte_app.csv')
    C.gravar_csv(tempos, saida / 'tempos_resposta_api.csv')
    C.gravar_csv(pares[['loja_id', 'data_origem', 'data', 'horizonte_dias', 'vendas', 'vendas_previstas', 'ingenuo']],
                 saida / 'pares_teste_app_vs_ingenuo.csv')
    C.gravar_json(resumo, saida / 'resumo_avaliacao_app.json')
    pd.set_option('display.width', 200)
    print(tab[['horizonte', 'pares', 'rmse_app', 'mae_app', 'rmse_ingenuo_t7', 'mae_ingenuo_t7', 'reducao_rmse_pct',
               'estatistica_hln_t', 'p_holm', 'origens_consecutivas']].round(3).to_string(index=False))
    print(tempos.round(2).to_string(index=False))
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in resumo['tempos_segundos'].items()})


if __name__ == '__main__':
    main()
