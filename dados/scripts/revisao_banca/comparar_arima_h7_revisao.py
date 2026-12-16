"""ARIMA H7 revisado para a banca (63 lojas, mesmos 9682 pares do AutoML).

Variantes (--variante):
  dias_abertos  Série composta apenas pelos dias com loja aberta e venda > 0
                (mesmo universo do template/AutoML). Não há zeros artificiais
                de fechamento. Para cada par (origem o, alvo t), o passo h é o
                número de dias abertos em (o, t] segundo o calendário de
                abertura registrado no train.csv (calendário de funcionamento
                tratado como conhecido/planejado). auto_arima não sazonal com
                os mesmos limites do ARIMA original.
  sazonal_m7    Calendário diário completo, como no ARIMA original (fechamento
                = 0, lacunas imputadas pela mediana passada do mesmo dia da
                semana), mas com auto_arima sazonal m=7, D=1 fixo e P,Q <= 1.
                D=1 é fixado porque o teste OCSB do auto_arima escolhia D=0 e,
                no piloto, isso gerou viés forte (loja 18: RMSE 4149, viés
                +2942; com D=1: RMSE 1285, viés +33).

  sazonal_m7_promocao  Igual a sazonal_m7 (D=1 fixo), com a promoção diária
                (Promo do train.csv) como exógena: SARIMAX com promoção
                corrigido. Ordens selecionadas JÁ com a exógena (no original
                foram selecionadas sem ela e com D=0). A promoção dos 7 dias
                futuros vem do registro retrospectivo (disponibilidade ex ante
                não comprovada, como no SARIMAX+promo original). Dias de
                lacuna recebem promoção 0 + indicador 'promocao_desconhecida'
                (só incluído se a loja tiver lacunas no treino).

Em todas: ordens por AIC só com dados até 2015-01-23; no teste, os estados são
atualizados com update(maxiter=0) até cada origem (coeficientes não são
reestimados); previsão truncada em 0. Checkpoint por loja.

  .venv/bin/python -u dados/scripts/revisao_banca/comparar_arima_h7_revisao.py \
      --variante dias_abertos --processos 6
"""
from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import comum as C

FONTE = C.ORIGINAL_H7 / 'previsoes_teste_h7_63_lojas.csv'
RAW = C.DADOS / 'brutos' / 'train.csv'
CAMPOS = ['loja_id', 'data_origem', 'data', 'vendas', 'previsao_automl', 'previsao_arima', 'passos']
LIMITES = dict(start_p=0, start_q=0, max_p=2, max_q=2, max_d=1, max_order=4,
               stepwise=True, information_criterion='aic', suppress_warnings=True,
               error_action='ignore', trace=False)


def carregar_pares() -> pd.DataFrame:
    p = pd.read_csv(FONTE, parse_dates=['data_origem', 'data'])
    ids = pd.read_csv(C.PROCESSADOS / 'amostra_arima.csv').loja_id.astype(int)
    if len(p) != 9682 or p.loja_id.nunique() != 63 or set(p.loja_id) != set(ids):
        raise ValueError('Fonte não corresponde aos 9682 pares das 63 lojas.')
    if not (p.data - p.data_origem == pd.Timedelta(days=7)).all():
        raise ValueError('Horizonte H7 incoerente.')
    return p.sort_values(['loja_id', 'data_origem']).reset_index(drop=True)


def carregar_bruto(ids) -> pd.DataFrame:
    r = pd.read_csv(RAW, usecols=['Store', 'Date', 'Sales', 'Open', 'Promo'], parse_dates=['Date'],
                    dtype={'Store': int, 'Sales': float, 'Open': int, 'Promo': int})
    r = r.loc[r.Store.isin(ids)]
    if r.duplicated(['Store', 'Date']).any():
        raise ValueError('Registros duplicados na base bruta.')
    return r


def regularizar(loja_raw: pd.DataFrame, ultima: pd.Timestamp) -> tuple[pd.Series, int]:
    """Idêntico ao ARIMA original: fechamento=0, lacunas pela mediana passada do dia da semana."""
    serie = loja_raw.set_index('Date')['Sales'].where(loja_raw.set_index('Date')['Open'] == 1, 0.0)
    cal = pd.date_range(serie.index.min(), ultima, freq='D')
    dados = serie.reindex(cal).astype(float)
    hist_dow = {i: [] for i in range(7)}
    hist_tot: list[float] = []
    valores, faltas = [], 0
    for dia, v in dados.items():
        if pd.isna(v):
            faltas += 1
            ant = hist_dow[dia.dayofweek]
            valores.append(float(np.median(ant)) if ant else (float(np.median(hist_tot)) if hist_tot else 0.0))
        else:
            valores.append(float(v))
            hist_dow[dia.dayofweek].append(float(v))
            hist_tot.append(float(v))
    return pd.Series(valores, index=cal), faltas


def processar_loja(variante: str, loja: int, pares: pd.DataFrame, bruto: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from pmdarima import auto_arima
    warnings.filterwarnings('ignore')
    inicio = time.monotonic()
    bruto = bruto.sort_values('Date')
    registros = []
    if variante == 'dias_abertos':
        abertos = bruto.loc[(bruto.Open == 1) & (bruto.Sales > 0)].set_index('Date')['Sales'].astype(float)
        datas = abertos.index
        inicial = abertos.loc[:C.CORTE]
        modelo = auto_arima(inicial.to_numpy(), seasonal=False, **LIMITES)
        ultima = C.CORTE
        for linha in pares.itertuples(index=False):
            o, t = linha.data_origem, linha.data
            if o > ultima:
                novos = abertos.loc[(datas > ultima) & (datas <= o)].to_numpy()
                if len(novos):
                    modelo.update(novos, maxiter=0)
                ultima = o
            h = int(((datas > o) & (datas <= t)).sum())
            if h < 1 or t not in datas:
                raise ValueError(f'Loja {loja}: alvo {t.date()} não é dia aberto (h={h}).')
            prev = max(0.0, float(np.asarray(modelo.predict(n_periods=h))[-1]))
            registros.append((loja, o, t, float(linha.vendas), float(linha.vendas_previstas), prev, h))
        info = {'dias_treino_inicial': int(len(inicial)), 'lacunas_imputadas': 0}
    elif variante == 'sazonal_m7_promocao':
        regular, lacunas = regularizar(bruto, pares.data_origem.max())
        promo = bruto.set_index('Date')['Promo'].astype(float)
        ultimo_alvo = pares.data.max()
        cal = pd.date_range(regular.index.min(), ultimo_alvo, freq='D')
        p_cal = promo.reindex(cal)
        exog = pd.DataFrame({'promocao': p_cal.fillna(0.0).to_numpy()}, index=cal)
        desconhecida = p_cal.isna().astype(float)
        usa_ind = bool(desconhecida.loc[:C.CORTE].any())
        if usa_ind:
            exog['promocao_desconhecida'] = desconhecida.to_numpy()
        # Promoção futura precisa existir em todos os 7 passos de cada origem.
        for o in pares.data_origem:
            if p_cal.loc[o + pd.Timedelta(days=1):o + pd.Timedelta(days=7)].isna().any():
                raise ValueError(f'Loja {loja}: promoção futura ausente após {o.date()}.')
        inicial = regular.loc[:C.CORTE]
        modelo = auto_arima(inicial.to_numpy(), X=exog.loc[:C.CORTE].to_numpy(), seasonal=True,
                            m=7, D=1, max_P=1, max_Q=1, **LIMITES)
        ultima = C.CORTE
        for linha in pares.itertuples(index=False):
            o = linha.data_origem
            if o > ultima:
                ini = ultima + pd.Timedelta(days=1)
                novos = regular.loc[ini:o].to_numpy()
                if len(novos):
                    modelo.update(novos, X=exog.loc[ini:o].to_numpy(), maxiter=0)
                ultima = o
            futuro = exog.loc[o + pd.Timedelta(days=1):o + pd.Timedelta(days=7)].to_numpy()
            prev = max(0.0, float(np.asarray(modelo.predict(n_periods=7, X=futuro))[-1]))
            registros.append((loja, o, linha.data, float(linha.vendas), float(linha.vendas_previstas), prev, 7))
        info = {'dias_treino_inicial': int(len(inicial)), 'lacunas_imputadas': int(lacunas),
                'exogenas': exog.columns.tolist(),
                'coef_promocao': float(dict(zip(modelo.arima_res_.model.param_names,
                                                modelo.arima_res_.params)).get('x1', np.nan))}
    else:
        regular, lacunas = regularizar(bruto, pares.data_origem.max())
        inicial = regular.loc[:C.CORTE]
        modelo = auto_arima(inicial.to_numpy(), seasonal=True, m=7, D=1, max_P=1, max_Q=1,
                            **LIMITES)
        ultima = C.CORTE
        for linha in pares.itertuples(index=False):
            o = linha.data_origem
            if o > ultima:
                novos = regular.loc[ultima + pd.Timedelta(days=1):o].to_numpy()
                if len(novos):
                    modelo.update(novos, maxiter=0)
                ultima = o
            prev = max(0.0, float(np.asarray(modelo.predict(n_periods=7))[-1]))
            registros.append((loja, o, linha.data, float(linha.vendas), float(linha.vendas_previstas), prev, 7))
        info = {'dias_treino_inicial': int(len(inicial)), 'lacunas_imputadas': int(lacunas)}
    df = pd.DataFrame(registros, columns=CAMPOS)
    detalhes = {'loja_id': loja, 'variante': variante, 'ordem': list(modelo.order),
                'ordem_sazonal': list(modelo.seasonal_order), 'aic': float(modelo.aic()),
                'origens_avaliadas': int(len(df)), **info,
                'passos_distribuicao': {str(k): int(v) for k, v in df.passos.value_counts().sort_index().items()},
                'tempo_segundos': round(time.monotonic() - inicio, 1)}
    return df, detalhes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variante', choices=['dias_abertos', 'sazonal_m7', 'sazonal_m7_promocao'], required=True)
    ap.add_argument('--processos', type=int, default=6)
    ap.add_argument('--max-lojas', type=int, help='Piloto: limita o número de lojas.')
    ap.add_argument('--saida', type=Path)
    ap.add_argument('--retomar', action='store_true')
    a = ap.parse_args()
    piloto = a.max_lojas is not None
    padrao = C.REVISAO / ('_piloto' if piloto else '') / f'arima_{a.variante}'
    saida = C.preparar_saida(a.saida or padrao, a.retomar)
    pasta_lojas = saida / 'lojas'
    pasta_lojas.mkdir(exist_ok=True)

    pares = carregar_pares()
    lojas = sorted(pares.loja_id.unique().tolist())[: a.max_lojas]
    bruto = carregar_bruto(lojas)
    inicio = time.monotonic()
    saidas, ajustes, pendentes = [], [], []
    for loja in lojas:
        csv, js = pasta_lojas / f'loja_{loja}.csv', pasta_lojas / f'loja_{loja}.json'
        if csv.exists() and js.exists():
            saidas.append(pd.read_csv(csv, parse_dates=['data_origem', 'data']))
            ajustes.append(json.loads(js.read_text(encoding='utf-8')))
        else:
            pendentes.append(loja)
    print(f'{len(lojas) - len(pendentes)} lojas recuperadas; {len(pendentes)} a processar.', flush=True)
    with ProcessPoolExecutor(max_workers=a.processos) as ex:
        futuros = {ex.submit(processar_loja, a.variante, loja,
                             pares.loc[pares.loja_id == loja].reset_index(drop=True),
                             bruto.loc[bruto.Store == loja].copy()): loja for loja in pendentes}
        for n, f in enumerate(as_completed(futuros), 1):
            df, det = f.result()
            loja = futuros[f]
            C.gravar_csv(df, pasta_lojas / f'loja_{loja}.csv')
            C.gravar_json(det, pasta_lojas / f'loja_{loja}.json')
            saidas.append(df)
            ajustes.append(det)
            print(f'[{n}/{len(pendentes)}] loja {loja}: ordem {det["ordem"]}{det["ordem_sazonal"]} '
                  f'({det["tempo_segundos"]}s)', flush=True)

    res = pd.concat(saidas, ignore_index=True).sort_values(['data_origem', 'loja_id']).reset_index(drop=True)
    esperado = pares.loc[pares.loja_id.isin(lojas)]
    chave = ['loja_id', 'data_origem', 'data']
    uni = res.merge(esperado[chave + ['vendas']], on=chave, how='outer', indicator=True, validate='1:1')
    if not (uni._merge == 'both').all() or not np.allclose(uni.vendas_x, uni.vendas_y):
        raise ValueError('Pareamento com os pares do AutoML falhou.')
    ordens = pd.Series([f'{tuple(d["ordem"])}x{tuple(d["ordem_sazonal"])}' for d in ajustes]).value_counts()
    original = json.loads((C.EXPERIMENTOS / 'baselines_h7' / 'arima' / 'resumo_arima_h7_63_lojas.json')
                          .read_text(encoding='utf-8'))
    resumo = {
        'tipo': f'REVISAO_BANCA_ARIMA_H7_{a.variante.upper()}', 'piloto': piloto,
        'lojas': len(lojas), 'pares': int(len(res)), 'origens': int(res.data_origem.nunique()),
        'arima': C.metricas(res.vendas, res.previsao_arima),
        'xgboost_original_mesmos_pares': C.metricas(res.vendas, res.previsao_automl),
        'arima_original_63_lojas': original.get('arima'),
        'ordens_frequencia': ordens.to_dict(),
        'passos_distribuicao': {str(k): int(v) for k, v in res.passos.value_counts().sort_index().items()},
        'ajustes': sorted(ajustes, key=lambda d: d['loja_id']),
        'decisoes': ([
            'Série somente com dias abertos e venda > 0; sem zeros de fechamento.',
            'Passo h = número de dias abertos entre origem e alvo (calendário de funcionamento tratado como conhecido).',
            'Lacunas de calendário (ex.: 2º semestre de 2014 em parte das lojas) não são imputadas: a série apenas pula os dias ausentes.',
            'auto_arima não sazonal, mesmos limites do ARIMA original (p,q<=2, d<=1, ordem<=4, AIC).',
        ] if a.variante == 'dias_abertos' else [
            'SARIMAX com promoção corrigido: sazonal m=7, D=1 fixo, P,Q<=1; exógenas promocao (+ promocao_desconhecida se houver lacunas no treino).',
            'Ordens selecionadas por AIC já com a exógena de promoção (no SARIMAX+promo original foram herdadas de uma seleção sem promoção e com D=0).',
            'Termos de dia da semana (dow_sin/cos, fim_semana) omitidos: a diferenciação sazonal D=1 os anula.',
            'Promoção dos 7 dias futuros lida retrospectivamente do train.csv (disponibilidade ex ante não comprovada, igual ao original).',
            'Fechamento = 0 e lacunas imputadas como no ARIMA original.',
        ] if a.variante == 'sazonal_m7_promocao' else [
            'Calendário completo, fechamento = 0 e lacunas imputadas exatamente como no ARIMA original.',
            'auto_arima sazonal m=7 com diferenciação sazonal D=1 fixa (P,Q<=1); demais limites iguais ao original.',
            'D=1 fixado porque a escolha automática (teste OCSB -> D=0) gerou viés forte no piloto (loja 18: RMSE 4149, viés +2942; com D=1: 1285, +33).',
        ]) + ['Ordens selecionadas apenas com dados até 2015-01-23; update(maxiter=0) até cada origem; previsão truncada em 0.'],
        'tempo_total_segundos': round(time.monotonic() - inicio, 1),
        'ambiente': C.ambiente(),
    }
    C.gravar_csv(res, saida / f'comparacao_arima_{a.variante}_h7.csv')
    C.gravar_json(resumo, saida / f'resumo_arima_{a.variante}_h7.json')
    print(json.dumps({k: resumo[k] for k in ('lojas', 'pares', 'arima', 'xgboost_original_mesmos_pares',
                                              'ordens_frequencia', 'passos_distribuicao', 'tempo_total_segundos')},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
