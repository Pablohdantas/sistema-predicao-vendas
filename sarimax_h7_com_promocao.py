
#!/usr/bin/env python3
"""Auditoria complementar SARIMAX H7 com promocao observada na data futura.

Executar na raiz do repositorio sistema-predicao-vendas, com .venv ativo:
    python sarimax_h7_com_promocao.py --modo verificar
    python -u sarimax_h7_com_promocao.py --modo executar --max-lojas 1 --max-origens 5
    python -u sarimax_h7_com_promocao.py --modo executar

Nao altera o experimento original. Salva resultados em diretorio NOVO.

Protocolo:
* Mesmas ordens por loja, selecao original por AIC SEM promocao, obtidas no JSON
  do SARIMAX original; constantes fixas trend='c', como na implementacao original.
* Reajuste no periodo de treino ate 2015-01-23, agora com exogenas de calendario,
  promocao e indicador para promo desconhecida em lacunas do historico.
* No teste, estados atualizados apenas com vendas observadas ate cada origem;
  promocao dos proximos sete dias vem de registros retrospectivos do train.csv.
* A disponibilidade ex ante da programacao promocional NAO foi comprovada.
* Resultado: sensibilidade ao adicionar promocao ao baseline, nao comparacao
  com otimizacao de hiperparametros sob o novo conjunto de exogenas.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DADOS = ROOT / 'dados'
CORTE = pd.Timestamp('2015-01-23')
FONTE = DADOS / 'processados/experimentos/cientifico_h7_flaml/previsoes_teste_h7_63_lojas.csv'
RAW = DADOS / 'brutos/train.csv'
ORIGINAL = DADOS / 'processados/experimentos/baselines_h7/sarimax_auto/completo/resumo_sarimax_h7.json'
SAIDA = DADOS / 'processados/experimentos/baselines_h7/sarimax_promocao_complementar'
CHAVES = ['loja_id', 'data_origem', 'data']
COLUNAS_SAIDA = CHAVES + ['vendas', 'previsao_automl', 'previsao_sarimax_promocao']


def ler_fontes() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, dict]]:
    for p in (FONTE, RAW, ORIGINAL):
        if not p.is_file():
            raise FileNotFoundError(f'Arquivo exigido nao encontrado: {p}')

    p = pd.read_csv(FONTE, parse_dates=['data_origem', 'data'])
    requeridas = set(CHAVES + ['horizonte_dias', 'vendas', 'vendas_previstas'])
    if not requeridas.issubset(p.columns):
        raise ValueError(f'Faltam colunas na fonte: {sorted(requeridas - set(p.columns))}')
    if (len(p) != 9682 or p['loja_id'].nunique() != 63
            or p['data_origem'].nunique() != 183
            or p.duplicated(CHAVES).any()
            or not (p['horizonte_dias'] == 7).all()
            or not (p['data'] - p['data_origem'] == pd.Timedelta(days=7)).all()
            or p['data_origem'].min() < CORTE):
        raise ValueError('Fonte nao corresponde aos 9.682 pares / 63 lojas / 183 origens H7')
    if not np.isfinite(p[['vendas', 'vendas_previstas']].to_numpy(dtype=float)).all():
        raise ValueError('Valores nao finitos na fonte FLAML')
    p = p.sort_values(CHAVES).reset_index(drop=True)

    raw = pd.read_csv(RAW, usecols=['Store', 'Date', 'Sales', 'Open', 'Promo'], parse_dates=['Date'])
    raw = raw[raw['Store'].isin(p['loja_id'].unique())].copy()
    if raw.duplicated(['Store', 'Date']).any():
        raise ValueError('Datas duplicadas em train.csv para lojas da amostra')
    if not raw['Promo'].dropna().isin([0, 1]).all():
        raise ValueError('Valores invalidos de Promo encontrados')
    raw.loc[raw['Open'] == 0, 'Sales'] = 0.0

    original = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    if original.get('lojas') != 63 or original.get('pares') != 9682:
        raise ValueError('Resumo original SARIMAX nao corresponde a amostra')
    ajustes = {int(x['loja_id']): x for x in original.get('ajustes', [])}
    if len(ajustes) != 63 or set(ajustes) != set(p['loja_id'].unique()):
        raise ValueError('Ordens originais indisponiveis para todas as 63 lojas')
    for loja, ajuste in ajustes.items():
        if len(ajuste['ordem']) != 3 or len(ajuste['ordem_sazonal']) != 4:
            raise ValueError(f'Ordens invalidas para loja {loja}')
        if ajuste['ordem_sazonal'][3] != 7:
            raise ValueError(f'Periodo sazonal inesperado para loja {loja}')
    return p, raw, ajustes


def exogenas(datas: pd.DatetimeIndex, promo: pd.Series) -> pd.DataFrame:
    """Promo desconhecida: numericamente 0 + indicador de ausencia 1."""
    dias = pd.DatetimeIndex(datas)
    dow = dias.dayofweek.to_numpy()
    valores = pd.to_numeric(promo.reindex(dias), errors='coerce')
    if not valores.dropna().isin([0, 1]).all():
        raise ValueError('Indicador promocional fora de {0, 1}')
    return pd.DataFrame({
        'dow_sin': np.sin(2 * np.pi * dow / 7),
        'dow_cos': np.cos(2 * np.pi * dow / 7),
        'fim_semana': (dow >= 5).astype(float),
        'promocao': valores.fillna(0).to_numpy(dtype=float),
        'promocao_desconhecida': valores.isna().to_numpy(dtype=float),
    }, index=dias)


def vendas_diarias_causais(loja_raw: pd.DataFrame, ultima_origem: pd.Timestamp) -> tuple[pd.Series, int]:
    """Mesma regra causal de imputacao do baseline SARIMAX original."""
    calendario = pd.date_range(loja_raw.index.min(), ultima_origem, freq='D')
    src = loja_raw['Sales'].reindex(calendario)
    por_dia = {i: [] for i in range(7)}
    total: list[float] = []
    valores: list[float] = []
    lacunas = 0
    for dia, valor in src.items():
        if pd.isna(valor):
            lacunas += 1
            referencias = por_dia[dia.dayofweek] or total
            valores.append(float(np.median(referencias)) if referencias else 0.0)
        else:
            x = float(valor)
            valores.append(x)
            por_dia[dia.dayofweek].append(x)
            total.append(x)
    return pd.Series(valores, index=calendario, dtype=float), lacunas


def auditar_cobertura(p: pd.DataFrame, raw: pd.DataFrame) -> None:
    # Verifica todos os sete passos de CADA origem, nao apenas o dia-alvo.
    expected = pd.DataFrame({
        'Store': np.repeat(p['loja_id'].to_numpy(dtype=int), 7),
        'Date': (np.repeat(p['data_origem'].to_numpy(), 7)
                 + pd.to_timedelta(np.tile(np.arange(1, 8), len(p)), unit='D')),
    })
    f = expected.merge(raw[['Store', 'Date', 'Promo']], on=['Store', 'Date'],
                       how='left', validate='many_to_one', sort=False)
    if f['Promo'].isna().any():
        raise ValueError(f'Promocao ausente em {int(f["Promo"].isna().sum())} passos futuros')
    print(f'Cobertura exogena H1-H7: {len(f):,}/{len(p) * 7:,} passos (100%)')


def metricas(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    pos = y > 0
    den = float(np.sum((y - y.mean()) ** 2))
    return {
        'n': len(y),
        'rmse': float(np.sqrt(np.mean((y - pred) ** 2))),
        'mae': float(np.mean(np.abs(y - pred))),
        'r2': float(1 - np.sum((y - pred) ** 2) / den) if den > 0 else None,
        'rmspe': float(np.sqrt(np.mean(((y[pos] - pred[pos]) / y[pos]) ** 2))) if pos.any() else None,
    }


def gravar_csv_atomico(df: pd.DataFrame, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temp = caminho.with_name(caminho.name + '.tmp')
    df.to_csv(temp, index=False, date_format='%Y-%m-%d')
    os.replace(temp, caminho)


def gravar_json_atomico(obj: dict, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temp = caminho.with_name(caminho.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, caminho)


def checar_checkpoint(c: pd.DataFrame, esperado: pd.DataFrame, loja: int) -> None:
    if list(c.columns) != COLUNAS_SAIDA or len(c) != len(esperado):
        raise ValueError(f'Checkpoint invalido da loja {loja}')
    c = c.sort_values(CHAVES).reset_index(drop=True)
    e = esperado.sort_values(CHAVES).reset_index(drop=True)
    for coluna in CHAVES:
        if not c[coluna].equals(e[coluna]):
            raise ValueError(f'Checkpoint divergente da loja {loja}: {coluna}')
    if (not np.allclose(c['vendas'], e['vendas'], atol=1e-8, rtol=0)
            or not np.allclose(c['previsao_automl'], e['vendas_previstas'], atol=1e-5, rtol=0)
            or not np.isfinite(c['previsao_sarimax_promocao']).all()):
        raise ValueError(f'Valores inconsistentes no checkpoint da loja {loja}')


def executar(p: pd.DataFrame, raw: pd.DataFrame, ajustes: dict[int, dict], args: argparse.Namespace) -> None:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    grupos = list(p.groupby('loja_id', sort=True))
    if args.max_lojas:
        grupos = grupos[:args.max_lojas]
    piloto = args.max_lojas is not None or args.max_origens is not None
    pasta = (SAIDA / f'piloto_{args.max_lojas or 63}lojas_{args.max_origens or "todas"}origens'
             if piloto else SAIDA / 'completo')
    checkpoints = pasta / 'lojas'
    outputs: list[pd.DataFrame] = []
    info: list[dict] = []

    for i, (loja, g) in enumerate(grupos, start=1):
        loja = int(loja)
        g = g.sort_values(CHAVES).reset_index(drop=True)
        if args.max_origens:
            g = g.head(args.max_origens).copy()
        arq = checkpoints / f'loja_{loja}.csv'
        detalhes = checkpoints / f'loja_{loja}.json'
        if not args.sem_retomar and arq.exists() and detalhes.exists():
            c = pd.read_csv(arq, parse_dates=['data_origem', 'data'])
            checar_checkpoint(c, g, loja)
            outputs.append(c)
            info.append(json.loads(detalhes.read_text(encoding='utf-8')))
            print(f'[{i}/{len(grupos)}] Loja {loja}: checkpoint recuperado', flush=True)
            continue

        shop = raw.loc[raw['Store'] == loja].set_index('Date').sort_index()
        if shop.empty:
            raise ValueError(f'Loja {loja}: sem dados brutos')
        serie, lacunas = vendas_diarias_causais(shop, g['data_origem'].max())
        promo = shop['Promo']
        treino = serie.loc[:CORTE]
        if len(treino) < 180:
            raise ValueError(f'Loja {loja}: treino inicial insuficiente')
        x_treino = exogenas(treino.index, promo)

        # Registra as lacunas antes de remover a coluna do modelo.
        # CORRECAO DO ERRO KeyError: 'promocao_desconhecida'.
        lacunas_promocao_treino = int(
            x_treino['promocao_desconhecida'].sum()
        )

        nomes_exogenas = list(x_treino.columns)
        if lacunas_promocao_treino == 0:
            nomes_exogenas.remove('promocao_desconhecida')

        x_treino = x_treino[nomes_exogenas]

        ordem = tuple(int(x) for x in ajustes[loja]['ordem'])
        ordem_sazonal = tuple(int(x) for x in ajustes[loja]['ordem_sazonal'])

        modelo = SARIMAX(
            treino.to_numpy(dtype=float), exog=x_treino.to_numpy(dtype=float),
            order=ordem, seasonal_order=ordem_sazonal, trend='c',
            enforce_stationarity=False, enforce_invertibility=False,
        )
        estado = modelo.fit(disp=False, maxiter=args.maxiter)
        convergiu = bool(estado.mle_retvals.get('converged', False))
        if not np.isfinite(estado.params).all():
            raise ValueError(f'Loja {loja}: parametros nao finitos')
        if not convergiu:
            print(f'AVISO loja {loja}: ajuste nao convergiu com maxiter={args.maxiter}', flush=True)

        origem_anterior = CORTE
        registros = []
        for linha in g.itertuples(index=False):
            origem = pd.Timestamp(linha.data_origem)
            if origem > origem_anterior:
                novas_datas = pd.date_range(
                    origem_anterior + pd.Timedelta(days=1),
                    origem,
                    freq='D'
                )
                novas_vendas = serie.reindex(novas_datas)
                if novas_vendas.isna().any():
                    raise ValueError('Historico irregular apos regularizacao')

                estado = estado.append(
                    novas_vendas.to_numpy(dtype=float),
                    exog=exogenas(
                        novas_datas, promo
                    )[nomes_exogenas].to_numpy(dtype=float),
                    refit=False
                )
                origem_anterior = origem

            futuras = pd.date_range(
                origem + pd.Timedelta(days=1),
                periods=7,
                freq='D'
            )
            x_futuro = exogenas(futuras, promo)
            if (x_futuro['promocao_desconhecida'] > 0).any():
                raise ValueError(
                    f'Loja {loja}, origem {origem.date()}: promocao futura ausente'
                )

            pred = float(
                estado.forecast(
                    steps=7,
                    exog=x_futuro[nomes_exogenas].to_numpy(dtype=float)
                )[-1]
            )
            if not np.isfinite(pred):
                raise ValueError(
                    f'Loja {loja}, origem {origem.date()}: previsao nao finita'
                )

            registros.append({
                'loja_id': loja,
                'data_origem': origem,
                'data': pd.Timestamp(linha.data),
                'vendas': float(linha.vendas),
                'previsao_automl': float(linha.vendas_previstas),
                'previsao_sarimax_promocao': max(0.0, pred),
            })

        c = pd.DataFrame(registros, columns=COLUNAS_SAIDA)
        detalhe = {
            'loja_id': loja,
            'ordem': list(ordem),
            'ordem_sazonal': list(ordem_sazonal),
            'convergiu': convergiu,
            'maxiter': args.maxiter,
            'ordens_reutilizadas_do_sarimax_original': True,
            'lacunas_vendas': lacunas,
            'lacunas_promocao_no_treino': lacunas_promocao_treino,
            'pares': len(c),
            'exogenas_efetivas': nomes_exogenas,
        }

        gravar_csv_atomico(c, arq)
        gravar_json_atomico(detalhe, detalhes)
        outputs.append(c)
        info.append(detalhe)

        print(
            f'[{i}/{len(grupos)}] Loja {loja}: '
            f'{len(c)} pares; convergiu={convergiu}',
            flush=True
        )

    result = pd.concat(outputs, ignore_index=True).sort_values(CHAVES).reset_index(drop=True)

    if not piloto and (len(result) != 9682 or result['loja_id'].nunique() != 63):
        raise ValueError('Resultado completo nao cobre a amostra original')

    y = result['vendas'].to_numpy(dtype=float)

    resumo = {
        'tipo': 'sarimax_h7_promocao_complementar',
        'piloto': piloto,
        'caracterizacao': (
            'Cenario retrospectivo com promocao real dos proximos sete dias; '
            'disponibilidade ex ante nao comprovada'
        ),
        'ordens': 'Fixadas por loja no SARIMAX original, selecionadas SEM promocao',
        'tendencia': "trend='c' preservado do SARIMAX original",
        'exogenas_base': ['dow_sin', 'dow_cos', 'fim_semana', 'promocao'],
        'exogena_adicional_se_houver_lacunas': 'promocao_desconhecida',
        'promocao_desconhecida': (
            '0 + indicador 1 para datas historicas ausentes; '
            'os sete dias futuros tem promo conhecida retrospectivamente'
        ),
        'lojas': int(result['loja_id'].nunique()),
        'pares': len(result),
        'origens': int(result['data_origem'].nunique()),
        'sarimax_promocao': metricas(
            y,
            result['previsao_sarimax_promocao'].to_numpy(dtype=float)
        ),
        'xgboost_original': metricas(
            y,
            result['previsao_automl'].to_numpy(dtype=float)
        ),
        'convergencia': dict(Counter(str(a['convergiu']) for a in info)),
        'ajustes': info,
        'gerado_em_utc': datetime.now(timezone.utc).isoformat(),
    }

    gravar_csv_atomico(
        result,
        pasta / 'comparacao_sarimax_h7_promocao.csv'
    )
    gravar_json_atomico(
        resumo,
        pasta / 'resumo_sarimax_h7_promocao.json'
    )

    print('\n=== RESULTADO COMPLEMENTAR ===')
    for nome in ('sarimax_promocao', 'xgboost_original'):
        m = resumo[nome]
        print(
            f'{nome}: n={m["n"]} RMSE={m["rmse"]:.2f} '
            f'MAE={m["mae"]:.2f} R2={m["r2"]:.4f} '
            f'RMSPE={m["rmspe"] * 100:.2f}%'
        )

    print('Convergencia:', resumo['convergencia'])
    print('Arquivos salvos em:', pasta)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--modo', choices=['verificar', 'executar'], default='verificar')
    parser.add_argument('--max-lojas', type=int, default=None)
    parser.add_argument('--max-origens', type=int, default=None)
    parser.add_argument('--maxiter', type=int, default=75)
    parser.add_argument('--sem-retomar', action='store_true')

    args = parser.parse_args()

    for nome in ('max_lojas', 'max_origens', 'maxiter'):
        valor = getattr(args, nome)
        if valor is not None and valor < 1:
            parser.error(
                f'--{nome.replace("_", "-")} deve ser positivo'
            )

    p, raw, ajustes = ler_fontes()

    print('=== SARIMAX H7 + PROMOCAO (COMPLEMENTAR) ===')
    print(
        f'Amostra: {len(p)} pares, '
        f'{p.loja_id.nunique()} lojas, '
        f'{p.data_origem.nunique()} origens'
    )
    print('Ordens originais disponiveis:', len(ajustes))

    auditar_cobertura(p, raw)

    if args.modo == 'verificar':
        print('Verificacao concluida. Nenhum arquivo criado ou alterado.')
    else:
        executar(p, raw, ajustes, args)


if __name__ == '__main__':
    main()
