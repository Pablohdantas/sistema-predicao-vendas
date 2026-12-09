"""Utilidades compartilhadas pelos scripts de revisão da banca.

As funções de carga/preparo reproduzem fielmente as de
``dados/scripts/executar_automl_rossmann_h7_flaml.py`` (que não é alterado),
com a única diferença de aceitar uma lista de atributos numéricos para
permitir a ablação. Todos os resultados vão para
``dados/processados/experimentos/revisao_banca/``; os experimentos originais
nunca são lidos para escrita.
"""
import gc
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[3]
DADOS = ROOT / 'dados'
PROCESSADOS = DADOS / 'processados'
TREINAMENTO = PROCESSADOS / 'treinamento'
EXPERIMENTOS = PROCESSADOS / 'experimentos'
ORIGINAL_H7 = EXPERIMENTOS / 'cientifico_h7_flaml'
REVISAO = EXPERIMENTOS / 'revisao_banca'
CORTE = pd.Timestamp('2015-01-23')

NUMERICAS = ['promocao', 'promocao_continua', 'mes_renovacao_promocao',
             'feriado', 'feriado_escolar', 'distancia_concorrente', 'dia_semana',
             'dia_mes', 'mes', 'semana_ano', 'lag_7', 'lag_14', 'lag_21',
             'lag_28', 'media_movel_7', 'media_movel_28']
CATEGORICAS = ['tipo_loja', 'sortimento']
META = ['loja_id', 'data', 'data_origem']
# Indicadores comerciais/calendário observados na DATA-ALVO (conhecidos só ex post
# ou por planejamento): retirados na ablação pedida pela banca.
INDICADORES_DATA_ALVO = ['promocao', 'feriado', 'feriado_escolar',
                         'promocao_continua', 'mes_renovacao_promocao']
NUMERICAS_SEM_INDICADORES = [c for c in NUMERICAS if c not in INDICADORES_DATA_ALVO]


# ---------------------------------------------------------------- gravação
def gravar_json(obj, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=destino.parent, suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, destino)


def gravar_csv(df: pd.DataFrame, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=destino.parent, suffix='.tmp')
    os.close(fd)
    df.to_csv(tmp, index=False, date_format='%Y-%m-%d')
    os.replace(tmp, destino)


def preparar_saida(saida: Path, retomar: bool) -> Path:
    """Garante que a pasta é nova (ou retomada explicitamente) e fica sob revisao_banca."""
    saida = saida.resolve()
    if REVISAO.resolve() not in saida.parents and saida != REVISAO.resolve():
        raise SystemExit(f'Saída {saida} fora de {REVISAO}; recusado para proteger os originais.')
    if saida.exists() and any(saida.iterdir()) and not retomar:
        raise SystemExit(f'{saida} já contém arquivos. Use --retomar ou outra --saida.')
    saida.mkdir(parents=True, exist_ok=True)
    return saida


def ambiente() -> dict:
    import importlib.metadata as md
    versoes = {}
    for p in ('numpy', 'pandas', 'scikit-learn', 'xgboost', 'lightgbm', 'flaml',
              'statsmodels', 'pmdarima', 'scipy', 'shap'):
        try:
            versoes[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    try:
        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, check=True).stdout.strip()
        sujo = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'],
                                   capture_output=True, text=True).stdout.strip())
    except Exception:  # noqa: BLE001
        commit, sujo = None, None
    return {'git_commit': commit, 'git_arvore_modificada': sujo,
            'python': platform.python_version(), 'versoes': versoes,
            'gerado_em_utc': datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------- dados H7
def carregar():
    """Cópia de ``carregar`` do script FLAML original, com as mesmas verificações."""
    df = pd.read_csv(PROCESSADOS / 'atributos_h7.csv', parse_dates=['data', 'data_origem'],
                     low_memory=False)
    if df.duplicated(['loja_id', 'data']).any():
        raise ValueError('Pares loja-data repetidos.')
    if not (df['data'] - df['data_origem']).eq(pd.Timedelta(days=7)).all():
        raise ValueError('Horizonte diferente de H7.')
    treino = df.loc[df['data'] <= CORTE].copy().reset_index(drop=True)
    teste = df.loc[df['data_origem'] >= CORTE].copy().reset_index(drop=True)
    del df
    if treino.empty or teste.empty or treino['data'].max() >= teste['data'].min():
        raise ValueError('Corte temporal externo inválido.')
    metadados = pd.read_csv(TREINAMENTO / 'metadata_treino.csv', parse_dates=['data', 'data_origem'])
    if len(metadados) != len(treino) or not metadados[META].equals(treino[META]):
        raise ValueError('Metadados/índices de validação não correspondem ao dataset.')
    folds = []
    with np.load(TREINAMENTO / 'indices_validacao_temporal.npz') as indices:
        for i in range(1, 5):
            ti = indices[f'treino_{i}'].astype(np.int64)
            vi = indices[f'validacao_{i}'].astype(np.int64)
            if (not len(ti) or not len(vi) or ti.min() < 0 or vi.min() < 0
                    or ti.max() >= len(treino) or vi.max() >= len(treino)
                    or np.intersect1d(ti, vi).size):
                raise ValueError(f'Índices inválidos na dobra {i}.')
            if treino.iloc[ti]['data'].max() > treino.iloc[vi]['data_origem'].min():
                raise ValueError(f'Vazamento temporal na dobra {i}.')
            folds.append((ti, vi))
    amostra = pd.read_csv(PROCESSADOS / 'amostra_arima.csv')['loja_id'].astype(int).tolist()
    if len(amostra) != 63 or len(set(amostra)) != 63 or not set(amostra).issubset(set(teste.loja_id)):
        raise ValueError('A amostra fixa de 63 lojas é inválida.')
    gc.collect()
    return treino, teste, folds, amostra


def preparar(a, b, numericas=NUMERICAS):
    """Imputação e categorias aprendidas somente do treino (idêntico ao original)."""
    a = a[numericas + CATEGORICAS].copy()
    b = b[numericas + CATEGORICAS].copy()
    mediana = pd.to_numeric(a['distancia_concorrente'], errors='coerce').median()
    if pd.isna(mediana):
        raise ValueError('Distância inteiramente ausente no treino.')
    for x in (a, b):
        for c in numericas:
            x[c] = pd.to_numeric(x[c], errors='coerce').astype('float32')
        x['distancia_concorrente'] = x['distancia_concorrente'].fillna(mediana)
        for c in CATEGORICAS:
            x[c] = x[c].fillna('desconhecido').astype(str)
    for c in CATEGORICAS:
        categorias = sorted(a[c].unique())
        a[c] = pd.Categorical(a[c], categories=categorias)
        b[c] = pd.Categorical(b[c], categories=categorias)
    x_a = pd.get_dummies(a, columns=CATEGORICAS, dtype='int8')
    x_b = pd.get_dummies(b, columns=CATEGORICAS, dtype='int8').reindex(columns=x_a.columns, fill_value=0)
    return x_a, x_b


def metricas(real, previsto):
    y = np.asarray(real, dtype=float)
    p = np.asarray(previsto, dtype=float)
    validos = y > 0
    return {'quantidade': int(len(y)),
            'rmse': float(np.sqrt(mean_squared_error(y, p))),
            'mae': float(mean_absolute_error(y, p)),
            'r2': float(r2_score(y, p)),
            'rmspe': float(np.sqrt(np.mean(((y[validos] - p[validos]) / y[validos]) ** 2)))
            if validos.any() else None}
