"""Apoio comum aos testes: dados sintéticos determinísticos e isolamento do armazenamento.

Os testes usam unittest (biblioteca padrão), para rodar sem dependências
novas; o pytest também os coleta:
    .venv/bin/python -m unittest discover -s tests -v
    .venv/bin/python -m pytest            # quando pytest estiver instalado
O teste de fluxo completo (treino real) só roda com RODAR_TESTES_LENTOS=1.
"""
import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
LENTO = os.environ.get('RODAR_TESTES_LENTOS') == '1'


def dataset_sintetico(lojas=(1, 2), dias=200, inicio='2024-01-01', semente=0) -> pd.DataFrame:
    """Vendas diárias com sazonalidade semanal, tendência leve e promoção."""
    rng = np.random.default_rng(semente)
    datas = pd.date_range(inicio, periods=dias, freq='D')
    linhas = []
    for loja in lojas:
        base = 4000 + 800 * loja
        for i, d in enumerate(datas):
            promo = int(d.dayofweek < 5 and (i // 7) % 2 == 0)
            vendas = (base * (1 + 0.25 * np.sin(2 * np.pi * d.dayofweek / 7)) * (1 + 0.15 * promo)
                      + 2 * i + rng.normal(0, 150))
            linhas.append({
                'loja_id': loja, 'data': d.strftime('%Y-%m-%d'), 'vendas': round(max(vendas, 0), 2),
                'promocao': promo, 'promocao_continua': int(loja % 2 == 0),
                'mes_renovacao_promocao': int(d.month in (1, 4, 7, 10)) if loja % 2 == 0 else np.nan,
                'feriado': int(d.month == 1 and d.day == 1), 'feriado_escolar': int(d.month == 7),
                'distancia_concorrente': 500.0 * loja, 'tipo_loja': 'a' if loja % 2 else 'b',
                'sortimento': 'a',
            })
    return pd.DataFrame(linhas)


def csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode('utf-8')


class ApiIsoladaTestCase(unittest.TestCase):
    """Cria TestClient com todas as pastas de execução apontando para um diretório temporário."""

    def setUp(self):
        from fastapi.testclient import TestClient

        from backend.app import main
        from backend.app.routers import execucoes as r_execucoes
        from backend.app.routers import previsoes_automaticas as r_prev_auto
        from backend.app.routers import previsoes_semanais as r_semanais
        from backend.app.routers import treinamento_semanal as r_treino_semanal
        from backend.app.services import execucoes_service, previsao_service, treinamento_service

        self.tmp = Path(tempfile.mkdtemp(prefix='teste_execucoes_'))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for modulo in (execucoes_service, treinamento_service, r_execucoes, previsao_service, r_prev_auto):
            p = mock.patch.object(modulo, 'PASTA_EXECUCOES', self.tmp)
            p.start()
            self.addCleanup(p.stop)
        for modulo in (r_treino_semanal, treinamento_service):
            p = mock.patch.object(modulo, 'EXECUCAO_ATIVA', None)
            p.start()
            self.addCleanup(p.stop)
        for f in (r_semanais.carregar_modelo_semanal, r_semanais.carregar_explicador_semanal,
                  previsao_service.carregar_modelo):
            f.cache_clear()
            self.addCleanup(f.cache_clear)
        self.r_treino_semanal = r_treino_semanal
        self.client = TestClient(main.app)

    def enviar(self, df=None, nome='dados.csv', conteudo=None):
        conteudo = csv_bytes(df) if conteudo is None else conteudo
        return self.client.post('/datasets/upload', files={'arquivo': (nome, conteudo, 'text/csv')})
