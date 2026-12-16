"""Fluxo completo upload -> treino multihorizonte -> previsão semanal -> SHAP.

Treina de verdade (FLAML com 1 tentativa/1 s por algoritmo) numa base sintética
pequena, em diretório temporário. Leva dezenas de segundos; por isso só roda com
    RODAR_TESTES_LENTOS=1 .venv/bin/python -m unittest tests.test_fluxo_e2e -v
(ou `pytest -m lento` com a mesma variável).
"""
import time
import unittest

import numpy as np

from apoio import LENTO, ApiIsoladaTestCase, dataset_sintetico

try:
    import pytest
    marcador = pytest.mark.lento
except ImportError:  # pytest não instalado: unittest puro
    def marcador(cls):
        return cls


@marcador
@unittest.skipUnless(LENTO, 'defina RODAR_TESTES_LENTOS=1 para o fluxo com treinamento real')
class TestFluxoCompleto(ApiIsoladaTestCase):
    TIMEOUT = 300

    def test_upload_treino_previsao_shap(self):
        # 1. upload
        r = self.enviar(dataset_sintetico(lojas=(1, 2), dias=200))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()['valido'], r.json()['erros'])
        execucao = r.json()['execucao_id']

        # 2. treino em segundo plano (thread real) + polling do status
        r = self.client.post(f'/treinamentos-semanais/{execucao}',
                             json={'tentativas': 1, 'tempo_por_algoritmo': 1})
        self.assertEqual(r.status_code, 202, r.text)
        limite = time.monotonic() + self.TIMEOUT
        while True:
            status = self.client.get(f'/treinamentos-semanais/{execucao}').json()
            if status['status'] != 'em_andamento' or time.monotonic() > limite:
                break
            time.sleep(1)
        self.assertEqual(status['status'], 'concluido', status)
        self.assertIn(status['algoritmo_vencedor'], ('lgbm', 'xgboost'))
        pasta = self.tmp / execucao / 'multihorizonte'
        for arq in ('modelo_multihorizonte.joblib', 'relatorio.json', 'previsoes_teste.csv', 'previsoes_futuras.json'):
            self.assertTrue((pasta / arq).is_file(), arq)
        # treino repetido é recusado (não sobrescreve)
        self.assertEqual(self.client.post(f'/treinamentos-semanais/{execucao}', json={}).status_code, 409)

        # 3. previsão semanal
        url = f'/previsoes/execucoes/{execucao}/lojas/1/semanal'
        r = self.client.post(url)
        self.assertEqual(r.status_code, 200, r.text)
        prev = r.json()
        self.assertEqual([p['horizonte_dias'] for p in prev['previsoes']], list(range(1, 8)))
        valores = np.array([p['vendas_previstas'] for p in prev['previsoes']])
        self.assertTrue(np.isfinite(valores).all() and (valores >= 0).all())
        self.assertAlmostEqual(prev['total_semanal_previsto'], round(valores.sum(), 2), places=1)
        self.assertEqual(prev['data_origem'], '2024-07-18')  # último dia observado (200 dias desde 2024-01-01)
        # registro imutável por origem: segunda chamada devolve a mesma previsão
        self.assertEqual(self.client.post(url).json()['previsoes'], prev['previsoes'])

        # 4. explicação SHAP de cada dia
        for dia in (1, 7):
            r = self.client.post(f'/previsoes/execucoes/{execucao}/lojas/1/semanal/explicacao/{dia}')
            self.assertEqual(r.status_code, 200, r.text)
            exp = r.json()
            self.assertEqual(exp['horizonte_dias'], dia)
            shap = exp['explicabilidade']
            self.assertLess(shap['diferenca_reconstrucao'], 0.1)
            self.assertTrue(shap['principais_contribuicoes'])
            self.assertAlmostEqual(exp['vendas_previstas'], prev['previsoes'][dia - 1]['vendas_previstas'], places=1)


if __name__ == '__main__':
    unittest.main()
