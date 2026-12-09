"""Regra de fechamento habitual: dias da semana em que a loja costuma fechar recebem previsão 0.

Unitários (calendario_funcionamento_service) e de rota, com um modelo XGBoost
pequeno treinado na hora sobre os exemplos do próprio pipeline (sem FLAML),
para rodar rápido em toda execução da suíte.
"""
import unittest

import joblib
import numpy as np
import pandas as pd

from apoio import ApiIsoladaTestCase, dataset_sintetico
from backend.app.services.calendario_funcionamento_service import (
    aplicar_fechamento_habitual,
    dias_fechados_habituais,
    frequencia_abertura,
)

DOMINGO = 6


def com_domingos_abertos(df: pd.DataFrame, loja: int, quantos: int) -> pd.DataFrame:
    """Remove os domingos da loja, mantendo apenas os `quantos` primeiros."""
    datas = pd.to_datetime(df.data)
    domingos = df.index[(df.loja_id == loja) & (datas.dt.dayofweek == DOMINGO)]
    return df.drop(index=domingos[quantos:]).reset_index(drop=True)


class TestRegraFechamento(unittest.TestCase):
    def setUp(self):
        # 286 dias (01/01/2024, segunda, a 12/10/2024, sábado) = exatamente 40 domingos
        # dentro do período do histórico, mesmo removendo domingos; lojas 1 e 2.
        self.base = dataset_sintetico(lojas=(1, 2), dias=286)
        self.assertEqual((pd.to_datetime(self.base.data[self.base.loja_id == 1]).dt.dayofweek == DOMINGO).sum(), 40)

    def test_loja_que_fecha_aos_domingos(self):
        df = com_domingos_abertos(self.base, loja=1, quantos=0)
        self.assertEqual(dias_fechados_habituais(df, 1), {DOMINGO})
        self.assertEqual(dias_fechados_habituais(df, 2), set())  # outra loja não é afetada

    def test_loja_que_abre_todos_os_dias(self):
        self.assertEqual(dias_fechados_habituais(self.base, 1), set())
        self.assertTrue(all(f == 1.0 for f in frequencia_abertura(self.base, 1).values()))

    def test_loja_com_poucos_domingos_abertos(self):
        # 3 de 40 domingos (7,5%) < 10% -> fechado habitual
        df = com_domingos_abertos(self.base, loja=1, quantos=3)
        self.assertAlmostEqual(frequencia_abertura(df, 1)[DOMINGO], 3 / 40)
        self.assertEqual(dias_fechados_habituais(df, 1), {DOMINGO})

    def test_limiar_de_10_por_cento(self):
        # 4 de 40 domingos = exatamente 10% -> não é "menos de 10%": continua aberto
        df = com_domingos_abertos(self.base, loja=1, quantos=4)
        self.assertEqual(dias_fechados_habituais(df, 1), set())
        df = com_domingos_abertos(self.base, loja=1, quantos=8)  # 20%
        self.assertEqual(dias_fechados_habituais(df, 1), set())

    def test_registro_com_venda_zero_conta_como_fechado(self):
        df = self.base.copy()
        domingo = pd.to_datetime(df.data).dt.dayofweek == DOMINGO
        df.loc[(df.loja_id == 1) & domingo, 'vendas'] = 0.0
        self.assertEqual(dias_fechados_habituais(df, 1), {DOMINGO})

    def test_loja_inexistente_nao_tem_dias_fechados(self):
        self.assertEqual(dias_fechados_habituais(self.base, 99), set())

    def test_aplicar_zera_marca_e_recalcula_total(self):
        previsao = {'loja_id': 1, 'data_origem': '2024-07-13', 'previsoes': [
            {'horizonte_dias': h, 'data_prevista': str((pd.Timestamp('2024-07-13') + pd.Timedelta(days=h)).date()),
             'vendas_previstas': 100.0} for h in range(1, 8)], 'total_semanal_previsto': 700.0}
        r = aplicar_fechamento_habitual(previsao, {DOMINGO})
        marcados = [i for i in r['previsoes'] if i['fechado_previsto']]
        self.assertEqual([i['data_prevista'] for i in marcados], ['2024-07-14'])  # domingo
        self.assertEqual(marcados[0]['vendas_previstas'], 0.0)
        self.assertEqual(r['total_semanal_previsto'], 600.0)
        self.assertEqual(r['dias_fechados_habituais'], ['domingo'])
        self.assertEqual(previsao['total_semanal_previsto'], 700.0)  # entrada não é alterada


class TestRotasComFechamento(ApiIsoladaTestCase):
    """Loja 1 fecha aos domingos; loja 2 abre todos os dias."""

    def setUp(self):
        super().setUp()
        df = com_domingos_abertos(dataset_sintetico(lojas=(1, 2), dias=200), loja=1, quantos=0)
        self.execucao = self.enviar(df).json()['execucao_id']
        self._treinar_modelo_pequeno(df)

    def _treinar_modelo_pequeno(self, df):
        from xgboost import XGBRegressor

        from backend.app.services.pipeline_multihorizonte_service import preparar_exemplos
        from backend.app.services.preprocessamento_service import ajustar_preprocessamento, transformar_atributos
        dados = df.copy()
        dados['loja_id'] = dados.loja_id.astype(str)
        dados['data'] = pd.to_datetime(dados['data'])
        exemplos = preparar_exemplos(dados)
        esquema = ajustar_preprocessamento(exemplos)
        modelo = XGBRegressor(n_estimators=20, max_depth=3, random_state=0)
        modelo.fit(transformar_atributos(exemplos, esquema), exemplos['vendas'].to_numpy(float))
        destino = self.tmp / self.execucao / 'multihorizonte'
        destino.mkdir()
        joblib.dump({'tipo': 'multihorizonte', 'horizontes': list(range(1, 8)), 'algoritmo': 'xgboost',
                     'modelo': modelo, 'preprocessamento': esquema}, destino / 'modelo_multihorizonte.joblib')

    def prever(self, loja):
        r = self.client.post(f'/previsoes/execucoes/{self.execucao}/lojas/{loja}/semanal')
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_previsao_zera_domingo_da_loja_que_fecha(self):
        corpo = self.prever(1)
        domingos = [p for p in corpo['previsoes'] if pd.Timestamp(p['data_prevista']).dayofweek == DOMINGO]
        self.assertEqual(len(domingos), 1)
        self.assertTrue(domingos[0]['fechado_previsto'])
        self.assertEqual(domingos[0]['vendas_previstas'], 0.0)
        outros = [p for p in corpo['previsoes'] if p not in domingos]
        self.assertTrue(all(not p['fechado_previsto'] and p['vendas_previstas'] > 0 for p in outros))
        self.assertAlmostEqual(corpo['total_semanal_previsto'], sum(p['vendas_previstas'] for p in corpo['previsoes']), places=1)
        self.assertEqual(corpo['dias_fechados_habituais'], ['domingo'])
        # o registro imutável preserva a marca
        self.assertEqual(self.prever(1)['previsoes'], corpo['previsoes'])

    def test_loja_aberta_todos_os_dias_nao_tem_fechamento(self):
        corpo = self.prever(2)
        self.assertTrue(all(not p['fechado_previsto'] and p['vendas_previstas'] > 0 for p in corpo['previsoes']))
        self.assertEqual(corpo['dias_fechados_habituais'], [])

    def test_explicacao_do_dia_fechado_traz_mensagem(self):
        corpo = self.prever(1)
        dia = next(p['horizonte_dias'] for p in corpo['previsoes'] if p['fechado_previsto'])
        r = self.client.post(f'/previsoes/execucoes/{self.execucao}/lojas/1/semanal/explicacao/{dia}')
        self.assertEqual(r.status_code, 200, r.text)
        exp = r.json()
        self.assertTrue(exp['fechado_previsto'])
        self.assertIsNone(exp['explicabilidade'])
        self.assertEqual(exp['vendas_previstas'], 0.0)
        self.assertIn('costuma fechar aos domingos', exp['mensagem'])

    def test_explicacao_de_dia_aberto_continua_com_shap(self):
        corpo = self.prever(1)
        dia = next(p['horizonte_dias'] for p in corpo['previsoes'] if not p['fechado_previsto'])
        exp = self.client.post(f'/previsoes/execucoes/{self.execucao}/lojas/1/semanal/explicacao/{dia}').json()
        self.assertFalse(exp['fechado_previsto'])
        self.assertLess(exp['explicabilidade']['diferenca_reconstrucao'], 0.1)
        self.assertTrue(np.isclose(exp['vendas_previstas'],
                                   corpo['previsoes'][dia - 1]['vendas_previstas'], atol=0.01))


if __name__ == '__main__':
    unittest.main()
