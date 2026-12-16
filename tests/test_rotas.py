"""Testes das rotas da API (sem treinamento real; pastas isoladas em diretório temporário)."""
import json
import unittest
import uuid
from unittest import mock

from apoio import ApiIsoladaTestCase, dataset_sintetico


class TestRotasBasicas(ApiIsoladaTestCase):
    def test_raiz_e_health(self):
        self.assertEqual(self.client.get('/').json()['status'], 'online')
        self.assertEqual(self.client.get('/health').json(), {'status': 'ok'})

    def test_openapi_lista_rotas_principais(self):
        caminhos = self.client.get('/openapi.json').json()['paths']
        for rota in ('/datasets/upload', '/treinamentos-semanais/{execucao_id}',
                     '/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal',
                     '/previsoes/execucoes/{execucao_id}/lojas/{loja_id}/semanal/explicacao/{dia}'):
            self.assertIn(rota, caminhos)


    def test_rotas_nao_duplicadas(self):
        # Regressão: main.py registrava treinamento_semanal_router duas vezes.
        # Nesta versão do FastAPI os routers incluídos não aparecem achatados em app.routes;
        # a duplicata se manifesta como "Duplicate Operation ID" ao gerar o OpenAPI.
        import warnings

        from backend.app.main import app
        app.openapi_schema = None
        try:
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter('always')
                app.openapi()
        finally:
            app.openapi_schema = None
        duplicadas = [str(a.message) for a in avisos if 'Duplicate Operation ID' in str(a.message)]
        self.assertEqual(duplicadas, [])


class TestUpload(ApiIsoladaTestCase):
    def test_upload_valido_cria_execucao(self):
        r = self.enviar(dataset_sintetico(dias=120))
        self.assertEqual(r.status_code, 200, r.text)
        corpo = r.json()
        self.assertTrue(corpo['valido'])
        self.assertEqual(corpo['status'], 'aguardando_treinamento')
        pasta = self.tmp / corpo['execucao_id']
        self.assertTrue((pasta / 'dataset.csv').is_file())
        self.assertEqual(json.loads((pasta / 'validacao.json').read_text())['execucao_id'], corpo['execucao_id'])

    def test_upload_rejeitado_nao_cria_execucao(self):
        df = dataset_sintetico(dias=120)
        df.loc[0, 'vendas'] = -1
        r = self.enviar(df)
        self.assertEqual(r.status_code, 200)
        corpo = r.json()
        self.assertFalse(corpo['valido'])
        self.assertEqual(corpo['status'], 'rejeitado')
        self.assertIsNone(corpo['execucao_id'])
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_upload_extensao_invalida_422(self):
        r = self.enviar(conteudo=b'a,b\n1,2\n', nome='dados.txt')
        self.assertEqual(r.status_code, 422)

    def test_upload_vazio_422(self):
        self.assertEqual(self.enviar(conteudo=b'', nome='dados.csv').status_code, 422)

    def test_upload_sem_arquivo_422(self):
        self.assertEqual(self.client.post('/datasets/upload').status_code, 422)

    def test_listagem_de_execucoes(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        r = self.client.get('/execucoes/')
        self.assertEqual(r.status_code, 200)
        self.assertIn(execucao, json.dumps(r.json()))


class TestTreinamentoSemanalRotas(ApiIsoladaTestCase):
    def test_id_invalido_422(self):
        self.assertEqual(self.client.get('/treinamentos-semanais/nao-e-um-id').status_code, 422)
        self.assertEqual(self.client.get('/treinamentos-semanais/' + 'g' * 32).status_code, 422)

    def test_id_inexistente_404(self):
        self.assertEqual(self.client.get(f'/treinamentos-semanais/{uuid.uuid4().hex}').status_code, 404)
        r = self.client.post(f'/treinamentos-semanais/{uuid.uuid4().hex}', json={})
        self.assertEqual(r.status_code, 404)

    def test_status_nao_iniciado(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        r = self.client.get(f'/treinamentos-semanais/{execucao}')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['status'], 'nao_iniciado')

    def test_configuracao_fora_dos_limites_422(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        for cfg in ({'tentativas': 0}, {'tentativas': 31}, {'tempo_por_algoritmo': 0}):
            with self.subTest(cfg=cfg):
                r = self.client.post(f'/treinamentos-semanais/{execucao}', json=cfg)
                self.assertEqual(r.status_code, 422)

    def test_inicio_e_conflitos_409(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        # Treino substituído por uma função vazia: só a orquestração da rota é testada aqui.
        with mock.patch.object(self.r_treino_semanal.threading, 'Thread') as Thread:
            r = self.client.post(f'/treinamentos-semanais/{execucao}', json={'tentativas': 1, 'tempo_por_algoritmo': 1})
            self.assertEqual(r.status_code, 202, r.text)
            Thread.return_value.start.assert_called_once()
            self.assertEqual(self.client.get(f'/treinamentos-semanais/{execucao}').json()['status'], 'em_andamento')
            # Outro treinamento enquanto o primeiro está ativo.
            outra = self.enviar(dataset_sintetico(dias=120, semente=1)).json()['execucao_id']
            self.assertEqual(self.client.post(f'/treinamentos-semanais/{outra}', json={}).status_code, 409)
            # Mesma execução de novo, já com processo liberado: status em andamento impede repetição.
            self.r_treino_semanal.EXECUCAO_ATIVA = None
            self.assertEqual(self.client.post(f'/treinamentos-semanais/{execucao}', json={}).status_code, 409)

    def test_em_andamento_sem_processo_vira_interrompido(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        with mock.patch.object(self.r_treino_semanal.threading, 'Thread'):
            self.client.post(f'/treinamentos-semanais/{execucao}', json={})
        self.r_treino_semanal.EXECUCAO_ATIVA = None
        self.assertEqual(self.client.get(f'/treinamentos-semanais/{execucao}').json()['status'], 'interrompido')

    def test_nao_sobrescreve_artefatos(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        (self.tmp / execucao / 'multihorizonte').mkdir()
        self.assertEqual(self.client.post(f'/treinamentos-semanais/{execucao}', json={}).status_code, 409)


class TestPrevisaoSemanalRotas(ApiIsoladaTestCase):
    def test_sem_modelo_treinado_404(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        r = self.client.post(f'/previsoes/execucoes/{execucao}/lojas/1/semanal')
        self.assertEqual(r.status_code, 404)

    def test_parametros_invalidos_422(self):
        execucao = self.enviar(dataset_sintetico(dias=120)).json()['execucao_id']
        base = f'/previsoes/execucoes/{execucao}/lojas'
        self.assertEqual(self.client.post(f'{base}/0/semanal').status_code, 422)
        self.assertEqual(self.client.post(f'{base}/1/semanal/explicacao/0').status_code, 422)
        self.assertEqual(self.client.post(f'{base}/1/semanal/explicacao/8').status_code, 422)
        self.assertEqual(self.client.post('/previsoes/execucoes/xyz/lojas/1/semanal').status_code, 422)

    def test_listar_lojas(self):
        execucao = self.enviar(dataset_sintetico(lojas=(3, 7), dias=120)).json()['execucao_id']
        r = self.client.get(f'/previsoes/execucoes/{execucao}/lojas')
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn('3', json.dumps(r.json()))
        self.assertIn('7', json.dumps(r.json()))


if __name__ == '__main__':
    unittest.main()
