"""Testes do validador do CSV (dados/scripts/template.py e backend validacao_csv_service)."""
import unittest

import numpy as np
import pandas as pd

from apoio import csv_bytes, dataset_sintetico
from backend.app.services.validacao_csv_service import MIN_DIAS_API, MIN_LINHAS_API, validar_csv
from dados.scripts.template import validar_template


def validar(df):
    return validar_template(df, min_linhas=MIN_LINHAS_API, min_dias=MIN_DIAS_API)


class TestValidarTemplate(unittest.TestCase):
    def setUp(self):
        self.df = dataset_sintetico(dias=120)

    def assertErroContem(self, df, trecho):
        r = validar(df)
        self.assertFalse(r.valido, f'esperava erro contendo {trecho!r}')
        self.assertTrue(any(trecho in e for e in r.erros), r.erros)

    def test_dataset_valido(self):
        r = validar(self.df)
        self.assertTrue(r.valido, r.erros)
        self.assertEqual(r.erros, [])

    def test_somente_colunas_obrigatorias_e_valido(self):
        self.assertTrue(validar(self.df[['loja_id', 'data', 'vendas']]).valido)

    def test_dataframe_vazio(self):
        self.assertErroContem(self.df.iloc[0:0], 'nenhuma linha')

    def test_coluna_obrigatoria_ausente(self):
        self.assertErroContem(self.df.drop(columns='vendas'), 'Colunas obrigatórias ausentes')

    def test_coluna_extra_gera_aviso(self):
        r = validar(self.df.assign(clima='sol'))
        self.assertTrue(r.valido)
        self.assertTrue(any('clima' in a for a in r.avisos))

    def test_loja_id_invalido(self):
        for valor in (0, -3, 1.5, 'abc'):
            df = self.df.astype({'loja_id': object})
            df.loc[0, 'loja_id'] = valor
            with self.subTest(valor=valor):
                self.assertErroContem(df, 'loja_id')

    def test_data_em_formato_errado(self):
        for valor in ('01/02/2024', '2024-13-01', '2024-2-1', ''):
            df = self.df.copy()
            df.loc[0, 'data'] = valor
            with self.subTest(valor=valor):
                self.assertErroContem(df, 'data inválida')

    def test_vendas_negativa(self):
        df = self.df.copy()
        df.loc[3, 'vendas'] = -1
        self.assertErroContem(df, 'vendas negativa')

    def test_vendas_nao_numerica_ou_infinita(self):
        for valor in ('muito', np.inf, np.nan):
            df = self.df.astype({'vendas': object})
            df.loc[0, 'vendas'] = valor
            with self.subTest(valor=valor):
                self.assertErroContem(df, 'vendas não numérica')

    def test_binaria_fora_de_0_1(self):
        df = self.df.copy()
        df.loc[0, 'promocao'] = 2
        self.assertErroContem(df, 'promocao deve conter apenas 0 ou 1')

    def test_binaria_vazia_so_onde_permitido(self):
        df = self.df.astype({'promocao_continua': object, 'feriado': object})
        df.loc[0, 'promocao_continua'] = np.nan
        self.assertTrue(validar(df).valido)
        df.loc[0, 'feriado'] = np.nan
        self.assertErroContem(df, 'feriado deve conter apenas 0 ou 1')

    def test_distancia_negativa(self):
        df = self.df.copy()
        df.loc[0, 'distancia_concorrente'] = -10
        self.assertErroContem(df, 'distancia_concorrente negativa')

    def test_duplicata_loja_data(self):
        df = pd.concat([self.df, self.df.iloc[[0]]], ignore_index=True)
        self.assertErroContem(df, 'duplicadas')

    def test_poucas_linhas(self):
        self.assertErroContem(self.df.head(50), 'Base muito pequena')

    def test_poucos_dias(self):
        df = dataset_sintetico(lojas=range(1, 5), dias=60)
        self.assertErroContem(df, 'Histórico curto')

    def test_dados_nao_diarios(self):
        df = dataset_sintetico(dias=800)
        df = df[pd.to_datetime(df.data).dt.dayofweek == 0]  # semanal
        self.assertErroContem(df, 'frequência DIÁRIA')

    def test_historico_curto_gera_aviso(self):
        r = validar(self.df)
        self.assertTrue(any('180 dias' in a for a in r.avisos))

    def test_nao_modifica_dataframe(self):
        copia = self.df.copy()
        validar(self.df)
        pd.testing.assert_frame_equal(self.df, copia)


class TestValidarCsv(unittest.TestCase):
    def test_csv_valido(self):
        r = validar_csv(csv_bytes(dataset_sintetico(dias=120)), 'base.csv')
        self.assertTrue(r['valido'], r['erros'])
        self.assertEqual(r['quantidade_linhas'], 240)

    def test_extensao_invalida(self):
        with self.assertRaisesRegex(ValueError, r'\.csv'):
            validar_csv(b'loja_id,data,vendas\n', 'base.xlsx')

    def test_extensao_maiuscula_aceita(self):
        self.assertTrue(validar_csv(csv_bytes(dataset_sintetico(dias=120)), 'BASE.CSV')['valido'])

    def test_arquivo_vazio(self):
        with self.assertRaisesRegex(ValueError, 'vazio'):
            validar_csv(b'', 'base.csv')

    def test_bom_utf8_aceito(self):
        conteudo = '﻿'.encode('utf-8') + csv_bytes(dataset_sintetico(dias=120))
        r = validar_csv(conteudo, 'base.csv')
        self.assertTrue(r['valido'], r['erros'])
        self.assertIn('loja_id', r['colunas_recebidas'])

    def test_conteudo_invalido_retorna_relatorio(self):
        df = dataset_sintetico(dias=120)
        df.loc[0, 'vendas'] = -5
        r = validar_csv(csv_bytes(df), 'base.csv')
        self.assertFalse(r['valido'])
        self.assertTrue(r['erros'])


if __name__ == '__main__':
    unittest.main()
