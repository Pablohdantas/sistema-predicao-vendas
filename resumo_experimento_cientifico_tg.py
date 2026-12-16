#!/usr/bin/env python3
"""Resumo de demonstracao do experimento cientifico H7.

Coloque este arquivo na RAIZ do projeto sistema-predicao-vendas e execute:
    python resumo_experimento_cientifico_tg.py

Somente LEITURA de relatorios JSON existentes: nao treina, calcula SHAP,
reescreve arquivos, nem altera a aplicacao web.
"""

from pathlib import Path
import json
import sys

RAIZ = Path(__file__).resolve().parent
BASE = RAIZ / "dados" / "processados" / "experimentos"

RELATORIOS = {
    "AutoML H7": BASE / "cientifico_h7_flaml" / "relatorio_h7.json",
    "ARIMA": BASE / "baselines_h7" / "arima" / "resumo_arima_h7_63_lojas.json",
    "SARIMAX": BASE / "baselines_h7" / "sarimax_auto" / "completo" / "resumo_sarimax_h7.json",
    "Ingênuo sazonal": BASE / "baselines_h7" / "relatorio_ingenuo_h7_63_lojas.json",
    "Diebold-Mariano": BASE / "baselines_h7" / "arima" / "diebold_mariano_h7.json",
    "SHAP global": BASE / "shap_global_h7" / "resumo_h2_shap_global_h7.json",
}


def ler(caminho):
    if not caminho.is_file():
        return None
    try:
        with caminho.open(encoding="utf-8") as f:
            dado = json.load(f)
        if not isinstance(dado, dict):
            raise ValueError("o JSON não contém um objeto")
        return dado
    except (OSError, ValueError) as erro:
        print(f"[AVISO] Não foi possível ler {caminho.relative_to(RAIZ)}: {erro}")
        return None


def obter(dado, *chaves):
    for chave in chaves:
        if not isinstance(dado, dict):
            return None
        dado = dado.get(chave)
    return dado


def numero(valor, casas=2):
    if valor is None or isinstance(valor, bool):
        return "não disponível"
    try:
        s = f"{float(valor):,.{casas}f}"
        return s.replace(",", "§").replace(".", ",").replace("§", ".")
    except (TypeError, ValueError):
        return "não disponível"


def inteiro(valor):
    if valor is None:
        return "não disponível"
    try:
        return f"{int(valor):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "não disponível"


def linha(nome, valor):
    print(f"  {nome:<34} {valor}")


def titulo(texto):
    print(f"\n{'=' * 65}\n{texto}\n{'=' * 65}")


def resultado_metricas(dado, chave):
    return numero(obter(dado, chave, "rmse"))


def main():
    if not (RAIZ / "dados").is_dir():
        print("ERRO: coloque este arquivo na raiz do repositório, ao lado da pasta 'dados'.")
        return 2

    fontes = {nome: ler(path) for nome, path in RELATORIOS.items()}
    auto = fontes["AutoML H7"]
    arima = fontes["ARIMA"]
    sarimax = fontes["SARIMAX"]
    ingenuo = fontes["Ingênuo sazonal"]
    dm = fontes["Diebold-Mariano"]
    shap = fontes["SHAP global"]

    titulo("TGII | RESUMO DO EXPERIMENTO CIENTÍFICO | ROSSMANN H7")
    print("Fonte: relatórios científicos salvos em dados/processados/experimentos/")
    print("Modo: SOMENTE LEITURA - nenhum experimento será reexecutado")

    titulo("1. BASE E PROTOCOLO DE AVALIAÇÃO")
    cobertura = obter(auto, "cobertura")
    linha("Lojas da base de treino:", inteiro(obter(cobertura, "lojas_treino")))
    linha("Observações de treino:", inteiro(obter(cobertura, "treino_linhas")))
    linha("Observações de teste externo:", inteiro(obter(cobertura, "teste_linhas")))
    linha("Horizonte científico:", f"H{obter(auto, 'horizonte')}" if obter(auto, "horizonte") else "não disponível")
    dobras = obter(cobertura, "dobras")
    linha("Dobras temporais expansivas:", inteiro(len(dobras)) if isinstance(dobras, list) else "não disponível")

    titulo("2. SELEÇÃO AUTOMÁTICA DOS MODELOS")
    candidatos = obter(auto, "resultados_validacao")
    if isinstance(candidatos, list):
        for nome, exibicao in (("lightgbm", "LightGBM"), ("xgboost", "XGBoost")):
            item = next((x for x in candidatos if obter(x, "algoritmo") == nome), None)
            linha(f"RMSE validação {exibicao}:", numero(obter(item, "melhor", "rmse")))
    else:
        linha("RMSE validação LightGBM:", "não disponível")
        linha("RMSE validação XGBoost:", "não disponível")
    linha("Modelo selecionado:", str(obter(auto, "vencedor", "algoritmo") or "não disponível").upper())
    linha("RMSE externo (1.115 lojas):", resultado_metricas(auto, "teste_todas_lojas"))

    titulo("3. HIPÓTESE H1 | COMPARAÇÃO H7 NAS MESMAS OBSERVAÇÕES")
    pares = obter(arima, "pares") or obter(auto, "teste_63_lojas", "quantidade")
    linha("Lojas da amostra pareada:", inteiro(obter(arima, "lojas") or obter(cobertura, "lojas_amostra")))
    linha("Previsões pareadas:", inteiro(pares))
    rmse_xgb = obter(arima, "automl", "rmse") or obter(auto, "teste_63_lojas", "rmse")
    rmse_arima = obter(arima, "arima", "rmse")
    linha("RMSE XGBoost:", numero(rmse_xgb))
    linha("RMSE ARIMA:", numero(rmse_arima))
    linha("RMSE SARIMAX:", resultado_metricas(sarimax, "sarimax"))
    linha("RMSE ingênuo sazonal:", resultado_metricas(ingenuo, "ingenuo_sazonal"))
    if rmse_xgb is not None and rmse_arima is not None:
        try:
            reducao = 100 * (1 - float(rmse_xgb) / float(rmse_arima))
            linha("Redução de RMSE vs. ARIMA:", numero(reducao, 1) + "%")
        except (TypeError, ValueError, ZeroDivisionError):
            linha("Redução de RMSE vs. ARIMA:", "não disponível")
    else:
        linha("Redução de RMSE vs. ARIMA:", "não disponível")
    p = obter(dm, "p_valor_unilateral")
    if p is not None:
        linha("Diebold-Mariano (p unilateral):", f"{float(p):.3e}")
    else:
        linha("Diebold-Mariano (p unilateral):", "não disponível")
    h1_completo = rmse_xgb is not None and rmse_arima is not None and p is not None
    h1_atendido = (h1_completo and float(rmse_xgb) <= 0.9 * float(rmse_arima)
                   and float(p) < 0.05)
    linha("H1 (critérios do TG):", "atendidos" if h1_atendido else
          "não atendidos" if h1_completo else "não verificável")

    titulo("4. HIPÓTESE H2 | EXPLICABILIDADE GLOBAL")
    linha("Subamostras SHAP:", inteiro(obter(shap, "subamostras")))
    linha("Observações por subamostra:", inteiro(obter(shap, "observacoes_por_subamostra")))
    linha("Comparações entre rankings:", inteiro(obter(shap, "correlacoes_pares")))
    linha("Spearman médio entre rankings:", numero(obter(shap, "spearman_medio_estabilidade_shap"), 4))
    linha("Spearman SHAP x permutação:", numero(obter(shap, "spearman_shap_permutacao"), 4))
    status_h2 = obter(shap, "h2_atende_criterios")
    linha("H2 (critérios do TG):", "atendidos" if status_h2 is True else
          "não atendidos" if status_h2 is False else "não verificável")

    titulo("5. NOTAS METODOLÓGICAS")
    print("  * H7 científico: independente do treinamento multihorizonte da interface.")
    print("  * SHAP global: importâncias do modelo; não demonstra causalidade.")
    print("  * A comparação usa informações diferentes nos modelos de referência.")
    print("  * Os resultados não comprovam ganhos reais de gestão de estoques.")

    faltantes = [nome for nome, dado in fontes.items() if dado is None]
    print("\n" + "-" * 65)
    if faltantes:
        print("ATENÇÃO: relatórios ausentes ou ilegíveis: " + ", ".join(faltantes))
        print("Os campos correspondentes foram marcados como 'não disponível'.")
        print("Confira os caminhos antes de gravar; nenhum valor foi inventado.")
        return 1
    print("OK: os 6 relatórios foram encontrados e lidos. Nenhum arquivo alterado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
