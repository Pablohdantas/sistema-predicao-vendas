"""Figura 10 do TCC: dez atributos de maior importância global SHAP (média de |SHAP|).

Reproduz o estilo da figura original do XGBoost (figura10_importancias_shap_h7.png),
cujo script não ficou versionado. O estilo foi reconstruído a partir da imagem e
conferido regenerando a figura original com `--original`.

Uso:
    python dados/scripts/revisao_banca/gerar_figura10_shap_lightgbm.py            # LightGBM final
    python dados/scripts/revisao_banca/gerar_figura10_shap_lightgbm.py --original --saida /tmp/x.png  # conferência (XGBoost)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[3]
EXP = RAIZ / 'dados' / 'processados' / 'experimentos'
FIGURAS = RAIZ / 'documentacao' / 'figuras'

FONTES = {
    'lightgbm': (EXP / 'revisao_banca' / 'shap_h2' / 'lightgbm_final' / 'importancias_shap.csv',
                 'shap_abs_medio_9682', 'LightGBM',
                 FIGURAS / 'figura10_importancias_shap_h7_lightgbm.png'),
    'xgboost': (EXP / 'shap_global_h7' / 'importancias_globais_h7.csv',
                'shap_abs_medio_10_subamostras', 'XGBoost',
                None),
}


def virgula(v: float) -> str:
    return f'{v:.2f}'.replace('.', ',')


def gerar(chave: str, saida: Path | None = None, dpi: int = 300) -> Path:
    arq, coluna, nome, padrao = FONTES[chave]
    saida = Path(saida or padrao)
    df = pd.read_csv(arq).sort_values(coluna, ascending=False).head(10)
    df = df.iloc[::-1]  # maior no topo

    fig, ax = plt.subplots(figsize=(10, 6))
    barras = ax.barh(df['atributo'], df[coluna], color='#1f77b4')
    maximo = df[coluna].max()
    for barra, valor in zip(barras, df[coluna]):
        ax.text(barra.get_width() + maximo * 0.008, barra.get_y() + barra.get_height() / 2,
                virgula(valor), va='center', fontsize=9)
    ax.set_title(f'Dez atributos de maior importância global — {nome}, horizonte H7', fontsize=13, pad=12)
    ax.set_xlabel('Média dos valores absolutos das contribuições SHAP')
    ax.set_xlim(0, maximo * 1.15)
    ax.grid(axis='x', color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saida, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    print(saida)
    for atributo, valor in zip(df['atributo'][::-1], df[coluna][::-1]):
        print(f'  {atributo:16s} {virgula(valor)}')
    return saida


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--original', action='store_true', help='regenera a figura do XGBoost para conferir o estilo')
    p.add_argument('--saida', help='caminho do PNG (obrigatório com --original)')
    a = p.parse_args()
    if a.original and not a.saida:
        p.error('--original exige --saida, para não gravar a conferência em documentacao/figuras')
    gerar('xgboost' if a.original else 'lightgbm', a.saida)
