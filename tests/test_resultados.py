"""Roda o script completo e confere os números publicados no artigo."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def saida(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("execucao")
    proc = subprocess.run(
        [sys.executable, str(RAIZ / "qsvm_simples.py")],
        cwd=pasta, capture_output=True, text=True, check=True,
    )
    return proc.stdout, pasta


def linha(texto, rotulo):
    """Retorna os números da linha da tabela que começa com `rotulo`."""
    for ln in texto.splitlines():
        if ln.strip().startswith(rotulo):
            return [float(x) for x in re.findall(r"\d+\.?\d*", ln[len(rotulo) + 2:])]
    raise AssertionError(f"linha não encontrada: {rotulo}")


def test_dados_e_pca(saida):
    texto, _ = saida
    assert "Treino: 455 amostras | Teste: 114 amostras (42 malignas)" in texto
    assert "8 componentes: 92.8%" in texto
    assert "16 H, 30 P, 28 CNOT, 256 amplitudes" in texto


@pytest.mark.parametrize("rotulo, esperado", [
    ("SVM RBF (referência, 30 atrib.)", [98.2, 95.2, 2, 0]),
    ("SVM linear (8 atrib.)", [96.5, 92.9, 3, 1]),
    ("SVM RBF (8 atrib.)", [95.6, 90.5, 4, 1]),
    ("QSVM ZZFeatureMap (α = 0.1)", [95.6, 90.5, 4, 1]),
])
def test_tabela_1(saida, rotulo, esperado):
    assert linha(saida[0], rotulo)[-4:] == esperado


@pytest.mark.parametrize("alfa, esperado", [
    ("0.1", [95.6, 90.5, 4, 1]),
    ("0.25", [91.2, 83.3, 7, 3]),
    ("0.5", [87.7, 81.0, 8, 6]),
    ("1.0", [84.2, 59.5, 17, 1]),
])
def test_tabela_2_largura_de_banda(saida, alfa, esperado):
    assert linha(saida[0], f"α = {alfa}")[-4:] == esperado


def test_memorizacao_sem_ajuste(saida):
    texto, _ = saida
    assert "similaridade = 0.011   vetores de suporte = 415 de 455 (91%)" in texto
    assert "vetores de suporte = 91 de 455 (20%)" in texto
    assert "QSVM         95.4%" in texto


def test_figuras_geradas(saida):
    _, pasta = saida
    for nome in ["circuito_zzfeaturemap_3qubits.png", "matrizes_kernel.png",
                 "matrizes_confusao.png"]:
        assert (pasta / "figuras" / nome).stat().st_size > 10_000
