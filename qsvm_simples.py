"""
Kernels clássicos e quânticos em SVM: um estudo no diagnóstico de câncer de mama.

Compara SVM linear, SVM RBF e SVM quântica (QSVM, kernel ZZFeatureMap simulado
no Qiskit) na base Breast Cancer Wisconsin (Diagnostic), com os mesmos dados,
a mesma divisão treino/teste e o mesmo ajuste por validação cruzada.

Uso:
    python qsvm_simples.py            # roda tudo e salva as figuras em figuras/
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from scipy.stats import binomtest
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

SEMENTE = 42
N_QUBITS = 8
GRADE_C = [0.1, 1, 10, 100]
GRADE_GAMMA = [0.01, 0.1, 1, 10]
GRADE_ALFA = [0.1, 0.25, 0.5, 1.0]
PASTA_FIG = Path("figuras")


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def avaliar(nome, y_real, y_prev, escore):
    """Métricas do artigo (classe positiva = maligno = 1).

    `escore` é a saída contínua do modelo (decision_function), usada na AUC.
    Sensibilidade e recall são a mesma métrica.
    """
    tn, fp, fn, tp = confusion_matrix(y_real, y_prev, labels=[0, 1]).ravel()
    return {
        "modelo": nome,
        "acuracia": 100 * accuracy_score(y_real, y_prev),
        "sensibilidade": 100 * recall_score(y_real, y_prev),
        "especificidade": 100 * tn / (tn + fp),
        "precisao": 100 * precision_score(y_real, y_prev, zero_division=0),
        "f1": 100 * f1_score(y_real, y_prev),
        "auc": roc_auc_score(y_real, escore),
        "fn": int(fn),
        "fp": int(fp),
    }


def imprimir_tabela(linhas, titulo):
    print(f"\n{titulo}")
    print(f"{'Modelo':<34}{'Acur.':>7}{'Sens.':>7}{'Espec.':>8}{'Prec.':>7}"
          f"{'F1':>7}{'AUC':>7}{'FN':>5}{'FP':>5}")
    for r in linhas:
        print(f"{r['modelo']:<34}{r['acuracia']:>7.1f}{r['sensibilidade']:>7.1f}"
              f"{r['especificidade']:>8.1f}{r['precisao']:>7.1f}{r['f1']:>7.1f}"
              f"{r['auc']:>7.3f}{r['fn']:>5}{r['fp']:>5}")
    print("(valores em %, exceto AUC; sensibilidade = recall)")


def mcnemar(y_real, prev_a, prev_b):
    """Teste exato de McNemar (binomial) entre dois classificadores no mesmo teste.

    Retorna (b, c, p): b = A acerta e B erra; c = A erra e B acerta.
    """
    acerto_a, acerto_b = prev_a == y_real, prev_b == y_real
    b = int((acerto_a & ~acerto_b).sum())
    c = int((~acerto_a & acerto_b).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def similaridade_media(K):
    """Média do kernel entre amostras diferentes (fora da diagonal)."""
    mascara = ~np.eye(K.shape[0], dtype=bool)
    return K[mascara].mean()


# --------------------------------------------------------------------------
# 1. Dados
# --------------------------------------------------------------------------
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # na biblioteca o maligno é 0; aqui passa a ser a classe positiva (1)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEMENTE
)
print(f"Base: {X.shape[0]} biópsias, {X.shape[1]} atributos, {y.sum()} malignas")
print(f"Treino: {len(y_tr)} amostras | Teste: {len(y_te)} amostras ({y_te.sum()} malignas)")

# --------------------------------------------------------------------------
# 2. Pré-processamento (ajustado só com o treino)
# --------------------------------------------------------------------------
prep = make_pipeline(
    StandardScaler(),            # média 0 e desvio-padrão 1
    PCA(n_components=N_QUBITS),  # 30 atributos -> 8 componentes (1 por qubit)
    MinMaxScaler((0, np.pi)),    # componentes -> ângulos em [0, π]
).fit(X_tr)
A = prep.transform(X_tr)
B = prep.transform(X_te)
variancia = prep.named_steps["pca"].explained_variance_ratio_.sum()
print(f"Variância guardada pelo PCA com {N_QUBITS} componentes: {100 * variancia:.1f}%")

resultados, tempos, vetores, media_cv = [], {}, {}, {}

# --------------------------------------------------------------------------
# 3. Referência: SVM RBF com os 30 atributos padronizados
# --------------------------------------------------------------------------
pad30 = StandardScaler().fit(X_tr)
ref = GridSearchCV(SVC(kernel="rbf"), {"C": GRADE_C, "gamma": GRADE_GAMMA}, cv=5)
ref.fit(pad30.transform(X_tr), y_tr)
X_te30 = pad30.transform(X_te)
resultados.append(avaliar("SVM RBF (referência, 30 atrib.)", y_te,
                          ref.predict(X_te30), ref.decision_function(X_te30)))
vetores["SVM RBF (30)"] = ref.best_estimator_.n_support_.sum()

# --------------------------------------------------------------------------
# 4. SVMs clássicas com 8 atributos
# --------------------------------------------------------------------------
t0 = time.perf_counter()
lin = GridSearchCV(SVC(kernel="linear"), {"C": GRADE_C}, cv=5).fit(A, y_tr)
tempos["SVM linear"] = time.perf_counter() - t0
resultados.append(avaliar("SVM linear (8 atrib.)", y_te, lin.predict(B), lin.decision_function(B)))
vetores["SVM linear"] = lin.best_estimator_.n_support_.sum()
media_cv["SVM linear"] = 100 * lin.best_score_

t0 = time.perf_counter()
rbf = GridSearchCV(SVC(kernel="rbf"), {"C": GRADE_C, "gamma": GRADE_GAMMA}, cv=5).fit(A, y_tr)
tempos["SVM RBF"] = time.perf_counter() - t0
resultados.append(avaliar("SVM RBF (8 atrib.)", y_te, rbf.predict(B), rbf.decision_function(B)))
vetores["SVM RBF"] = rbf.best_estimator_.n_support_.sum()
media_cv["SVM RBF"] = 100 * rbf.best_score_

# --------------------------------------------------------------------------
# 5. QSVM: kernel quântico ZZFeatureMap + ajuste da largura de banda α
# --------------------------------------------------------------------------
mapa = zz_feature_map(feature_dimension=N_QUBITS, reps=2, entanglement="linear")
kernel = FidelityStatevectorKernel(feature_map=mapa)
ops = mapa.count_ops()
print(f"\nCircuito ZZFeatureMap ({N_QUBITS} qubits, reps=2): "
      f"{ops.get('h', 0)} H, {ops.get('p', 0)} P, {ops.get('cx', 0)} CNOT, "
      f"{2 ** N_QUBITS} amplitudes por estado")

por_alfa = {}
t0 = time.perf_counter()
for alfa in GRADE_ALFA:
    K_tr = kernel.evaluate(alfa * A)            # treino x treino (455 x 455)
    K_te = kernel.evaluate(alfa * B, alfa * A)  # teste x treino (114 x 455)
    busca = GridSearchCV(SVC(kernel="precomputed"), {"C": GRADE_C}, cv=5).fit(K_tr, y_tr)
    por_alfa[alfa] = {
        "cv": 100 * busca.best_score_,
        "teste": avaliar(f"α = {alfa}", y_te, busca.predict(K_te),
                         busca.decision_function(K_te)),
        "vetores": busca.best_estimator_.n_support_.sum(),
        "similaridade": similaridade_media(K_tr),
        "K_tr": K_tr,
        "y_prev": busca.predict(K_te),
        "C": busca.best_params_["C"],
    }
tempos["QSVM (4 valores de α)"] = time.perf_counter() - t0

alfa_escolhido = max(GRADE_ALFA, key=lambda a: por_alfa[a]["cv"])
melhor = por_alfa[alfa_escolhido]
r = dict(melhor["teste"]); r["modelo"] = f"QSVM ZZFeatureMap (α = {alfa_escolhido})"
resultados.append(r)
vetores["QSVM"] = melhor["vetores"]
media_cv["QSVM"] = melhor["cv"]

# --------------------------------------------------------------------------
# 6. Relatório
# --------------------------------------------------------------------------
imprimir_tabela(resultados, "Tabela 1 – Resultados no conjunto de teste")
imprimir_tabela([por_alfa[a]["teste"] for a in GRADE_ALFA],
                f"Tabela 2 – QSVM por largura de banda (escolhido pela validação cruzada: α = {alfa_escolhido})")

print("\nAcurácia média na validação cruzada (5 partes):")
for k, v in media_cv.items():
    print(f"  {k:<12} {v:.1f}%")

print("\nQSVM por α: similaridade média (treino, fora da diagonal) e vetores de suporte")
for a in GRADE_ALFA:
    d = por_alfa[a]
    print(f"  α = {a:<5} similaridade = {d['similaridade']:.3f}   "
          f"vetores de suporte = {d['vetores']} de {len(y_tr)} "
          f"({100 * d['vetores'] / len(y_tr):.0f}%)")

print("\nTeste exato de McNemar no conjunto de teste (b = A acerta e B erra; c = o contrário):")
pares = [
    ("SVM linear x QSVM", lin.predict(B), melhor["y_prev"]),
    ("SVM RBF x QSVM", rbf.predict(B), melhor["y_prev"]),
    ("SVM linear x SVM RBF", lin.predict(B), rbf.predict(B)),
    (f"QSVM α = {alfa_escolhido} x α = 1.0", melhor["y_prev"], por_alfa[1.0]["y_prev"]),
]
for nome, pa, pb in pares:
    b, c, p = mcnemar(y_te, pa, pb)
    print(f"  {nome:<26} b = {b:>2}  c = {c:>2}  p = {p:.4f}")

print("\nHiperparâmetros escolhidos pela validação cruzada:")
print(f"  SVM RBF (30)  {ref.best_params_}")
print(f"  SVM linear    {lin.best_params_}")
print(f"  SVM RBF       {rbf.best_params_}")
print(f"  QSVM          α = {alfa_escolhido}, C = {melhor['C']}")

print("\nVetores de suporte dos modelos finais:")
for k, v in vetores.items():
    print(f"  {k:<14} {v}")

n_tr, n_te = len(y_tr), len(y_te)
milhar = lambda n: f"{n:,}".replace(",", ".")
print(f"\nPares de amostras por α: {milhar(n_tr * (n_tr - 1) // 2)} no treino e "
      f"{milhar(n_te * n_tr)} teste x treino")
print("Tempo de ajuste:")
for k, v in tempos.items():
    print(f"  {k:<24} {v:.2f} s")

# --------------------------------------------------------------------------
# 7. Figuras
# --------------------------------------------------------------------------
PASTA_FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "axes.formatter.use_locale": False})


def virgula(x, _=None):
    return f"{x:g}".replace(".", ",")


# 7.1 Circuito ZZFeatureMap com 3 qubits (só para ilustrar)
mapa3 = zz_feature_map(feature_dimension=3, reps=1, entanglement="linear")
fig = mapa3.draw(output="mpl", style="iqp")
fig.savefig(PASTA_FIG / "circuito_zzfeaturemap_3qubits.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 7.2 Matrizes de kernel com 40 amostras de treino (20 malignas + 20 benignas, sorteadas)
sorteio = np.random.default_rng(SEMENTE)
idx = np.r_[sorteio.choice(np.where(y_tr == 1)[0], 20, replace=False),
            sorteio.choice(np.where(y_tr == 0)[0], 20, replace=False)]
fig, eixos = plt.subplots(1, 2, figsize=(9, 4))
for ax, a, rotulo in zip(eixos, [1.0, alfa_escolhido], ["(a) sem ajuste", "(b) com ajuste"]):
    K = por_alfa[a]["K_tr"][np.ix_(idx, idx)]
    im = ax.imshow(K, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"{rotulo}, α = {virgula(a)}\nsimilaridade média = "
                 f"{virgula(round(similaridade_media(K), 3))}", fontsize=10)
    ax.axhline(19.5, color="gray", lw=0.8); ax.axvline(19.5, color="gray", lw=0.8)
    ax.set_xticks([9.5, 29.5], ["malignas", "benignas"])
    ax.set_yticks([9.5, 29.5], ["malignas", "benignas"], rotation=90, va="center")
cb = fig.colorbar(im, ax=eixos, fraction=0.025)
cb.set_label("K(xᵢ, xⱼ)")
cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(virgula))
fig.savefig(PASTA_FIG / "matrizes_kernel.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 7.3 Matrizes de confusão da QSVM com e sem ajuste
fig, eixos = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, a, rotulo in zip(eixos, [alfa_escolhido, 1.0], ["(a) com ajuste", "(b) sem ajuste"]):
    cm = confusion_matrix(y_te, por_alfa[a]["y_prev"], labels=[1, 0])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontweight="bold" if i != j else "normal")
    ax.set_xticks([0, 1], ["maligno", "benigno"]); ax.set_yticks([0, 1], ["maligno", "benigno"])
    ax.set_xlabel("Classe prevista"); ax.set_ylabel("Classe real")
    ax.set_title(f"{rotulo}, α = {virgula(a)}", fontsize=10)
fig.tight_layout()
fig.savefig(PASTA_FIG / "matrizes_confusao.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nFiguras salvas em {PASTA_FIG}/")
