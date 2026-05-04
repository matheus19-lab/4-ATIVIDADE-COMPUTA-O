"""
Atividade Prática IV – Breast Cancer Dataset
Disciplina: Tópicos Especiais em Computação – UFPI/CSHNB
Algoritmo: ID3 (DecisionTreeClassifier com criterion='entropy')
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    LeaveOneOut,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")
os.makedirs("resultados", exist_ok=True)

# ─────────────────────────────────────────
# 1. CARREGAMENTO DOS DADOS
# ─────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0 = Maligno, 1 = Benigno

print("=" * 60)
print("BREAST CANCER DATASET")
print("=" * 60)
print(f"Amostras: {X.shape[0]}  |  Atributos: {X.shape[1]}")
print(f"Malignos (0): {(y == 0).sum()}  |  Benignos (1): {(y == 1).sum()}")
print(f"Proporção Maligno/Benigno: {(y==0).sum()/(y==1).sum():.2f}")

# ─────────────────────────────────────────
# 2. ANÁLISE EXPLORATÓRIA
# ─────────────────────────────────────────

# 2.1 Estatísticas descritivas
desc = X.describe().T
desc.to_csv("resultados/estatisticas_descritivas.csv")
print("\nEstatísticas descritivas salvas em resultados/estatisticas_descritivas.csv")

# 2.2 Distribuição das classes
fig, ax = plt.subplots(figsize=(6, 4))
classes = ["Maligno (0)", "Benigno (1)"]
counts = [int((y == 0).sum()), int((y == 1).sum())]
bars = ax.bar(classes, counts, color=["#e74c3c", "#2ecc71"], edgecolor="black", width=0.5)
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
            f"{count}\n({count/len(y)*100:.1f}%)", ha="center", fontsize=11)
ax.set_title("Distribuição das Classes", fontsize=13)
ax.set_ylabel("Número de Amostras")
ax.set_ylim(0, max(counts) * 1.15)
plt.tight_layout()
plt.savefig("resultados/distribuicao_classes.png", dpi=150)
plt.close()

# 2.3 Boxplots dos 10 primeiros atributos por classe
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
axes = axes.flatten()
df_plot = X.copy()
df_plot["Classe"] = y.map({0: "Maligno", 1: "Benigno"})
for i, col in enumerate(data.feature_names[:10]):
    sns.boxplot(data=df_plot, x="Classe", y=col, ax=axes[i],
                palette={"Maligno": "#e74c3c", "Benigno": "#2ecc71"})
    axes[i].set_title(col, fontsize=8)
    axes[i].set_xlabel("")
plt.suptitle("Boxplots – 10 Primeiros Atributos por Classe", fontsize=13)
plt.tight_layout()
plt.savefig("resultados/boxplots_atributos.png", dpi=150)
plt.close()

# 2.4 Histogramas dos 10 primeiros atributos
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
axes = axes.flatten()
for i, col in enumerate(data.feature_names[:10]):
    axes[i].hist(X[col][y == 0], bins=25, alpha=0.6, color="#e74c3c", label="Maligno")
    axes[i].hist(X[col][y == 1], bins=25, alpha=0.6, color="#2ecc71", label="Benigno")
    axes[i].set_title(col, fontsize=8)
    axes[i].legend(fontsize=6)
plt.suptitle("Histogramas – 10 Primeiros Atributos por Classe", fontsize=13)
plt.tight_layout()
plt.savefig("resultados/histogramas_atributos.png", dpi=150)
plt.close()

# 2.5 Mapa de correlação
fig, ax = plt.subplots(figsize=(18, 15))
corr = X.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=False, fmt=".1f", cmap="coolwarm",
            ax=ax, linewidths=0.3, vmin=-1, vmax=1)
ax.set_title("Mapa de Correlação entre Atributos", fontsize=14)
plt.tight_layout()
plt.savefig("resultados/mapa_correlacao.png", dpi=150)
plt.close()

# Pares altamente correlacionados (|r| > 0.9)
corr_abs = corr.abs()
upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
high_corr = [(col, row, upper.loc[row, col])
             for col in upper.columns
             for row in upper.index
             if pd.notna(upper.loc[row, col]) and upper.loc[row, col] > 0.9]
high_corr.sort(key=lambda x: -x[2])

print(f"\nPares com correlação |r| > 0.90: {len(high_corr)}")
for a, b, r in high_corr[:10]:
    print(f"  {a[:28]:28s}  x  {b[:28]:28s}  →  r = {r:.3f}")

# Salva pares
pd.DataFrame(high_corr, columns=["Atributo_A", "Atributo_B", "Correlacao"]).to_csv(
    "resultados/pares_alta_correlacao.csv", index=False
)

print("\n[INFO] Análise exploratória concluída. Gráficos salvos em resultados/")

# ─────────────────────────────────────────
# 3. PREPARAÇÃO DOS CENÁRIOS
# ─────────────────────────────────────────
scaler = MinMaxScaler()
X_norm = pd.DataFrame(scaler.fit_transform(X), columns=data.feature_names)

cenarios = {
    "Nao_Normalizado": X,
    "Normalizado": X_norm,
}

# ─────────────────────────────────────────
# 4. FUNÇÕES AUXILIARES
# ─────────────────────────────────────────

def calcular_metricas(y_true, y_pred, y_prob=None):
    """Retorna dicionário com todas as métricas."""
    m = {
        "Acuracia":   accuracy_score(y_true, y_pred),
        "Precisao":   precision_score(y_true, y_pred, zero_division=0),
        "Recall":     recall_score(y_true, y_pred, zero_division=0),
        "F1-Score":   f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        m["AUC-ROC"] = roc_auc_score(y_true, y_prob)
    return m


def salvar_metricas_tabela(resultados_dict, nome_arquivo):
    """Salva dicionário de resultados como CSV."""
    df = pd.DataFrame(resultados_dict).T
    df.index.name = "Validacao"
    df.to_csv(f"resultados/{nome_arquivo}.csv", float_format="%.4f")
    return df


def plotar_matriz_confusao(y_true, y_pred, titulo, nome_arquivo):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Maligno", "Benigno"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(titulo, fontsize=11)
    plt.tight_layout()
    plt.savefig(f"resultados/{nome_arquivo}.png", dpi=150)
    plt.close()


def plotar_roc(y_true, y_prob, titulo, nome_arquivo):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#2980b9", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Taxa de Falsos Positivos")
    ax.set_ylabel("Taxa de Verdadeiros Positivos")
    ax.set_title(titulo, fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"resultados/{nome_arquivo}.png", dpi=150)
    plt.close()

# ─────────────────────────────────────────
# 5. CLASSIFICAÇÃO ID3 – TODOS OS CENÁRIOS
# ─────────────────────────────────────────

resumo_geral = {}   # {cenario: {validacao: metricas}}

for cenario_nome, X_cenario in cenarios.items():
    print("\n" + "=" * 60)
    print(f"CENÁRIO: {cenario_nome}")
    print("=" * 60)

    resultados_cenario = {}

    # ── 5.1 HOLD-OUT 80/20 ────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_cenario, y, test_size=0.2, random_state=42, stratify=y
    )

    clf_ho = DecisionTreeClassifier(criterion="entropy", random_state=42)
    clf_ho.fit(X_train, y_train)
    y_pred_ho = clf_ho.predict(X_test)
    y_prob_ho = clf_ho.predict_proba(X_test)[:, 1]

    m_ho = calcular_metricas(y_test, y_pred_ho, y_prob_ho)
    resultados_cenario["Hold-Out 80/20"] = m_ho

    print(f"\n[Hold-Out 80/20]")
    for k, v in m_ho.items():
        print(f"  {k}: {v:.4f}")

    plotar_matriz_confusao(y_test, y_pred_ho,
                           f"Matriz de Confusão – Hold-Out\n({cenario_nome})",
                           f"{cenario_nome}_cm_holdout")

    plotar_roc(y_test, y_prob_ho,
               f"Curva ROC – Hold-Out\n({cenario_nome})",
               f"{cenario_nome}_roc_holdout")

    # Árvore de decisão (Hold-Out)
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(clf_ho, feature_names=data.feature_names,
              class_names=["Maligno", "Benigno"],
              filled=True, max_depth=3, ax=ax, fontsize=8)
    ax.set_title(f"Árvore ID3 (max_depth=3) – {cenario_nome}", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"resultados/{cenario_nome}_arvore.png", dpi=120)
    plt.close()

    # ── 5.2 K-FOLD (K=5) ──────────────────────────────────────
    clf_kf = DecisionTreeClassifier(criterion="entropy", random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores_acc  = cross_val_score(clf_kf, X_cenario, y, cv=skf, scoring="accuracy")
    scores_prec = cross_val_score(clf_kf, X_cenario, y, cv=skf, scoring="precision")
    scores_rec  = cross_val_score(clf_kf, X_cenario, y, cv=skf, scoring="recall")
    scores_f1   = cross_val_score(clf_kf, X_cenario, y, cv=skf, scoring="f1")
    scores_auc  = cross_val_score(clf_kf, X_cenario, y, cv=skf, scoring="roc_auc")

    m_kf = {
        "Acuracia": scores_acc.mean(),
        "Precisao": scores_prec.mean(),
        "Recall":   scores_rec.mean(),
        "F1-Score": scores_f1.mean(),
        "AUC-ROC":  scores_auc.mean(),
    }
    resultados_cenario["K-Fold (K=5)"] = m_kf

    print(f"\n[K-Fold (K=5)]")
    for k, v in m_kf.items():
        print(f"  {k}: {v:.4f} (±{cross_val_score(clf_kf, X_cenario, y, cv=skf, scoring='accuracy').std():.4f})")

    # Boxplot das métricas por fold
    fold_data = {
        "Acuracia": scores_acc,
        "Precisao": scores_prec,
        "Recall":   scores_rec,
        "F1-Score": scores_f1,
        "AUC-ROC":  scores_auc,
    }
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(fold_data.values(), labels=fold_data.keys(), patch_artist=True,
               boxprops=dict(facecolor="#aed6f1"))
    ax.set_title(f"K-Fold (K=5) – Métricas por Fold\n({cenario_nome})", fontsize=11)
    ax.set_ylabel("Score")
    ax.set_ylim(0.7, 1.02)
    plt.tight_layout()
    plt.savefig(f"resultados/{cenario_nome}_kfold_boxplot.png", dpi=150)
    plt.close()

    # ── 5.3 LOOCV ─────────────────────────────────────────────
    print(f"\n[LOOCV] Executando {len(y)} iterações... (pode demorar)")
    loo = LeaveOneOut()
    clf_loo = DecisionTreeClassifier(criterion="entropy", random_state=42)

    y_true_loo, y_pred_loo, y_prob_loo = [], [], []
    for train_idx, test_idx in loo.split(X_cenario):
        X_tr = X_cenario.iloc[train_idx]
        X_te = X_cenario.iloc[test_idx]
        y_tr = y.iloc[train_idx]
        y_te = y.iloc[test_idx]
        clf_loo.fit(X_tr, y_tr)
        y_true_loo.append(int(y_te.values[0]))
        y_pred_loo.append(int(clf_loo.predict(X_te)[0]))
        y_prob_loo.append(clf_loo.predict_proba(X_te)[0][1])

    y_true_loo = np.array(y_true_loo)
    y_pred_loo = np.array(y_pred_loo)
    y_prob_loo = np.array(y_prob_loo)

    m_loo = calcular_metricas(y_true_loo, y_pred_loo, y_prob_loo)
    resultados_cenario["LOOCV"] = m_loo

    print(f"  Concluído.")
    for k, v in m_loo.items():
        print(f"  {k}: {v:.4f}")

    plotar_matriz_confusao(y_true_loo, y_pred_loo,
                           f"Matriz de Confusão – LOOCV\n({cenario_nome})",
                           f"{cenario_nome}_cm_loocv")

    plotar_roc(y_true_loo, y_prob_loo,
               f"Curva ROC – LOOCV\n({cenario_nome})",
               f"{cenario_nome}_roc_loocv")

    # ── Salvar métricas do cenário ─────────────────────────────
    df_res = salvar_metricas_tabela(resultados_cenario,
                                    f"{cenario_nome}_metricas")
    print(f"\nMétricas do cenário '{cenario_nome}':")
    print(df_res.to_string())

    resumo_geral[cenario_nome] = resultados_cenario

# ─────────────────────────────────────────
# 6. COMPARAÇÃO ENTRE CENÁRIOS
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("COMPARAÇÃO GERAL – ACURÁCIA")
print("=" * 60)

metricas_comparar = ["Acuracia", "Precisao", "Recall", "F1-Score", "AUC-ROC"]
validacoes = ["Hold-Out 80/20", "K-Fold (K=5)", "LOOCV"]

# Tabela comparativa
rows = []
for cenario, res in resumo_geral.items():
    for val, metr in res.items():
        row = {"Cenário": cenario, "Validação": val}
        row.update(metr)
        rows.append(row)

df_comparativo = pd.DataFrame(rows).set_index(["Cenário", "Validação"])
df_comparativo.to_csv("resultados/comparativo_geral.csv", float_format="%.4f")
print(df_comparativo.to_string())

# Gráfico comparativo – Acurácia
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(validacoes))
width = 0.35
cores = ["#2980b9", "#e67e22"]
for i, (cenario, res) in enumerate(resumo_geral.items()):
    accs = [res[v]["Acuracia"] for v in validacoes]
    bars = ax.bar(x + i * width - width / 2, accs, width,
                  label=cenario, color=cores[i], edgecolor="black")
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(validacoes)
ax.set_ylabel("Acurácia")
ax.set_title("Comparação de Acurácia – ID3\n(Normalizado vs Não Normalizado)", fontsize=12)
ax.set_ylim(0.85, 1.0)
ax.legend()
plt.tight_layout()
plt.savefig("resultados/comparativo_acuracia.png", dpi=150)
plt.close()

# Gráfico comparativo – todas as métricas (radar não é trivial, usa grouped bar)
fig, axes = plt.subplots(1, len(metricas_comparar), figsize=(20, 4))
for mi, metrica in enumerate(metricas_comparar):
    ax = axes[mi]
    for i, (cenario, res) in enumerate(resumo_geral.items()):
        vals = [res[v].get(metrica, np.nan) for v in validacoes]
        ax.bar(np.arange(len(validacoes)) + i * 0.35 - 0.175,
               vals, 0.35, label=cenario, color=cores[i], edgecolor="black")
    ax.set_xticks(np.arange(len(validacoes)))
    ax.set_xticklabels(["HO", "KF", "LOO"], fontsize=9)
    ax.set_title(metrica, fontsize=10)
    ax.set_ylim(0.85, 1.01)
    if mi == 0:
        ax.legend(fontsize=7)
plt.suptitle("Comparativo Geral de Métricas – ID3", fontsize=13)
plt.tight_layout()
plt.savefig("resultados/comparativo_todas_metricas.png", dpi=150)
plt.close()

# ─────────────────────────────────────────
# 7. RESUMO FINAL
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("ARQUIVOS GERADOS EM /resultados/")
print("=" * 60)
for f in sorted(os.listdir("resultados")):
    print(f"  {f}")

print("\n✓ Análise concluída com sucesso!")