import urllib.request, zipfile, io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (adjusted_rand_score,
                             normalized_mutual_info_score,
                             homogeneity_completeness_v_measure,
                             silhouette_score)
from scipy.optimize import linear_sum_assignment

# Скачиваем и распаковываем архив
url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "00240/UCI%20HAR%20Dataset.zip")
raw = urllib.request.urlopen(url).read()
zf = zipfile.ZipFile(io.BytesIO(raw))

def load(fname):
    with zf.open(fname) as f:
        return np.loadtxt(f)

X = load("UCI HAR Dataset/train/X_train.txt")      # признаки, 561 колонка
y = load("UCI HAR Dataset/train/y_train.txt").astype(int)  # истинные метки
subjects = load("UCI HAR Dataset/train/subject_train.txt").astype(int)

with zf.open("UCI HAR Dataset/activity_labels.txt") as f:
    activity_names = {}
    for line in f.read().decode().strip().split("\n"):
        n, name = line.split()
        activity_names[int(n)] = name

print("Размер выборки:", X.shape, "| кластеров ожидается:", len(activity_names))

# Стандартизация — признаки разной природы, это критично для KMeans
X_std = StandardScaler().fit_transform(X)

# PCA до 50 компонент: ускоряет расчёт и удаляет шум
pca50 = PCA(n_components=50, random_state=42)
X_red = pca50.fit_transform(X_std)
print(f"PCA: {X.shape[1]} -> 50 компонент, "
      f"объяснённая дисперсия = {pca50.explained_variance_ratio_.sum():.2%}")

kmeans = KMeans(n_clusters=6, n_init=10, random_state=42)
labels = kmeans.fit_predict(X_red)

# 2 главных компоненты — только для визуализации
X2 = PCA(n_components=2, random_state=42).fit_transform(X_std)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, lab, title in zip(
        axes,
        [labels, y],
        ["Кластеры KMeans", "Истинные активности"]):

    scatter = ax.scatter(X2[:, 0], X2[:, 1], c=lab, cmap="tab10",
                         s=8, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(handles=scatter.legend_elements()[0],
              labels=[activity_names[i] for i in sorted(set(lab))],
              title="Метка", fontsize=8, loc="best")

plt.tight_layout()
plt.savefig("har_clustering.png", dpi=150)
plt.show()

ct = pd.crosstab(pd.Series(labels, name="Кластер"),
                 pd.Series(y, name="Активность"))
ct.columns = [activity_names[i] for i in ct.columns]
print(ct)

# Жадное сопоставление кластеров с метками (алгоритм Венгера)
row, col = linear_sum_assignment(-ct.values)
mapping = {c: r for r, c in zip(row, col)}
acc_mapped = ct.values[row, col].sum() / len(y)
print(f"\nТочность лучшего сопоставления кластеров с метками: {acc_mapped:.1%}")

purity = sum(ct.values.max(axis=1)) / len(y)   # «чистота» кластеров
print(f"Purity: {purity:.1%}")

ari = adjusted_rand_score(y, labels)
nmi = normalized_mutual_info_score(y, labels)
h, c, v = homogeneity_completeness_v_measure(y, labels)
sil = silhouette_score(X_red, labels, sample_size=5000, random_state=42)

print(f"Adjusted Rand Index:        {ari:.3f}")
print(f"Normalized Mutual Info:     {nmi:.3f}")
print(f"Homogeneity / Completeness: {h:.3f} / {c:.3f}  (V-measure {v:.3f})")
print(f"Silhouette (по X_red):      {sil:.3f}")
