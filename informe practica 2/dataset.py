
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import LinearSVR
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr


df = pd.read_csv("realtor-data.csv")
df = df.dropna()
df = df.sample(100000, random_state=42)

y = df["price"]
X = df[["bed", "bath", "acre_lot", "house_size"]]


def correlation(y_true, y_pred):
    return pearsonr(y_true, y_pred)[0]


scoring = {
    "rmse": make_scorer(lambda y, p: np.sqrt(mean_squared_error(y, p)), greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
    "mse": make_scorer(mean_squared_error, greater_is_better=False),
    "r2": make_scorer(r2_score),
    "correlation": make_scorer(correlation),
}

modelos = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    "SVM": make_pipeline(StandardScaler(), LinearSVR(max_iter=1000, dual=False, loss='squared_epsilon_insensitive')),
}

for nombre, modelo in modelos.items():
    scores = cross_validate(modelo, X, y, scoring=scoring, cv=10, n_jobs=-1)

    rmse_mean = np.mean(-scores["test_rmse"])
    rmse_std = np.std(-scores["test_rmse"])
    mae_mean = np.mean(-scores["test_mae"])
    mae_std = np.std(-scores["test_mae"])
    mse_mean = np.mean(-scores["test_mse"])
    mse_std = np.std(-scores["test_mse"])
    r2_mean = np.mean(scores["test_r2"])
    r2_std = np.std(scores["test_r2"])
    corr_mean = np.mean(scores["test_correlation"])
    corr_std = np.std(scores["test_correlation"])

    print(f"\n{nombre}")
    print(f"root_mean_squared_error: {rmse_mean:.3f} +/- {rmse_std:.3f}")
    print(f"absolute_error: {mae_mean:.3f} +/- {mae_std:.3f}")
    print(f"squared_error: {mse_mean:.3f} +/- {mse_std:.3f}")
    print(f"r2: {r2_mean:.5f} +/- {r2_std:.5f}")
    print(f"correlation: {corr_mean:.5f} +/- {corr_std:.5f}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LinearRegression().fit(X_train_scaled, y_train)
knn = KNeighborsRegressor(n_neighbors=5).fit(X_train_scaled, y_train)
svm = LinearSVR(max_iter=1000, dual=False, loss='squared_epsilon_insensitive').fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)
y_pred_knn = knn.predict(X_test_scaled)
y_pred_svm = svm.predict(X_test_scaled)


idx = np.random.choice(len(y_test), 500, replace=False)
y_test_sample = y_test.iloc[idx]
y_pred_lr_sample = y_pred_lr[idx]
y_pred_knn_sample = y_pred_knn[idx]
y_pred_svm_sample = y_pred_svm[idx]

modelos_plot = [("Regresión Lineal", y_pred_lr_sample), ("KNN", y_pred_knn_sample), ("SVM", y_pred_svm_sample)]

plt.figure(figsize=(15, 10))
for i, (nombre, y_pred) in enumerate(modelos_plot, 1):
    plt.subplot(2, 3, i)
    plt.scatter(y_test_sample, y_pred, alpha=0.6, s=15)
    plt.plot([y_test_sample.min(), y_test_sample.max()],
             [y_test_sample.min(), y_test_sample.max()], 'r--')
    plt.xlabel("Valores Reales")
    plt.ylabel("Predicción")
    plt.title(f"{nombre} - Scatter")

    plt.subplot(2, 3, i + 3)
    hb = plt.hexbin(y_test_sample, y_pred, gridsize=30, cmap='Blues')
    plt.plot([y_test_sample.min(), y_test_sample.max()],
             [y_test_sample.min(), y_test_sample.max()], 'r--')
    plt.xlabel("Valores Reales")
    plt.ylabel("Predicción")
    plt.title(f"{nombre} - Hexbin")
    plt.colorbar(hb, label="Frecuencia")
plt.tight_layout()
plt.show()

r2_scores = [r2_score(y_test, y_pred_lr), r2_score(y_test, y_pred_knn), r2_score(y_test, y_pred_svm)]
plt.figure()
plt.bar(["Regresión", "KNN", "SVM"], r2_scores)
plt.title("Comparación de Modelos (R2)")
plt.xlabel("Modelo")
plt.ylabel("R2 Score")
plt.show()