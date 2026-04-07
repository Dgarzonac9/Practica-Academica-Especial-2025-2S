import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ================================
# 1. Cargar dataset
# ================================
df = pd.read_csv("data/EPL_2014_2025.csv")

# ================================
# 3. Selección de features
# ================================
features = [
    "diff_npxG",
    "diff_xGChain",
    "diff_xGBuildup",
    "diff_xG_last5",
    "diff_xG_allowed_last5",
    "diff_elo"
]

# ================================
# 4. Train/Test por temporada
# ================================
train_df = df[df["season"] < 2023]
test_df  = df[df["season"] >= 2023]

X_train = train_df[features]
y_train = train_df["target"]

X_test = test_df[features]
y_test = test_df["target"]

# ================================
# 5. Escalado sin fuga
# ================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ================================
# 6. Modelo Logistic Regression (binaria)
# ================================
logreg = LogisticRegression(
    multi_class="auto",   # ahora es binaria
    solver="lbfgs",
    max_iter=500,
    C=1.0,
    random_state=42
)

logreg.fit(X_train_scaled, y_train)

# ================================
# 7. Evaluación
# ================================
y_pred = logreg.predict(X_test_scaled)

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, digits=3))
