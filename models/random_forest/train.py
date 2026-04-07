import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ================================
# 1. Cargar dataset
# ================================
df = pd.read_csv("data/EPL_2014_2025.csv")

# ================================
# 2. Selección de características
# ================================
features = [
    # Diferenciales avanzadas de Understat (seguras)
    "diff_npxG",
    "diff_xGChain",
    "diff_xGBuildup",

    # Forma reciente
    "diff_xG_last5",
    "diff_xG_allowed_last5",

    # Elo
    "diff_elo"
]

# ================================
# 3. División Train/Test por temporada
# ================================
train_df = df[df["season"] < 2023]
test_df  = df[df["season"] >= 2023]

X_train = train_df[features]
y_train = train_df["target"]

X_test = test_df[features]
y_test = test_df["target"]

# ================================
# 4. Escalado (solo fit en train)
# ================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ================================
# 5. Random Forest
# ================================
rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_scaled, y_train)

# ================================
# 6. Evaluación
# ================================
y_pred = rf.predict(X_test_scaled)

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, digits=3))

# ================================
# 7. Importancia de características
# ================================
importances = rf.feature_importances_

print("\nImportancia de características:")
for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
    print(f"{feat}: {imp:.4f}")
