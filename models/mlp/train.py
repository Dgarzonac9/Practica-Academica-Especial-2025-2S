import pandas as pd
from sklearn.neural_network import MLPClassifier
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
# 4. Escalado (SOLO con train)
# ================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ================================
# 5. Modelo MLP
# ================================
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),  # arquitectura
    activation="relu",
    solver="adam",
    alpha=0.0005,                  # regularización L2
    learning_rate_init=0.001,
    max_iter=400,
    random_state=42,
)

mlp.fit(X_train_scaled, y_train)

# ================================
# 6. Evaluación
# ================================
y_pred = mlp.predict(X_test_scaled)

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, digits=3))
