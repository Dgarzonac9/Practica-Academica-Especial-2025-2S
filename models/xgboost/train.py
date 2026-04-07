import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# ================================
# 1. Cargar dataset
# ================================
df = pd.read_csv("data/EPL_2014_2025.csv")

# Asegurarse de que season sea numérica
df["season"] = df["season"].astype(int)

# Features seleccionadas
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

X = df[features]
y = df["target"]

# Train/test por tiempo
train = df[df["season"] < 2023].copy()
test  = df[df["season"] >= 2023].copy()

X_train = train[features]
y_train = train["target"]

X_test = test[features]
y_test = test["target"]

# Escalado
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modelo XGBoost binario
model = XGBClassifier(
    objective="binary:logistic",  # cambia a binario
    eval_metric="logloss",        # métrica para clasificación binaria
    n_estimators=600,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=4,
    gamma=0.25,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Predicciones
y_pred = model.predict(X_test_scaled)

# Evaluación
from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))
