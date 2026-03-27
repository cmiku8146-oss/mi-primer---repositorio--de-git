import pandas as pd

# Leer archivo (IMPORTANTE: separador ;)
df = pd.read_csv("traffic_cleaned.csv", sep=";")

print(df.head())
print(df.columns)

# =========================
# Variables
# =========================

X = df[[
    "Hora",
    "Dia de la semana",
    "MES",
    "Junction",
    "Tipo de dia",
    "Periodo del día"
]]

y = df["Vehicles"]

# =========================
# Convertir texto a números
# =========================

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in X.columns:
    X[col] = le.fit_transform(X[col])

y = le.fit_transform(y)

# =========================
# División de datos
# =========================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Modelo Random Forest
# =========================

from sklearn.ensemble import RandomForestClassifier

modelo = RandomForestClassifier(n_estimators=100, random_state=42)

modelo.fit(X_train, y_train)

# =========================
# Evaluación
# =========================

from sklearn.metrics import accuracy_score

y_pred = modelo.predict(X_test)

print("Precisión:", accuracy_score(y_test, y_pred))