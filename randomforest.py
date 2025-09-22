

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ==== 1) Veriyi oku
df = pd.read_excel("ArizaKesisim - Copy.xlsx")  # dosya adını gerektiği gibi yaz

# ==== 2) Hedef kolon
target_col = "ARIZA VAR/YOK"   # Excel’de 0/1 olarak güncelledin
y = df[target_col].astype(int)

# ==== 3) Dışlanacak kolonlar (isimle)
exclude_cols = [
    "BRANCH","CITY","DAY","DETECTION","DEVICE_SERIAL_NO","DEVICE_TYPE",
    "DISTRICT","FIRST_CONTACT","IDENTIFIER","INSERT_DATE",
    "MODEM_COVERGARE_COLOR_CODE","PLT","PRODUCT","REGION","REPORTAT",
    "SERVICENO","SSG","SUBSCRIBERID","TIMESTAMP","DSL_MODE","DSLAM","BOARDNO","SPEED","PACKAGE_SPEED","SPEED_TEST_RESULT"
]

X = df.drop(columns=exclude_cols + [target_col], errors="ignore")
print("Eğitimden çıkarılan kolonlar:", exclude_cols)

# ==== 4) Object tipindekileri sayıya zorla (sayısal değilse NaN olur)
for c in X.columns:
    if X[c].dtype == "object":
        X[c] = (X[c].astype(str).str.replace(",", ".", regex=False))
        X[c] = pd.to_numeric(X[c], errors="coerce")

# Tamamı NaN olan kolonları düş
all_nan_cols = X.columns[X.isna().all()].tolist()
if all_nan_cols:
    print("Tamamı NaN olduğu için düşülen kolonlar:", all_nan_cols)
    X = X.drop(columns=all_nan_cols)

# Sadece sayısal kalsın + eksikleri median ile doldur
X = X.select_dtypes(include=[np.number]).copy()
imp = SimpleImputer(strategy="median")
X = pd.DataFrame(imp.fit_transform(X), columns=X.columns, index=X.index)

# ==== 5) Train/Test böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==== 6) Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# ==== 7) Eğitim
model.fit(X_train, y_train)

# ==== 8) Değerlendirme
y_pred = model.predict(X_test)
print("Doğruluk Oranı:", round(accuracy_score(y_test, y_pred), 4))
print("\nSınıflandırma Raporu:\n", classification_report(y_test, y_pred))
print("\nKarmaşıklık Matrisi:\n", confusion_matrix(y_test, y_pred))

# ==== 9) Özellik önemleri (Top 20)
importances = model.feature_importances_
order = np.argsort(importances)[::-1]
topk = min(20, len(order))

plt.figure(figsize=(9,6))
plt.barh([X.columns[i] for i in order[:topk]][::-1],
         importances[order[:topk]][::-1])
plt.title("Random Forest - En Önemli Özellikler (Top 20)")
plt.xlabel("Önem")
plt.ylabel("Özellik")
plt.tight_layout()
plt.show()
