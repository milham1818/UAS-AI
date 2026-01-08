import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# 1. Eksplorasi Data (EDA)
# Mengambil dataset Titanic dari sumber publik
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("--- Struktur Dataset Awal ---")
print(df.info())
print("\nJumlah Missing Values:\n", df.isnull().sum())

# 2. Preprocessing Data
# a. Handling Missing Values: Mengisi 'Age' dengan nilai median
df['Age'] = df['Age'].fillna(df['Age'].median())

# b. Label Encoding: Mengubah 'Sex' menjadi numerik (0 dan 1)
# male -> 1, female -> 0 (atau sebaliknya tergantung encoder)
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

# c. Feature Selection: Memilih fitur sesuai instruksi di gambar
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch']
X = df[features]
y = df['Survived']

# 3. Splitting Data
# Rasio 80% training dan 20% testing dengan random_state=42
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 4. Modeling
# Menggunakan DecisionTreeClassifier dengan max_depth=3 dan criterion='gini'
model = DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=42)
model.fit(X_train, y_train)

# Evaluasi Singkat
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Hasil Model ---")
print(f"Akurasi Model: {accuracy * 100:.2f}%")

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Mengatur ukuran gambar agar jelas
plt.figure(figsize=(20,10))

# Membuat visualisasi pohon
plot_tree(model, 
          feature_names=features, 
          class_names=['Not Survived', 'Survived'], 
          filled=True, 
          rounded=True, 
          fontsize=12)

plt.title("Visualisasi Decision Tree - Prediksi Penumpang Titanic")
plt.show()

# Menampilkan fitur yang digunakan
print(f"Fitur yang digunakan: {features}")