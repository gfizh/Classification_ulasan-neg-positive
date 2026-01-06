import pandas as pd
import re
from stemmid import Stemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

df = pd.read_csv("dataset.csv")
stemmer = Stemmer()

# menggunakan regex untuk menghapus karakter yang tidak perlu
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)  # hapus simbol
    text = re.sub(r'\s+', ' ', text).strip()  # rapikan spasi
    return text

# 2. Normalisasi slang Gen Z biar model paham keyword
def normalize_slang(text):
    slang_map = {
        "gacor": "bagus",
        "gg": "bagus",
        "w banget": "sangat bagus",
        "slay": "keren",
        "kentang": "buruk",
        "lemot": "lambat",
        "ac tewas": "ac rusak",
        "rip moment": "buruk",
        "L banget": "sangat buruk",
        "W banget": "sangat bagus",
        "chaos": "tidak teratur",
    }
    for k, v in slang_map.items():
        text = text.replace(k, v)
    return text

# 3. Handle negasi sederhana biar lebih context-aware
#biar model nya jadi pinter dia bisa paham sedikit konteks
def handle_negation(text):
    negasi = ["tidak", "gak", "ga", "nggak", "bukan", "kurang", "lumayan"]
    tokens = text.split()
    for i in range(len(tokens)-1):
        if tokens[i] in negasi:
            tokens[i+1] = "NEG_" + tokens[i+1]
    return " ".join(tokens)

# Gabungkan preprocessing
df["text"] = df["text"].apply(clean_text)
df["text"] = df["text"].apply(normalize_slang)
df["text"] = df["text"].apply(handle_negation)
df["text"] = df["text"].apply(stemmer.loads)

# 4. TF-IDF vectorizer dengan parameter optimal
tfidf = TfidfVectorizer(
    ngram_range=(1,2),      # biar paham 1 kata & 2 kata
    max_features=5000,      # limit fitur biar fokus
    min_df=1,               # semua kata dipakai
    max_df=0.85,            # hapus kata terlalu umum
    sublinear_tf=True       # scaling lebih smooth
)

X = tfidf.fit_transform(df["text"])
y = df["label"]

# 5. Split dataset (80/20 paling umum)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Model Logistic Regression dengan balancing
model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Akurasi model:", round(accuracy * 100, 2), "%")

# 7. Simpan model
joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "tfidf.pkl")
print("Model berhasil disimpan!")
