import joblib
from stemmid import Stemmer

# Load model & TF-IDF
model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf.pkl")

stemmer = Stemmer()

text_input = input("Masukkan ulasan sekolah: ")
clean_text = stemmer.loads(text_input)

vec = tfidf.transform([clean_text])
pred = model.predict(vec)[0]

print("Sentimen:", "Positif" if pred == 1 else "Negatif")
