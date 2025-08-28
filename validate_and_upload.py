import pandas as pd
import re
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# 🔐 Google Sheets setup
scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name("credentials.json", scope)
client = gspread.authorize(creds)

# 📄 Load sheet using get_all_values to preserve all columns
sheet_id = "1R7hwm-c33DMudAA3JZGeYIvSAhhQXh2dzNycneI5a3s"
sheet = client.open_by_key(sheet_id).sheet1
raw_data = sheet.get_all_values()
headers = raw_data[0]
rows = raw_data[1:]
df = pd.DataFrame(rows, columns=headers)

# 🧼 Clean column names to remove extra spaces
df.columns = [col.strip() for col in df.columns]
print("Loaded columns:", df.columns.tolist())  # Debug print

# 🧠 Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 🧹 Basic stopword list
stop_words = set([
    "the", "is", "in", "and", "to", "a", "of", "it", "on", "for", "with", "as", "at", "by", "an", "be", "this", "that"
])

# 🔍 Loose Jaccard: regex tokenization, stopword removal
def jaccard_similarity(a, b):
    a_tokens = [w for w in re.findall(r'\b\w+\b', str(a).lower()) if w not in stop_words]
    b_tokens = [w for w in re.findall(r'\b\w+\b', str(b).lower()) if w not in stop_words]
    set_a = set(a_tokens)
    set_b = set(b_tokens)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

# 🔍 Cosine similarity with sentence embeddings
def cosine_sim(a, b):
    a = str(a).strip().lower()
    b = str(b).strip().lower()
    if not a or not b:
        return 0.0
    embeddings = model.encode([a, b])
    return cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

# ✅ Validation logic with relaxed thresholds
def validate_row(row):
    expected = str(row["Expected output"]).strip() if "Expected output" in row else ""
    actual = str(row["Actual output"]).strip() if "Actual output" in row else ""
    method = str(row["Validation Type"]).strip().lower() if "Validation Type" in row else "cosine"

    if method == "jaccard":
        score = jaccard_similarity(expected, actual)
        threshold = 0.4
    elif method == "cosine":
        score = cosine_sim(expected, actual)
        threshold = 0.3
    else:
        score = cosine_sim(expected, actual)  # fallback
        threshold = 0.3

    match = "✅" if score >= threshold else "❌"
    print(f"Validating: '{expected}' vs '{actual}' using {method} → Score: {score:.3f} → Match: {match}")
    return pd.Series([round(score, 3), match])

# 🧪 Apply validation
df[["Score", "Match"]] = df.apply(validate_row, axis=1)

# 📤 Upload results back to Google Sheet
sheet.clear()
sheet.append_row(df.columns.tolist())
for row in df.values.tolist():
    sheet.append_row(row)

print("📤 Validation complete and uploaded to Google Sheet.")
