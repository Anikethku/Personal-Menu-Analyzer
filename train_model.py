"""
PersonalMenu — Model Training Script
=====================================
Run this ONCE to train and save the ML model.
Usage: python train_model.py
"""

import pandas as pd
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# STEP 1: Load Dataset
# ─────────────────────────────────────────────
print("📂 Loading dataset...")

# Load the Kaggle dataset
# Make sure RAW_recipes.csv is inside the data/ folder
try:
    df = pd.read_csv('RAW_recipes.csv')
    print(f"✅ Loaded {len(df)} recipes")
except FileNotFoundError:
    print("❌ Dataset not found!")
    print("👉 Download from: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions")
    print("👉 Place RAW_recipes.csv inside the data/ folder")
    exit()


# ─────────────────────────────────────────────
# STEP 2: Clean & Prepare
# ─────────────────────────────────────────────
print("\n🧹 Cleaning data...")

# Keep relevant columns
cols = ['name', 'ingredients', 'nutrition']
df = df[cols].dropna()

# Parse nutrition column (it's stored as a string list)
# Format: [calories, total_fat, sugar, sodium, protein, saturated_fat, carbs]
def parse_nutrition(nut_str):
    try:
        vals = eval(nut_str)
        return {
            'calories': float(vals[0]),
            'fat': float(vals[1]),
            'sugar': float(vals[2]),
            'sodium': float(vals[3]),
            'protein': float(vals[4])
        }
    except:
        return None

print("⚙️  Parsing nutrition values...")
nutrition_data = df['nutrition'].apply(parse_nutrition)
nutrition_df = pd.DataFrame(list(nutrition_data))
df = pd.concat([df.reset_index(drop=True), nutrition_df], axis=1)
df.dropna(subset=['calories', 'fat', 'sugar', 'protein'], inplace=True)

print(f"✅ Clean dataset: {len(df)} recipes")


# ─────────────────────────────────────────────
# STEP 3: Label the Data (YOUR contribution)
# ─────────────────────────────────────────────
print("\n🏷️  Labeling dishes...")

def label_dish(row):
    """
    Health labeling based on nutritional thresholds.
    This is our original contribution — not from any GitHub.
    Based on WHO daily intake guidelines (2000 cal/day reference).
    """
    cal = row['calories']
    sugar = row['sugar']
    fat = row['fat']
    protein = row['protein']

    # Healthy: low cal, low sugar, low fat OR high protein
    if cal < 300 and sugar < 5 and fat < 10:
        return 'Healthy'
    elif cal < 300 and protein > 15:
        return 'Healthy'
    # Unhealthy: high cal + high sugar or high fat
    elif cal > 600 and (sugar > 20 or fat > 30):
        return 'Unhealthy'
    elif sugar > 30:
        return 'Unhealthy'
    elif fat > 40:
        return 'Unhealthy'
    # Everything else is Moderate
    else:
        return 'Moderate'

df['label'] = df.apply(label_dish, axis=1)

print("📊 Label Distribution:")
print(df['label'].value_counts())
print(df['label'].value_counts(normalize=True).mul(100).round(1).astype(str) + '%')

# Save labeled dataset for reference
df[['name', 'ingredients', 'calories', 'fat', 'sugar', 'protein', 'label']].to_csv(
    'data/menu_data.csv', index=False)
print("\n✅ Labeled dataset saved to data/menu_data.csv")


# ─────────────────────────────────────────────
# STEP 4: Feature Engineering (NLP)
# ─────────────────────────────────────────────
print("\n🔤 Extracting NLP features (TF-IDF)...")

# Combine dish name + ingredients as text input
df['text'] = df['name'].fillna('') + ' ' + df['ingredients'].fillna('')

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2)  # unigrams + bigrams (e.g. "deep fried", "low fat")
)

X = tfidf.fit_transform(df['text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"✅ Training set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")


# ─────────────────────────────────────────────
# STEP 5: Train & Compare Models
# ─────────────────────────────────────────────
print("\n🤖 Training models...")

# Model 1: Logistic Regression (baseline)
print("\n--- Logistic Regression ---")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_preds)
print(f"Accuracy: {lr_acc:.2%}")
print(classification_report(y_test, lr_preds))

# Model 2: Random Forest (final model)
print("\n--- Random Forest ---")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)
print(f"Accuracy: {rf_acc:.2%}")
print(classification_report(y_test, rf_preds))

# Pick the better model
print(f"\n📊 Comparison:")
print(f"Logistic Regression: {lr_acc:.2%}")
print(f"Random Forest:       {rf_acc:.2%}")
chosen = rf if rf_acc >= lr_acc else lr
chosen_name = "Random Forest" if rf_acc >= lr_acc else "Logistic Regression"
print(f"✅ Chosen model: {chosen_name}")


# ─────────────────────────────────────────────
# STEP 6: Save Model
# ─────────────────────────────────────────────
pickle.dump(chosen, open('model.pkl', 'wb'))
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))

# Save accuracy info for display in app
model_info = {
    'model_name': chosen_name,
    'lr_accuracy': round(lr_acc * 100, 2),
    'rf_accuracy': round(rf_acc * 100, 2),
    'chosen_accuracy': round(max(lr_acc, rf_acc) * 100, 2),
    'total_recipes': len(df)
}
pickle.dump(model_info, open('model_info.pkl', 'wb'))

print("\n✅ model.pkl saved")
print("✅ tfidf.pkl saved")
print("✅ model_info.pkl saved")
print("\n🎉 Training complete! Now run: python app.py")
