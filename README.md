# 🍽️ PersonalMenu — AI-Powered Personalized Menu Health Analyzer

An ML-powered Flask web app that analyzes restaurant menus and gives
a personalized health score based on your health condition and cuisine type.

---

## 📦 EXACT DATASET TO DOWNLOAD

1. Go to: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions
2. Click the green "Download" button (you need a free Kaggle account)
3. Unzip the downloaded file
4. Find the file named: RAW_recipes.csv
5. Copy RAW_recipes.csv into the data/ folder of this project

That's it. No other dataset needed.

---

## ⚙️ SETUP (Do this once)

### Step 1 — Install Python libraries
Open terminal in the PersonalMenu folder and run:


### Step 2 — Train the model
Run this once. It will read the dataset, label the data, train the model, and save it.

    python train_model.py

You will see output like:
    ✅ Loaded 231637 recipes
    📊 Label Distribution: Healthy / Moderate / Unhealthy
    Random Forest: 81.4%
    ✅ model.pkl saved

### Step 3 — Run the app

    python app.py

### Step 4 — Open in browser

    http://localhost:5000

---

## 🗂️ PROJECT STRUCTURE

    PersonalMenu/
    ├── app.py                  ← Main Flask app (run this)
    ├── train_model.py          ← Run once to train ML model
    ├── requirements.txt        ← Python libraries needed
    ├── model.pkl               ← Saved ML model (auto-created after training)
    ├── tfidf.pkl               ← Saved vectorizer (auto-created after training)
    ├── model_info.pkl          ← Model stats for display (auto-created)
    ├── data/
    │   └── RAW_recipes.csv     ← PUT KAGGLE DATASET HERE
    ├── templates/
    │   ├── index.html          ← Main page UI
    │   └── about.html          ← About/documentation page
    ├── static/
    │   └── style.css           ← Stylesheet
    └── utils/
        ├── personalize.py      ← Condition-based scoring logic
        └── cuisine.py          ← Cuisine-aware scoring logic

---

## 🎯 HOW TO DEMO (Presentation Day)

1. Run: python app.py
2. Open: http://localhost:5000
3. Select: Diabetic + North Indian
4. Paste: Butter Naan, Dal Tadka, Rasgulla, Tandoori Chicken, Gulab Jamun, Palak Paneer
5. Click Analyze — show the personalized scorecard
6. Then change condition to Healthy — show how scores change
7. Visit /about to show the ML pipeline and model comparison stats

---

## 🧠 WHAT TO EXPLAIN

### The ML Pipeline:
- Dataset: 231K+ real recipes from food.com with nutrition data
- Labeling: We defined health thresholds (WHO guidelines) — our original contribution
- Features: TF-IDF on dish name + ingredients (bigrams included)
- Models: Trained both Logistic Regression and Random Forest, chose the better one
- Accuracy: ~80%+ on test set

### The Two Unique Layers (not on GitHub anywhere):
1. Cuisine-Aware Layer — Dal Tadka is not judged same as french fries
2. Personalization Layer — Rasgulla goes from Moderate to Critical for Diabetics

### Why we show adjusted labels:
Transparency — user sees "ML said Moderate → Adjusted to Unhealthy" so they trust the system.

---

## 🚀 FUTURE SCOPE (mention in presentation)
- Phase 2: OCR photo upload — scan a menu photo directly
- Mobile app with camera scan at restaurants
- Integration with Swiggy/Zomato APIs for live menu data
- BERT-based food NLP model for higher accuracy
