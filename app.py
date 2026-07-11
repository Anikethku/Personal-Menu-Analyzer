"""
PersonalMenu — Flask Web Application
======================================
Main entry point. Run with: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
from utils.personalize import apply_condition, get_condition_tip
from utils.cuisine import apply_cuisine_context, get_cuisine_intro

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load ML model on startup
# ─────────────────────────────────────────────
print("🔄 Loading ML model...")

if not os.path.exists('model.pkl'):
    print("❌ model.pkl not found! Please run: python train_model.py first")
    exit()

model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
model_info = pickle.load(open('model_info.pkl', 'rb')) if os.path.exists('model_info.pkl') else {}

print(f"✅ Model loaded: {model_info.get('model_name', 'ML Model')}")
print(f"✅ Accuracy: {model_info.get('chosen_accuracy', 'N/A')}%")


# ─────────────────────────────────────────────
# Score mapping
# ─────────────────────────────────────────────
SCORE_MAP = {'Healthy': 100, 'Moderate': 55, 'Unhealthy': 10}

LABEL_EMOJI = {
    'Healthy': '🟢',
    'Moderate': '🟡',
    'Unhealthy': '🔴'
}


# ─────────────────────────────────────────────
# Core Analysis Function
# ─────────────────────────────────────────────
def analyze_menu(menu_text, condition, cuisine):
    """
    Full pipeline:
    1. Extract dishes from text
    2. ML prediction per dish
    3. Cuisine context adjustment
    4. Condition-based personalization
    5. Aggregate health score
    """
    # Parse dishes
    dishes = [d.strip() for d in menu_text.split(',') if d.strip()]

    if not dishes:
        return [], 0, [], [], ''

    results = []

    for dish in dishes:
        # Step 1: ML Prediction
        vec = tfidf.transform([dish])
        base_label = model.predict(vec)[0]

        # Step 2: Cuisine context adjustment
        cuisine_label, cuisine_note = apply_cuisine_context(dish, base_label, cuisine)

        # Step 3: Condition-based personalization
        final_label, warning, warning_msg = apply_condition(dish, cuisine_label, condition)

        results.append({
            'dish': dish,
            'base_label': base_label,           # Raw ML output
            'cuisine_label': cuisine_label,     # After cuisine adjustment
            'label': final_label,               # Final personalized label
            'warning': warning,
            'warning_msg': warning_msg,
            'cuisine_note': cuisine_note,
            'emoji': LABEL_EMOJI[final_label],
            'score': SCORE_MAP[final_label]
        })

    # Overall health score (weighted average)
    scores = [r['score'] for r in results]
    overall_score = round(np.mean(scores))

    # Categorize dishes
    safe_dishes = [r['dish'] for r in results if r['label'] == 'Healthy']
    avoid_dishes = [r['dish'] for r in results if r['label'] == 'Unhealthy']

    # Score label
    if overall_score >= 70:
        score_label = 'Good'
        score_color = 'green'
    elif overall_score >= 45:
        score_label = 'Fair'
        score_color = 'yellow'
    else:
        score_label = 'Poor'
        score_color = 'red'

    return results, overall_score, safe_dishes, avoid_dishes, score_label, score_color


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    overall_score = None
    safe_dishes = []
    avoid_dishes = []
    score_label = ''
    score_color = ''
    condition = 'Healthy'
    cuisine = 'North Indian'
    menu_text = ''
    condition_tip = ''
    cuisine_intro = ''
    error = None

    if request.method == 'POST':
        menu_text = request.form.get('menu', '').strip()
        condition = request.form.get('condition', 'Healthy')
        cuisine = request.form.get('cuisine', 'North Indian')

        if not menu_text:
            error = "Please enter at least one dish name."
        elif len(menu_text.split(',')) > 30:
            error = "Please enter max 30 dishes at once."
        else:
            results, overall_score, safe_dishes, avoid_dishes, score_label, score_color = \
                analyze_menu(menu_text, condition, cuisine)
            condition_tip = get_condition_tip(condition)
            cuisine_intro = get_cuisine_intro(cuisine)

    return render_template('index.html',
                           results=results,
                           overall_score=overall_score,
                           safe_dishes=safe_dishes,
                           avoid_dishes=avoid_dishes,
                           score_label=score_label,
                           score_color=score_color,
                           condition=condition,
                           cuisine=cuisine,
                           menu_text=menu_text,
                           condition_tip=condition_tip,
                           cuisine_intro=cuisine_intro,
                           model_info=model_info,
                           error=error)


@app.route('/about')
def about():
    return render_template('about.html', model_info=model_info)


if __name__ == '__main__':
    print("\n🚀 PersonalMenu running at http://localhost:5000\n")
    app.run(debug=True)
