"""
PersonalMenu — Personalization Layer
======================================
Adjusts ML predictions based on user's health condition.
This is our original contribution — not in any standard ML pipeline.
"""

# ─────────────────────────────────────────────────────────────────
# Condition-based risk rules
# For each condition: which keywords trigger an upgrade in risk level
# upgrade = what the label changes TO if keyword is found
# ─────────────────────────────────────────────────────────────────

CONDITION_RULES = {

    'Diabetic': {
        'description': 'High sugar and high-GI foods are dangerous',
        'keywords': [
            # Sweets & desserts
            'sugar', 'sweet', 'dessert', 'candy', 'chocolate', 'cake',
            'cookie', 'brownie', 'pudding', 'ice cream', 'halwa', 'kheer',
            'rasgulla', 'gulab jamun', 'jalebi', 'ladoo', 'barfi', 'mithai',
            # High-GI carbs
            'naan', 'white rice', 'biryani', 'fried rice', 'maida',
            'refined flour', 'white bread', 'puri', 'bhatura',
            # Sugary drinks
            'juice', 'soda', 'cola', 'milkshake', 'lassi', 'smoothie',
            # Honey / syrups
            'honey', 'maple syrup', 'jaggery', 'molasses'
        ],
        'upgrade': {
            'Healthy': 'Moderate',
            'Moderate': 'Unhealthy'
        },
        'warning_message': '⚠️ High sugar/GI — Risky for Diabetics'
    },

    'Hypertensive': {
        'description': 'High sodium and salty foods raise blood pressure',
        'keywords': [
            # Salty / processed
            'salt', 'salty', 'pickle', 'papad', 'chips', 'namkeen',
            'processed', 'canned', 'preserved', 'smoked', 'cured',
            # Sauces high in sodium
            'soy sauce', 'fish sauce', 'oyster sauce', 'ketchup',
            # Fried snacks
            'fry', 'fried', 'deep fry', 'bhujia', 'pakora', 'samosa',
            # Fast food
            'burger', 'pizza', 'hot dog', 'sausage', 'bacon',
            # High-sodium meats
            'salami', 'pepperoni', 'ham', 'prosciutto'
        ],
        'upgrade': {
            'Healthy': 'Moderate',
            'Moderate': 'Unhealthy'
        },
        'warning_message': '⚠️ High sodium — Risky for Hypertension'
    },

    'Obese': {
        'description': 'High calorie and high fat foods worsen obesity',
        'keywords': [
            # High fat cooking
            'butter', 'cream', 'ghee', 'oil', 'lard', 'tallow',
            # Fried
            'fried', 'deep fried', 'pan fried', 'tempura', 'battered',
            # Cheese & dairy fat
            'cheese', 'full cream', 'heavy cream', 'sour cream',
            # High calorie dishes
            'pizza', 'burger', 'pasta', 'lasagna', 'alfredo',
            'biryani', 'mutton', 'pork belly', 'lamb',
            # Desserts
            'cake', 'pastry', 'donut', 'waffle', 'pancake',
            'ice cream', 'chocolate', 'cheesecake'
        ],
        'upgrade': {
            'Healthy': 'Moderate',
            'Moderate': 'Unhealthy'
        },
        'warning_message': '⚠️ High calorie/fat — Not ideal for weight management'
    },

    'Healthy': {
        'description': 'No restrictions — standard scoring applies',
        'keywords': [],
        'upgrade': {},
        'warning_message': ''
    }
}


def apply_condition(dish_name, base_label, condition):
    """
    Applies health condition rules to a dish.

    Args:
        dish_name  (str): Name of the dish
        base_label (str): ML predicted label (Healthy/Moderate/Unhealthy)
        condition  (str): User's health condition

    Returns:
        tuple: (final_label, warning_triggered, warning_message)
    """
    rules = CONDITION_RULES.get(condition, CONDITION_RULES['Healthy'])

    if not rules['keywords']:
        return base_label, False, ''

    dish_lower = dish_name.lower()
    triggered = any(kw in dish_lower for kw in rules['keywords'])

    if triggered and base_label != 'Unhealthy':
        new_label = rules['upgrade'].get(base_label, base_label)
        return new_label, True, rules['warning_message']

    # Already unhealthy — still show warning if keyword matches
    if triggered and base_label == 'Unhealthy':
        return base_label, True, rules['warning_message']

    return base_label, False, ''


def get_condition_tip(condition):
    """Returns a tip shown at top of results for the user's condition."""
    tips = {
        'Diabetic': '💡 Tip: Choose low-GI foods. Avoid sugar, refined flour, and white rice.',
        'Hypertensive': '💡 Tip: Avoid high-sodium foods. Choose grilled or steamed dishes.',
        'Obese': '💡 Tip: Choose low-calorie options. Prefer grilled, steamed, or salad-based dishes.',
        'Healthy': '💡 You have no restrictions. Enjoy a balanced meal!'
    }
    return tips.get(condition, '')
