"""
PersonalMenu — Cuisine-Aware Scoring Layer
============================================
Adjusts ML labels based on cuisine context.
Prevents unfair penalization of cultural staple dishes.

Example: Dal Tadka might get flagged Unhealthy due to oil content,
but it is a protein-rich North Indian staple — we soften that to Moderate.
"""

# ─────────────────────────────────────────────────────────────────
# Cuisine staples that should not be heavily penalized
# These are nutritionally important dishes in their cultural context
# ─────────────────────────────────────────────────────────────────

CUISINE_STAPLES = {

    'North Indian': {
        'staples': [
            'dal', 'roti', 'chapati', 'sabzi', 'daal', 'rajma',
            'chole', 'paneer', 'tandoori', 'lassi', 'chaas',
            'palak', 'methi', 'kadhi', 'idli', 'poha', 'upma',
            'moong', 'sprouts', 'chana', 'lentil', 'raita'
        ],
        'context_note': 'North Indian staple — culturally important protein source'
    },

    'South Indian': {
        'staples': [
            'idli', 'dosa', 'sambar', 'rasam', 'upma', 'uttapam',
            'pongal', 'avial', 'kootu', 'mor kuzhambu', 'curd rice',
            'coconut chutney', 'tamarind', 'curry leaf', 'appam',
            'puttu', 'kanji', 'rice', 'ragi', 'foxtail millet'
        ],
        'context_note': 'South Indian staple — fermented/light cooking method'
    },

    'Chinese': {
        'staples': [
            'steamed', 'stir fry', 'tofu', 'bok choy', 'congee',
            'wonton soup', 'hot and sour soup', 'dim sum', 'edamame',
            'spring roll', 'noodle soup', 'miso', 'seaweed', 'lotus'
        ],
        'context_note': 'Chinese staple — light cooking method'
    },

    'Italian': {
        'staples': [
            'bruschetta', 'minestrone', 'grilled', 'caprese',
            'ribollita', 'panzanella', 'risotto', 'osso buco',
            'primavera', 'marinara', 'pomodoro', 'gnocchi'
        ],
        'context_note': 'Italian staple — Mediterranean diet context'
    },

    'Continental': {
        'staples': [
            'grilled', 'salad', 'soup', 'roasted', 'baked',
            'steamed vegetables', 'poached', 'braised', 'quinoa',
            'couscous', 'lentil soup', 'vinaigrette', 'herb chicken'
        ],
        'context_note': 'Continental — typically lighter preparation'
    }
}


# ─────────────────────────────────────────────────────────────────
# Cuisine-specific foods that ARE genuinely unhealthy
# (override staple softening if these are found)
# ─────────────────────────────────────────────────────────────────

CUISINE_JUNK_OVERRIDE = {
    'North Indian': ['butter chicken with extra cream', 'deep fried', 'halwa', 'gulab jamun'],
    'South Indian': ['deep fried vada', 'unniyappam', 'fried banana'],
    'Chinese': ['deep fried', 'sweet and sour pork', 'General Tso'],
    'Italian': ['carbonara', 'quattro formaggi', 'tiramisu', 'panna cotta'],
    'Continental': ['beef wellington', 'duck confit', 'cream sauce']
}


def apply_cuisine_context(dish_name, base_label, cuisine):
    """
    Adjusts label based on cuisine context.

    Args:
        dish_name  (str): Name of the dish
        base_label (str): Current label (post ML prediction)
        cuisine    (str): Selected cuisine type

    Returns:
        tuple: (adjusted_label, context_note or '')
    """
    dish_lower = dish_name.lower()

    cuisine_data = CUISINE_STAPLES.get(cuisine, {})
    staples = cuisine_data.get('staples', [])
    context_note = cuisine_data.get('context_note', '')

    # Check if dish is a known junk item for this cuisine — don't soften
    junk_list = CUISINE_JUNK_OVERRIDE.get(cuisine, [])
    if any(j in dish_lower for j in junk_list):
        return base_label, ''

    # If dish matches a staple and was unfairly flagged Unhealthy → soften to Moderate
    is_staple = any(s in dish_lower for s in staples)
    if is_staple and base_label == 'Unhealthy':
        return 'Moderate', context_note

    # If dish matches a staple and was Moderate → keep but add note
    if is_staple and base_label == 'Moderate':
        return 'Moderate', context_note

    return base_label, ''


def get_cuisine_intro(cuisine):
    """Returns a short description of the cuisine shown in results."""
    intros = {
        'North Indian': '🫓 North Indian cuisine — rich in lentils, breads, and dairy. Heavy dishes balanced with protein-rich dals.',
        'South Indian': '🥥 South Indian cuisine — fermented foods, rice-based, lighter on fat. Generally gut-friendly.',
        'Chinese': '🥢 Chinese cuisine — varies widely. Steamed and stir-fried dishes are generally lighter.',
        'Italian': '🍝 Italian cuisine — Mediterranean base. Olive oil, tomatoes, and herbs are health positives.',
        'Continental': '🥗 Continental cuisine — grilled, baked, and roasted preparations. Generally balanced.'
    }
    return intros.get(cuisine, '')
