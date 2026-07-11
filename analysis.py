"""
PersonalMenu — ML Analysis & Visualization Script
===================================================
Run this to generate all plots and evaluation reports.
All plots are saved as PNG files in the plots/ folder.

Usage: python analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize

# ── Style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor':  '#0d0f14',
    'axes.facecolor':    '#13161e',
    'axes.edgecolor':    '#252936',
    'axes.labelcolor':   '#e8eaf0',
    'xtick.color':       '#7a7f94',
    'ytick.color':       '#7a7f94',
    'text.color':        '#e8eaf0',
    'grid.color':        '#252936',
    'grid.linewidth':    0.8,
    'font.family':       'DejaVu Sans',
    'axes.titlesize':    13,
    'axes.titleweight':  'bold',
    'axes.titlepad':     14,
})

COLORS = {
    'Healthy':   '#2ecc71',
    'Moderate':  '#f1c40f',
    'Unhealthy': '#e74c3c',
    'accent':    '#5b8cff',
    'accent2':   '#a29bfe',
    'muted':     '#7a7f94',
}

os.makedirs('plots', exist_ok=True)
print("📁 plots/ folder ready")


# ══════════════════════════════════════════════════════════════════
# LOAD & PREPARE DATA
# ══════════════════════════════════════════════════════════════════
print("\n📂 Loading dataset...")
try:
    df = pd.read_csv('data/RAW_recipes.csv')
    print(f"✅ Loaded {len(df):,} recipes")
except FileNotFoundError:
    print("❌ RAW_recipes.csv not found in data/ folder.")
    exit()

# Parse nutrition
def parse_nutrition(nut_str):
    try:
        vals = eval(nut_str)
        return {
            'calories': float(vals[0]),
            'fat':      float(vals[1]),
            'sugar':    float(vals[2]),
            'sodium':   float(vals[3]),
            'protein':  float(vals[4])
        }
    except:
        return None

print("⚙️  Parsing nutrition...")
nutrition_data = df['nutrition'].apply(parse_nutrition)
nutrition_df   = pd.DataFrame(list(nutrition_data))
df = pd.concat([df[['name','ingredients']].reset_index(drop=True), nutrition_df], axis=1)
df.dropna(inplace=True)

# Label
def label_dish(row):
    cal, sugar, fat, protein = row['calories'], row['sugar'], row['fat'], row['protein']
    if cal < 300 and sugar < 5 and fat < 10:    return 'Healthy'
    elif cal < 300 and protein > 15:             return 'Healthy'
    elif cal > 600 and (sugar > 20 or fat > 30): return 'Unhealthy'
    elif sugar > 30:                             return 'Unhealthy'
    elif fat > 40:                               return 'Unhealthy'
    else:                                        return 'Moderate'

df['label'] = df.apply(label_dish, axis=1)
print(f"✅ Labeled {len(df):,} recipes\n")

# TF-IDF
df['text'] = df['name'].fillna('') + ' ' + df['ingredients'].fillna('')
tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1,2))
X = tfidf.fit_transform(df['text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Train models
print("🤖 Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_acc   = accuracy_score(y_test, lr_preds)

print("🤖 Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)

print(f"\n✅ LR Accuracy:  {lr_acc:.2%}")
print(f"✅ RF Accuracy:  {rf_acc:.2%}")
labels = ['Healthy', 'Moderate', 'Unhealthy']


# ══════════════════════════════════════════════════════════════════
# PLOT 1 — LABEL DISTRIBUTION
# ══════════════════════════════════════════════════════════════════
print("\n📊 Plot 1: Label Distribution...")
counts = df['label'].value_counts()[labels]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Dataset Label Distribution', fontsize=15, fontweight='bold', color='#e8eaf0', y=1.02)

# Bar chart
bar_colors = [COLORS[l] for l in labels]
bars = axes[0].bar(labels, counts.values, color=bar_colors, width=0.5,
                   edgecolor='#0d0f14', linewidth=1.5)
axes[0].set_title('Recipe Count by Health Label')
axes[0].set_xlabel('Health Label')
axes[0].set_ylabel('Number of Recipes')
axes[0].grid(axis='y', alpha=0.4)
axes[0].set_axisbelow(True)
for bar, val in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                 f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold',
                 color=bar.get_facecolor())

# Pie chart
wedge_colors = [COLORS[l] for l in labels]
wedges, texts, autotexts = axes[1].pie(
    counts.values, labels=labels, colors=wedge_colors,
    autopct='%1.1f%%', startangle=90,
    wedgeprops={'edgecolor': '#0d0f14', 'linewidth': 2},
    textprops={'color': '#e8eaf0', 'fontsize': 11}
)
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(11)
axes[1].set_title('Label Proportions')

plt.tight_layout()
plt.savefig('plots/01_label_distribution.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/01_label_distribution.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 2 — NUTRITION DISTRIBUTION BY LABEL
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 2: Nutrition Distribution...")
sample = df.sample(min(20000, len(df)), random_state=42)
nutrients = ['calories', 'fat', 'sugar', 'protein']
titles    = ['Calories', 'Fat (PDV%)', 'Sugar (PDV%)', 'Protein (PDV%)']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Nutrition Distribution by Health Label', fontsize=15, fontweight='bold',
             color='#e8eaf0')
axes = axes.flatten()

for i, (nut, title) in enumerate(zip(nutrients, titles)):
    for lbl in labels:
        subset = sample[sample['label'] == lbl][nut]
        # clip for readability
        subset = subset[subset < subset.quantile(0.97)]
        axes[i].hist(subset, bins=40, alpha=0.65, label=lbl,
                     color=COLORS[lbl], edgecolor='none')
    axes[i].set_title(title)
    axes[i].set_xlabel(title)
    axes[i].set_ylabel('Frequency')
    axes[i].legend(framealpha=0.2, labelcolor='linecolor')
    axes[i].grid(alpha=0.3)
    axes[i].set_axisbelow(True)

plt.tight_layout()
plt.savefig('plots/02_nutrition_distribution.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/02_nutrition_distribution.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 3 — CONFUSION MATRICES (Both Models)
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 3: Confusion Matrices...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Confusion Matrices — Model Comparison', fontsize=15,
             fontweight='bold', color='#e8eaf0')

for ax, preds, title, acc in zip(
        axes,
        [lr_preds, rf_preds],
        ['Logistic Regression', 'Random Forest'],
        [lr_acc, rf_acc]):

    cm = confusion_matrix(y_test, preds, labels=labels)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    im = ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=15)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted Label');  ax.set_ylabel('True Label')
    ax.set_title(f'{title}\nAccuracy: {acc:.2%}')

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i][j]
            pct = cm_pct[i][j]
            color = 'white' if pct > 50 else '#e8eaf0'
            ax.text(j, i, f'{val:,}\n({pct:.1f}%)', ha='center', va='center',
                    color=color, fontsize=9, fontweight='bold')

    plt.colorbar(im, ax=ax, label='% of True Label')

plt.tight_layout()
plt.savefig('plots/03_confusion_matrices.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/03_confusion_matrices.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 4 — MODEL COMPARISON BAR CHART
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 4: Model Comparison...")

lr_report = classification_report(y_test, lr_preds, output_dict=True)
rf_report = classification_report(y_test, rf_preds, output_dict=True)

metrics     = ['Accuracy', 'Precision\n(Healthy)', 'Recall\n(Healthy)',
               'Precision\n(Moderate)', 'Recall\n(Moderate)',
               'Precision\n(Unhealthy)', 'Recall\n(Unhealthy)', 'F1-Score\n(Macro)']
lr_vals = [
    lr_acc,
    lr_report['Healthy']['precision'],   lr_report['Healthy']['recall'],
    lr_report['Moderate']['precision'],  lr_report['Moderate']['recall'],
    lr_report['Unhealthy']['precision'], lr_report['Unhealthy']['recall'],
    lr_report['macro avg']['f1-score']
]
rf_vals = [
    rf_acc,
    rf_report['Healthy']['precision'],   rf_report['Healthy']['recall'],
    rf_report['Moderate']['precision'],  rf_report['Moderate']['recall'],
    rf_report['Unhealthy']['precision'], rf_report['Unhealthy']['recall'],
    rf_report['macro avg']['f1-score']
]

x   = np.arange(len(metrics))
w   = 0.35
fig, ax = plt.subplots(figsize=(16, 6))
b1 = ax.bar(x - w/2, lr_vals, w, label='Logistic Regression',
            color=COLORS['accent'],  alpha=0.85, edgecolor='#0d0f14')
b2 = ax.bar(x + w/2, rf_vals, w, label='Random Forest',
            color=COLORS['accent2'], alpha=0.85, edgecolor='#0d0f14')

ax.set_title('Model Performance Comparison — All Metrics', fontsize=14)
ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0, 1.12); ax.set_ylabel('Score')
ax.axhline(y=1.0, color='#252936', linestyle='--', linewidth=0.8)
ax.legend(framealpha=0.2); ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)

for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
            f'{h:.2f}', ha='center', va='bottom', fontsize=8,
            color='#e8eaf0', fontweight='bold')

plt.tight_layout()
plt.savefig('plots/04_model_comparison.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/04_model_comparison.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 5 — FEATURE IMPORTANCE (Top 20 Words)
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 5: Feature Importance...")
feature_names  = tfidf.get_feature_names_out()
importances    = rf.feature_importances_
top_idx        = np.argsort(importances)[::-1][:20]
top_features   = feature_names[top_idx]
top_importance = importances[top_idx]

# Color each bar by which label that word likely belongs to
bar_palette = [COLORS['accent']] * 20

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(range(20), top_importance[::-1], color=bar_palette,
               edgecolor='#0d0f14', alpha=0.85)
ax.set_yticks(range(20))
ax.set_yticklabels(top_features[::-1], fontsize=11)
ax.set_xlabel('Feature Importance Score')
ax.set_title('Top 20 Most Important Words/Phrases\nfor Health Classification (Random Forest)', fontsize=13)
ax.grid(axis='x', alpha=0.3); ax.set_axisbelow(True)

for bar, val in zip(bars, top_importance[::-1]):
    ax.text(val + 0.0001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9, color='#e8eaf0')

plt.tight_layout()
plt.savefig('plots/05_feature_importance.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/05_feature_importance.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 6 — LEARNING CURVE
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 6: Learning Curve (this takes ~2 min)...")
train_sizes, train_scores, test_scores = learning_curve(
    LogisticRegression(max_iter=500, random_state=42),
    X, y, cv=3,
    train_sizes=np.linspace(0.1, 1.0, 8),
    scoring='accuracy', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
test_mean  = test_scores.mean(axis=1)
test_std   = test_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(train_sizes, train_mean, 'o-', color=COLORS['accent'],
        label='Training Accuracy', linewidth=2.5, markersize=7)
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                alpha=0.15, color=COLORS['accent'])

ax.plot(train_sizes, test_mean, 'o-', color=COLORS['green'],
        label='Validation Accuracy', linewidth=2.5, markersize=7)
ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std,
                alpha=0.15, color=COLORS['green'])

ax.set_title('Learning Curve — How Model Improves With More Data', fontsize=13)
ax.set_xlabel('Training Set Size')
ax.set_ylabel('Accuracy')
ax.legend(framealpha=0.2)
ax.grid(alpha=0.3); ax.set_axisbelow(True)
ax.set_ylim(0.4, 1.05)

plt.tight_layout()
plt.savefig('plots/06_learning_curve.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/06_learning_curve.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 7 — CROSS VALIDATION SCORES
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 7: Cross Validation...")
cv_lr = cross_val_score(LogisticRegression(max_iter=500, random_state=42),
                        X, y, cv=5, scoring='accuracy', n_jobs=-1)
cv_rf = cross_val_score(RandomForestClassifier(n_estimators=50, random_state=42),
                        X, y, cv=5, scoring='accuracy', n_jobs=-1)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('5-Fold Cross Validation Results', fontsize=14,
             fontweight='bold', color='#e8eaf0')

for ax, scores, name, color in zip(
        axes,
        [cv_lr, cv_rf],
        ['Logistic Regression', 'Random Forest'],
        [COLORS['accent'], COLORS['accent2']]):

    fold_labels = [f'Fold {i+1}' for i in range(5)]
    bars = ax.bar(fold_labels, scores, color=color, alpha=0.8,
                  edgecolor='#0d0f14', width=0.5)
    ax.axhline(scores.mean(), color=COLORS['green'], linestyle='--',
               linewidth=2, label=f'Mean: {scores.mean():.3f}')
    ax.set_title(f'{name}\nMean: {scores.mean():.3f} ± {scores.std():.3f}')
    ax.set_ylabel('Accuracy'); ax.set_ylim(0.5, 1.05)
    ax.legend(framealpha=0.2); ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)

    for bar, val in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.003,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10,
                fontweight='bold', color='#e8eaf0')

plt.tight_layout()
plt.savefig('plots/07_cross_validation.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/07_cross_validation.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 8 — CALORIE BOX PLOT BY LABEL
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 8: Box Plots...")
sample2 = df.sample(min(15000, len(df)), random_state=1)
sample2 = sample2[sample2['calories'] < sample2['calories'].quantile(0.95)]

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('Nutrition Statistics by Health Label (Box Plots)', fontsize=14,
             fontweight='bold', color='#e8eaf0')

for ax, nutrient, title in zip(axes,
                                ['calories', 'sugar', 'fat'],
                                ['Calories', 'Sugar (PDV%)', 'Fat (PDV%)']):
    data_by_label = [sample2[sample2['label'] == lbl][nutrient].values for lbl in labels]
    bp = ax.boxplot(data_by_label, patch_artist=True, notch=False,
                    medianprops={'color': '#0d0f14', 'linewidth': 2.5})
    for patch, lbl in zip(bp['boxes'], labels):
        patch.set_facecolor(COLORS[lbl])
        patch.set_alpha(0.75)
    for whisker in bp['whiskers']:
        whisker.set_color('#7a7f94')
    for cap in bp['caps']:
        cap.set_color('#7a7f94')
    for flier in bp['fliers']:
        flier.set(marker='o', color='#7a7f94', alpha=0.3, markersize=3)

    ax.set_xticks([1,2,3]); ax.set_xticklabels(labels)
    ax.set_title(title); ax.set_ylabel(title)
    ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('plots/08_boxplots.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/08_boxplots.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 9 — TRAIN vs TEST ACCURACY SUMMARY
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 9: Train vs Test Accuracy...")
lr_train_acc = accuracy_score(y_train, lr.predict(X_train))
rf_train_acc = accuracy_score(y_train, rf.predict(X_train))

categories   = ['LR Train', 'LR Test', 'RF Train', 'RF Test']
values       = [lr_train_acc, lr_acc, rf_train_acc, rf_acc]
bar_colors   = [COLORS['accent'], COLORS['accent'],
                COLORS['accent2'], COLORS['accent2']]
alphas       = [0.5, 1.0, 0.5, 1.0]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(categories, values, color=bar_colors, width=0.5, edgecolor='#0d0f14')
for bar, alpha in zip(bars, alphas):
    bar.set_alpha(alpha)

ax.set_ylim(0.5, 1.08)
ax.set_title('Train vs Test Accuracy\n(Check for Overfitting)', fontsize=13)
ax.set_ylabel('Accuracy')
ax.axhline(1.0, color='#252936', linestyle='--', linewidth=0.8)
ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
            f'{val:.3f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#e8eaf0')

ax.text(0.5, 0.06, '* Faded bars = Train  |  Solid bars = Test',
        transform=ax.transAxes, ha='center', fontsize=9, color='#7a7f94')
plt.tight_layout()
plt.savefig('plots/09_train_vs_test.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/09_train_vs_test.png")


# ══════════════════════════════════════════════════════════════════
# PLOT 10 — CORRELATION HEATMAP (Nutrition Features)
# ══════════════════════════════════════════════════════════════════
print("📊 Plot 10: Correlation Heatmap...")
num_cols = ['calories', 'fat', 'sugar', 'sodium', 'protein']
corr = df[num_cols].sample(min(30000, len(df)), random_state=42).corr()

fig, ax = plt.subplots(figsize=(8, 6))
mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask)] = True

cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
            annot=True, fmt='.2f', linewidths=1, linecolor='#0d0f14',
            ax=ax, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 11, 'weight': 'bold'})

ax.set_title('Nutrition Feature Correlation Heatmap', fontsize=13)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('plots/10_correlation_heatmap.png', dpi=150, bbox_inches='tight',
            facecolor='#0d0f14')
plt.close()
print("   ✅ Saved: plots/10_correlation_heatmap.png")


# ══════════════════════════════════════════════════════════════════
# PRINT FULL CLASSIFICATION REPORTS
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CLASSIFICATION REPORT — LOGISTIC REGRESSION")
print("="*60)
print(classification_report(y_test, lr_preds, target_names=labels))

print("="*60)
print("CLASSIFICATION REPORT — RANDOM FOREST")
print("="*60)
print(classification_report(y_test, rf_preds, target_names=labels))

print("="*60)
print("CROSS VALIDATION SUMMARY")
print("="*60)
print(f"Logistic Regression: {cv_lr.mean():.3f} ± {cv_lr.std():.3f}")
print(f"Random Forest:       {cv_rf.mean():.3f} ± {cv_rf.std():.3f}")


# ══════════════════════════════════════════════════════════════════
# DONE
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("🎉 ALL 10 PLOTS GENERATED SUCCESSFULLY!")
print("="*60)
print("\n📁 Find all plots inside the  plots/  folder:\n")
plot_files = [
    "01_label_distribution.png   — Dataset class balance",
    "02_nutrition_distribution.png — How nutrition differs by label",
    "03_confusion_matrices.png   — LR vs RF prediction accuracy",
    "04_model_comparison.png     — Full metrics comparison",
    "05_feature_importance.png   — Top 20 words the model uses",
    "06_learning_curve.png       — Model improvement with more data",
    "07_cross_validation.png     — 5-fold CV stability check",
    "08_boxplots.png             — Nutrition spread per label",
    "09_train_vs_test.png        — Overfitting check",
    "10_correlation_heatmap.png  — Nutrition feature correlations",
]
for f in plot_files:
    print(f"  ✅ {f}")

print("\n💡 Show these to your ML professor to prove the training work.")
print("   The plots folder has everything you need.\n")
