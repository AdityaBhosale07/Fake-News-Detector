"""
Fake News Detection - Model Training Script
AICTE Internship Project
Dataset: evaluation.csv (8117 real-world news articles)
  - label 1 = Real News
  - label 0 = Fake News
"""

import pandas as pd
import numpy as np
import pickle
import os
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score, roc_curve)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── 1. Load Dataset ──────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'evaluation.csv')

def load_dataset():
    """
    Load evaluation.csv — real-world news dataset.
    Columns: title, text, label  (1=Real, 0=Fake)
    Combines title + text for richer features.
    """
    df = pd.read_csv(DATA_PATH, sep=';', index_col=0)
    # Combine title and article body for better signal
    df['combined'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    df = df[['combined', 'label']].rename(columns={'combined': 'text'})
    df = df.dropna().reset_index(drop=True)
    return df


# ─── 2. Text Preprocessing ───────────────────────────────────────────────────
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)    # remove URLs
    text = re.sub(r'\(reuters\)', '', text)        # strip wire service tags
    text = re.sub(r'[^a-zA-Z\s]', '', text)       # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── 3. Feature Engineering helpers ──────────────────────────────────────────
def add_features(df):
    df = df.copy()
    df['text_clean'] = df['text'].apply(preprocess_text)
    df['char_count'] = df['text'].apply(len)
    df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
    df['excl_count'] = df['text'].apply(lambda x: str(x).count('!'))
    df['caps_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )
    return df


# ─── 4. Train & Evaluate ─────────────────────────────────────────────────────
def train_and_evaluate():
    print("=" * 60)
    print("  FAKE NEWS DETECTION — AICTE INTERNSHIP PROJECT")
    print("=" * 60)

    # Load real dataset
    print("\n[1/5] Loading dataset (evaluation.csv)...")
    df = load_dataset()
    df = add_features(df)
    real_count = (df.label == 1).sum()
    fake_count = (df.label == 0).sum()
    print(f"      Dataset size : {len(df)} samples")
    print(f"      Real news (1): {real_count} | Fake news (0): {fake_count}")

    X = df['text_clean']
    y = df['label']   # 1=Real, 0=Fake

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    print("\n[2/5] Training models...")
    results = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        acc = accuracy_score(y_test, y_pred)
        try:
            auc = roc_auc_score(y_test, model.predict_proba(X_test_vec)[:, 1])
        except Exception:
            auc = acc
        results[name] = {"model": model, "accuracy": acc, "auc": auc, "y_pred": y_pred}
        print(f"      {name:<22} Accuracy: {acc:.4f}  AUC: {auc:.4f}")

    best_name = max(results, key=lambda k: results[k]["auc"])
    best = results[best_name]
    print(f"\n      Best Model: {best_name} (AUC={best['auc']:.4f})")

    # Save model & vectorizer
    print("\n[3/5] Saving model artifacts...")
    os.makedirs("models", exist_ok=True)
    with open("models/best_model.pkl", "wb") as f:
        pickle.dump(best["model"], f)
    with open("models/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open("models/model_name.txt", "w") as f:
        f.write(best_name)
    print(f"      Saved: models/best_model.pkl, models/vectorizer.pkl")

    # Plots — note: label 0=Fake, 1=Real
    print("\n[4/5] Generating evaluation plots...")
    os.makedirs("static", exist_ok=True)
    _plot_confusion_matrix(y_test, best["y_pred"], best_name)
    _plot_model_comparison(results)
    _plot_roc_curves(results, X_test_vec, y_test)
    _plot_label_distribution(real_count, fake_count)

    # Report
    print("\n[5/5] Classification Report for Best Model:")
    print(classification_report(y_test, best["y_pred"], target_names=["Fake", "Real"]))
    print("=" * 60)
    print("  Training complete! Run app.py to launch the web app.")
    print("=" * 60)


def _plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'], ax=ax)
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_xlabel('Predicted', fontsize=11)
    plt.tight_layout()
    plt.savefig('static/confusion_matrix.png', dpi=150)
    plt.close()


def _plot_model_comparison(results):
    names = list(results.keys())
    accs  = [results[n]["accuracy"] for n in names]
    aucs  = [results[n]["auc"] for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - 0.2, accs, 0.4, label='Accuracy', color='steelblue')
    bars2 = ax.bar(x + 0.2, aucs, 0.4, label='AUC-ROC', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Model Comparison — Accuracy & AUC-ROC', fontsize=13, fontweight='bold')
    ax.legend()
    for bar in bars1: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                               f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                               f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig('static/model_comparison.png', dpi=150)
    plt.close()


def _plot_roc_curves(results, X_test_vec, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['blue','green','red','purple','orange']
    for (name, res), color in zip(results.items(), colors):
        try:
            proba = res["model"].predict_proba(X_test_vec)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, proba)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f'{name} (AUC={res["auc"]:.3f})')
        except Exception:
            pass
    ax.plot([0,1],[0,1],'k--', lw=1)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.05])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curves — All Models', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.savefig('static/roc_curves.png', dpi=150)
    plt.close()


def _plot_label_distribution(real_count, fake_count):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(['Real News', 'Fake News'], [real_count, fake_count],
                  color=['#22c55e', '#ef4444'], edgecolor='white', width=0.5)
    ax.set_title('Dataset Label Distribution', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Articles', fontsize=11)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(real_count, fake_count) * 1.2)
    plt.tight_layout()
    plt.savefig('static/label_distribution.png', dpi=150)
    plt.close()


if __name__ == "__main__":
    train_and_evaluate()
