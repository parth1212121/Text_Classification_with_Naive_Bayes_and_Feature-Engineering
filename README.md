# Text Classification with Naïve Bayes and Feature Engineering

This project implements a **Multinomial Naïve Bayes classifier** for text classification tasks.  
It explores the impact of **stopword removal, stemming, and n-gram feature engineering** (unigrams, bigrams, trigrams) on classification performance.  
The models were trained on a dataset of news articles, with categories such as *World, Sports, Business, and Science/Technology*.

---

## 🚀 Features
- **Naïve Bayes Classifier** implemented from scratch (`naive_bayes.py`).
- **Preprocessing options**:
  - Tokenization  
  - Stopword removal  
  - Stemming (Porter Stemmer)  
- **Feature Engineering**:
  - Unigrams, Bigrams, Trigrams, Quadgrams  
  - POS-tag n-grams  
- **Flexible Modeling**:
  - Description-only models  
  - Title-only models  
  - Combined Title + Description models  
  - Separate parameter model for Title and Description using MLE  
- **Baselines**:
  - Random guessing  
  - Most frequent class prediction  
- **Evaluation Metrics**:
  - Accuracy, Precision, Recall, F1-score  
  - Confusion matrix with visualization  
- **Word Cloud Visualization** for each class.

---

## 📂 Project Structure
```
.
├── naive_bayes.py      # Core Naïve Bayes implementation
├── analyze.py          # Preprocessing, evaluation, and feature engineering
├── data/
│   ├── Q1/train.csv    # Training data (not included here)
│   ├── Q1/test.csv     # Test data (not included here)
└── README.md
```

---

## ⚙️ Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/<your-username>/text-classification-naive-bayes.git
cd text-classification-naive-bayes
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- nltk
- wordcloud

Before first run, download required NLTK corpora:
```python
import nltk
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("averaged_perceptron_tagger")
```

---

## ▶️ Usage
Run different experiments using:
```bash
python analyze.py <mode>
```

### Available Modes
- `test_original` → Run Naïve Bayes on raw text  
- `test_transformed` → Run with stopword removal + stemming  
- `bigram_test` → Run with unigram + bigram features  
- `compare_models` → Compare performance of all preprocessing modes  
- `compare_title_models` → Evaluate models using only Titles  
- `compare_combined_models` → Evaluate concatenated Title + Description  
- `compare_separate_mle_models` → Use separate MLE for Title & Description  
- `compare_baselines` → Compare against random and most frequent baselines  
- `evaluate_confusion_matrix` → Generate confusion matrix for best model  
- `evaluate_all_confusion_matrices` → Confusion matrices for all models  
- `evaluate_trigrams_mle` → Run with trigram features  

---

## 📊 Example Results
- Best **Description-only** model: Unigrams + Bigrams + Stopword removal → **90.3% Test Accuracy**  
- Best **Title-only** model: Unigrams + Bigrams + Stopword removal + Stemming → **87.5% Test Accuracy**  
- Best **Combined model** (separate MLE for Title & Description) → **91.2% Test Accuracy**  
- Random baseline: ~25% accuracy  
- Most frequent class baseline: ~25% accuracy  

---

## 📸 Visualizations
- **Word Clouds** show most frequent terms per class.  
- **Confusion Matrices** highlight per-class performance and misclassifications.  

---

## ✨ Acknowledgments
- Implemented as part of **COL774: Machine Learning (Assignment 2)** at IIT Delhi.  
- Inspired by classical Naïve Bayes methods for text classification.  
