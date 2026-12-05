# Movie & Product Review Sentiment Classifier (NLP)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade, end-to-end Natural Language Processing (NLP) machine learning system that classifies movie and product reviews into **Positive** or **Negative** sentiment. Built with **Scikit-Learn**, **NLTK**, **Pandas**, and **Streamlit**, featuring zero data leakage, reproducible pipelines, and model evaluation on the full 50,000 IMDb dataset.

---

## 1. Project Overview & Objectives

Sentiment analysis is a cornerstone of conversational AI, brand monitoring, customer feedback automation, and e-commerce product evaluation. The goal of this project is to build an accurate, explainable, and production-ready NLP application that:
- Automatically detects binary sentiment (**Positive** vs. **Negative**) from raw textual reviews.
- Solves data leakage by encapsulating custom regex text normalization and TF-IDF n-gram vectorization within `sklearn.pipeline.Pipeline`.
- Evaluates and benchmarks **Logistic Regression** and **Multinomial Naive Bayes** on held-out test data.
- Deploys an interactive, modern **Streamlit web application** (`SentimentAI`) with real-time confidence scores and influential keyword attribution.

---

## 2. Key Features

- **Robust Text Normalization**: Automated removal of HTML artifacts, URLs, punctuation, special symbols, and uninformative numbers, paired with stop-word filtering.
- **Leak-Free TF-IDF Pipeline**: Vectorization parameters (`max_features=10000`, `ngram_range=(1,2)`) are fit strictly on the training partition.
- **Model Comparison**: Logistic Regression vs. Multinomial Naive Bayes benchmarked using Accuracy, Precision, Recall, and F1-Score.
- **Interactive Web App (SentimentAI)**:
  - Clean UI with dynamic sentiment badges and color-coded alerts.
  - Multi-model dropdown switcher (Best Model, Logistic Regression, Naive Bayes).
  - Pre-loaded sample reviews for movies and products.
  - Real-time probability breakdown (Positive % vs. Negative %).
  - Top influential keywords visualization for prediction explainability.
  - Dedicated tab displaying all high-resolution evaluation graphs.

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| **Programming Language** | Python 3.13 |
| **NLP & Text Processing** | NLTK, Python Regular Expressions (`re`) |
| **Feature Extraction** | Scikit-Learn `TfidfVectorizer` (Sublinear TF, Unigrams + Bigrams) |
| **Machine Learning** | Scikit-Learn `LogisticRegression`, `MultinomialNB`, `Pipeline` |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Serialization** | Joblib |
| **Interactive Dashboard** | Streamlit |

---

## 4. Dataset Information & Preprocessing

### Dataset Source
- **IMDb Large Movie Review Dataset**: 50,000 balanced reviews (25,000 positive, 25,000 negative).
- **Data Hygiene**:
  - Missing values: 0
  - Duplicate reviews removed: 418 records
  - Cleaned dataset count: 49,582 records (24,884 positive / 24,698 negative)

### Preprocessing Steps (`preprocess.py`)
1. **Case Normalization**: All text is converted to lowercase.
2. **HTML Stripping**: Tags such as `<br />`, `<p>`, etc., are removed via regex.
3. **URL & Noise Removal**: Links (`http://`, `https://`, `www.`) are stripped.
4. **Punctuation & Special Characters**: Non-alphabetic symbols are removed.
5. **Number Filtering**: Standalone numeric tokens are removed.
6. **Stop-Word Removal**: 179 English stop words are filtered out to focus on semantic content.
7. **Whitespace Compaction**: Multi-spaces and trailing whitespaces are collapsed.

### TF-IDF Vectorization
The text is transformed into numerical vectors using **Term Frequency–Inverse Document Frequency**:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$
- `max_features = 10000`
- `ngram_range = (1, 2)` (captures single words and word pairs like "not good", "highly recommend")
- `min_df = 2` (ignores one-off typos)
- `max_df = 0.95` (ignores corpus-wide ubiquitous words)
- `sublinear_tf = True` (applies sublinear scaling $1 + \log(\text{TF})$)

---

## 5. Machine Learning Models & Training Methodology

### Partitioning
- **Split Ratio**: 80% Training (39,665 reviews) and 20% Testing (9,917 reviews).
- **Stratification**: Class balance preserved across splits (Train: 19,907 Pos / 19,758 Neg; Test: 4,977 Pos / 4,940 Neg).
- **Reproducibility**: Seed fixed at `random_state=42`.

### Algorithms Benchmarked
1. **Logistic Regression**: Linear decision boundary optimized via L-BFGS solver with L2 regularization (`C=1.0`, `max_iter=1000`).
2. **Multinomial Naive Bayes**: Probabilistic classifier modeling multinomial word distributions with Laplace smoothing (`alpha=1.0`).

---

## 6. Actual Evaluation Results

Both models were strictly evaluated on the held-out 20% test dataset (**9,917 unseen reviews**).

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | **89.83%** | **89.01%** | **90.96%** | **0.8997** | 🏆 **Best Model** |
| **Multinomial Naive Bayes** | 87.10% | 86.44% | 88.13% | 0.8727 | Baseline |

### Confusion Matrix Breakdown (Test Set: 9,917 Samples)

#### Logistic Regression
- **True Negatives (TN)**: 4,394 (Correctly identified negative reviews)
- **False Positives (FP)**: 546 (Negative reviews predicted as positive)
- **False Negatives (FN)**: 462 (Positive reviews predicted as negative)
- **True Positives (TP)**: 4,515 (Correctly identified positive reviews)
- *Total Negative Test Samples*: 4,940
- *Total Positive Test Samples*: 4,977

#### Multinomial Naive Bayes
- **True Negatives (TN)**: 4,251
- **False Positives (FP)**: 689
- **False Negatives (FN)**: 588
- **True Positives (TP)**: 4,389

### Selection Rationale
**Logistic Regression** outperformed Multinomial Naive Bayes across all four metrics:
- +2.73% higher overall accuracy (**89.83%** vs. 87.10%).
- +2.70% higher F1-Score (**0.8997** vs. 0.8727).
- Balanced Precision (89.01%) and Recall (90.96%), minimizing both false negatives and false positives.
- Seamless calibration of prediction probabilities for customer-facing confidence metrics.

---

## 7. Generated Visualizations

All evaluation plots are saved in the `results/` directory:

1. **`results/confusion_matrix_logistic.png`**: Heatmap of actual vs. predicted labels for Logistic Regression.
2. **`results/confusion_matrix_naive_bayes.png`**: Heatmap of actual vs. predicted labels for Multinomial Naive Bayes.
3. **`results/model_accuracy_comparison.png`**: Bar chart comparing test accuracies.
4. **`results/model_metrics_comparison.png`**: Grouped bar chart comparing Precision, Recall, and F1-Score.
5. **`results/class_distribution.png`**: Pie and bar chart verifying balanced distribution in the test split.

---

## 8. Sample Predictions & Sanity Verification

Predictions generated by `models/best_model.joblib`:

| Input Review | True Intent | Predicted Sentiment | Positive Prob | Negative Prob | Verification |
|:---|:---:|:---:|:---:|:---:|:---:|
| *"The movie was absolutely fantastic. The acting and storyline were amazing."* | Positive | **Positive** 😊 | **87.98%** | 12.02% | Correct |
| *"This product is terrible. It stopped working after two days."* | Negative | **Negative** 😞 | 10.13% | **89.87%** | Correct |
| *"Exceeded all my expectations! Five stars, truly wonderful craftsmanship."* | Positive | **Positive** 😊 | **90.35%** | 9.65% | Correct |
| *"Horrible experience. The screen was cracked and customer service was useless."* | Negative | **Negative** 😞 | 7.15% | **92.85%** | Correct |
| *"A masterpiece of cinema. Thrilling and emotionally deep."* | Positive | **Positive** 😊 | **86.92%** | 13.08% | Correct |
| *"Complete waste of money and time. Do not buy this garbage."* | Negative | **Negative** 😞 | 2.35% | **97.65%** | Correct |

---

## 9. Project Directory Structure

```
Movie  Product Review/
│
├── app.py                     # Streamlit interactive web application
├── train.py                   # Data cleaning, split, pipeline training & saving
├── preprocess.py              # Custom NLP text cleaning & sklearn TextPreprocessor
├── evaluate.py                # Model evaluation, metric calculation & visualization
├── test_inference.py          # Sanity check script for model inference
├── requirements.txt           # Python package dependencies
├── README.md                  # Comprehensive technical documentation
├── .gitignore                 # Version control ignore rules
│
├── data/
│   └── dataset.csv            # IMDb 50,000 reviews dataset (49,582 deduplicated)
│
├── models/
│   ├── logistic_regression_pipeline.joblib   # Fitted pipeline (Preprocessor + TF-IDF + LR)
│   ├── naive_bayes_pipeline.joblib           # Fitted pipeline (Preprocessor + TF-IDF + MNB)
│   ├── best_model.joblib                     # Best performing model (Logistic Regression)
│   └── test_split.joblib                     # Serialized held-out test split (X_test, y_test)
│
├── results/
│   ├── model_comparison.csv                  # Tabular metric comparison
│   ├── evaluation_report.txt                 # Formatted evaluation report
│   ├── confusion_matrix_logistic.png         # LR Confusion Matrix plot
│   ├── confusion_matrix_naive_bayes.png      # MNB Confusion Matrix plot
│   ├── model_accuracy_comparison.png         # Model Accuracy comparison plot
│   ├── model_metrics_comparison.png          # Precision, Recall, F1 comparison plot
│   └── class_distribution.png                # Test dataset class distribution plot
│
└── screenshots/
    ├── app_dashboard.png                     # Screenshot of the Streamlit application
    └── app_main.png                          # Screenshot of main UI
```

---

## 10. Installation & Execution Guide

### Step 1: Clone or Navigate to the Workspace
```bash
cd "e:\Codenova\Movie  Product Review"
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Train the Machine Learning Pipelines
To re-run the full training pipeline (cleans data, fits pipelines, saves `.joblib` artifacts):
```bash
python train.py
```

### Step 4: Run Evaluation & Generate Visualizations
To evaluate on held-out test data and generate metrics and graphs:
```bash
python evaluate.py
```

### Step 5: Test Inference via CLI
To quickly verify model inference on sample test reviews:
```bash
python test_inference.py
```

### Step 6: Launch the Streamlit Web Application
Run the following command to launch the dashboard in your web browser:
```bash
streamlit run app.py
```
Or with explicit port and host configuration:
```bash
streamlit run app.py --server.port 8501
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 11. Future Improvements

1. **Transformer Ensembles**: Fine-tuning pre-trained transformer architectures (e.g. RoBERTa, DistilBERT) to capture nuanced sarcasm and bidirectional semantic context.
2. **Aspect-Based Sentiment Analysis (ABSA)**: Extending classification to identify sentiment towards specific product attributes (e.g., battery life, camera quality, shipping speed).
3. **Multilingual Support**: Integrating language identification and multilingual embeddings (XLM-RoBERTa) for non-English reviews.
4. **FastAPI Microservice**: Packaging the pipeline into a REST/gRPC API containerized with Docker for production deployment.

