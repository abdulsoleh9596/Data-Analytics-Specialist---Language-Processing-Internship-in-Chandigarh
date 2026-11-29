# Data-Analytics-Specialist---Language-Processing-Internship-in-Chandigarh
All weeks tasks and outcomes
# Data Analytics Specialist - Language Processing Internship (YuvaIntern)

**Intern Name:** Abdul Soleh  
**Duration:** 19-Oct-2026 to 16-Nov-2026 (4 Weeks)  
**Domain:** Natural Language Processing & Data Analytics  

## Overview
This repository contains the complete Python implementations, analytical pipelines, and reproducible scripts developed across four weekly tasks for the **Data Analytics Specialist - Language Processing Internship** at YuvaIntern.

## Repository Contents
1. **Week 1 (`week1_eda_preprocessing.py`):** Exploratory Data Analysis (EDA), n-gram frequency profiling, noise auditing, and a six-stage text preprocessing pipeline using NLTK and regular expressions.
2. **Week 2 (`week2_text_classification.py`):** Leak-free multi-class text classification comparing Bag-of-Words and sublinear TF-IDF features across Multinomial Naive Bayes, Logistic Regression, and Linear SVM on the AG News dataset.
3. **Week 3 (`week3_sentiment_and_ner.py`):** Integrated Sentiment Analysis (VADER lexicon vs. TF-IDF + Logistic Regression) and Named Entity Recognition (spaCy) pipeline for entity-linked opinion mining.
4. **Week 4 (`week4_language_trends_nmf.py`):** Diachronic language trend detection using Non-Negative Matrix Factorization (NMF) topic modeling and temporal keyword tracking.

## Setup & Execution
```bash
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/YuvaIntern-NLP-Data-Analytics.git](https://github.com/YOUR_USERNAME/YuvaIntern-NLP-Data-Analytics.git)
cd YuvaIntern-NLP-Data-Analytics

# Install required dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run any weekly task
python week1_eda_preprocessing.py
### 3. `requirements.txt` & `.gitignore`

**File: `requirements.txt`**
```text
numpy>=1.26.0
pandas>=2.1.0
scikit-learn>=1.4.0
nltk>=3.8.1
spacy>=3.7.2
matplotlib>=3.8.0
seaborn>=0.13.0
datasets>=2.18.0