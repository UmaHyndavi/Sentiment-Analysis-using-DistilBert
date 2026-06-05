# Tweet Sentiment Classification using DistilBERT & Logistic Regression Baseline

This repository contains a full pipeline to process text data from a social media dataset which is downloaded from kaggle and classify statements into three primary buckets: **Positive**, **Negative**, or **Neutral**. 

To measure performance objectively, the project evaluates two distinct methodologies: a traditional Machine Learning baseline and a fine-tuned Deep Learning transformer.

---

## Workflow & Methodologies

### 1. Data Consolidation & Mapping
The initial dataset contains highly specific emotion tags (e.g., *Anger, Serenity, Frustration*). To create a robust multi-class classifier, these fine-grained emotions are cleaned, stripped of trailing whitespaces, and grouped into three distinct numeric targets:
* **0**: Negative
* **1**: Neutral
* **2**: Positive

### 2. Traditional Baseline Model (TF-IDF + Logistic Regression)
Before running the deep learning model, a traditional machine learning pipeline is built as a baseline. This approach looks at words as independent statistical frequencies rather than contextual grammar.

* **TF-IDF Vectorization (Term Frequency-Inverse Document Frequency):** This numerical extraction technique converts raw text strings into a mathematical matrix. It measures how often a word appears in a specific tweet (Term Frequency) balanced against how common that word is across the entire dataset (Inverse Document Frequency). This downweights words like "the" or "is" while highlighting descriptive sentiment words like "terrible" or "amazing".
* **Logistic Regression:** A lightweight classification algorithm trained on top of the generated TF-IDF matrices. It serves as a fast, highly interpretable benchmark to measure how well a basic statistical model performs before applying deep learning.

### 3. Advanced Transformer Model (DistilBERT)
To catch deep contextual nuances, sarcasm, and sentence structure that TF-IDF ignores, we fine-tune **`distilbert-base-uncased`**.
* The original massive pre-trained language head is swapped with a fresh, untrained 3-class linear classification head.
* The model parameters are pushed onto hardware acceleration layers (`cuda` or `cpu`) for optimized matrix calculations.
* **Training Engine:** Runs using the `AdamW` optimizer at a fine-tuning learning rate of `2e-5` with regularized `weight_decay=0.01` to enforce model generalization.

---


