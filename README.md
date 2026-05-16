# Part 3: NLP and Sequence Modeling Mini Project

## Overview

This project builds an NLP pipeline to classify customer support messages into three sentiment categories: `positive`, `neutral`, and `negative`. It compares traditional text vectorization approaches with a deep learning sequence model (LSTM).

**Dataset Source:** [Masai Module 5 Assignment — Google Drive Folder](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)

---

## Problem Statement

Given a customer support message, classify its sentiment as **positive**, **neutral**, or **negative**. This is a **text classification** problem — a supervised NLP task where the input is raw text and the output is one of three discrete labels.

---

## Dataset

| Property          | Value                                      |
|-------------------|--------------------------------------------|
| File              | `customer_support_text_classification.csv` |
| Total records     | 1500                                       |
| Input column      | `customer_message`                         |
| Target column     | `sentiment_label`                          |
| Classes           | positive (479), neutral (524), negative (497) |
| Missing values    | None                                       |

The dataset is nearly balanced across classes — no special handling needed.

---

## Project Structure

```
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── dataset_exploration.png
    ├── baseline_confusion_matrix.png
    ├── lstm_training_curves.png
    ├── lstm_confusion_matrix.png
    ├── model_evaluation.csv
    └── sample_predictions.txt
```

> **Note:** `customer_support_text_classification.csv` is not included. Download from the dataset source link above.

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

---

## Approach

### Text Preprocessing
1. Lowercasing
2. Removing ticket numbers and digits
3. Removing punctuation and special characters
4. Tokenization (splitting into words)
5. Stopword removal

### Text Vectorization

**Why convert text to vectors?**  
ML models cannot process raw strings — they require numerical input. Vectorization encodes the statistical and semantic properties of text into numbers.

| Method        | Description                                                                 |
|---------------|-----------------------------------------------------------------------------|
| Bag of Words  | Counts word occurrences. Simple but ignores word order and word importance  |
| TF-IDF        | Weights words by frequency in a document vs. rarity across all documents   |
| Tokenizer sequences | Maps each word to an integer index for use in embedding layers       |

### Models

**Baseline Models:**
- Naive Bayes + Bag of Words
- Logistic Regression + TF-IDF (with bigrams)

**Sequence Model:**
```
Input sequence (max length 50)
  → Embedding(5000 vocab, 64-dim)
  → LSTM(64 units)
  → Dropout(0.4)
  → Dense(32, ReLU)
  → Dense(3, Softmax)

Loss: Categorical Cross-Entropy
Optimizer: Adam
```

---

## Results Summary

| Model                        | Test Accuracy |
|------------------------------|---------------|
| Naive Bayes + BoW            | 1.0000        |
| Logistic Regression + TF-IDF | 1.0000        |
| LSTM                         | 0.3500        |



---

## Task 6: Attention and Transformer Reflection

### Why do RNNs struggle with long-term dependencies?
RNNs process tokens sequentially and pass information through a hidden state. Over long sequences, gradients shrink exponentially during backpropagation (**vanishing gradient problem**), making it hard to learn connections between distant words.

### How do LSTMs help with memory?
LSTMs introduce **gates** (input, forget, output) and a **cell state** — a dedicated memory lane. The forget gate decides what to discard, the input gate decides what to store, and the output gate controls what gets passed forward. This allows LSTMs to selectively preserve information across long sequences.

### What does Attention solve?
Even LSTMs compress the full input into a single vector — a bottleneck for long sequences. **Attention** lets the decoder look back at all encoder states and selectively focus on the most relevant tokens at each step. This removes the information bottleneck entirely.

### Why are Transformers important in modern NLP and Generative AI?
Transformers replace recurrence with **self-attention**, where every token attends to every other token in parallel. This makes them:
- **Faster to train** (parallelizable, no sequential bottleneck)
- **Better at long-range dependencies** (direct token-to-token attention)
- **Highly scalable** (performance improves consistently with more data and parameters)

Transformers are the foundation of all modern LLMs — BERT, GPT, T5 — and underpin systems like ChatGPT, making them central to the Generative AI era.

---

## Requirements

See `requirements.txt`.
