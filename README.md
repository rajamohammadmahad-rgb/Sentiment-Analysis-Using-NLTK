# Sentiment Analysis Using NLTK and Machine Learning

A Python-based sentiment analysis application that compares a lexicon-based approach (VADER) with a supervised Machine Learning model (Logistic Regression).

The application classifies user-provided text into three sentiment categories:
- Positive
- Negative
- Neutral

## Project Overview

This project explores how Natural Language Processing (NLP) can be used to identify sentiment in written reviews.

Using an Amazon reviews dataset, I developed and evaluated a Logistic Regression classification model and explored VADER sentiment analysis. I then integrated both approaches into a command-line application that allows users to enter text and compare the predictions.

## Technologies Used

- **Python** – Main programming language.
- **Scikit-learn** – Machine Learning model development and evaluation.
- **NLTK** – Natural Language Processing and VADER sentiment analysis.
- **TF-IDF** – Converting textual data into numerical features.
- **Joblib** – Saving and loading trained Machine Learning components.

## Methodology

### 1. Data Preparation

Amazon review ratings were converted into three sentiment categories:

| Star Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

### 2. VADER Sentiment Analysis

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a lexicon-based sentiment analysis tool provided by NLTK.

It uses predefined word associations and linguistic rules to calculate sentiment polarity.

The compound score determines the predicted sentiment:

- Compound score ≥ 0.05: Positive
- Compound score ≤ -0.05: Negative
- Otherwise: Neutral

### 3. Supervised Machine Learning

A Logistic Regression classifier was trained using TF-IDF (Term Frequency–Inverse Document Frequency) text vectorisation.

The model learns patterns from labelled reviews and uses these patterns to classify previously unseen text.

The dataset was divided into training and testing sets using a stratified 70/30 split.

### 4. Model Evaluation

The Logistic Regression model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Class-specific metrics were also examined to understand how effectively the model identifies positive, negative and neutral reviews.

## Command-Line Application

The final application integrates both sentiment analysis approaches.

Users can:
- Enter their own text for sentiment classification.
- Receive predictions from Logistic Regression and VADER.
- View the Logistic Regression model's prediction confidence.
- Compare predictions from both approaches.
- Continue submitting text without restarting the application.
- Handle empty inputs.

### Example Output

```text
Please provide your sentiment: I love your burgers

Model prediction: Positive
Model confidence: 89.58%
VADER prediction: Positive
VADER compound score: 0.6369

Both models agree: Positive
```

*Example output from an application test.*

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/rajamohammadmahad-rgb/Sentiment-Analysis-Using-NLTK.git
```

### 2. Navigate into the project

```bash
cd Sentiment-Analysis-Using-NLTK
```

### 3. Install dependencies

```bash
pip install scikit-learn==1.6.1 nltk joblib
```

The saved Scikit-learn model was created using version 1.6.1, so using a compatible version is important.

### 4. Download the VADER lexicon

Open Python and run:

```python
import nltk
nltk.download('vader_lexicon')
```

This only needs to be downloaded once.

### 5. Run the application

```bash
python sentiment_cli.py
```

The three saved model artefacts must remain in the same directory as the Python script.

## Project Files

| File | Purpose |
|---|---|
| `sentiment_cli.py` | Main command-line application |
| `sentiment_model.pkl` | Trained Logistic Regression model |
| `tfidf_vectorizer.pkl` | Saved TF-IDF vectorizer |
| `label_encoder.pkl` | Saved label encoder |
| `.gitignore` | Specifies files excluded from Git |

## Future Improvements

I intend to explore transformer-based NLP models, particularly **RoBERTa through Hugging Face Transformers**.

Unlike traditional lexicon-based approaches, transformer models can represent words in context, potentially improving the interpretation of complex language, mixed sentiment and sarcasm.

I would also like to investigate fine-tuning a transformer model on labelled review data and comparing its performance against the existing Logistic Regression and VADER approaches.

## Key Learning Outcomes

Through this project, I developed practical experience with:

- Natural Language Processing and sentiment analysis.
- Text vectorisation using TF-IDF.
- Supervised Machine Learning and classification.
- Comparing different approaches to sentiment analysis.
- Evaluating classification models.
- Saving and integrating trained models into a Python application.

---

**Developed as part of my internship with Syntecxhub.**

[GitHub Repository](https://github.com/rajamohammadmahad-rgb/Sentiment-Analysis-Using-NLTK)