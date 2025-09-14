# Sentiment Analysis of Customer Reviews using Python and NLP

## Project Overview
This project demonstrates **Sentiment Analysis** on movie reviews using **Python** and **Natural Language Processing (NLP)** techniques.  
The main goal is to classify reviews as **Positive** or **Negative** based on textual data. The analysis includes data preprocessing, feature extraction, model training, evaluation, and prediction on custom reviews.

- **Project Type:** Text Analytics / Machine Learning  
- **Dataset Used:** IMDB Movie Reviews (`IMDB Dataset.csv`)  
- **Purpose:** Understand customer sentiment through text and implement NLP techniques.  
- **Outcome:** A trained model that can predict the sentiment of any review input.

---

## Dataset
- The dataset contains **50,000 IMDB movie reviews** labeled as **positive** or **negative**.  
- Columns:
  - `review` → text of the movie review  
  - `sentiment` → target label (positive/negative)  
- **Source:** [Kaggle - IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

> **Note:** Even though the project is titled "Customer Reviews", using IMDB movie reviews is suitable because both datasets involve sentiment analysis of textual feedback.

---

## Project Steps

### 1. Libraries Imported
- **Python Libraries:** pandas, numpy, matplotlib, seaborn  
- **NLP & ML:** scikit-learn (Logistic Regression, MultinomialNB), NLTK, WordCloud  
- **Utilities:** re (regular expressions), pickle (to save trained models)

### 2. Data Loading & Inspection
- Dataset loaded using `pandas.read_csv()`
- Basic info and missing value check performed.

### 3. Advanced Text Preprocessing
- **HTML tags removed** (`<br>` etc.)  
- **Special characters and numbers removed**  
- **Text lowercased**  
- **Stopwords removed** (using NLTK)  
- **Lemmatization applied** to reduce words to root form  

```python
df['review_clean'] = df['review'].apply(preprocess_advanced)
4. Visualizations
Sentiment Distribution: Bar chart & Pie chart

Word Clouds: Top words in positive and negative reviews

Frequent Words: Bar plots showing top 20 words for positive and negative reviews

5. Train-Test Split
Data split into 80% training and 20% testing for model evaluation.

6. TF-IDF Vectorization
TF-IDF vectorization with unigrams and bigrams

Converts text into numerical features suitable for ML models.

7. Model Training
Logistic Regression and Multinomial Naive Bayes trained on TF-IDF features.

8. Custom Review Predictions
Example reviews tested to predict positive/negative sentiment.

python
Copy code
sample_reviews = [
    "The movie was absolutely amazing, I loved the acting and the storyline!",
    "I did not enjoy this movie at all. The plot was boring and predictable."
]
9. Model Evaluation
Confusion matrix, classification report for model accuracy.

Distribution of predicted sentiments visualized.

10. Save Model & TF-IDF Vectorizer
Trained models and TF-IDF vectorizer saved using pickle for future predictions.

python
Copy code
pickle.dump(lr_model, open("sentiment_model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf_vectorizer.pkl", "wb"))
How to Use
Clone this repository.

Place the dataset IMDB Dataset.csv in the project folder.

Open the Jupyter Notebook.

Run all steps sequentially.

Add your own reviews in the sample_reviews list to test the model's prediction.

Technologies Used
Python

Pandas, NumPy

Matplotlib, Seaborn

Scikit-learn: Logistic Regression, MultinomialNB

NLTK: Stopwords removal, Lemmatization

WordCloud: Visual representation of frequent words

Pickle: Save and load trained models

Key Outcomes
A functional Sentiment Analysis model trained on IMDB reviews.

Visualization insights (Word Clouds, Sentiment distribution).

Predict sentiment for custom reviews using saved model.

The project demonstrates NLP preprocessing, feature extraction, model training, evaluation, and deployment in a simplified manner.