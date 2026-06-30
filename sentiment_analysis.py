# ==========================
# Import Required Libraries
# ==========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
from collections import Counter
# ==========================
# Load the Dataset
# ==========================

df = pd.read_csv("dataset/reviews_cleaned.csv")

# ==========================
# Display Basic Information
# ==========================

print("=" * 60)
print("First 5 Rows")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("Dataset Shape")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("Column Names")
print("=" * 60)
print(df.columns)

print("\n" + "=" * 60)
print("Dataset Information")
print("=" * 60)
print(df.info())

print("\n" + "=" * 60)
print("Missing Values")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("Duplicate Rows")
print("=" * 60)
print(df.duplicated().sum())

print("\n" + "=" * 60)
print("Statistical Summary")
print("=" * 60)
print(df.describe(include="all"))
# ==========================
# Data Cleaning
# ==========================

print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Remove rows with missing review text
df.dropna(subset=['review_text'], inplace=True)

# Reset index
df.reset_index(drop=True, inplace=True)

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Rows After Cleaning:")
print(df.duplicated().sum())
# ==========================
# Text Preprocessing
# ==========================

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Tokenize
    words = text.split()

    # Remove stopwords and lemmatize
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

df["clean_review"] = df["review_text"].apply(clean_text)

print("\nCleaned Reviews")
print(df[["review_text", "clean_review"]].head())
# ==========================
# Sentiment Analysis using VADER
# ==========================

sia = SentimentIntensityAnalyzer()

def get_sentiment(text):

    score = sia.polarity_scores(text)

    compound = score['compound']

    if compound >= 0.05:
        return "Positive"

    elif compound <= -0.05:
        return "Negative"

    else:
        return "Neutral"

# Create a new sentiment column
df["predicted_sentiment"] = df["clean_review"].apply(get_sentiment)

print("\nPredicted Sentiments")
print(df[["clean_review", "predicted_sentiment"]].head())
# ==========================
# Sentiment Distribution
# ==========================

print("\nSentiment Counts")
print(df["predicted_sentiment"].value_counts())

print("\nSentiment Percentage")
print(round(df["predicted_sentiment"].value_counts(normalize=True) * 100, 2))
# ==========================
# Sentiment Distribution Chart
# ==========================

plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x="predicted_sentiment",
    order=["Positive","Neutral","Negative"]
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.show()
# ==========================
# Rating Distribution
# ==========================

plt.figure(figsize=(8,5))

sns.countplot(data=df, x="rating")

plt.title("Rating Distribution")
plt.xlabel("Ratings")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.show()
# ==========================
# Word Cloud
# ==========================

text = " ".join(df["clean_review"])

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(text)

plt.figure(figsize=(15,6))

plt.imshow(wordcloud, interpolation="bilinear")

plt.axis("off")

plt.title("Most Frequent Words")

plt.show()
# ==========================
# Top 20 Frequent Words
# ==========================

all_words = " ".join(df["clean_review"]).split()

word_counts = Counter(all_words)

top_words = word_counts.most_common(20)

top_df = pd.DataFrame(top_words, columns=["Word","Frequency"])

print(top_df)
plt.figure(figsize=(12,6))

sns.barplot(data=top_df, x="Frequency", y="Word")

plt.title("Top 20 Most Frequent Words")

plt.tight_layout()

plt.show()
# ==========================
# Actual vs Predicted
# ==========================

comparison = pd.crosstab(
    df["sentiment"],
    df["predicted_sentiment"]
)

print(comparison)
# ==========================
# Save Results
# ==========================

df.to_csv("outputs/sentiment_analysis_results.csv", index=False)

print("\nResults saved successfully!")