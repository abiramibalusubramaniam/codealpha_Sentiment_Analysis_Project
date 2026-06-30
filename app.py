import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # Required so Flask can generate charts without a display
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud

# nltk.download('vader_lexicon')
# nltk.download('stopwords')
# nltk.download('wordnet')

app = Flask(__name__)
sia = SentimentIntensityAnalyzer()

DATA_FILE = "data/history.csv"
DATASET_FILE = "dataset/reviews_cleaned.csv"
CHARTS_DIR = "static/charts"

os.makedirs("data", exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

if not os.path.exists(DATA_FILE):
    pd.DataFrame(columns=["text", "sentiment"]).to_csv(DATA_FILE, index=False)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def get_sentiment(text):
    score = sia.polarity_scores(text)["compound"]

    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def save_data(text, sentiment):
    df = pd.read_csv(DATA_FILE)
    df = pd.concat([df, pd.DataFrame([[text, sentiment]], columns=["text", "sentiment"])])
    df.to_csv(DATA_FILE, index=False)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(words)


def generate_dashboard_charts():
    """
    Runs the full sentiment_analysis.py pipeline on the dataset and saves
    each chart as a PNG inside static/charts so it can be shown on the website.
    Returns a dict describing which charts were generated, plus summary stats.
    """
    if not os.path.exists(DATASET_FILE):
        return {"error": f"Dataset not found at {DATASET_FILE}"}

    df = pd.read_csv(DATASET_FILE)
    df.drop_duplicates(inplace=True)
    df.dropna(subset=["review_text"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["clean_review"] = df["review_text"].apply(clean_text)
    df["predicted_sentiment"] = df["clean_review"].apply(get_sentiment)

    sns.set_theme(style="darkgrid")
    gold = "#D4AF37"

    # --- Sentiment Distribution ---
    plt.figure(figsize=(8, 5))
    sns.countplot(
        data=df,
        x="predicted_sentiment",
        order=["Positive", "Neutral", "Negative"],
        color=gold,
    )
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/sentiment_distribution.png", dpi=120)
    plt.close()

    # --- Rating Distribution ---
    if "rating" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=df, x="rating", color=gold)
        plt.title("Rating Distribution")
        plt.xlabel("Ratings")
        plt.ylabel("Number of Reviews")
        plt.tight_layout()
        plt.savefig(f"{CHARTS_DIR}/rating_distribution.png", dpi=120)
        plt.close()

    # --- Word Cloud ---
    text_blob = " ".join(df["clean_review"])
    wordcloud = WordCloud(
        width=1000, height=500, background_color="white", colormap="YlOrBr"
    ).generate(text_blob)
    plt.figure(figsize=(15, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Most Frequent Words")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/wordcloud.png", dpi=120)
    plt.close()

    # --- Top 20 Frequent Words ---
    all_words = " ".join(df["clean_review"]).split()
    word_counts = Counter(all_words)
    top_words = word_counts.most_common(20)
    top_df = pd.DataFrame(top_words, columns=["Word", "Frequency"])

    plt.figure(figsize=(12, 6))
    sns.barplot(data=top_df, x="Frequency", y="Word", color=gold)
    plt.title("Top 20 Most Frequent Words")
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/top_words.png", dpi=120)
    plt.close()

    # --- Actual vs Predicted (only if a ground-truth "sentiment" column exists) ---
    comparison_table = None
    if "sentiment" in df.columns:
        comparison = pd.crosstab(df["sentiment"], df["predicted_sentiment"])
        comparison_table = comparison.to_html(classes="comparison-table", border=0)

        plt.figure(figsize=(7, 5))
        sns.heatmap(comparison, annot=True, fmt="d", cmap="YlOrBr")
        plt.title("Actual vs Predicted Sentiment")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"{CHARTS_DIR}/actual_vs_predicted.png", dpi=120)
        plt.close()

    sentiment_counts = df["predicted_sentiment"].value_counts()
    sentiment_percentages = round(df["predicted_sentiment"].value_counts(normalize=True) * 100, 1)

    return {
        "total_reviews": len(df),
        "has_rating": "rating" in df.columns,
        "has_comparison": comparison_table is not None,
        "comparison_table": comparison_table,
        "sentiment_counts": sentiment_counts.to_dict(),
        "sentiment_percentages": sentiment_percentages.to_dict(),
    }


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    text = ""

    if request.method == "POST":
        text = request.form["text"]
        result = get_sentiment(text)
        save_data(text, result)

    df = pd.read_csv(DATA_FILE)
    counts = df["sentiment"].value_counts().to_dict()

    return render_template(
        "index.html",
        result=result,
        text=text,
        counts=counts,
        history=df.tail(5).to_dict(orient="records"),
    )


@app.route("/dashboard")
def dashboard():
    summary = generate_dashboard_charts()
    return render_template("dashboard.html", summary=summary)


if __name__ == "__main__":
    app.run(debug=True)