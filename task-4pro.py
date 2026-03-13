# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("twitter_training.csv", header=None)

# Rename columns
df.columns = ["ID", "Topic", "Sentiment", "Tweet"]

# Display first rows
print(df.head())

# Dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Remove missing rows
df = df.dropna()

# -------------------------------
# Sentiment Distribution
# -------------------------------

sentiment_counts = df["Sentiment"].value_counts()

print(sentiment_counts)

# Bar Chart
plt.figure()
sns.countplot(x="Sentiment", data=df)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# -------------------------------
# Topic Distribution
# -------------------------------

plt.figure(figsize=(10,5))
df["Topic"].value_counts().head(10).plot(kind="bar")
plt.title("Top Topics in Dataset")
plt.xlabel("Topic")
plt.ylabel("Number of Tweets")
plt.show()

# -------------------------------
# WordCloud for Positive Tweets
# -------------------------------

positive_tweets = " ".join(df[df["Sentiment"]=="Positive"]["Tweet"])

wordcloud = WordCloud(width=800, height=400, background_color="white").generate(positive_tweets)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Most Common Words in Positive Tweets")
plt.show()

# -------------------------------
# WordCloud for Negative Tweets
# -------------------------------

negative_tweets = " ".join(df[df["Sentiment"]=="Negative"]["Tweet"])

wordcloud = WordCloud(width=800, height=400, background_color="black").generate(negative_tweets)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Most Common Words in Negative Tweets")
plt.show()