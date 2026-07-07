import numpy as np 
import pandas as pd 
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("IMDB Dataset.csv")

# print(df.head(3))
# print(df.shape)
# print(df.info)
# df = df.sample(10000)
# print(df.shape)

df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0}).astype(np.int64)
# print(df.head())

import re #cleaning HTML tags
clean = re.compile('<.*?>')
re.sub(clean, '', df.iloc[2].review)

def cleanhtml(text):
    clen = re.compile('<.*?>')
    return re.sub(clen, '', text)
df['review'] = df['review'].apply(cleanhtml)

def convertlower(text):
    return text.lower()
df['review'] = df['review'].apply(convertlower)

def removespecialchar(text):
    x = ''

    for i in text:
        if i.isalnum() or i.isspace():
            x += i
        else:
            x += ' '
    return x

df['review'] = df['review'].apply(removespecialchar)

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def removestopwords(text):
    x = []
    for i in text.split():
        if i not in stop_words:
            x.append(i)
    return " ".join(x)

df['review'] = df['review'].apply(removestopwords)

# print(df.head())

from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()

def stemwords(text):
    y = []
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

df['review'] = df['review'].apply(stemwords)

def joinwords(text):
    return " ".join(text.split())

df['review'] = df['review'].apply(joinwords)

#data cleaning done

cv = CountVectorizer(max_features=5000)
X = cv.fit_transform(df['review']).toarray()
y = df.iloc[:, -1].values

print(df['sentiment'].dtype)
print(df['sentiment'].unique())
print(y.dtype)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=11)

clf1 = GaussianNB()
clf1.fit(X_train, y_train)

clf2 = MultinomialNB()
clf2.fit(X_train, y_train)

clf3 = BernoulliNB()
clf3.fit(X_train, y_train)

y_pred1 = clf1.predict(X_test)
y_pred2 = clf2.predict(X_test)
y_pred3 = clf3.predict(X_test)

print("Accuracy of Gaussian NB:", accuracy_score(y_test, y_pred1))
print("Accuracy of Multinomial NB:", accuracy_score(y_test, y_pred2))
print("Accuracy of Bernoulli NB:", accuracy_score(y_test, y_pred3))








