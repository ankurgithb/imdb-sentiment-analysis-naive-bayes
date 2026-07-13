IMDB Sentiment Analysis using Naive Bayes

A machine learning project that classifies IMDB movie reviews as positive or negative using Natural Language Processing (NLP) and three different Naive Bayes classifiers.

Overview

This project demonstrates the complete workflow of text classification, including data preprocessing, feature extraction, model training, and performance evaluation. The models are trained on the IMDB movie review dataset and compared based on their prediction accuracy.

Features:-

* Text preprocessing
    * HTML tag removal
    * Lowercase conversion
    * Special character removal
    * Stopword removal
    * Stemming using Porter Stemmer
    * Extra whitespace removal
* Feature extraction using CountVectorizer
* Train-test split for model evaluation
* Comparison of three Naive Bayes algorithms:
    * Gaussian Naive Bayes
    * Multinomial Naive Bayes
    * Bernoulli Naive Bayes
* Accuracy evaluation for each model

Technologies Used

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn

Project Structure

.
├── main.py
├── IMDB Dataset.csv
├── requirements.txt
└── README.md

Installation

1. Clone the repository.

git clone https://github.com/ankurgithb/imdb-sentiment-analysis-naive-bayes.git

2. Move into the project directory.

cd imdb-sentiment-analysis-naive-bayes

3. Install the required packages.

pip install -r requirements.txt

4. Run the project.

python main.py

Results

Model	Accuracy
Gaussian Naive Bayes	71.41%
Multinomial Naive Bayes	84.91%
Bernoulli Naive Bayes	85.34%

What I Learned

* Text preprocessing techniques for NLP
* Feature extraction using CountVectorizer
* Working with NLTK for stopword removal and stemming
* Training and comparing multiple Naive Bayes classifiers
* Evaluating classification models using accuracy

