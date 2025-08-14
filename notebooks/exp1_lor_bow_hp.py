import mlflow
import dagshub
import pandas as pd
import numpy as np
import re
import string
import mlflow.sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk


# Dagshub section 
dagshub.init(repo_owner='parthgiht', repo_name='MLOPs-mini-project', mlflow=True)
mlflow.set_tracking_uri('https://dagshub.com/parthgiht/MLOPs-mini-project.mlflow')

# Load data section 
df = pd.read_csv('https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv').drop(columns = ['tweet_id'])

# Define text preprocessing function section
def lemmatization(text):
    """Lemmatization the text"""
    lemmatizer = WordNetLemmatizer()
    text = text.split()
    text = [lemmatizer.lemmatize(word) for word in text]
    return " ".join(text)

def remove_stop_words(text):
    """Remove stop words from the text"""
    stop_words = set(stopwords.words('english'))
    text = [word for word in str(text).split() if word not in stop_words]
    return " ".join(text)

def remove_numbers(text):
    """Remove numbers from the text"""
    text = ''.join([char for char in text if not char.isdigit()])
    return text

def lower_case(text):
    """Convert text to lower case"""
    text = text.split()
    text = [word.lower() for word in text]
    return " ".join(text)

def removing_punctuations(text):
    """Remove punctuations from the text"""
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    text = text.replace(';',"")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def removing_urls(text):
    """Remove URLs from the text"""
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)

def normalize_text(df):
    """Normalize the text data"""
    try:
        df['content'] = df['content'].apply(lower_case)
        df['content'] = df['content'].apply(remove_stop_words)
        df['content'] = df['content'].apply(remove_numbers)
        df['content'] = df['content'].apply(removing_punctuations)
        df['content'] = df['content'].apply(removing_urls)
        df['content'] = df['content'].apply(lemmatization)
        return df
    except Exception as e:
        print(f"Error during text normalization: {e}")
        raise

# Normalize the text data section 
df = normalize_text(df)

x = df['sentiment'].isin(['happiness','sadness'])
df  = df[x]

df['sentiment'] = df['sentiment'].replace({'sadness' : 0, 'happiness' : 1})

# Set the experiment name 
mlflow.set_experiment("Logistic Regression Hyperparameter Tuning")

# Define the feature extraction methods 
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['content'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

# Define the hyperparameter grid for logistic regression 
param_grid = {
    'C' : [0.1, 1, 10],
    'penalty' : ['l1', 'l2'],
    'solver' : ['liblinear']
}

# Start the parent run for the hyperparameter tuning
with mlflow.start_run():

    grid_search = GridSearchCV(LogisticRegression(), param_grid, cv = 5, scoring = 'f1', n_jobs = -1)
    grid_search.fit(X_train, y_train)

    for params, mean_score, std_score in zip(grid_search.cv_results_['params'], grid_search.cv_results_['mean_test_score'], grid_search.cv_results_['std_test_score']):
        with mlflow.start_run(run_name = f"LR with params : {params}", nested = True):
            model = LogisticRegression(**params)
            model.fit(X_train, y_train)

            # Model evaluation 
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            # Log parameters and metrics 
            mlflow.log_params(params)
            mlflow.log_metric("mean_cv_score", mean_score)
            mlflow.log_metric("std_cv_score", std_score)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)

            # print the result for verification
            print(f"Mean CV score: {mean_score}, Std CV score: {std_score}")
            print(f"Accuracy: {accuracy}")
            print(f"Precision: {precision}")
            print(f"Recall: {recall}")
            print(f"F1: {f1}")

    # Best params (now outside the loop)
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    mlflow.log_params({"best_" + k: v for k, v in best_params.items()})
    mlflow.log_metric("best_cv_score", best_score)

    print(f"Best params: {best_params}")
    print(f"Best score: {best_score}")

    # Use the refitted best estimator for final evaluation and logging
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    mlflow.log_metric("best_accuracy", accuracy)
    mlflow.log_metric("best_precision", precision)
    mlflow.log_metric("best_recall", recall)
    mlflow.log_metric("best_f1_score", f1)

    # Log best model manually to avoid the unsupported endpoint
    import tempfile
    import shutil
    temp_dir = tempfile.mkdtemp()
    try:
        mlflow.sklearn.save_model(best_model, temp_dir)
        mlflow.log_artifacts(temp_dir, "model")
    finally:
        shutil.rmtree(temp_dir)

    # Save and log the notebook (once)
    mlflow.log_artifact(__file__)