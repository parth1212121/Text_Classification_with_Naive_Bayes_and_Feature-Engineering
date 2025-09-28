import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from naive_bayes import NaiveBayes  
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from nltk import pos_tag
from nltk.tokenize import word_tokenize


nltk.download("stopwords")


stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

nltk.download('averaged_perceptron_tagger')
nltk.download('punkt')


def tokenize_text(text, lowercase=True):
    if lowercase:
        text = text.lower()
    return text.split()

def preprocess_text(df, text_col="Description", remove_stopwords=False, apply_stemming=False):

    processed_text = []
    
    for text in df[text_col].astype(str):
        words = tokenize_text(text, lowercase=False)

        if remove_stopwords:
            words = [word for word in words if word not in stop_words]

        if apply_stemming:
            words = [stemmer.stem(word) for word in words]

        processed_text.append(words)

    df["Tokenized Text"] = processed_text
    return df


def generate_ngrams(words, n=2):
    """ Generate n-grams (bigrams, trigrams, etc.) from a list of words. """
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def generate_pos_ngrams(words, n=2):
    """ Generate n-grams of POS tags instead of words. """
    pos_tags = [tag for word, tag in pos_tag(words)]  # Get POS tags
    return [" ".join(pos_tags[i:i + n]) for i in range(len(pos_tags) - n + 1)]  # Generate POS n-grams

def add_features(words, unigram=True, bigram=True, trigram=False, quadgram=False, pos=False):
    """
    Generates unigrams, bigrams, trigrams, and optionally applies stemming and POS n-grams.
    """
    final_words = []

    if unigram:
        final_words += words

    if bigram:
        final_words += generate_ngrams(words, 2)

    if trigram:
        final_words += generate_ngrams(words, 3)

    if quadgram:
        final_words += generate_ngrams(words, 4)

    if pos:
        final_words += generate_pos_ngrams(words, 1)

    return final_words


def preprocess_text_with_bigrams(df, text_col="Description", remove_stopwords=False, apply_stemming=False, unigram=True, bigram=True, trigram = False, quadgram=False,pos=False):

    df = preprocess_text(df, text_col=text_col, remove_stopwords=remove_stopwords, apply_stemming=apply_stemming)  # Apply unigram preprocessing first

    df["Tokenized Text"] = df["Tokenized Text"].apply(
        lambda words: add_features(words,unigram,bigram,trigram,quadgram,pos)
    )

    return df



def preprocess_combined_text(df, title_settings, desc_settings, text_col="Description"):

    df = preprocess_text_with_bigrams(df, "Title", **title_settings)
    df["Tokenized Title"] = df["Tokenized Text"]  # Store separately

    df = preprocess_text_with_bigrams(df, "Description", **desc_settings)
    df["Tokenized Description"] = df["Tokenized Text"]

    df["Tokenized Text"] = df["Tokenized Title"] + df["Tokenized Description"]
    return df



def preprocess_separate_texts(df, title_settings, desc_settings, text_col="Description"):

    df = preprocess_text_with_bigrams(df, "Title", **title_settings)
    df["Tokenized Title"] = df["Tokenized Text"]  # Store separately

    df = preprocess_text_with_bigrams(df, "Description", **desc_settings)
    df["Tokenized Description"] = df["Tokenized Text"]

    return df


class NaiveBayesSeparateMLE:
    """
    Naïve Bayes Classifier that learns separate parameters for Title and Description.
    Uses log-probabilities instead of simple voting.
    """

    def __init__(self):
        self.nb_title = NaiveBayes()
        self.nb_desc = NaiveBayes()
        self.title_settings = None
        self.desc_settings = None


    def fit(self, df, title_settings, desc_settings):

        self.title_settings = title_settings
        self.desc_settings = desc_settings
        df = preprocess_separate_texts(df, title_settings, desc_settings)
        self.nb_title.fit(df, smoothing=1.0, class_col="Class Index", text_col="Tokenized Title")
        self.nb_desc.fit(df, smoothing=1.0, class_col="Class Index", text_col="Tokenized Description")

    def predict(self, df):
 
        df = preprocess_separate_texts(df, self.title_settings, self.desc_settings)

        df["Predicted"] = np.nan  # Initialize the column

        for index, row in df.iterrows():
            max_log_prob = -np.inf
            best_class = None

            for poss_class in self.nb_title.freq_class:
                
                log_prob = np.log(self.nb_title.class_phi[poss_class])

                
                for word in row["Tokenized Title"]:
                    if word in self.nb_title.word_class_param[poss_class]:
                        log_prob += np.log(self.nb_title.word_class_param[poss_class][word])
                    else:
                        log_prob += np.log((self.nb_title.lap_smooth) /
                                           (self.nb_title.class_doc_sz[poss_class] + (self.nb_title.lap_smooth * self.nb_title.vocab_size)))

                for word in row["Tokenized Description"]:
                    if word in self.nb_desc.word_class_param[poss_class]:
                        log_prob += np.log(self.nb_desc.word_class_param[poss_class][word])
                    else:
                        log_prob += np.log((self.nb_desc.lap_smooth) /
                                           (self.nb_desc.class_doc_sz[poss_class] + (self.nb_desc.lap_smooth * self.nb_desc.vocab_size)))

                if log_prob > max_log_prob:
                    max_log_prob = log_prob
                    best_class = poss_class

            df.at[index, "Predicted"] = best_class

        return df





def evaluate_model(predictions, true_labels):

    return {
        "Accuracy": accuracy_score(true_labels, predictions),
        "Precision": precision_score(true_labels, predictions, average="weighted"),
        "Recall": recall_score(true_labels, predictions, average="weighted"),
        "F1-score": f1_score(true_labels, predictions, average="weighted"),
    }

def run_naive_bayes(preprocessing_function, mode, text_col="Description"):

    train_df = pd.read_csv("../data/Q1/train.csv")
    test_df = pd.read_csv("../data/Q1/test.csv")

    train_df = preprocessing_function(train_df, text_col=text_col)
    test_df = preprocessing_function(test_df, text_col=text_col)

    nb = NaiveBayes()
    nb.fit(train_df, smoothing=1.0, class_col="Class Index", text_col="Tokenized Text")

    train_predictions = nb.predict(train_df, text_col="Tokenized Text", predicted_col="Predicted")["Predicted"]
    test_predictions = nb.predict(test_df, text_col="Tokenized Text", predicted_col="Predicted")["Predicted"]

    train_metrics = evaluate_model(train_predictions, train_df["Class Index"])
    test_metrics = evaluate_model(test_predictions, test_df["Class Index"])

    print(f"\nPerformance Metrics - {mode} ({text_col})")
    print(f"Training Accuracy: {train_metrics['Accuracy']:.4f}")
    print(f"Testing Accuracy: {test_metrics['Accuracy']:.4f}")
    print(f"Precision: {test_metrics['Precision']:.4f}")
    print(f"Recall: {test_metrics['Recall']:.4f}")
    print(f"F1-score: {test_metrics['F1-score']:.4f}")

    return {
        "Mode": mode,
        "Feature Used": text_col,
        "Train Accuracy": train_metrics["Accuracy"],
        "Test Accuracy": test_metrics["Accuracy"],
        "Precision": test_metrics["Precision"],
        "Recall": test_metrics["Recall"],
        "F1-score": test_metrics["F1-score"],
    }

def compare_all_models(text_col="Description"):

    configurations = [
        ("Unigram Only", False, False, True, False),
        ("Unigram + Stopwords Removed", True, False, True, False),
        ("Unigram + Stemming", False, True, True, False),
        ("Unigram + Stopwords + Stemming", True, True, True, False),
        ("Bigram Only", False, False, False, True),
        ("Bigram + Stopwords Removed", True, False, False, True),
        ("Bigram + Stemming", False, True, False, True),
        ("Bigram + Stopwords + Stemming", True, True, False, True),
        ("Unigram + Bigram", False, False, True, True),
        ("Unigram + Bigram + Stopwords Removed", True, False, True, True),
        ("Unigram + Bigram + Stemming", False, True, True, True),
        ("Unigram + Bigram + Stopwords + Stemming", True, True, True, True),
    ]

    results = []
    for mode, remove_stopwords, apply_stemming, unigram, bigram in configurations:
        preprocessing_function = lambda df, text_col=text_col: preprocess_text_with_bigrams(df, text_col, remove_stopwords, apply_stemming, unigram, bigram)
        result = run_naive_bayes(preprocessing_function, mode, text_col)
        results.append(result)

    results_df = pd.DataFrame(results)
    print(f"\nComparison of All Models Using {text_col}:\n")
    print(results_df)

    return results_df

def evaluate_best_model(text_col="Description"):

    results = compare_all_models(text_col)

    print("\nFinal Comparison:")
    print("Best Model:", results.loc[results["F1-score"].idxmax()])



def evaluate_best_model_combined():

    print("\nEvaluating Combined Title + Description Model...\n")

    # **Modify these settings based on the best results from previous experiments**
    best_title_settings = {
        "remove_stopwords": True,
        "apply_stemming": True,
        "unigram": True,
        "bigram": True,
    }

    best_desc_settings = {
        "remove_stopwords": True,
        "apply_stemming": False,
        "unigram": True,
        "bigram": True,
    }

    text_col="Description"

    preprocessing_function = lambda df, text_col=text_col: preprocess_combined_text(df, best_title_settings, best_desc_settings, text_col="Description")
    result = run_naive_bayes(preprocessing_function, "Combined Title + Description", text_col="Tokenized Text")

    print("\nFinal Results:")
    print("Best Combined Model:", result)




def evaluate_best_model_separate_mle():

    print("\nEvaluating Separate Title + Description Model with MLE & Bigrams...\n")

    # **Use best settings identified in previous experiments**
    title_settings = {"remove_stopwords": True, "apply_stemming": True, "unigram": True, "bigram": True}
    desc_settings = {"remove_stopwords": True, "apply_stemming": False, "unigram": True, "bigram": True}

    train_df = pd.read_csv("../data/Q1/train.csv")
    test_df = pd.read_csv("../data/Q1/test.csv")

    nb_sep_mle = NaiveBayesSeparateMLE()
    nb_sep_mle.fit(train_df, title_settings, desc_settings)

    train_preds = nb_sep_mle.predict(train_df)["Predicted"]
    test_preds = nb_sep_mle.predict(test_df)["Predicted"]

    train_metrics = evaluate_model(train_preds, train_df["Class Index"])
    test_metrics = evaluate_model(test_preds, test_df["Class Index"])

    print("\nPerformance Metrics - Separate Title & Description Model (MLE & Bigrams)")
    print(f"Training Accuracy: {train_metrics['Accuracy']:.4f}")
    print(f"Testing Accuracy: {test_metrics['Accuracy']:.4f}")
    print(f"Precision: {test_metrics['Precision']:.4f}")
    print(f"Recall: {test_metrics['Recall']:.4f}")
    print(f"F1-score: {test_metrics['F1-score']:.4f}")

    print("\nFinal Results:")
    print("Best Separate Model (MLE & Bigrams):", test_metrics)


def generate_word_clouds(df, mode, class_col="Class Index", text_col="Tokenized Text"):

    class_labels = df[class_col].unique()  # Get unique class labels

    for class_label in class_labels:
        words = [word for text in df.loc[df[class_col] == class_label, text_col] if isinstance(text, list) for word in text]
        word_freq = Counter(words)

        # Generate and display word cloud
        wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate_from_frequencies(word_freq)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Word Cloud (Title) for Class {class_label}, ({mode})")
        if(mode=="Original Preprocessing"):
            plt.savefig(f"./Word_Cloud_Title_for_Class_{class_label}_({mode})_Q1")
        else:
            plt.savefig(f"./Word_Cloud_Title_for_Class_{class_label}_({mode})_Q2")
        plt.show()


def random_baseline_accuracy(df, class_col="Class Index"):

    num_classes = df[class_col].nunique()
    random_preds = np.random.randint(1, num_classes + 1, size=len(df))  # Assuming classes are 1-indexed

    accuracy = accuracy_score(df[class_col], random_preds)
    return accuracy


# def most_frequent_class_baseline_accuracy(df, class_col="Class Index"):
#     """
#     Computes accuracy if we simply predict every sample as the most frequent class.
#     """
#     most_frequent_class = df[class_col].mode()[0]  # Find the most common class
#     constant_preds = np.full(len(df), most_frequent_class)  # Predict it for all samples

#     accuracy = accuracy_score(df[class_col], constant_preds)
#     return accuracy

def most_frequent_class_baseline_accuracy(train_df, test_df):
    most_freq_class = train_df["Class Index"].mode().iloc[0]
    accuracy = (test_df["Class Index"] == most_freq_class).mean()
    return accuracy, most_freq_class

def compare_baselines():

    print("\nEvaluating Baselines...\n")

    train_df = pd.read_csv("../data/Q1/train.csv")
    test_df = pd.read_csv("../data/Q1/test.csv")

    # Compute baseline accuracies
    random_acc = random_baseline_accuracy(test_df)
    most_freq_acc, most_freq_class = most_frequent_class_baseline_accuracy(train_df,test_df)


    # Get best model's accuracy (Separate Model with MLE & Bigrams)
    best_model_acc = 0.9125  # From previous results

    # Improvement calculations
    random_improvement = best_model_acc - random_acc
    most_freq_improvement = best_model_acc - most_freq_acc

    # Print results
    print(f"Baseline 1: Random Guessing Accuracy = {random_acc:.4f}")
    print(f"Most Frequent Class: '{most_freq_class}'")
    print(f"Baseline 2: Most Frequent Class Accuracy = {most_freq_acc:.4f}")
    print(f"Best Model Accuracy = {best_model_acc:.4f}")
    print(f"Improvement Over Random Guessing = +{random_improvement:.4f}")
    print(f"Improvement Over Most Frequent Class Prediction = +{most_freq_improvement:.4f}")

    return {
        "Random Baseline Accuracy": random_acc,
        "Most Frequent Class Accuracy": most_freq_acc,
        "Best Model Accuracy": best_model_acc,
        "Improvement Over Random": random_improvement,
        "Improvement Over Most Frequent Class": most_freq_improvement,
    }










def plot_confusion_matrix(cm, class_labels, model_name):

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(f"./confusion_matrix_{model_name}.png")
    plt.show()

def analyze_confusion_matrix(cm, class_labels, model_name):

    correct_classifications = np.diag(cm)  # Extract diagonal (correctly classified samples)
    most_accurately_classified_class = class_labels[np.argmax(correct_classifications)]
    highest_value = np.max(correct_classifications)

    print(f"Model: {model_name}")
    print(f"Class with Highest Correct Predictions: {most_accurately_classified_class} ({highest_value} samples)")
    print("This means the model is most confident in classifying this category correctly.\n")

def evaluate_model_confusion_matrix(preprocessing_function, model_name):

    print(f"Generating Confusion Matrix for {model_name}...\n")

    train_df = pd.read_csv("../data/Q1/train.csv")
    test_df = pd.read_csv("../data/Q1/test.csv")

    train_df = preprocessing_function(train_df)
    test_df = preprocessing_function(test_df)

    nb = NaiveBayes()
    nb.fit(train_df, smoothing=1.0, class_col="Class Index", text_col="Tokenized Text")
    test_preds = nb.predict(test_df, text_col="Tokenized Text", predicted_col="Predicted")["Predicted"]

    cm = confusion_matrix(test_df["Class Index"], test_preds)

    print("\nClassification Report:\n", classification_report(test_df["Class Index"], test_preds))

    plot_confusion_matrix(cm, test_df["Class Index"].unique(), model_name)

    analyze_confusion_matrix(cm, test_df["Class Index"].unique(), model_name)


def evaluate_best_model_confusion_matrix():

    print(" Generating Confusion Matrix for **Best Model: Title + Description (Separate MLE & Bigrams)...\n")

    title_settings = {"remove_stopwords": True, "apply_stemming": True, "unigram": True, "bigram": True}
    desc_settings = {"remove_stopwords": True, "apply_stemming": False, "unigram": True, "bigram": True}

    train_df = pd.read_csv("../data/Q1/train.csv")
    test_df = pd.read_csv("../data/Q1/test.csv")

    nb_sep_mle = NaiveBayesSeparateMLE()
    nb_sep_mle.fit(train_df, title_settings, desc_settings)
    test_preds = nb_sep_mle.predict(test_df)["Predicted"]

    cm = confusion_matrix(test_df["Class Index"], test_preds)

    accuracy = accuracy_score(test_df["Class Index"], test_preds)

    print("Accuracy ---> " ,accuracy )

    print("\nClassification Report:\n", classification_report(test_df["Class Index"], test_preds))

    plot_confusion_matrix(cm, test_df["Class Index"].unique(), "Title + Description (Separate MLE & Bigrams)")

    analyze_confusion_matrix(cm, test_df["Class Index"].unique(), "Title + Description (Separate MLE & Bigrams)")


def evaluate_all_confusion_matrices():

    print("Evaluating Confusion Matrices for All Best Models...\n")

    # Model 1: Title Features Only
    evaluate_model_confusion_matrix(
        lambda df: preprocess_text_with_bigrams(df, text_col="Title", remove_stopwords=True, apply_stemming=True, unigram=True, bigram=True),
        "Title Features Only"
    )

    # Model 2: Description Features Only
    evaluate_model_confusion_matrix(
        lambda df: preprocess_text_with_bigrams(df, text_col="Description", remove_stopwords=True, apply_stemming=False, unigram=True, bigram=True),
        "Description Features Only"
    )

    # Model 3: Concatenated Title + Description
    evaluate_model_confusion_matrix(
        lambda df: preprocess_combined_text(df,title_settings = {
                                                        "remove_stopwords": True,
                                                        "apply_stemming": True,
                                                        "unigram": True,
                                                        "bigram": True,
                                                    },
                                                    desc_settings = {
                                                        "remove_stopwords": True,
                                                        "apply_stemming": False,
                                                        "unigram": True,
                                                        "bigram": True,
    },
    text_col="Description"),
        "Concatenated Title + Description"
    )

    # Model 4: Title + Description (Separate Parameters, MLE & Bigrams)
    evaluate_best_model_confusion_matrix()














########              TRIGRAMS                   ###########


def evaluate_naive_bayes_mle_with_trigrams():
    """
    Train and evaluate Naïve Bayes with separate MLE parameters while incorporating trigrams.
    """
    print(" Evaluating Naïve Bayes (MLE) with Trigram Feature...\n")

    # Load dataset
    train_df = pd.read_csv("../data/Q1/train.csv")
    test_df = pd.read_csv("../data/Q1/test.csv")

    # Preprocess text using best preprocessing settings + Trigrams
    title_settings = {"remove_stopwords": True, "apply_stemming": True, "unigram": True, "bigram": True, "trigram": True ,"quadgram": False, "pos": False}
    desc_settings = {"remove_stopwords": True, "apply_stemming": False, "unigram": True, "bigram": True, "trigram": True,"quadgram": False, "pos": False}   


    # Train Naïve Bayes with Trigram Feature
    nb_mle_trigrams = NaiveBayesSeparateMLE()
    nb_mle_trigrams.fit(train_df, title_settings, desc_settings)

    # Predict on test data
    test_preds = nb_mle_trigrams.predict(test_df)["Predicted"]
    train_preds = nb_mle_trigrams.predict(train_df)["Predicted"]


    # Evaluate model performance
    test_metrics = evaluate_model(test_preds, test_df["Class Index"])
    train_metrics = evaluate_model(train_preds, train_df["Class Index"])

    print("Performance Metrics - Naïve Bayes (MLE) with Trigrams:")
    print(f"Training Accuracy: {train_metrics['Accuracy']:.4f}")
    print(f"Testing Accuracy: {test_metrics['Accuracy']:.4f}")
    print(f"Precision: {test_metrics['Precision']:.4f}")
    print(f"Recall: {test_metrics['Recall']:.4f}")
    print(f"F1-score: {test_metrics['F1-score']:.4f}")

    return test_metrics


def main():
    # Check for command-line argument
    if len(sys.argv) != 2:
        print("Usage: python analyze.py [test_original | test_transformed | wordcloud_original | wordcloud_transformed]")
        return

    if sys.argv[1] == "test_original":
        preprocessing_function = lambda df, text_col: preprocess_text_with_bigrams(df, remove_stopwords=False, apply_stemming=False, unigram=True, bigram=False)
        run_naive_bayes(preprocessing_function, "Original Preprocessing")

    elif sys.argv[1] == "test_transformed":
        preprocessing_function = lambda df, text_col: preprocess_text_with_bigrams(df, remove_stopwords=True, apply_stemming=True, unigram=True, bigram=False)
        run_naive_bayes(preprocessing_function, "Transformed Preprocessing")

    elif sys.argv[1] == "wordcloud_original":
        df = pd.read_csv("../data/Q1/train.csv")  # Use training data for word clouds
        df = preprocess_text(df,remove_stopwords=False, apply_stemming=False)
        generate_word_clouds(df,"Original Preprocessing")

    elif sys.argv[1] == "wordcloud_transformed":
        df = pd.read_csv("../data/Q1/train.csv")  # Use training data for word clouds
        df = preprocess_text(df,remove_stopwords=True, apply_stemming=True)
        generate_word_clouds(df, "Transformed Preprocessing")

    elif sys.argv[1] == "wordcloud_original_title":
        df = pd.read_csv("../data/Q1/train.csv")  # Use training data for word clouds
        df = preprocess_text(df,text_col="Title",remove_stopwords=False, apply_stemming=False)
        generate_word_clouds(df,"Original Preprocessing")

    elif sys.argv[1] == "wordcloud_transformed_title":
        df = pd.read_csv("../data/Q1/train.csv")  # Use training data for word clouds
        df = preprocess_text(df,text_col="Title",remove_stopwords=True, apply_stemming=True)
        generate_word_clouds(df, "Transformed Preprocessing")

    elif sys.argv[1] == "bigram_test":
       # preprocessing_function = lambda df, text_col: preprocess_text_with_bigrams(df, remove_stopwords=True, apply_stemming=True, unigram=True, bigram=True)
        run_naive_bayes( preprocess_text_with_bigrams, "Bigram Features (Unigrams + Bigrams)")

    elif sys.argv[1] == "compare_models":
        evaluate_best_model()

    elif sys.argv[1] == "compare_title_models":
        evaluate_best_model("Title")

    elif sys.argv[1] == "compare_combined_models":
        evaluate_best_model_combined()

    elif sys.argv[1] == "compare_separate_mle_models":
        evaluate_best_model_separate_mle()

    elif sys.argv[1] == "compare_baselines":
        compare_baselines()

    elif sys.argv[1] == "evaluate_confusion_matrix":
        evaluate_best_model_confusion_matrix()

    elif sys.argv[1] == "evaluate_all_confusion_matrices":
        evaluate_all_confusion_matrices()

    elif sys.argv[1] == "evaluate_trigrams_mle":
        evaluate_naive_bayes_mle_with_trigrams() 

    else:
        print("Invalid argument. Use:")
        print("  'test_original' → Run Naïve Bayes on original data")
        print("  'test_transformed' → Run Naïve Bayes on transformed data")
        print("  'wordcloud_original' → Generate word clouds for original data")
        print("  'wordcloud_transformed' → Generate word clouds for transformed data")

if __name__ == "__main__":
    main()
