"""Builder pipeline: kombinasi (set fitur x model)."""
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from .features import HandcraftedFeatures

FEATURE_SETS = ["bow", "tfidf_word", "tfidf_char", "tfidf_hand", "tfidf_hand_select"]
MODELS = ["NB", "SVM", "LR"]

PARAM_GRIDS = {
    "NB": {"clf__alpha": [0.1, 0.5, 1.0]},
    "SVM": {"clf__C": [0.1, 1, 10]},
    "LR": {"clf__C": [0.1, 1, 10]},
}


def _text_vectorizer(feature_set: str):
    if feature_set == "bow":
        return CountVectorizer(ngram_range=(1, 1), min_df=3, max_features=50000, stop_words="english")
    if feature_set == "tfidf_char":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                               max_features=100000, sublinear_tf=True)
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000,
                           sublinear_tf=True, stop_words="english")


def _classifier(name: str):
    if name == "NB":
        return MultinomialNB(alpha=0.1)
    if name == "SVM":
        return LinearSVC(C=1.0, class_weight="balanced")
    if name == "LR":
        return LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", solver="liblinear")
    raise ValueError(name)


def build_pipeline(feature_set: str, model: str, k: int = 10000) -> Pipeline:
    """Input pipeline = DataFrame dengan kolom 'raw' (teks asli) dan 'clean' (teks bersih)."""
    transformers = [("text", _text_vectorizer(feature_set), "clean")]
    if feature_set in ("tfidf_hand", "tfidf_hand_select"):
        hand = Pipeline([("feat", HandcraftedFeatures()), ("scale", MinMaxScaler(clip=True))])
        transformers.append(("hand", hand, "raw"))

    steps = [("prep", ColumnTransformer(transformers))]
    if feature_set == "tfidf_hand_select":
        steps.append(("select", SelectKBest(chi2, k=k)))
    steps.append(("clf", _classifier(model)))
    return Pipeline(steps)
