from ticket_classifier.data import load_splits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train, _, _ = load_splits()
tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
X = tfidf.fit_transform(train["text"])
clf = LogisticRegression(alpha=0.1, max_iter=2000).fit(X, train["category"])

weights = clf.coef_[list(clf.classes_).index("card_arrival")]
words = tfidf.get_feature_names_out()
for i in weights.argsort()[::-1][:10]:
    print(f"{words[i]:20s} {weights[i]:.2f}")
