from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer

data = fetch_20newsgroups(subset="all")

print("Number of instances:", len(data.data))
print("Data type:", type(data.data[0]))
print("Target variable:", data.target_names)
print("Number of categories:", len(data.target_names))

X = CountVectorizer().fit_transform(data.data)
print("Number of features:", X.shape[1])