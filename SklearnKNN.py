from sklearn.neighbors import KNeighborsClassifier

class SklearnKNNWrapper:
    """
    Provides the same .fit(...) and .predict(...) interface as SimpleKNNClassifier,
    but delegates to scikit-learn's KNeighborsClassifier for comparison.
    """

    def __init__(self, k_neighbors=5, distance_metric="euclidean"):
        
        self.model = KNeighborsClassifier(
            n_neighbors=k_neighbors,
            metric=distance_metric, 
            algorithm="brute",
        )

    def fit(self, features, labels):
        self.model.fit(features, labels)
        return self

    def predict(self, query_features):
        return self.model.predict(query_features)

