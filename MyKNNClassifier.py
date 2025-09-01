import numpy as np

class MyKNNClassifier:
    """
    KNN classifier:

      - "Fits" by remembering the training data (KNN is a lazy learner).
      - Computes distances using either "euclidean" (L2) or "manhattan" (L1).
      - Finds the k closest training examples for each test example.
      - Predicts the label by majority vote (ties broken by the smallest label).

    """

    def __init__(self, k_neighbors=5, distance_metric="euclidean"):

        # Basic parameter checks
        if not isinstance(k_neighbors, int) or k_neighbors < 1:
            raise ValueError("k_neighbors must be an integer >= 1")

        if distance_metric not in ("euclidean", "manhattan"):
            raise ValueError("distance_metric must be 'euclidean' or 'manhattan'")
        
        # Parameter assignments
        self.k_neighbors = int(k_neighbors)
        self.distance_metric = distance_metric

        self.training_features = None 
        self.training_labels = None    

    def fit(self, features, labels):
        """
        Store the training data.

        features: 2D NumPy array (num_samples, num_features)
        labels:   1D NumPy array (num_samples,)
        """
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels)

        # Basic shape checks
        if features.ndim != 2:
            raise ValueError("features must be a 2D array of shape (n_samples, n_features)")
        if labels.ndim != 1:
            raise ValueError("labels must be a 1D array of shape (n_samples,)")
        if features.shape[0] != labels.shape[0]:
            raise ValueError("features and labels must have the same number of rows")

        self.training_features = features
        self.training_labels = labels
        return self  # return self to allow method chaining (why not ? :)


    def predict(self, query_features):
        """
        Predict labels for the given query examples.

        query_features: 2D NumPy array of shape (num_queries, num_features)
        returns: 1D NumPy array of predicted labels (num_queries,)
        """
        if self.training_features is None or self.training_labels is None:
            raise RuntimeError("You must call fit(...) before predict(...)")

        # Compute distances from queries to training examples
        distances = self._compute_pairwise_distances(query_features)  # shape (num_queries, num_train)

        # Find indices of the k nearest neighbors for each query
        neighbor_indices = self._get_k_nearest_indices(distances, self.k_neighbors)  # (num_queries, k)

        # Look up the neighbor labels
        neighbor_labels = self.training_labels[neighbor_indices]  # (num_queries, k)

        # Map each label to a small integer index
        unique_labels = np.unique(self.training_labels)
        label_to_small_index = {label: i for i, label in enumerate(unique_labels)}

        # Map neighbor labels to small indices
        mapped = np.vectorize(label_to_small_index.get)(neighbor_labels)  # (num_queries, k)

        # Count how many times each label appears in the k neighbors for every query
        def count_labels(row):
            # Ensure all labels up to len(unique_labels) are counted
            return np.bincount(row, minlength=len(unique_labels))

        vote_counts = np.apply_along_axis(count_labels, axis=1, arr=mapped)  # (num_queries, num_classes)

        # Pick the label index with the highest count for each query (ties -> smallest index)
        winner_small_indices = np.argmax(vote_counts, axis=1)  # (num_queries,)

        # Map back to the original label values
        predicted_labels = unique_labels[winner_small_indices]
        return predicted_labels


    def _compute_pairwise_distances(self, query_features):
        """
        Compute the distance from each query example to each training example.

        query_features: 2D array of shape (num_queries, num_features)
        returns: 2D array distances of shape (num_queries, num_train)
        """
        if self.training_features is None:
            raise RuntimeError("You must call fit(...) before predict(...)")

        X = np.asarray(query_features, dtype=float)
        T = self.training_features

        # Euclidean distance:
        #   Distance = sqrt( sum( (a_i - b_i)^2 ) )
        # Manhattan distance:
        #  Distance = sum( |a_i - b_i| )
        if self.distance_metric == "euclidean":
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 * a·b
            x_norm_sq = np.sum(X ** 2, axis=1, keepdims=True)       
            t_norm_sq = np.sum(T ** 2, axis=1, keepdims=True).T       
            dist_sq = x_norm_sq + t_norm_sq - 2.0 * (X @ T.T)
            
            # Replace tiny negative values (from floating-point error) with 0
            dist_sq = np.maximum(dist_sq, 0.0)
            distances = np.sqrt(dist_sq)
            return distances

        else:
            distances = np.sum(np.abs(X[:, None, :] - T[None, :, :]), axis=2)
            return distances

    def _get_k_nearest_indices(self, distances, k):
        """
        For each query example, find the indices of the k nearest training examples.

        distances: 2D array of shape (num_queries, num_train)
        k: integer number of neighbors
        returns: 2D array of indices shape (num_queries, k)
        """
        # If k is larger than the training set, clamp it
        k = int(min(k, distances.shape[1]))

        # It returns indices to an array such that the first k indices are the positions
        # of the k smallest elements (in arbitrary order), which we then sort locally.

        rough_indices = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]  # (num_queries, k)

        # Sort those k candidates by their actual distances to get true neighbor order
        row_ids = np.arange(distances.shape[0])[:, None]                      # (num_queries, 1)
        rough_dists = distances[row_ids, rough_indices]

        order_within_k = np.argsort(rough_dists, axis=1)                       # (num_queries, k)
        sorted_indices = rough_indices[row_ids, order_within_k]                # (num_queries, k)

        return sorted_indices