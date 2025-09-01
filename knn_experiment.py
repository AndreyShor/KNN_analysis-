import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Data set
from sklearn.datasets import load_iris, load_wine, load_breast_cancer

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from MyKNNClassifier import MyKNNClassifier
from SklearnKNN import SklearnKNNWrapper


# Contains configuration for the KNN experiments

@dataclass
class ExperimentConfig:
    # K value for KNN
    k_values: tuple = (1, 3, 5, 7)

    # Distance metrics to use
    distance_metrics: tuple = ("euclidean", "manhattan")

    # Different fractions of the dataset to use for training
    training_fractions: tuple = (0.5, 0.7, 0.9)

    # Random seed for reproducibility, make randomness less random 
    random_seed: int = 42


class ExperimentRunner:
    """
    This class will make sure that all experiments are run with the given configuration.
    """

    def __init__(self, output_directory, config=ExperimentConfig()):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.config = config

    def run(self):
        """
        Load datasets, evaluate, save CSVs, and zip everything.
        """
        output_paths = []

        datasets = [
            ("iris", load_iris(return_X_y=True)),
            ("wine", load_wine(return_X_y=True)),
            ("breast_cancer", load_breast_cancer(return_X_y=True)),
        ]

        # Get Data set name, features and labels
        for dataset_name, (features, labels) in datasets:

            results_df = self._evaluate_one_dataset(features, labels, dataset_name=dataset_name)
            
            csv_path = self.output_directory / f"{dataset_name}_knn_results.csv"
            results_df.to_csv(csv_path, index=False)
           
            print(f"Saved results to {csv_path}")
            output_paths.append(csv_path)

        # Zip all CSV files into a single archive for convenience
        zip_path = self.output_directory / "knn_experiment_results.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in output_paths:
                zf.write(path, arcname=path.name)
        print(f"Zipped all results to {zip_path}")
        output_paths.append(zip_path)

        return output_paths
    
    def _memory_bytes_for_training(self, features, labels):
        """Rough memory usage of training arrays (in bytes)."""
        return int(features.nbytes + labels.nbytes)

    def _evaluate_one_dataset(self, features, labels, dataset_name):

        results_rows = []

        for train_frac in self.config.training_fractions:

            # Split into train/test with stratification to keep class balance
            X_train, X_test, y_train, y_test = train_test_split(
                features,
                labels,
                train_size=train_frac,
                random_state=self.config.random_seed,
                stratify=labels,
            )

            # Make features under a common scale for fairer distance comparisons
            scaler = StandardScaler()
            scaler.fit(X_train)

            X_train_scaled = scaler.transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Iterate over K values
            for k in self.config.k_values:

                # Iterate over distance metrics
                for metric in self.config.distance_metrics:
                    # Iterate over implementation types
                    for implementation in ("custom", "sklearn"):

                        # Choose which classifier to use
                        if implementation == "custom":
                            classifier = MyKNNClassifier(k_neighbors=k, distance_metric=metric)
                        else:
                            classifier = SklearnKNNWrapper(k_neighbors=k, distance_metric=metric)

                        # Measure "training" time (for KNN, this is mostly just storing arrays)
                        t0 = time.perf_counter()
                        classifier.fit(X_train_scaled, y_train)
                        training_time_seconds = time.perf_counter() - t0

                        # Measure prediction time
                        t1 = time.perf_counter()
                        y_pred = classifier.predict(X_test_scaled)
                        prediction_time_seconds = time.perf_counter() - t1

                        # Compute standard metrics
                        acc = accuracy_score(y_test, y_pred)
                        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
                        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
                        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

                        # Store one row of results
                        results_rows.append({
                            "dataset": dataset_name,
                            "train_size": len(X_train_scaled),
                            "test_size": len(X_test_scaled),
                            "k": k,
                            "metric": metric,
                            "implementation": implementation,
                            "train_time_sec": training_time_seconds,
                            "pred_time_sec": prediction_time_seconds,
                            "memory_bytes": self._memory_bytes_for_training(X_train_scaled, y_train),
                            "accuracy": acc,
                            "precision_macro": prec,
                            "recall_macro": rec,
                            "f1_macro": f1,
                        })

        # Convert collected rows to a DataFrame for convenient saving/analysis
        return pd.DataFrame(results_rows)


def main():
    output_dir = Path("results")
    runner = ExperimentRunner(output_directory=output_dir)
    runner.run()


if __name__ == "__main__":
    main()
