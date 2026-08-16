import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from sentence_transformers import SentenceTransformer
from ml.features import load_and_clean, build_features, TARGET


class LeadScorer:
    def __init__(self):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            random_state=1,
            class_weight="balanced",
        )
        self.feature_columns = None

    def train(self, df):
        y = df[TARGET].values
        X, self.feature_columns = build_features(df, embedder=self.embedder)
        print("Matrix Features shape: ", X.shape)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=1, stratify=y
        )
        self.model.fit(X_train, y_train)
        probs = self.model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        auc = roc_auc_score(y_test, probs)
        print("\n===model accuracy===")
        print("ROC-AUC:", round(auc, 3))
        print(classification_report(y_test, preds))
        return auc

    def score_leads(self, df):
        X, _ = build_features(df, embedder=self.embedder, feature_columns=self.feature_columns)
        probs = self.model.predict_proba(X)[:, 1]
        scores = (probs * 100).round().astype(int)
        return scores

    def save(self, path="ml/model.joblib"):
        joblib.dump({"model": self.model, "columns": self.feature_columns}, path)
        print("The model is saved in:", path)

    def load(self, path="ml/model.joblib"):
        data = joblib.load(path)
        self.model = data["model"]      
        self.feature_columns = data["columns"]