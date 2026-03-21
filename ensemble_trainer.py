"""
Ensemble model trainer using XGBoost, LightGBM, and RandomForest
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import os

class EnsembleTrainer:
    def __init__(self, model_dir="./models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.ensemble = None

    def prepare_features(self, df_signals):
        """
        df_signals: DataFrame from signals table with exit_price IS NOT NULL.
        Returns X (features) and y (labels: 1=WIN, 0=LOSS).
        """
        features = []
        labels = []
        for _, row in df_signals.iterrows():
            feat = {
                'entry_price': row['entry'],
                'stop_loss_pct': abs(row['entry'] - row['stop_loss']) / row['entry'],
                'confidence': row['confidence'],
                'direction': 1 if row['direction'] == 'LONG' else 0,
                'rsi_at_entry': row['rsi_at_entry'] if pd.notna(row['rsi_at_entry']) else 50,
                'volume_ratio_at_entry': row['volume_ratio_at_entry'] if pd.notna(row['volume_ratio_at_entry']) else 1,
                'atr_pct_at_entry': row['atr_pct_at_entry'] if pd.notna(row['atr_pct_at_entry']) else 1
            }
            features.append(feat)
            labels.append(1 if row['win_loss'] == 'WIN' else 0)
        X = pd.DataFrame(features)
        y = np.array(labels)
        return X, y

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        lgb_model = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.01, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
        )
        xgb_model = xgb.XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.01,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
        )
        rf_model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=20,
            random_state=42, n_jobs=-1
        )

        self.ensemble = VotingClassifier(
            estimators=[('lgb', lgb_model), ('xgb', xgb_model), ('rf', rf_model)],
            voting='soft', weights=[0.4, 0.4, 0.2]
        )
        self.ensemble.fit(X_train, y_train)

        y_pred = self.ensemble.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Ensemble accuracy on test set: {acc:.2%}")

        joblib.dump(self.ensemble, os.path.join(self.model_dir, "voting_ensemble.joblib"))
        return self.ensemble

    def load(self):
        path = os.path.join(self.model_dir, "voting_ensemble.joblib")
        if os.path.exists(path):
            self.ensemble = joblib.load(path)
            return True
        return False

    def predict_proba(self, features_dict):
        """features_dict must contain same keys as training features"""
        if self.ensemble is None:
            return 0.5
        df = pd.DataFrame([features_dict])
        return self.ensemble.predict_proba(df)[0][1]