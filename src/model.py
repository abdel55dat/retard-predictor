import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import os

def prepare_features(df):
    df = df.copy()
    
    # Encodage des variables catégorielles
    encoders = {}
    for col in ["client", "destination", "transporteur", "jour_semaine", "meteo"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    features = ["client", "destination", "transporteur", "nb_palettes",
                "distance_km", "jour_semaine", "meteo", "heure_depart", "nb_arrets"]
    
    X = df[features]
    y = df["retard"] if "retard" in df.columns else None
    
    return X, y, encoders


def train_model(df):
    X, y, encoders = prepare_features(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    results = {
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 1),
        "classification_report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "feature_importance": dict(zip(X.columns, model.feature_importances_)),
    }
    
    return model, encoders, results


def save_model(model, encoders, path="data/model.pkl"):
    os.makedirs("data", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "encoders": encoders}, f)


def load_model(path="data/model.pkl"):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["encoders"]


def predict(model, encoders, input_dict):
    df = pd.DataFrame([input_dict])
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col])
    
    features = ["client", "destination", "transporteur", "nb_palettes",
                "distance_km", "jour_semaine", "meteo", "heure_depart", "nb_arrets"]
    
    proba = model.predict_proba(df[features])[0]
    prediction = model.predict(df[features])[0]
    
    return {
        "prediction": int(prediction),
        "probabilite_retard": round(proba[1] * 100, 1),
        "probabilite_a_lheure": round(proba[0] * 100, 1),
    }


if __name__ == "__main__":
    from src.generate_data import generate_livraisons
    df = generate_livraisons()
    
    print("Entraînement du modèle...")
    model, encoders, results = train_model(df)
    
    print(f"\nPrécision : {results['accuracy']}%")
    print("\nRapport de classification :")
    print(results["classification_report"])
    print("\nImportance des features :")
    for feat, imp in sorted(results["feature_importance"].items(), 
                            key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {round(imp*100, 1)}%")
    
    save_model(model, encoders)
    print("\nModèle sauvegardé dans data/model.pkl")