import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

CLIENTS = ["MEDIA MARKT", "FNAC", "DARTY", "BOULANGER", "CDISCOUNT"]
DESTINATIONS = ["Paris", "Lyon", "Marseille", "Bordeaux", "Lille"]
TRANSPORTEURS = ["DHL", "XPO", "GEODIS", "DB SCHENKER", "KUEHNE+NAGEL"]
JOURS_SEMAINE = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi"]

def generate_livraisons(n=1000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    
    rows = []
    for i in range(n):
        nb_palettes = random.randint(1, 33)
        distance_km = random.randint(50, 900)
        transporteur = random.choice(TRANSPORTEURS)
        jour = random.choice(JOURS_SEMAINE)
        meteo = random.choice(["Beau", "Pluie", "Neige", "Brouillard"])
        heure_depart = random.randint(6, 18)
        nb_arrets = random.randint(1, 5)
        
        # Logique de retard réaliste
        score_retard = 0
        if meteo == "Neige": score_retard += 3
        if meteo == "Brouillard": score_retard += 2
        if meteo == "Pluie": score_retard += 1
        if jour == "Vendredi": score_retard += 2
        if jour == "Lundi": score_retard += 1
        if heure_depart < 8: score_retard += 1
        if heure_depart > 15: score_retard += 2
        if nb_palettes > 25: score_retard += 1
        if distance_km > 600: score_retard += 2
        if nb_arrets > 3: score_retard += 1
        if transporteur == "XPO": score_retard += 1
        
        # Ajout de bruit aléatoire
        score_retard += random.randint(-2, 2)
        retard = 1 if score_retard >= 4 else 0
        
        rows.append({
            "id_livraison": f"LIV-{i+1:04d}",
            "client": random.choice(CLIENTS),
            "destination": random.choice(DESTINATIONS),
            "transporteur": transporteur,
            "nb_palettes": nb_palettes,
            "distance_km": distance_km,
            "jour_semaine": jour,
            "meteo": meteo,
            "heure_depart": heure_depart,
            "nb_arrets": nb_arrets,
            "retard": retard,
        })
    
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = generate_livraisons()
    print(df.head(10))
    print(f"\nTotal : {len(df)} livraisons")
    print(f"Retards : {df['retard'].sum()} ({df['retard'].mean()*100:.1f}%)")