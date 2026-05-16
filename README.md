# SIB — Smart Team Matching V3

## Lancement (3 étapes)

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Entraîner le modèle (une seule fois)
python sib_model_v2.py

# 3. Lancer le dashboard
python app.py
```

Ouvrir ensuite : **http://localhost:5000**

---

## Workflow complet

1. **Saisir le projet** — intitulé, client, ville, dates, compétences, budget
2. **L'IA analyse** — filtres durs (disponibilité, permis, CIN) + scoring XGBoost
3. **Résultat instantané** — équipe ranked + véhicule disponible + matériel à allouer
4. **Valider** — le système met à jour automatiquement :
   - ✅ Employés → indisponibles sur la période
   - ✅ Véhicule → marqué "En mission"
   - ✅ Stock matériel → quantités retirées
   - ✅ Missions → créées dans l'historique (source: IA_V3)
   - ✅ Log → affectation enregistrée

---

## Structure

```
sib_final/
├── app.py               ← Backend Flask + toutes les API
├── sib_model_v2.py      ← Moteur XGBoost (entraînement)
├── requirements.txt
├── static/
│   └── index.html       ← Dashboard complet (4 pages)
└── data/
    ├── SIB_Data_Complete_Etape1_Big.xlsx  ← Base ERP
    ├── sib_model_v2.pkl                   ← Modèle entraîné
    ├── sib_features_v2.csv                ← Features ML
    └── affectations_log.json              ← Créé automatiquement
```

---

## API endpoints

| Endpoint | Méthode | Description |
|---|---|---|
| `/api/competences` | GET | Liste des compétences pour l'autocomplete |
| `/api/match` | POST | Matching IA — retourne équipe + véhicule + matériel |
| `/api/valider` | POST | Valide et met à jour toute la base |
| `/api/disponibles` | GET | Statut disponibilité de l'équipe |
| `/api/log` | GET | Historique des affectations |
