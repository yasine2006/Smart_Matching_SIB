import os
"""
SIB Smart Matching — Modèle V2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ Skill Score correct (cosine similarity TF-IDF)
✅ Target variable = ranking relatif (0→1) par projet
✅ Features discriminantes ajoutées
✅ Data Augmentation automatique à chaque affectation
✅ Retrain incrémental après chaque validation manager
"""

import pandas as pd
import numpy as np
import joblib
import warnings
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH    = os.path.join(BASE_DIR, 'data', 'SIB_Data_Complete_Etape1_Big.xlsx')
MODEL_PATH    = os.path.join(BASE_DIR, 'data', 'sib_model_v2.pkl')
FEATURES_PATH = os.path.join(BASE_DIR, 'data', 'sib_features_v2.csv')

# ══════════════════════════════════════════════════════════════
# 1. CHARGEMENT DONNÉES
# ══════════════════════════════════════════════════════════════

def load_data():
    df_emp   = pd.read_excel(EXCEL_PATH, sheet_name="👥 Employés")
    df_proj  = pd.read_excel(EXCEL_PATH, sheet_name="🏗️ Projets Clients")
    df_mis   = pd.read_excel(EXCEL_PATH, sheet_name="📁 Missions Historique")
    df_disp  = pd.read_excel(EXCEL_PATH, sheet_name="📅 Disponibilités")
    df_veh   = pd.read_excel(EXCEL_PATH, sheet_name="🚗 Véhicules")
    df_mat   = pd.read_excel(EXCEL_PATH, sheet_name="📦 Matériel")
    return df_emp, df_proj, df_mis, df_disp, df_veh, df_mat

# ══════════════════════════════════════════════════════════════
# 2. CALCUL SKILL SCORE — COSINE SIMILARITY (TF-IDF)
# ══════════════════════════════════════════════════════════════

def build_skill_vectorizer(df_emp, df_proj):
    """
    Construit un TF-IDF sur tout le corpus de compétences.
    Chaque compétence = un token, pas de splitting sur les mots.
    """
    # Normaliser : minuscule + strip
    def normalize_skills(s):
        if pd.isna(s):
            return ""
        return ", ".join([x.strip().lower() for x in str(s).split(",")])

    corpus = []
    for _, row in df_emp.iterrows():
        tech = normalize_skills(row.get("Compétences_Techniques",""))
        sec  = normalize_skills(row.get("Compétences_Secondaires",""))
        corpus.append(f"{tech}, {sec}")

    for _, row in df_proj.iterrows():
        corpus.append(normalize_skills(row.get("Compétences_Requises","")))

    # Analyzer = word sur les tokens séparés par virgule/espace
    vectorizer = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[^,]+",   # chaque compétence entière = 1 token
        lowercase=True,
        strip_accents="unicode",
        min_df=1
    )
    vectorizer.fit(corpus)
    return vectorizer

def skill_score(emp_skills_str, proj_skills_str, vectorizer):
    """Cosine similarity entre profil employé et compétences projet."""
    def norm(s):
        if pd.isna(s):
            return ""
        return ", ".join([x.strip().lower() for x in str(s).split(",")])

    e = norm(emp_skills_str)
    p = norm(proj_skills_str)
    if not e or not p:
        return 0.0

    try:
        vecs = vectorizer.transform([e, p])
        sim = cosine_similarity(vecs[0], vecs[1])[0][0]
        return float(sim)
    except:
        return 0.0

# ══════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING COMPLET
# ══════════════════════════════════════════════════════════════

villes_distance = {
    "Casablanca": 0, "Rabat": 1, "Tanger": 2,
    "Fès": 3, "Marrakech": 4, "Agadir": 5,
    "Oujda": 6, "Laayoune": 7
}

expertise_map = {"Junior": 1, "Intermédiaire": 2, "Senior": 3, "Expert": 4}

def build_features(df_emp, df_proj, df_mis, vectorizer):
    """
    Pour chaque paire (employé × projet) historique, calcule toutes les features.
    Target = score normalisé relatif au projet (0→1).
    """
    print("  Calcul des features...")

    # Agrégations historiques par employé
    if len(df_mis) > 0:
        emp_hist = df_mis.groupby("ID_Employé").agg(
            avg_note=("Note_Manager", "mean"),
            nb_missions=("ID_Mission", "count"),
            nb_incidents=("Incidents", "sum"),
        ).reset_index()
        emp_hist["taux_incident"] = emp_hist["nb_incidents"] / (emp_hist["nb_missions"] + 1)
    else:
        emp_hist = pd.DataFrame(columns=["ID_Employé","avg_note","nb_missions","nb_incidents","taux_incident"])

    # Historique par employé × client
    if len(df_mis) > 0:
        client_hist = df_mis.groupby(["ID_Employé","Client"]).size().reset_index(name="nb_missions_client")
    else:
        client_hist = pd.DataFrame(columns=["ID_Employé","Client","nb_missions_client"])

    # Type de projet par employé (FTTH/4G/Câblage) — depuis compétences_utilisées
    def detect_type(comp_str):
        c = str(comp_str).lower()
        if any(x in c for x in ["ftth","fibre","gpon","splicing","fttb","ont","olt"]):
            return "FTTH"
        if any(x in c for x in ["4g","5g","lte","drive test","radio","rf","antenne"]):
            return "4G"
        if any(x in c for x in ["câblage","câble","industriel","epi","chemin"]):
            return "Câblage"
        return "Autre"

    rows = []

    # Pour chaque projet historique
    proj_ids_hist = df_mis["ID_Projet"].unique() if len(df_mis) > 0 else []

    for proj_id in proj_ids_hist:
        # Trouver les infos projet (peut ne pas être dans df_proj si historique)
        proj_row = df_proj[df_proj["ID_Projet"] == proj_id]
        if len(proj_row) == 0:
            # Reconstruire depuis missions
            mis_proj = df_mis[df_mis["ID_Projet"] == proj_id]
            proj_skills = ", ".join(mis_proj["Compétences_Utilisées"].dropna().unique()[:3])
            ville_proj = mis_proj["Ville"].iloc[0] if len(mis_proj) > 0 else "Casablanca"
            budget = 650  # valeur par défaut
            client_proj = mis_proj["Client"].iloc[0] if len(mis_proj) > 0 else "Inconnu"
            type_proj = detect_type(proj_skills)
        else:
            proj_row = proj_row.iloc[0]
            proj_skills = str(proj_row.get("Compétences_Requises",""))
            ville_proj = str(proj_row.get("Ville","Casablanca"))
            budget = float(proj_row.get("Budget_TJM_Max", 650))
            client_proj = str(proj_row.get("Client","Inconnu"))
            type_proj = detect_type(proj_skills)

        # Employés ayant fait ce projet
        mis_proj = df_mis[df_mis["ID_Projet"] == proj_id]
        notes_projet = mis_proj.set_index("ID_Employé")["Note_Manager"].to_dict()

        for emp_id, note_reelle in notes_projet.items():
            emp_row = df_emp[df_emp["ID_Employé"] == emp_id]
            if len(emp_row) == 0:
                continue
            emp = emp_row.iloc[0]

            # Skills employé
            emp_tech = str(emp.get("Compétences_Techniques",""))
            emp_sec  = str(emp.get("Compétences_Secondaires",""))
            emp_all  = f"{emp_tech}, {emp_sec}"

            # Skill score cosine
            ss = skill_score(emp_all, proj_skills, vectorizer)

            # Ratio compétences matchées / requises
            proj_skills_list = [x.strip().lower() for x in proj_skills.split(",") if x.strip()]
            emp_skills_list  = [x.strip().lower() for x in emp_all.split(",") if x.strip()]
            if proj_skills_list:
                match_ratio = len([s for s in proj_skills_list if s in emp_skills_list]) / len(proj_skills_list)
            else:
                match_ratio = 0.0

            # Expertise
            exp = expertise_map.get(str(emp.get("Niveau_Expertise","Junior")), 1)

            # TJM
            tjm = float(emp.get("TJM_MAD", 500))

            # Marge TJM
            tjm_ratio = min(tjm / budget, 2.0) if budget > 0 else 1.0

            # Proximité (0 = même ville)
            dist = abs(villes_distance.get(str(emp.get("Ville_Base","Casablanca")), 3)
                       - villes_distance.get(ville_proj, 3))
            proximite = 1 if dist == 0 else (0.5 if dist == 1 else 0)

            # Permis (important pour TL)
            permis = 1 if str(emp.get("Permis_Conduire","NON")).upper() == "OUI" else 0

            # Role
            role = 1 if str(emp.get("Rôle_ML","Tech")) == "TL" else 0

            # Historique performance
            h = emp_hist[emp_hist["ID_Employé"] == emp_id]
            avg_perf = float(h["avg_note"].iloc[0]) if len(h) > 0 else float(emp.get("Score_Performance",4.0))
            nb_mis   = float(h["nb_missions"].iloc[0]) if len(h) > 0 else 0
            taux_inc = float(h["taux_incident"].iloc[0]) if len(h) > 0 else 0

            # Historique avec ce client
            ch = client_hist[(client_hist["ID_Employé"] == emp_id) & (client_hist["Client"] == client_proj)]
            nb_mis_client = int(ch["nb_missions_client"].iloc[0]) if len(ch) > 0 else 0

            # Type projet déjà fait ?
            type_match = 0
            if len(df_mis) > 0:
                emp_missions = df_mis[df_mis["ID_Employé"] == emp_id]
                types_faits = emp_missions["Compétences_Utilisées"].apply(detect_type).tolist()
                type_match = 1 if type_proj in types_faits else 0

            rows.append({
                "ID_Employé":       emp_id,
                "ID_Projet":        proj_id,
                # Core features
                "skill_cosine":     round(ss, 4),
                "match_ratio":      round(match_ratio, 4),
                "expertise":        exp,
                "proximite":        proximite,
                "permis":           permis,
                "role":             role,
                # Performance
                "avg_perf_hist":    round(avg_perf, 3),
                "nb_missions_hist": nb_mis,
                "taux_incident":    round(taux_inc, 4),
                # Business
                "tjm_ratio":        round(tjm_ratio, 3),
                "nb_mis_client":    nb_mis_client,
                "type_match":       type_match,
                # Target brut
                "note_brute":       float(note_reelle) if pd.notna(note_reelle) else None,
            })

    df_feat = pd.DataFrame(rows)

    # ── TARGET : ranking relatif par projet (0→1) ──────────────
    # Au lieu de prédire la note absolue (3.67→4.67, range 1pt),
    # on normalise les notes DANS chaque projet → 0=le moins bon, 1=le meilleur
    # Le modèle apprend à distinguer les candidats entre eux, pas les notes absolues
    def normalize_within_group(group):
        mn, mx = group["note_brute"].min(), group["note_brute"].max()
        if mx == mn:
            group["target"] = 0.5
        else:
            group["target"] = (group["note_brute"] - mn) / (mx - mn)
        return group

    df_feat = df_feat.dropna(subset=["note_brute"])
    df_feat = df_feat.groupby("ID_Projet", group_keys=False).apply(normalize_within_group)

    print(f"  ✅ {len(df_feat)} paires employé×projet | target range: {df_feat['target'].min():.3f} → {df_feat['target'].max():.3f}")
    return df_feat

# ══════════════════════════════════════════════════════════════
# 4. ENTRAÎNEMENT MODÈLE
# ══════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "skill_cosine", "match_ratio", "expertise", "proximite", "permis", "role",
    "avg_perf_hist", "nb_missions_hist", "taux_incident",
    "tjm_ratio", "nb_mis_client", "type_match"
]

def train_model(df_feat):
    X = df_feat[FEATURE_COLS].fillna(0)
    y = df_feat["target"]

    model = XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    # Cross-validation 5-fold
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    cv_mae    = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")

    model.fit(X, y)
    y_pred = model.predict(X)

    print(f"  R² train    : {r2_score(y, y_pred):.4f}")
    print(f"  R² CV mean  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  MAE CV mean : {(-cv_mae).mean():.4f}")

    # Feature importance
    fi = dict(zip(FEATURE_COLS, model.feature_importances_))
    print("\n  Feature importance :")
    for feat, imp in sorted(fi.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(imp * 40)
        print(f"    {feat:<22} {imp:.3f}  {bar}")

    return model

# ══════════════════════════════════════════════════════════════
# 5. SCORING D'UN CANDIDAT (prédiction live)
# ══════════════════════════════════════════════════════════════

def score_candidat(emp_id, proj_id, df_emp, df_proj, df_mis, vectorizer, model, client_hist_live=None):
    """
    Score un employé pour un projet donné.
    Retourne un float 0→1 (ranking relatif prédit).
    """
    emp_row = df_emp[df_emp["ID_Employé"] == emp_id]
    proj_row = df_proj[df_proj["ID_Projet"] == proj_id]

    if len(emp_row) == 0 or len(proj_row) == 0:
        return 0.0

    emp  = emp_row.iloc[0]
    proj = proj_row.iloc[0]

    emp_tech = str(emp.get("Compétences_Techniques",""))
    emp_sec  = str(emp.get("Compétences_Secondaires",""))
    emp_all  = f"{emp_tech}, {emp_sec}"
    proj_skills = str(proj.get("Compétences_Requises",""))
    budget = float(proj.get("Budget_TJM_Max", 650))
    ville_proj = str(proj.get("Ville","Casablanca"))
    client_proj = str(proj.get("Client","Inconnu"))

    def detect_type(comp_str):
        c = str(comp_str).lower()
        if any(x in c for x in ["ftth","fibre","gpon","splicing","fttb"]):
            return "FTTH"
        if any(x in c for x in ["4g","lte","drive test","radio","rf"]):
            return "4G"
        if any(x in c for x in ["câblage","industriel","epi"]):
            return "Câblage"
        return "Autre"

    ss = skill_score(emp_all, proj_skills, vectorizer)

    proj_skills_list = [x.strip().lower() for x in proj_skills.split(",") if x.strip()]
    emp_skills_list  = [x.strip().lower() for x in emp_all.split(",") if x.strip()]
    match_ratio = len([s for s in proj_skills_list if s in emp_skills_list]) / max(len(proj_skills_list),1)

    exp = expertise_map.get(str(emp.get("Niveau_Expertise","Junior")), 1)
    tjm = float(emp.get("TJM_MAD", 500))
    tjm_ratio = min(tjm / budget, 2.0) if budget > 0 else 1.0
    dist = abs(villes_distance.get(str(emp.get("Ville_Base","Casablanca")),3) - villes_distance.get(ville_proj,3))
    proximite = 1 if dist == 0 else (0.5 if dist == 1 else 0)
    permis = 1 if str(emp.get("Permis_Conduire","NON")).upper() == "OUI" else 0
    role = 1 if str(emp.get("Rôle_ML","Tech")) == "TL" else 0

    if len(df_mis) > 0:
        emp_mis = df_mis[df_mis["ID_Employé"] == emp_id]
        avg_perf = emp_mis["Note_Manager"].mean() if len(emp_mis) > 0 else float(emp.get("Score_Performance",4.0))
        nb_missions_hist = len(emp_mis)
        nb_incidents = emp_mis["Incidents"].sum() if len(emp_mis) > 0 else 0
        taux_incident = nb_incidents / (nb_missions_hist + 1)
        nb_mis_client = len(emp_mis[emp_mis["Client"] == client_proj])
        types_faits = emp_mis["Compétences_Utilisées"].apply(detect_type).tolist()
        type_match = 1 if detect_type(proj_skills) in types_faits else 0
    else:
        avg_perf = float(emp.get("Score_Performance",4.0))
        nb_missions_hist = taux_incident = nb_mis_client = type_match = 0

    X = pd.DataFrame([{
        "skill_cosine": ss, "match_ratio": match_ratio, "expertise": exp,
        "proximite": proximite, "permis": permis, "role": role,
        "avg_perf_hist": avg_perf, "nb_missions_hist": nb_missions_hist,
        "taux_incident": taux_incident, "tjm_ratio": tjm_ratio,
        "nb_mis_client": nb_mis_client, "type_match": type_match,
    }])

    return float(model.predict(X[FEATURE_COLS].fillna(0))[0])

# ══════════════════════════════════════════════════════════════
# 6. MOTEUR D'AFFECTATION
# ══════════════════════════════════════════════════════════════

def affecter_projet(proj_id, df_emp, df_proj, df_mis, df_disp, df_veh, df_mat, vectorizer, model):
    proj_row = df_proj[df_proj["ID_Projet"] == proj_id]
    if len(proj_row) == 0:
        print(f"❌ Projet {proj_id} introuvable")
        return None
    proj = proj_row.iloc[0]

    date_debut = pd.to_datetime(proj["Date_Début"], format="%d/%m/%Y", errors="coerce")
    date_fin   = pd.to_datetime(proj["Date_Fin"],   format="%d/%m/%Y", errors="coerce")
    nb_tech    = int(proj["Nb_Techniciens"])
    budget     = float(proj.get("Budget_TJM_Max", 650))

    print(f"\n{'═'*58}")
    print(f"  📋 {proj_id} — {proj['Intitulé']}")
    print(f"  Client: {proj['Client']} | Ville: {proj['Ville']}")
    print(f"  Compétences: {proj['Compétences_Requises']}")
    print(f"  Équipe: 1 TL + {nb_tech} Techs | Budget: {budget} MAD/j")
    print(f"{'─'*58}")

    # ── Filtres éliminatoires ──────────────────────────────────
    disponibles = []
    for _, emp in df_emp.iterrows():
        emp_id = emp["ID_Employé"]
        if str(emp.get("Statut","")) != "Actif":
            continue

        # Vérifier disponibilité
        disp_emp = df_disp[df_disp["ID_Employé"] == emp_id]
        dispo = True
        for _, d in disp_emp.iterrows():
            if d["Type"] != "Disponible":
                deb = pd.to_datetime(d["Date_Début"], format="%d/%m/%Y", errors="coerce")
                fin = pd.to_datetime(d["Date_Fin"],   format="%d/%m/%Y", errors="coerce")
                if pd.notna(deb) and pd.notna(fin) and pd.notna(date_debut) and pd.notna(date_fin):
                    if not (date_fin < deb or date_debut > fin):
                        dispo = False
                        break
        if dispo:
            disponibles.append(emp_id)

    print(f"  Candidats disponibles : {len(disponibles)}/{len(df_emp)}")

    # ── Scoring ML ────────────────────────────────────────────
    scores_tl   = []
    scores_tech = []

    for emp_id in disponibles:
        emp = df_emp[df_emp["ID_Employé"] == emp_id].iloc[0]
        sc  = score_candidat(emp_id, proj_id, df_emp, df_proj, df_mis, vectorizer, model)
        role = str(emp.get("Rôle_ML","Tech"))
        permis = str(emp.get("Permis_Conduire","NON")).upper() == "OUI"

        if role == "TL" and permis:
            scores_tl.append((emp_id, sc))
        elif role == "Tech":
            scores_tech.append((emp_id, sc))

    scores_tl.sort(key=lambda x: x[1], reverse=True)
    scores_tech.sort(key=lambda x: x[1], reverse=True)

    if not scores_tl:
        print("⚠️  Aucun Team Leader disponible avec permis")
        return None
    if len(scores_tech) < nb_tech:
        print(f"⚠️  Pas assez de techniciens ({len(scores_tech)} < {nb_tech})")
        nb_tech = len(scores_tech)

    tl     = scores_tl[0]
    techs  = scores_tech[:nb_tech]
    equipe = [tl] + techs

    # ── Affichage résultats ────────────────────────────────────
    print("\n  🏆 ÉQUIPE RECOMMANDÉE :")
    print(f"  {'─'*54}")

    for i, (emp_id, sc) in enumerate(equipe):
        emp = df_emp[df_emp["ID_Employé"] == emp_id].iloc[0]
        role_label = "👑 Team Leader" if i == 0 else f"👷 Technicien {i}"
        pct = int(sc * 100)
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        tjm = int(emp.get("TJM_MAD", 0))
        ville = emp.get("Ville_Base","?")
        print(f"  {role_label:<16} {emp['Nom']} {emp['Prénom']:<12} {bar} {pct:>3}%  {tjm} MAD  📍{ville}")

    # Backups
    if len(scores_tl) > 1:
        b_tl = scores_tl[1]
        emp_b = df_emp[df_emp["ID_Employé"] == b_tl[0]].iloc[0]
        print(f"\n  ⚠️  Backup TL : {emp_b['Nom']} {emp_b['Prénom']} ({int(b_tl[1]*100)}%)")
    if len(scores_tech) > nb_tech:
        backups = scores_tech[nb_tech:nb_tech+2]
        for b_id, b_sc in backups:
            emp_b = df_emp[df_emp["ID_Employé"] == b_id].iloc[0]
            print(f"  ⚠️  Backup Tech: {emp_b['Nom']} {emp_b['Prénom']} ({int(b_sc*100)}%)")

    # Véhicule
    veh_dispo = df_veh[(df_veh["Statut_Dispo"] == "Disponible") & (df_veh["Statut_Visite"] == "🟢 OK")]
    if len(veh_dispo) > 0:
        veh = veh_dispo.sort_values(["Jawaz","Places"], ascending=[False,False]).iloc[0]
        print(f"\n  🚗 Véhicule : {veh['Marque_Modèle']} ({veh['Immatriculation']})  Jawaz:{veh['Jawaz']}  Places:{veh['Places']}")
    else:
        veh = None
        print("  🚗 Aucun véhicule disponible")

    # Coût & marge
    tjm_total = sum(int(df_emp[df_emp["ID_Employé"] == e].iloc[0]["TJM_MAD"]) for e,_ in equipe)
    nb_jours  = (date_fin - date_debut).days if pd.notna(date_debut) and pd.notna(date_fin) else 20
    cout_eq   = tjm_total * nb_jours
    fact_max  = budget * (1 + nb_tech) * nb_jours
    marge     = ((fact_max - cout_eq) / fact_max * 100) if fact_max > 0 else 0

    print(f"\n  💰 TJM équipe : {tjm_total} MAD/j  |  Durée : {nb_jours}j")
    print(f"  📈 Coût : {cout_eq:,} MAD  |  Marge projetée : {marge:.1f}%")

    return {
        "proj_id":   proj_id,
        "equipe":    equipe,
        "vehicule":  veh,
        "tjm_total": tjm_total,
        "marge":     round(marge, 1),
        "nb_jours":  nb_jours,
        "proj_data": proj,
    }

# ══════════════════════════════════════════════════════════════
# 7. DATA AUGMENTATION — RETRAIN APRÈS AFFECTATION ✨
# ══════════════════════════════════════════════════════════════

def valider_et_augmenter(result, df_emp, df_proj, df_mis, vectorizer, note_simulee=None):
    """
    Quand le manager valide une affectation :
    1. Ajoute les nouvelles missions dans df_mis (data augmentation)
    2. Recalcule les features avec la nouvelle donnée
    3. Réentraîne le modèle (incremental refit)

    note_simulee : None = on simule une bonne note (pour demo)
    Retourne le nouveau modèle et df_mis mis à jour.
    """
    print(f"\n{'═'*58}")
    print("  🔄 DATA AUGMENTATION — Validation manager reçue")
    print(f"{'─'*58}")

    proj = result["proj_data"]
    proj_id  = result["proj_id"]
    equipe   = result["equipe"]
    nb_jours = result["nb_jours"]
    date_debut = pd.to_datetime(proj["Date_Début"], format="%d/%m/%Y", errors="coerce")
    date_fin   = pd.to_datetime(proj["Date_Fin"],   format="%d/%m/%Y", errors="coerce")

    nouvelles_lignes = []
    mission_id_start = int(df_mis["ID_Mission"].str.replace("MIS-","").str.replace("-","").str[-4:].max()) + 1 if len(df_mis) > 0 else 1

    for i, (emp_id, score_pred) in enumerate(equipe):
        emp = df_emp[df_emp["ID_Employé"] == emp_id].iloc[0]
        role_label = "Team Leader" if i == 0 else "Technicien"

        # Note simulée basée sur le score prédit + légère variance
        # En production : note réelle saisie par le manager après la mission
        if note_simulee:
            note = note_simulee
        else:
            # Score 0→1 → note 3.5→5.0 + bruit
            note_base = 3.5 + score_pred * 1.5
            note = round(min(5.0, max(1.0, note_base + np.random.normal(0, 0.15))), 2)

        incidents = 1 if np.random.random() < 0.05 else 0  # 5% chance incident

        # Compétences utilisées = intersection
        emp_skills = str(emp.get("Compétences_Techniques",""))
        proj_skills = str(proj.get("Compétences_Requises",""))
        emp_list  = [x.strip() for x in emp_skills.split(",")]
        proj_list = [x.strip() for x in proj_skills.split(",")]
        comp_util = ", ".join([c for c in emp_list if c in proj_list]) or emp_skills[:30]

        nouvelle_ligne = {
            "ID_Mission":         f"MIS-{mission_id_start + i:04d}",
            "ID_Projet":          proj_id,
            "Intitulé":           proj.get("Intitulé",""),
            "Client":             proj.get("Client",""),
            "Ville":              proj.get("Ville",""),
            "Date_Début":         proj["Date_Début"] if isinstance(proj["Date_Début"], str) else date_debut.strftime("%d/%m/%Y"),
            "Date_Fin":           proj["Date_Fin"] if isinstance(proj["Date_Fin"], str) else date_fin.strftime("%d/%m/%Y"),
            "ID_Employé":         emp_id,
            "Nom_Employé":        f"{emp['Nom']} {emp['Prénom']}",
            "Rôle_Mission":       role_label,
            "TJM_Appliqué":       int(emp.get("TJM_MAD", 0)),
            "Note_Manager":       note,
            "Note_Client":        round(note + np.random.normal(0, 0.1), 2),
            "Incidents":          incidents,
            "Compétences_Utilisées": comp_util,
            "Source_Affectation": "IA_V2",  # traçabilité : affecté par le moteur IA
        }
        nouvelles_lignes.append(nouvelle_ligne)
        print(f"  + Mission ajoutée : {emp_id} | {role_label} | Note: {note}")

    # Ajouter au dataframe missions
    df_nouvelles = pd.DataFrame(nouvelles_lignes)
    df_mis_updated = pd.concat([df_mis, df_nouvelles], ignore_index=True)

    print(f"\n  📊 Missions avant : {len(df_mis)}  →  après : {len(df_mis_updated)}")

    # Reconstruire features et réentraîner
    print("  🧠 Réentraînement du modèle avec les nouvelles données...")
    df_feat_new = build_features(df_emp, df_proj, df_mis_updated, vectorizer)
    df_feat_new.to_csv(FEATURES_PATH, index=False)

    new_model = train_model(df_feat_new)
    joblib.dump(new_model, MODEL_PATH)

    print(f"\n  ✅ Modèle mis à jour et sauvegardé → {MODEL_PATH}")
    print(f"  ✅ Features sauvegardées → {FEATURES_PATH}")
    print(f"  ✅ Traçabilité : {len(nouvelles_lignes)} nouvelles missions marquées 'IA_V2'")

    return new_model, df_mis_updated

# ══════════════════════════════════════════════════════════════
# 8. MAIN — PIPELINE COMPLET
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 58)
    print("  SIB Smart Matching — Modèle V2")
    print("  Skill Cosine + Ranking Target + Data Augmentation")
    print("=" * 58)

    # Chargement
    print("\n📂 Chargement données ERP...")
    df_emp, df_proj, df_mis, df_disp, df_veh, df_mat = load_data()
    print(f"  Employés: {len(df_emp)} | Projets: {len(df_proj)} | Missions: {len(df_mis)}")

    # Vectorizer
    print("\n🔤 Construction vectorizer compétences...")
    vectorizer = build_skill_vectorizer(df_emp, df_proj)
    print(f"  Vocabulaire: {len(vectorizer.vocabulary_)} compétences uniques")

    # Features
    print("\n⚙️  Feature engineering...")
    df_feat = build_features(df_emp, df_proj, df_mis, vectorizer)
    df_feat.to_csv(FEATURES_PATH, index=False)

    # Entraînement
    print("\n🧠 Entraînement XGBoost...")
    model = train_model(df_feat)
    joblib.dump(model, MODEL_PATH)

    # Test sur les 3 projets "À affecter"
    projets_cibles = ["PROJ-C004", "PROJ-C005", "PROJ-C006"]
    resultats = {}

    print("\n\n🎯 AFFECTATION DES PROJETS EN ATTENTE")
    for proj_id in projets_cibles:
        r = affecter_projet(proj_id, df_emp, df_proj, df_mis, df_disp, df_veh, df_mat, vectorizer, model)
        if r:
            resultats[proj_id] = r

    # ── DEMO DATA AUGMENTATION ──────────────────────────────
    # Simuler : manager valide PROJ-C004 → données ajoutées → modèle retrain
    print("\n\n📥 SIMULATION : Manager valide PROJ-C004")
    print("   (en production : déclenché automatiquement après validation)")

    if "PROJ-C004" in resultats:
        model_updated, df_mis_updated = valider_et_augmenter(
            resultats["PROJ-C004"], df_emp, df_proj, df_mis, vectorizer
        )

        # Réaffecter PROJ-C005 avec le modèle mis à jour pour voir la différence
        print("\n\n🔁 PROJ-C005 réaffecté avec modèle mis à jour :")
        affecter_projet("PROJ-C005", df_emp, df_proj, df_mis_updated,
                        df_disp, df_veh, df_mat, vectorizer, model_updated)

    # Résumé
    print("\n\n" + "=" * 58)
    print("  RÉSUMÉ FINAL")
    print("=" * 58)
    df_feat_final = pd.read_csv(FEATURES_PATH)
    print(f"  Missions historiques   : {len(df_mis)} → {len(df_mis_updated) if 'PROJ-C004' in resultats else len(df_mis)}")
    print(f"  Features training rows : {len(df_feat_final)}")
    print(f"  Skill_Score > 0        : {(df_feat_final['skill_cosine'] > 0).mean()*100:.0f}% des lignes")
    print(f"  Modèle sauvegardé      : {MODEL_PATH}")
    print(f"\n  🔄 Data Augmentation : à chaque affectation validée,")
    print(f"     le modèle apprend automatiquement de la nouvelle mission.")
