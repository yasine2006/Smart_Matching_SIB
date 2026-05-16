"""
SIB Smart Matching V3 — Backend complet
Workflow : Input projet → Match IA → Valider → Tout se met à jour
"""

import os, json, warnings
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
from flask import Flask, jsonify, request, send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH    = os.path.join(BASE_DIR, 'data', 'SIB_Data_Complete_Etape1_Big.xlsx')
MODEL_PATH    = os.path.join(BASE_DIR, 'data', 'sib_model_v2.pkl')
LOG_PATH = os.path.join(BASE_DIR, 'data', 'affectations_log.json')

app = Flask(__name__, static_folder='static', static_url_path='')

FEATURE_COLS = [
    "skill_cosine","match_ratio","expertise","proximite","permis","role",
    "avg_perf_hist","nb_missions_hist","taux_incident","tjm_ratio","nb_mis_client","type_match"
]
expertise_map     = {"Junior":1,"Intermédiaire":2,"Senior":3,"Expert":4}
villes_distance   = {"Casablanca":0,"Rabat":1,"Tanger":2,"Fès":3,"Marrakech":4,"Agadir":5}

# ── Helpers ───────────────────────────────────────────────────

def load_sheets():
    xl = pd.ExcelFile(EXCEL_PATH)
    df_emp  = xl.parse("👥 Employés")
    df_mis  = xl.parse("📁 Missions Historique")
    df_disp = xl.parse("📅 Disponibilités")
    df_veh  = xl.parse("🚗 Véhicules")
    df_mat  = xl.parse("📦 Matériel")
    return df_emp, df_mis, df_disp, df_veh, df_mat

def save_sheets(df_emp, df_mis, df_disp, df_veh, df_mat):
    with pd.ExcelWriter(EXCEL_PATH, engine='openpyxl', mode='a', if_sheet_exists='replace') as w:
        df_emp.to_excel(w,  sheet_name="👥 Employés",          index=False)
        df_mis.to_excel(w,  sheet_name="📁 Missions Historique", index=False)
        df_disp.to_excel(w, sheet_name="📅 Disponibilités",     index=False)
        df_veh.to_excel(w,  sheet_name="🚗 Véhicules",          index=False)
        df_mat.to_excel(w,  sheet_name="📦 Matériel",           index=False)

def build_vec(df_emp):
    def norm(s): return ", ".join([x.strip().lower() for x in str(s).split(",")]) if pd.notna(s) else ""
    corpus = [f"{norm(r.get('Compétences_Techniques',''))}, {norm(r.get('Compétences_Secondaires',''))}" for _, r in df_emp.iterrows()]
    vec = TfidfVectorizer(analyzer="word", token_pattern=r"[^,]+", lowercase=True, strip_accents="unicode")
    vec.fit(corpus)
    return vec

def sim(a, b, vec):
    def norm(s): return ", ".join([x.strip().lower() for x in str(s).split(",")]) if pd.notna(s) else ""
    a, b = norm(a), norm(b)
    if not a or not b: return 0.0
    try:
        v = vec.transform([a, b])
        return float(cosine_similarity(v[0], v[1])[0][0])
    except: return 0.0

def detect_type(s):
    c = str(s).lower()
    if any(x in c for x in ["ftth","fibre","gpon","splicing","fttb","ont","olt"]): return "FTTH"
    if any(x in c for x in ["4g","lte","drive test","radio","rf","antenne"]): return "4G"
    if any(x in c for x in ["câblage","industriel","epi","chemin"]): return "Câblage"
    return "Autre"

def score_emp(emp, proj_skills, budget, ville_proj, client, df_mis, vec, model):
    emp_all = f"{emp.get('Compétences_Techniques','')}, {emp.get('Compétences_Secondaires','')}"
    ss = sim(emp_all, proj_skills, vec)
    plist = [x.strip().lower() for x in proj_skills.split(",") if x.strip()]
    elist = [x.strip().lower() for x in emp_all.split(",") if x.strip()]
    mr = len([s for s in plist if s in elist]) / max(len(plist), 1)
    exp = expertise_map.get(str(emp.get("Niveau_Expertise","Junior")), 1)
    tjm = float(emp.get("TJM_MAD", 500))
    tjm_r = min(tjm / budget, 2.0) if budget > 0 else 1.0
    dist = abs(villes_distance.get(str(emp.get("Ville_Base","")), 3) - villes_distance.get(ville_proj, 3))
    prox = 1 if dist == 0 else (0.5 if dist == 1 else 0)
    permis = 1 if str(emp.get("Permis_Conduire","NON")).upper() == "OUI" else 0
    role_n = 1 if str(emp.get("Rôle_ML","Tech")) == "TL" else 0
    emp_id = emp.get("ID_Employé","")
    em = df_mis[df_mis["ID_Employé"] == emp_id] if len(df_mis) > 0 else pd.DataFrame()
    ap = float(em["Note_Manager"].mean()) if len(em) > 0 else float(emp.get("Score_Performance", 4.0))
    if np.isnan(ap): ap = 4.0
    nm = len(em)
    ti = int(em["Incidents"].sum()) / (nm + 1) if len(em) > 0 else 0
    nc = len(em[em["Client"] == client]) if len(em) > 0 else 0
    tf = 1 if detect_type(proj_skills) in (em["Compétences_Utilisées"].apply(detect_type).tolist() if len(em) > 0 else []) else 0
    X = pd.DataFrame([{"skill_cosine":ss,"match_ratio":mr,"expertise":exp,"proximite":prox,"permis":permis,"role":role_n,
                        "avg_perf_hist":ap,"nb_missions_hist":nm,"taux_incident":ti,"tjm_ratio":tjm_r,"nb_mis_client":nc,"type_match":tf}])
    return float(model.predict(X[FEATURE_COLS].fillna(0))[0])

def is_dispo(emp_id, date_debut, date_fin, df_disp):
    emp_d = df_disp[df_disp["ID_Employé"] == emp_id]
    for _, d in emp_d.iterrows():
        if str(d.get("Type","")) in ("Projet en cours","Congé","Absence"):
            deb = pd.to_datetime(d.get("Date_Début"), format="%d/%m/%Y", errors="coerce")
            fin = pd.to_datetime(d.get("Date_Fin"),   format="%d/%m/%Y", errors="coerce")
            if pd.notna(deb) and pd.notna(fin):
                if not (date_fin < deb or date_debut > fin):
                    return False
    return True

def log_affectation(entry):
    logs = []
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH) as f:
            try: logs = json.load(f)
            except: logs = []
    logs.insert(0, entry)
    with open(LOG_PATH, 'w') as f:
        json.dump(logs[:50], f, ensure_ascii=False, indent=2)

# ── Routes ────────────────────────────────────────────────────

@app.route('/')
def index(): return send_from_directory('static', 'index.html')

@app.route('/api/competences')
def competences():
    """Retourne toutes les compétences disponibles pour l'autocomplete"""
    df_emp, *_ = load_sheets()
    skills = set()
    for _, r in df_emp.iterrows():
        for col in ["Compétences_Techniques","Compétences_Secondaires"]:
            val = r.get(col,"")
            if pd.notna(val):
                for s in str(val).split(","):
                    s = s.strip()
                    if s: skills.add(s)
    return jsonify(sorted(skills))

@app.route('/api/match', methods=['POST'])
def match():
    """
    Body: { intitule, client, ville, date_debut, date_fin, nb_tech, competences, budget }
    Returns: équipe recommandée + véhicule + matériel
    """
    body = request.json
    intitule    = body.get("intitule","Projet SIB")
    client      = body.get("client","Client")
    ville       = body.get("ville","Casablanca")
    date_debut  = pd.to_datetime(body.get("date_debut"), errors="coerce")
    date_fin    = pd.to_datetime(body.get("date_fin"),   errors="coerce")
    nb_tech     = int(body.get("nb_tech", 2))
    competences = body.get("competences","")
    budget      = float(body.get("budget", 650))

    if pd.isna(date_debut) or pd.isna(date_fin):
        return jsonify({"error":"Dates invalides"}), 400

    df_emp, df_mis, df_disp, df_veh, df_mat = load_sheets()

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        return jsonify({"error": f"Modèle introuvable: {str(e)}"}), 500

    vec = build_vec(df_emp)

    tl_list, tech_list = [], []

    for _, emp in df_emp.iterrows():
        emp_id = str(emp.get("ID_Employé",""))
        if str(emp.get("Statut","")).lower() != "actif": continue
        if not is_dispo(emp_id, date_debut, date_fin, df_disp): continue

        sc   = score_emp(emp, competences, budget, ville, client, df_mis, vec, model)
        role = str(emp.get("Rôle_ML","Tech"))
        has_permis = str(emp.get("Permis_Conduire","NON")).upper() == "OUI"

        info = {
            "id":          emp_id,
            "nom":         f"{emp.get('Nom','')} {emp.get('Prénom','')}".strip(),
            "ville":       str(emp.get("Ville_Base","")),
            "tjm":         int(emp.get("TJM_MAD", 0)),
            "expertise":   str(emp.get("Niveau_Expertise","")),
            "permis":      has_permis,
            "score":       round(sc * 100, 1),
            "perf":        float(emp.get("Score_Performance", 0)),
            "nb_missions": int(emp.get("Nb_Missions", 0)),
            "competences": str(emp.get("Compétences_Techniques","")),
        }
        if role == "TL" and has_permis:
            tl_list.append(info)
        elif role == "Tech":
            tech_list.append(info)

    tl_list.sort(key=lambda x: x["score"],   reverse=True)
    tech_list.sort(key=lambda x: x["score"], reverse=True)

    if not tl_list:
        return jsonify({"error":"Aucun Team Leader disponible avec permis valide"}), 200
    if len(tech_list) < nb_tech:
        return jsonify({"error":f"Pas assez de techniciens disponibles ({len(tech_list)} / {nb_tech} requis)"}), 200

    equipe  = tl_list[:1] + tech_list[:nb_tech]
    backups = {"tl": tl_list[1:2], "techs": tech_list[nb_tech:nb_tech+2]}

    # Véhicule disponible
    veh_dispo = df_veh[
        (df_veh["Statut_Dispo"] == "Disponible") &
        (df_veh["Statut_Visite"].astype(str).str.contains("OK"))
    ]
    vehicule = None
    if len(veh_dispo) > 0:
        v = veh_dispo.sort_values(["Jawaz","Places"], ascending=[False,False]).iloc[0]
        vehicule = {
            "id":     str(v.get("ID_Véhicule","")),
            "modele": str(v.get("Marque_Modèle","")),
            "immat":  str(v.get("Immatriculation","")),
            "jawaz":  str(v.get("Jawaz","")),
            "places": int(v.get("Places", 0)),
            "visite": str(v.get("Visite_Tech_Prochaine","")),
        }

    # Matériel disponible
    materiel = []
    for _, m in df_mat.iterrows():
        qte = int(m.get("Quantité_Disponible", 0))
        if qte > 0:
            materiel.append({
                "id":       str(m.get("ID_Article","")),
                "nom":      str(m.get("Désignation","")),
                "type":     str(m.get("Catégorie","")),
                "quantite": qte,
                "besoin":   1 if "EPI" in str(m.get("Catégorie","")) or "Laptop" in str(m.get("Désignation","")) or "SIM" in str(m.get("Désignation","")) else 0,
            })

    # Finances
    tjm_total = sum(e["tjm"] for e in equipe)
    nb_jours  = (date_fin - date_debut).days
    cout_eq   = tjm_total * nb_jours
    fact_est  = budget * (1 + nb_tech) * nb_jours
    marge     = round((fact_est - cout_eq) / fact_est * 100, 1) if fact_est > 0 else 0

    return jsonify({
        "projet": {
            "intitule":    intitule,
            "client":      client,
            "ville":       ville,
            "date_debut":  body.get("date_debut"),
            "date_fin":    body.get("date_fin"),
            "nb_tech":     nb_tech,
            "competences": competences,
            "budget":      budget,
        },
        "equipe":   equipe,
        "backups":  backups,
        "vehicule": vehicule,
        "materiel": materiel,
        "finances": {
            "tjm_total": tjm_total,
            "nb_jours":  nb_jours,
            "cout":      cout_eq,
            "marge":     marge,
        }
    })


@app.route('/api/valider', methods=['POST'])
def valider():
    """
    Valide l'affectation :
    1. Marque les employés comme indisponibles sur la période
    2. Marque le véhicule comme affecté
    3. Retire le matériel du stock
    4. Ajoute les missions dans l'historique
    5. Log l'affectation
    """
    body        = request.json
    projet      = body.get("projet", {})
    equipe_ids  = body.get("equipe_ids", [])
    vehicule_id = body.get("vehicule_id")
    materiel    = body.get("materiel", [])   # [{id, qte_utilisee}]

    intitule   = projet.get("intitule","")
    client     = projet.get("client","")
    ville      = projet.get("ville","")
    date_debut = projet.get("date_debut","")
    date_fin   = projet.get("date_fin","")
    competences= projet.get("competences","")
    budget     = float(projet.get("budget", 650))

    df_emp, df_mis, df_disp, df_veh, df_mat = load_sheets()

    # ── 1. Marquer employés indisponibles ──────────────────────
    nouvelles_dispos = []
    for emp_id in equipe_ids:
        nouvelles_dispos.append({
            "ID_Employé":  emp_id,
            "Type":        "Projet en cours",
            "Date_Début":  date_debut,
            "Date_Fin":    date_fin,
            "Raison_Projet": intitule,
        })

    df_disp_updated = pd.concat([df_disp, pd.DataFrame(nouvelles_dispos)], ignore_index=True)

    # ── 2. Marquer véhicule affecté ────────────────────────────
    df_veh_updated = df_veh.copy()
    if vehicule_id:
        mask = df_veh_updated["ID_Véhicule"].astype(str) == str(vehicule_id)
        df_veh_updated.loc[mask, "Statut_Dispo"] = "En mission"

    # ── 3. Mise à jour stock matériel ──────────────────────────
    df_mat_updated = df_mat.copy()
    for m in materiel:
        mask = df_mat_updated["ID_Article"].astype(str) == str(m["id"])
        qte_utilisee = int(m.get("qte_utilisee", 0))
        if qte_utilisee > 0:
            df_mat_updated.loc[mask, "Quantité_Disponible"] = (
                df_mat_updated.loc[mask, "Quantité_Disponible"].astype(int) - qte_utilisee
            ).clip(lower=0)

    # ── 4. Ajouter missions dans l'historique ──────────────────
    max_id = 0
    if len(df_mis) > 0:
        try:
            nums = df_mis["ID_Mission"].str.extract(r'(\d+)').astype(int)
            max_id = int(nums.max().iloc[0])
        except: max_id = len(df_mis)

    nouvelles_missions = []
    for i, emp_id in enumerate(equipe_ids):
        emp_row = df_emp[df_emp["ID_Employé"] == emp_id]
        if len(emp_row) == 0: continue
        emp = emp_row.iloc[0]
        role_label = "Team Leader" if i == 0 else "Technicien"
        comp_util = ", ".join([
            s.strip() for s in str(emp.get("Compétences_Techniques","")).split(",")
            if s.strip().lower() in competences.lower()
        ]) or str(emp.get("Compétences_Techniques",""))[:50]

        nouvelles_missions.append({
            "ID_Mission":            f"MIS-{max_id + i + 1:04d}",
            "ID_Projet":             f"PROJ-{datetime.now().strftime('%y%m%d%H%M')}",
            "Intitulé":              intitule,
            "Client":                client,
            "Ville":                 ville,
            "Date_Début":            date_debut,
            "Date_Fin":              date_fin,
            "ID_Employé":            emp_id,
            "Nom_Employé":           f"{emp.get('Nom','')} {emp.get('Prénom','')}",
            "Rôle_Mission":          role_label,
            "TJM_Appliqué":          int(emp.get("TJM_MAD", 0)),
            "Note_Manager":          None,
            "Note_Client":           None,
            "Incidents":             0,
            "Compétences_Utilisées": comp_util,
            "Source_Affectation":    "IA_V3",
        })

    df_mis_updated = pd.concat([df_mis, pd.DataFrame(nouvelles_missions)], ignore_index=True)

    # ── 5. Sauvegarder tout ────────────────────────────────────
    try:
        save_sheets(df_emp, df_mis_updated, df_disp_updated, df_veh_updated, df_mat_updated)
    except Exception as e:
        return jsonify({"error": f"Erreur sauvegarde: {str(e)}"}), 500

    # ── 6. Log ─────────────────────────────────────────────────
    entry = {
        "timestamp":   datetime.now().strftime("%d/%m/%Y %H:%M"),
        "projet":      intitule,
        "client":      client,
        "ville":       ville,
        "dates":       f"{date_debut} → {date_fin}",
        "equipe_ids":  equipe_ids,
        "nb_missions": len(nouvelles_missions),
        "vehicule_id": vehicule_id,
        "materiel":    materiel,
        "total_missions_bd": len(df_mis_updated),
    }
    log_affectation(entry)

    return jsonify({
        "success": True,
        "message": f"Affectation validée — {len(equipe_ids)} employés indisponibles, {len(nouvelles_missions)} missions créées",
        "updates": {
            "employes_bloques":   len(equipe_ids),
            "missions_creees":    len(nouvelles_missions),
            "vehicule_affecte":   vehicule_id is not None,
            "materiel_retire":    len([m for m in materiel if m.get("qte_utilisee",0) > 0]),
            "total_missions_bd":  len(df_mis_updated),
        }
    })


@app.route('/api/log')
def get_log():
    if not os.path.exists(LOG_PATH): return jsonify([])
    with open(LOG_PATH) as f:
        try: return jsonify(json.load(f))
        except: return jsonify([])


@app.route('/api/disponibles')
def disponibles():
    """Retourne les employés disponibles aujourd'hui"""
    df_emp, _, df_disp, _, _ = load_sheets()
    aujourd_hui = datetime.now()
    result = []
    for _, emp in df_emp.iterrows():
        if str(emp.get("Statut","")).lower() != "actif": continue
        dispo = is_dispo(str(emp.get("ID_Employé","")), aujourd_hui, aujourd_hui, df_disp)
        result.append({
            "id":    str(emp.get("ID_Employé","")),
            "nom":   f"{emp.get('Nom','')} {emp.get('Prénom','')}",
            "role":  str(emp.get("Rôle_ML","")),
            "dispo": dispo,
        })
    return jsonify(result)


if __name__ == '__main__':
    print("\n" + "="*52)
    print("  SIB Smart Matching V3")
    print("  http://localhost:5000")
    print("="*52 + "\n")
    app.run(debug=True, port=5000)
