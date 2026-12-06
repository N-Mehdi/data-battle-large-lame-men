"""Interface d'identification de la nacre : déposer un dossier d'images, lire la réponse rang par rang.

    streamlit run app/app.py
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import moteur as m

NOMS = {"classe": "Classe", "ordre": "Ordre", "famille": "Famille", "genre": "Genre", "espece": "Espèce"}
COULEURS = {  # décision -> (fond, texte)
    "tranché": ("#1b7f5c", "#ffffff"),
    "déduit par élimination": ("#2a7f9e", "#ffffff"),
    "hésitation": ("#d98a1f", "#ffffff"),
    "aucun taxon connu ne convient": ("#b5483a", "#ffffff"),
    "non calibrable": ("#7a7f87", "#ffffff"),
    "non lu": ("#e3e6ea", "#4a4f57"),
    "non rendu": ("#e3e6ea", "#4a4f57"),
    "non appris": ("#e3e6ea", "#4a4f57"),
}
EXPLICATIONS = {
    "tranché": "un seul taxon dépasse le seuil : le modèle répond et descend au rang suivant",
    "déduit par élimination": "aucun taxon appris n'est retenu, mais il ne reste qu'un taxon connu possible (monde clos)",
    "hésitation": "plusieurs taxons restent possibles : la réponse s'arrête ici",
    "aucun taxon connu ne convient": "aucun taxon ne dépasse le seuil : la réponse s'arrête ici",
    "non calibrable": "trop peu de coquillages de calibrage pour ce rang",
    "non lu": "un rang au-dessus n'a pas été tranché : ce rang n'est pas lu",
    "non rendu": "rang calculé mais non rendu dans la réponse (réglage « dernier rang rendu »)",
    "non appris": "le modèle n'a appris aucun taxon à ce rang",
}
JEU_PAR_DEFAUT = m.DEPOT / "data" / "dataset_jury"  # emplacement prévu des données : voir data/README.md

st.set_page_config(page_title="Nacre · identification", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1350px;}
      .fil {display:flex; flex-wrap:wrap; align-items:center; gap:.35rem; margin:.2rem 0 .6rem 0;}
      .maillon {padding:.3rem .75rem; border-radius:999px; font-weight:600; font-size:1.02rem;}
      .fleche {color:#9aa0a8; font-size:1.1rem;}
      .badge {display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.8rem; font-weight:600;}
      .rang {font-size:.78rem; letter-spacing:.06em; text-transform:uppercase; color:#7a7f87; margin-bottom:.1rem;}
      .petit {color:#6b7079; font-size:.86rem;}
      .etape {font-size:.8rem; letter-spacing:.08em; text-transform:uppercase; color:#1b7f5c; font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)


def fr(x, nd: int = 2) -> str:
    return "–" if x is None or pd.isna(x) else f"{x:.{nd}f}".replace(".", ",")


def pct(x) -> str:
    return "–" if x is None else f"{round(100 * x)} %"


def badge(decision: str) -> str:
    fond, texte = COULEURS.get(decision, ("#e3e6ea", "#4a4f57"))
    return f'<span class="badge" style="background:{fond};color:{texte}">{decision}</span>'


@st.cache_resource(show_spinner="Chargement du modèle…")
def modele(chemin: str, _mtime: float) -> dict:
    return m.charger_modele(Path(chemin))


@st.cache_resource(show_spinner="Chargement du réseau de description (DINOv2)…")
def extracteur(spec: str):
    return m.creer_extracteur(spec)


# ------------------------------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Réglages")
    modeles = m.lister_modeles()
    if not modeles:
        st.error("Aucun modèle .joblib trouvé dans `modeles/`.")
        st.stop()
    choix = st.selectbox("Modèle", modeles, format_func=lambda p: p.stem,
                         help="Fichiers .joblib de `modeles/` (dépôt) et de `modeles_locaux/` (à côté du dépôt).")
    paquet = modele(str(choix), choix.stat().st_mtime)
    appris = m.appris(paquet)
    st.caption(f"{len(paquet['ref_ind'])} coquillages d'apprentissage · description `{paquet['spec'].split(':')[0]}`")

    st.subheader("Règle de décision")
    g_classe = st.select_slider("Garantie à la classe", [0.95, 0.90, 0.85, 0.80, 0.75, 0.70], value=0.90, format_func=pct,
                                help="Part des coquillages connus dont la vraie classe doit rester retenue. Plus elle est haute, plus le seuil est bas et plus le modèle hésite.")
    g_suite = st.select_slider("Garantie aux rangs suivants", [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60], value=0.75, format_func=pct)
    jusqu_a = st.selectbox("Dernier rang rendu", list(m.NIVEAUX), index=list(m.NIVEAUX).index("genre"), format_func=NOMS.get,
                           help="L'espèce est apprise sur un seul lot par espèce : l'équipe ne la revendique pas.")
    monde_clos = st.toggle("Monde clos", value=True,
                           help="Suppose qu'aucun taxon nouveau n'est présent : quand aucun taxon appris n'est retenu, le modèle raisonne par élimination parmi les taxons connus.")
    with st.expander("Taxons appris par ce modèle"):
        for n in m.NIVEAUX:
            st.markdown(f"**{NOMS[n]}** : " + (", ".join(appris[n]) if n in appris else "aucun"))

# ------------------------------------------------------------------------------------------- 1. données
st.title("Identification de la nacre")
st.caption("Déposez un dossier d'images micro (et macro) avec son tableau .csv : le modèle rend, rang par rang, le taxon retenu, sa probabilité et ce qui l'a fait s'arrêter.")

st.markdown('<div class="etape">1 · Données à identifier</div>', unsafe_allow_html=True)
st.info("Mettez en premier le coquillage 20_6 : c'est le plus renseigné (images micro et macro), il donne les résultats "
        "les plus détaillés. Vous pouvez ensuite mettre les autres coquillages.", icon="💡")
onglet_local, onglet_depot = st.tabs(["Dossier sur cet ordinateur", "Déposer un dossier"])

with onglet_local:
    st.markdown('<span class="petit">Le plus rapide : rien n\'est copié. Le dossier contient `micro/`, éventuellement `macro/`, et un tableau .csv (une ligne par image), comme `dataset_jury`.</span>', unsafe_allow_html=True)
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    chemin = c1.text_input("Chemin du dossier", value=str(JEU_PAR_DEFAUT) if JEU_PAR_DEFAUT.exists() else "")
    if c2.button("Charger", use_container_width=True, type="primary"):
        if chemin and Path(chemin).expanduser().is_dir():
            st.session_state["racine"] = str(Path(chemin).expanduser())
            st.session_state.pop("resultats", None)
        else:
            st.error("Ce dossier n'existe pas.")

with onglet_depot:
    st.markdown('<span class="petit">Glissez le dossier entier (images .tif et tableau .csv). Les fichiers sont copiés dans `app_travail/depots/`. Sans tableau, chaque sous-dossier est lu comme un coquillage.</span>', unsafe_allow_html=True)
    try:
        fichiers = st.file_uploader("Dossier à identifier", accept_multiple_files="directory", label_visibility="collapsed")
    except Exception:  # version de Streamlit sans dépôt de dossier
        fichiers = st.file_uploader("Fichiers à identifier", accept_multiple_files=True, label_visibility="collapsed")
    if fichiers and st.button("Utiliser ces fichiers", type="primary"):
        cle = hashlib.sha1("|".join(sorted(f"{f.name}:{f.size}" for f in fichiers)).encode()).hexdigest()[:12]
        depot = m.TRAVAIL / "depots" / cle
        for f in fichiers:
            cible = depot / f.name
            cible.parent.mkdir(parents=True, exist_ok=True)
            if not cible.exists():
                cible.write_bytes(f.getbuffer())
        tableaux = sorted(depot.rglob("*.csv"), key=lambda p: (len(p.parts), "dictionnaire" in p.name))
        st.session_state["racine"] = str(tableaux[0].parent if tableaux else depot)
        st.session_state.pop("resultats", None)

if "racine" not in st.session_state:
    st.info("Choisissez un dossier pour commencer.")
    st.stop()

racine = Path(st.session_state["racine"])
try:
    images, avec_tableau = m.inventaire(racine)
except Exception as e:
    st.error(f"Impossible de lire ce dossier : {e}")
    st.stop()

# ------------------------------------------------------------------------------------------- 2. coquillages
st.markdown('<div class="etape">2 · Coquillages trouvés</div>', unsafe_allow_html=True)
resume = m.resume_coquillages(images, racine, paquet["spec"])
resume = resume[resume["Images micro"] > 0].reset_index(drop=True)
if resume.empty:
    st.error("Aucune image micro lisible dans ce dossier : le modèle identifie à partir de la micro.")
    st.stop()
st.caption(f"`{racine}` · " + ("tableau .csv lu" if avec_tableau else "pas de tableau : un sous-dossier = un coquillage")
           + f" · {len(resume)} coquillage(s), {int(resume['Images micro'].sum())} images micro, {int(resume['Images macro'].sum())} images macro")
resume.insert(0, "À identifier", True)
edite = st.data_editor(
    resume, hide_index=True, use_container_width=True, key=f"sel_{racine}", disabled=[c for c in resume.columns if c != "À identifier"],
    column_config={"À identifier": st.column_config.CheckboxColumn(help="Décochez les coquillages à laisser de côté.", width="small"),
                   "Déjà décrit": st.column_config.CheckboxColumn(help="Descriptions déjà en cache : l'identification est immédiate."),
                   "Fichiers manquants": st.column_config.NumberColumn(help="Lignes du tableau sans fichier sur le disque.")},
)
choisis = edite[edite["À identifier"]]
if choisis.empty:
    st.info("Cochez au moins un coquillage.")
    st.stop()
a_decrire = int(choisis.loc[~choisis["Déjà décrit"], "Images micro"].sum())
avec_macro = bool((choisis["Images macro"] > 0).any())
c1, c2, c3 = st.columns([2.2, 2, 1.3], vertical_alignment="center")
c1.markdown(f"**{len(choisis)} coquillage(s) à identifier** sur {len(resume)}")
utiliser_macro = c2.toggle("Lire la réflectance macro", value=avec_macro, disabled=not avec_macro,
                           help="Calcule l'indice d'iridescence à partir des images macro ; il peut écarter un ordre (règle physique de l'équipe).")
lancer = c3.button("Identifier", type="primary", use_container_width=True)
if a_decrire:
    st.caption(f"{a_decrire} image(s) micro à décrire : environ {max(1, round(a_decrire * 6.5 / 60))} min sur ce processeur (6 à 7 s par image). Les descriptions sont gardées en cache.")

# ------------------------------------------------------------------------------------------- 3. calcul
if lancer:
    ids = [str(i) for i in choisis["Coquillage"]]
    debut = time.time()
    irid: dict[str, float] = {}
    macro_info: dict[str, dict] = {}
    with st.status("Identification en cours…", expanded=True) as etat:
        barre = st.progress(0.0)
        ext = None
        for k, i in enumerate(ids):
            if not m.cache_pret(racine, i, paquet["spec"]):
                ext = ext or extracteur(paquet["spec"])
                n = int(choisis.loc[choisis["Coquillage"] == i, "Images micro"].iloc[0])
                ligne = st.empty()
                ligne.write(f"**{i}** · description de {n} images micro…")
                m.decrire_micro(images, racine, i, paquet["spec"], ext,
                                rappel=lambda a, b, ligne=ligne, i=i: ligne.write(f"**{i}** · images micro décrites : {a} / {b}"))
                ligne.write(f"**{i}** · {n} images micro décrites")
            if utiliser_macro and int(choisis.loc[choisis["Coquillage"] == i, "Images macro"].iloc[0]):
                ligne = st.empty()
                try:
                    info = m.iridescence_macro(images, racine, i, rappel=lambda a, b, ligne=ligne, i=i: ligne.write(f"**{i}** · images macro lues : {a} / {b}"))
                    if info:
                        irid[i], macro_info[i] = info["iridescence"], info
                        ligne.write(f"**{i}** · iridescence macro : {fr(info['iridescence'])} ({info['n_angles']} angles)")
                except Exception as e:
                    ligne.warning(f"{i} : réflectance macro non calculée ({type(e).__name__} : {e})")
            barre.progress((k + 1) / len(ids))
        meta, X = m.charger_descriptions(racine, ids, paquet["spec"])
        st.session_state["resultats"] = m.identifier(paquet, meta, X, irid, alpha_classe=1 - g_classe, alpha=1 - g_suite,
                                                     jusqu_a=jusqu_a, monde_clos=monde_clos)
        st.session_state["macro_info"] = macro_info
        st.session_state["contexte"] = dict(modele=choix.stem, g_classe=g_classe, g_suite=g_suite, jusqu_a=jusqu_a, monde_clos=monde_clos,
                                            racine=str(racine))
        etat.update(label=f"Identification terminée en {time.time() - debut:.0f} s", state="complete", expanded=False)

if "resultats" not in st.session_state:
    st.stop()

resultats: dict[str, dict] = st.session_state["resultats"]
ctx = st.session_state["contexte"]
arbre = m.arbre_connu(paquet)

# ------------------------------------------------------------------------------------------- 4. résultats
st.markdown('<div class="etape">3 · Réponses</div>', unsafe_allow_html=True)
if (ctx["modele"], ctx["g_classe"], ctx["g_suite"], ctx["jusqu_a"], ctx["monde_clos"]) != (choix.stem, g_classe, g_suite, jusqu_a, monde_clos):
    st.warning("Les réglages ont changé depuis ce calcul : cliquez sur « Identifier » pour les appliquer (immédiat, les descriptions sont en cache).")
st.caption(f"Modèle `{ctx['modele']}` · garantie {pct(ctx['g_classe'])} à la classe, {pct(ctx['g_suite'])} ensuite · réponse rendue jusqu'au rang « {NOMS[ctx['jusqu_a']].lower()} » · "
           + ("monde clos" if ctx["monde_clos"] else "monde ouvert"))

synthese = m.tableau_resume(resultats)
st.dataframe(synthese[["Coquillage", "Réponse", "Niveau atteint", "Hésite entre", "Macro", "Images micro", "Rang de nouveauté"]],
             hide_index=True, use_container_width=True,
             column_config={"Rang de nouveauté": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f",
                                                                                 help="Proche de 0 : le coquillage ressemble peu à ce que le modèle connaît.")})
st.download_button("Télécharger le tableau complet (.csv)", synthese.to_csv(index=False).encode("utf-8"), "reponses_nacre.csv", "text/csv")


def graphe(r: dict) -> str:
    """Arbre taxonomique connu, en DOT : probabilité du modèle sur chaque taxon appris, chemin retenu en vert."""
    chemin = m.chemin_reponse(r)
    sur_chemin = {(n, t) for n, t in zip(m.NIVEAUX, chemin)}
    L = ['digraph G {', 'rankdir=LR; bgcolor="transparent"; nodesep=0.16; ranksep=0.55; newrank=true;',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.12,0.06", color="#c9ced6", fillcolor="#ffffff"];',
         'edge [color="#c9ced6", arrowsize=0.6];',
         f'racine [label="Coquillage\\n{r["id_ind"]}", shape=box, fillcolor="#20242b", fontcolor="#ffffff", color="#20242b"];']
    for n in m.NIVEAUX:
        d = r["niveaux"][n]
        probas = dict(d["probas"])
        titre = NOMS[n] + (f"\\nseuil {fr(d['seuil'])} · garantie {pct(d['garantie'])}" if d["appris"] and d["seuil"] is not None else "")
        titre += "\\n(non rendu)" if d["decision"] == "non rendu" else ""
        k = m.NIVEAUX.index(n)
        au_dessus = chemin[k - 1] if k and len(chemin) >= k else None
        L.append(f'subgraph cluster_{n} {{ label="{titre}"; fontname="Helvetica"; fontsize=10; fontcolor="#7a7f87"; color="#eceef1"; style="rounded";')
        for t in sorted(arbre[n], key=lambda t: (arbre[n][t] or "", t)):
            p = probas.get(t)
            nom = f"{n}__{t}".replace(" ", "_").replace("-", "_")
            if (n, t) in sur_chemin:
                style = 'fillcolor="#1b7f5c", fontcolor="#ffffff", color="#1b7f5c", penwidth=2'
            elif t in d["ecartes_macro"]:
                style = 'fillcolor="#fbeae7", fontcolor="#b5483a", color="#b5483a", style="rounded,filled,dashed"'
            elif p is None:
                style = 'fillcolor="#f6f7f9", fontcolor="#a3a8b0", color="#dfe2e7", style="rounded,filled,dashed"'
            else:
                teinte = int(255 - 95 * p)
                style = f'fillcolor="#{teinte:02x}{min(255, teinte + 12):02x}ff", fontcolor="#20242b"'
            if p is not None and (n, t) not in sur_chemin and t not in d["ecartes_macro"] and au_dessus and arbre[n][t] != au_dessus:
                style = 'fillcolor="#f6f7f9", fontcolor="#8a9099", color="#dfe2e7"'  # hors de la branche retenue
            sous = fr(p) if p is not None else "non appris"
            if t in d["ecartes_macro"]:
                sous += " · écarté (macro)"
            L.append(f'"{nom}" [label="{t}\\n{sous}", {style}];')
        L.append("}")
    for n in m.NIVEAUX:
        k = m.NIVEAUX.index(n)
        for t, parent in arbre[n].items():
            nom = f"{n}__{t}".replace(" ", "_").replace("-", "_")
            origine = "racine" if parent is None else f"{m.NIVEAUX[k - 1]}__{parent}".replace(" ", "_").replace("-", "_")
            attributs = 'color="#1b7f5c", penwidth=2.4' if (n, t) in sur_chemin else ""
            L.append(f'"{origine}" -> "{nom}" [{attributs}];')
    L.append("}")
    return "\n".join(L)


def fiche(r: dict) -> None:
    chemin = m.chemin_reponse(r)
    # --- fil de la réponse
    maillons = []
    for n, t in zip(m.NIVEAUX, chemin):
        fond, texte = COULEURS.get(r["niveaux"][n]["decision"], COULEURS["tranché"])
        p = dict(r["niveaux"][n]["probas"]).get(t)
        maillons.append(f'<span class="maillon" style="background:{fond};color:{texte}" title="{NOMS[n]} · {r["niveaux"][n]["decision"]}">{t}'
                        + (f' <span style="opacity:.8;font-weight:500">{fr(p)}</span>' if p is not None else "") + "</span>")
    if not maillons:
        maillons = ['<span class="maillon" style="background:#b5483a;color:#fff">indéterminé</span>']
    st.markdown('<div class="fil">' + '<span class="fleche">›</span>'.join(maillons) + "</div>", unsafe_allow_html=True)
    if r["hesite_entre"]:
        st.markdown(f"**Arrêt :** hésite entre {r['hesite_entre'].split(' : ', 1)[-1]} ({r['hesite_entre'].split(' : ', 1)[0]}).")

    c = st.columns(5)
    c[0].metric("Rang atteint", NOMS.get(r["niveau_atteint"], "aucun"))
    c[1].metric("Images micro", r["n_images"])
    c[2].metric("Ressemblance au plus proche connu", fr(r["sim_hors_lot"]), help="Similarité cosinus avec le coquillage d'apprentissage le plus ressemblant, hors de son lot. 1 = identique.")
    c[3].metric("Rang de nouveauté", fr(r["rang_nouveaute"]), help="Part des coquillages d'apprentissage aussi isolés que celui-ci. Sous 0,10 : peut-être un taxon que le modèle ne connaît pas.")
    c[4].metric("Iridescence macro", fr(r["iridescence"]) if r["iridescence"] is not None else "pas de macro",
                help=f"Déplacement de la couleur avec l'angle d'éclairage. Seuil de la règle : {fr(r['seuil_macro'])}.")
    if r["rang_nouveaute"] <= 0.10:
        st.warning("Coquillage isolé : il ressemble peu à ce que le modèle connaît. La réponse peut désigner le taxon connu le plus proche d'un taxon absent de l'apprentissage.")
    if r["effet_macro"] == "contredit":
        st.warning(f"La réflectance macro contredit la micro. Micro seule : {r['reponse_micro']}. Réponse rendue : {r['reponse']}.")
    elif r["effet_macro"] in ("confirme", "précise"):
        st.success(f"La réflectance macro {r['effet_macro']} la lecture micro.")

    # --- arborescence
    st.markdown("##### Arborescence")
    st.graphviz_chart(graphe(r), use_container_width=True)
    st.markdown('<span class="petit">Chaque case porte la probabilité donnée par le modèle à ce rang (les rangs sont lus séparément, les probabilités ne se multiplient pas). '
                'Vert : chemin rendu. Bleu : d\'autant plus foncé que la probabilité est haute. Gris plein : taxon hors de la branche retenue. Pointillé gris : taxon connu mais non appris (moins de 3 coquillages). '
                'Pointillé rouge : écarté par la réflectance macro.</span>', unsafe_allow_html=True)

    # --- détail par rang
    st.markdown("##### Rang par rang")
    for n in m.NIVEAUX:
        d = r["niveaux"][n]
        with st.container(border=True):
            g, dr = st.columns([1.15, 2.6], vertical_alignment="top")
            with g:
                st.markdown(f'<div class="rang">{NOMS[n]}</div>', unsafe_allow_html=True)
                rendu = dict(zip(m.NIVEAUX, chemin)).get(n)
                st.markdown(f"#### {rendu or '—'}")
                st.markdown(badge(d["decision"]), unsafe_allow_html=True)
                st.markdown(f'<span class="petit">{EXPLICATIONS.get(d["decision"], "")}</span>', unsafe_allow_html=True)
                if d["seuil"] is not None and d["appris"]:
                    st.markdown(f'<span class="petit">Seuil pour retenir un taxon : <b>{fr(d["seuil"])}</b> (garantie {pct(d["garantie"])})</span>', unsafe_allow_html=True)
                if d["note"]:
                    st.markdown(f'<span class="petit">{d["note"]}</span>', unsafe_allow_html=True)
            with dr:
                if not d["probas"]:
                    st.markdown('<span class="petit">Aucun taxon appris à ce rang.</span>', unsafe_allow_html=True)
                    continue
                t = pd.DataFrame(d["probas"], columns=["Taxon", "Probabilité"])
                t["Au-dessus du seuil"] = t["Probabilité"] >= (d["seuil"] or 0) - 1e-9 if d["seuil"] is not None else False
                k = m.NIVEAUX.index(n)
                au_dessus = chemin[k - 1] if k and len(chemin) >= k else None
                hors = {x for x in t["Taxon"] if au_dessus and arbre[n].get(x) not in (None, au_dessus)}
                t["Statut"] = ["retenu" if x in d["retenus"] else "écarté par la macro" if x in d["ecartes_macro"]
                               else "hors de la branche retenue" if x in hors else "" for x in t["Taxon"]]
                st.dataframe(t, hide_index=True, use_container_width=True,
                             column_config={"Probabilité": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})

    with st.expander("Coquillages d'apprentissage les plus ressemblants"):
        st.write(r["plus_proches"])
        st.markdown('<span class="petit">Entre parenthèses : ordre et genre du voisin, puis similarité.</span>', unsafe_allow_html=True)
    info = st.session_state.get("macro_info", {}).get(r["id_ind"])
    if info:
        with st.expander(f"Réflectance macro · {info['n_images']} images, {info['n_angles']} angles"):
            courbe = info["courbe"].rename(columns={"angle_illumination": "Angle d'éclairage (°)", "L_moy": "Clarté L*", "chroma_moy": "Chroma"})
            st.line_chart(courbe.set_index("Angle d'éclairage (°)")[["Clarté L*", "Chroma"]])
            if info["illisibles"]:
                st.warning(f"{len(info['illisibles'])} image(s) macro illisible(s) ignorée(s).")


st.markdown("#### Détail par coquillage")
ids = list(resultats)
onglets = st.tabs(ids)
for onglet, i in zip(onglets, ids):
    with onglet:
        fiche(resultats[i])
