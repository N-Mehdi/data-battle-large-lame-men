"""Sensibilité aux seuils : cas jouet sans image."""

import pandas as pd

from nacre.taxo.seuils import rejouer


def test_rejouer_reponse_stable_puis_fragile():
    probas = pd.DataFrame([dict(id_ind="a", niveau="classe", taxon="Bivalve", proba=0.9),
                           dict(id_ind="a", niveau="classe", taxon="Gasteropode", proba=0.1),
                           dict(id_ind="a", niveau="ordre", taxon="Pteriida", proba=0.7),
                           dict(id_ind="a", niveau="ordre", taxon="Veneroida", proba=0.2)])
    parents = {("ordre", "Pteriida"): "Bivalve", ("ordre", "Veneroida"): "Bivalve"}
    regle = dict(seuil=4.0, references_fortes={}, references_faibles={}, ordres_faibles=[])
    stable = dict(classe=dict(scores=[0.3] * 20), ordre=dict(scores=[0.5] * 20))  # seuils fixes : 0,7 et 0,5
    d = rejouer(dict(calibrage=stable, parents=parents, regle_macro=regle), probas, {}, n=50)
    assert len(d) == 1 and d.part.iloc[0] == 1.0 and d.rendue.iloc[0] and d.reponse.iloc[0] == "Bivalve > Pteriida"
    fragile = dict(classe=dict(scores=[0.3] * 20), ordre=dict(scores=[0.5] * 17 + [0.85] * 3))  # Veneroida gardé ou non selon le tirage
    d = rejouer(dict(calibrage=fragile, parents=parents, regle_macro=regle), probas, {}, n=200)
    assert set(d.reponse) == {"Bivalve", "Bivalve > Pteriida"} and abs(d.part.sum() - 1) < 1e-9 and d.part.max() < 1
