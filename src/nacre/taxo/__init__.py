"""Prédiction hiérarchique (classe > ordre > famille > genre > espèce) avec arrêt quand la confiance manque."""

from .hierarchie import ModeleHierarchique, nouveaute

__all__ = ["ModeleHierarchique", "nouveaute"]
