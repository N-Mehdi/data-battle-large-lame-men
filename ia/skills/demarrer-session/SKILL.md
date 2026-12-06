---
name: demarrer-session
description: Au début d'une session Claude sur ce dépôt : synchronise git et repère sa tâche, sans lire plus que nécessaire.
---

# Démarrer une session

1. `git pull --rebase`.
2. Rôle donné par l'humain (`data-juge`, `micro`, `macro`) ; sinon le demander.
3. Lire `memory/TASKS.md`, prendre une tâche de son rôle en ajoutant `@rôle`, commit + push tout de suite.
4. Lire le reste seulement si utile : ta section de `docs/pistes-par-role.md`, `docs/modeles.md`, `memory/RESULTS.md` (dernières lignes), le carnet d'un autre rôle si tu dépends de son code.
