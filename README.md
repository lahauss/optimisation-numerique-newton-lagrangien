# Optimisation numérique — Newton, régions de confiance, Lagrangien augmenté

Implémentation en Julia de méthodes numériques d'optimisation sans et avec contraintes, dans le cadre du TP-Projet d'Optimisation Numérique (ENSEEIHT, 2A SN).

**Documentation complète des algorithmes** : voir `doc-projet.pdf`.

## Méthodes implémentées

### Optimisation sans contraintes
- **Méthode de Newton** (`src/newton.jl`) — résolution itérative par direction de Newton, avec critères d'arrêt (condition nécessaire d'ordre 1, stagnation de l'itéré/de la fonction, nombre max d'itérations).
- **Régions de confiance** (`src/regions_de_confiance.jl`) — globalisation de la méthode de Newton, avec résolution du sous-problème par :
  - le **pas de Cauchy** (`src/cauchy.jl`) — solution approchée le long de la direction de plus forte pente.
  - le **gradient conjugué tronqué** (`src/gct.jl`) — solution approchée plus précise, retrouvant asymptotiquement la convergence quadratique de Newton.

### Optimisation avec contraintes
- **Lagrangien augmenté** (`src/lagrangien_augmente.jl`) — résolution de problèmes avec contraintes d'égalité par une suite de sous-problèmes sans contraintes, avec mise à jour des multiplicateurs de Lagrange et du paramètre de pénalité.

## Structure du projet

.
├── doc-projet.pdf              # Documentation détaillée des algorithmes
├── notebooks/                  # Sujets et études numériques
│   ├── newton.ipynb
│   ├── regions_de_confiance.ipynb
│   └── lagrangien_augmente.ipynb
├── src/                        # Implémentation des algorithmes
│   ├── newton.jl
│   ├── regions_de_confiance.jl
│   ├── cauchy.jl
│   ├── gct.jl
│   └── lagrangien_augmente.jl
└── test/                       # Tests unitaires par algorithme
    ├── fonctions_de_tests.jl
    └── tester_*.jl

## Installation

Prérequis : [Julia](https://julialang.org/).

git clone https://github.com/lahauss/optimisation-numerique-newton-lagrangien.git
cd optimisation-numerique-newton-lagrangien
julia

Puis dans le REPL Julia, installer les dépendances si nécessaire via `] instantiate` (si un `Project.toml` est présent).

## Exécution

Ouvrir les notebooks dans l'ordre (Newton -> Régions de confiance -> Lagrangien augmenté) avec Jupyter (kernel Julia) ou IJulia, ou exécuter les tests directement :

julia test/tester_newton.jl
julia test/tester_rc_cauchy.jl
julia test/tester_rc_gct.jl
julia test/tester_lagrangien_augmente.jl

## Auteure

Salma FADEL — ENSEEIHT (N7/INP Toulouse), Groupe B2

## Illustration

![Newton](newton.gif)
