# Predict the Next Guard Action

Projet de machine learning en Python pour predire la prochaine action d'un gardien a partir d'une sequence d'actions precedente.

## Description

Cette application:
- genere un dataset synthetique de sequences d'actions
- entraine un modele Random Forest
- predit l'action suivante avec un score de confiance
- propose un mode interactif en ligne de commande (CLI)
- sauvegarde les predictions effectuees dans un historique

Actions prises en charge:
- Walk
- Check Cell
- Rest
- Talk

## Fonctionnement

1. Au lancement, l'application cherche un modele deja entraine (`guard_model.pkl`) et un encodeur (`label_encoder.pkl`).
2. Si ces fichiers n'existent pas, elle:
   - genere automatiquement les donnees
   - entraine le modele
   - sauvegarde les artefacts
3. Ensuite, elle ouvre un menu interactif pour faire des predictions.

## Technologies

- Python 3
- NumPy
- scikit-learn (RandomForestClassifier, LabelEncoder)
- JSON / Pickle

## Installation

1. Cloner le projet
2. Installer les dependances:

```bash
pip install numpy scikit-learn
```

## Lancer le projet

```bash
python app.py
```

## Utilisation (menu)

Le programme propose les options suivantes:

1. Predict next action
2. View history (last 10)
3. Save history
4. Run examples
5. Exit

Pour une prediction manuelle, entrer une sequence separee par des virgules.

Exemple:

```text
Walk, Check Cell, Walk, Rest
```

Sortie attendue (exemple):

```text
Predicted: Talk (78.00% confidence)
```

## Structure du projet

- `app.py`: logique principale (dataset, entrainement, prediction, interface CLI)
- `guard_actions_dataset.json`: dataset de sequences
- `guard_model.pkl`: modele entraine sauvegarde
- `label_encoder.pkl`: encodeur des labels
- `prediction_history.json`: historique des predictions (cree apres sauvegarde)

## Ameliorations possibles

- utiliser des donnees reelles au lieu de donnees synthetiques
- evaluer le modele sur un jeu de test dedie
- comparer plusieurs algorithmes (XGBoost, LSTM, etc.)
- ajouter une interface web (Flask/Streamlit)
- exporter les metriques de performance

## Licence

Projet libre d'utilisation a des fins educatives et de demonstration.
