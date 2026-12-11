# SmartMove

SmartMove est un projet de reconnaissance d'activités humaines à partir des données du jeu **UCI Human Activity Recognition Using Smartphones**. À partir de 561 variables précalculées issues des accéléromètres et gyroscopes d'un smartphone, le projet compare plusieurs modèles de classification, applique une validation croisée sans fuite entre participants, puis fournit une application Streamlit interactive pour tester les prédictions.

## Objectifs

- Explorer et comprendre les 561 caractéristiques du jeu UCI HAR.
- Éviter la fuite de données avec une validation croisée par participant (`GroupKFold`).
- Comparer KNN, régression logistique, forêt aléatoire, SVM linéaire et SVM RBF.
- Sélectionner des hyperparamètres avec une règle à un écart-type.
- Evaluer les modeles sur le jeu de test officiel.
- Exposer le modele final dans une interface Streamlit.

## Donnees

Le jeu de donnees contient 30 participants ayant realise six activites :

- Marche
- Montée d'escalier
- Descente d'escalier
- Assis
- Debout
- Allonge

Les donnees sont deja organisees en ensembles d'apprentissage et de test :

- 7 352 observations d'apprentissage
- 2 947 observations de test
- 561 variables numériques par observation
- Les signaux inertiels bruts sont egalement disponibles dans les dossiers `Inertial Signals`

Le dossier `data/UCI HAR Dataset` contient la documentation d'origine du jeu UCI HAR.

## Resultats

Les performances ci-dessous sont calculees sur le jeu de test officiel.

| Modele | Accuracy | F1 macro | Precision macro | Rappel macro |
|---|---:|---:|---:|---:|
| SVM linéaire | 95,25 % | 95,20 % | 95,36 % | 95,12 % |
| Régression logistique | 94,47 % | 94,48 % | 94,74 % | 94,36 % |
| SVM RBF | 94,50 % | 94,43 % | 94,65 % | 94,33 % |
| Forêt aléatoire | 91,41 % | 91,14 % | 91,75 % | 90,96 % |
| KNN | 89,62 % | 89,24 % | 90,64 % | 89,03 % |

Le SVM linéaire obtient la meilleure accuracy sur le test. La régression logistique a été retenue comme pipeline final pour l'application : elle offre des performances proches du SVM, une inférence plus rapide et des probabilités natives.

En validation croisee par participant avec 5 plis, la regression logistique atteint un F1 macro moyen d'environ **93,33 %** avec la configuration `C = 0,01`. Les erreurs finales se concentrent principalement entre assis/debout et entre les trois types de marche.

## Structure du projet

```text
Projet-ai/
|-- app/
|   `-- app.py                # Application Streamlit
|-- data/
|   `-- UCI HAR Dataset/      # Jeu de donnees UCI HAR
|-- models/
|   |-- knn_raw.joblib
|   |-- knn_scaled.joblib
|   |-- logreg.joblib
|   |-- rf.joblib
|   |-- svm_linear.joblib
|   `-- svm_rbf.joblib
|-- notebooks/
|   |-- 01_exploration.ipynb
|   |-- 02_protocol.ipynb
|   |-- 03_models.ipynb
|   |-- 04_search.ipynb
|   `-- 05_evaluation.ipynb
|-- results/
|   |-- best_params.json
|   |-- config.json
|   |-- step3_*.csv
|   |-- step4_*.csv/png
|   `-- test_predictions.csv
|-- src/
|   |-- data.py               # Chargement et nommage des donnees
|   |-- pipelines.py          # Pipelines sklearn
|   |-- cv.py                 # Validation croisee et metriques
|   |-- search.py             # Recherche d'hyperparametres
|   `-- evaluate.py           # Evaluation test et bootstrap
|-- requirements.txt
`-- README.md
```

## Installation

Nécessite Python 3.12. Un environnement virtuel est recommandé sur Windows.

```powershell
cd C:\Users\user\Desktop\Projet-ai
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si l'installation bloque la politique d'exécution PowerShell, l'environnement peut être activé par :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Lancer l'application

Depuis la racine du projet :

```powershell
streamlit run app/app.py
```

L'application propose deux modes :

1. Sélectionner une observation du jeu de test officiel et afficher la prédiction, les probabilités, le signal corporel et les variables de gravité.
2. Importer un CSV contenant exactement les 561 colonnes UCI HAR avec les noms et l'ordre attendus.

Un exemple de CSV peut être téléchargé directement depuis l'application.

## Parcours d'analyse

Executer les notebooks dans cet ordre :

1. `01_exploration.ipynb` : exploration, dimensions, classes, redondance et ACP.
2. `02_protocol.ipynb` : validation aleatoire comparee a la validation par participant.
3. `03_models.ipynb` : comparaison des modeles et de leurs hyperparametres.
4. `04_search.ipynb` : recherche finalisee et regle de selection a un ecart-type.
5. `05_evaluation.ipynb` : evaluation finale, matrices de confusion et predictions du test.

## Methodologie

- Separation explicite des sujets pour la validation croisee : aucun participant ne doit apparaitre simultanement dans l'apprentissage et la validation d'un pli.
- Métrique principale : F1 macro, afin de donner le même poids aux six classes.
- Standardisation et transformation placees dans des pipelines scikit-learn afin d'eviter toute fuite pendant les plis.
- Seed fixe a `42`.
- Selection finale du modele avant l'ouverture des resultats du jeu de test.
- Confiance des prédictions basée sur les probabilités de la régression logistique : ces probabilités ne sont pas garanties calibrées.

## Exports principaux

- `models/` : pipelines entraînes sauvegardés avec Joblib.
- `results/best_params.json` : meilleurs hyperparametres et decisions retenues.
- `results/config.json` : versions, seed, nombre d'observations, protocoles et metriques.
- `results/step3_*.csv` : courbes de complexite et comparaison initiale des modeles.
- `results/step4_table3.csv` : comparaison finale sur le test.
- `results/test_predictions.csv` : predictions et sujets pour chaque observation du test.
- `results/step4_confusion.png` : matrices de confusion des modeles principaux.
