# NLP Support Ticket Classifier

Classer automatiquement un ticket de support informatique dans l'une des quatre catégories : incident, demande, problème ou changement.

## Vue d'ensemble

```mermaid
flowchart LR
  A[Tickets CSV] --> B[Nettoyage]
  B --> C[Embeddings<br/>MiniLM multilingue]
  C --> D[(ChromaDB)]
  C --> E[Random Forest]
  E --> F[Rapport Evidently]
```

| Étape | Fichier |
|---|---|
| Nettoyage du texte | `src/preprocessing/preprocess.py` |
| Embeddings `paraphrase-multilingual-MiniLM-L12-v2` | `src/embeddings/generate_embeddings.py` |
| Index vectoriel | `src/embeddings/index_chromadb.py` |
| Entraînement et choix du modèle | `src/models/train_classifier.py` |
| Rapport de suivi | `src/monitoring/evidently_monitoring.py` |

## Résultats

Mesures sur 4 000 tickets de test (20 % des 20 000 tickets), enregistrées dans [metrics.json](models/classifier/metrics.json) :

| Modèle | Exactitude |
|---|---|
| **Random Forest (retenu)** | **77,3 %** |
| Régression logistique | 74,8 % |

La classe la plus fréquente (incident) représente 39,9 % des tickets : c'est le score d'un modèle qui répondrait toujours « incident ».

![Matrice de confusion du Random Forest](models/classifier/confusion_matrix.png)

Le rapport de suivi affiche environ 95 % : il est calculé sur l'ensemble des tickets, dont ceux de l'entraînement. Il sert à montrer le fonctionnement d'Evidently, pas à mesurer la qualité du modèle.

## Démarrage

Prérequis : Python 3.10.

```bash
git clone https://github.com/manalfarouq/NLP-Support-Ticket-Classifier.git
cd NLP-Support-Ticket-Classifier
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # peut rester vide : tout a une valeur par défaut
```

Placer le jeu de données, qui n'est pas versionné, dans `data/raw/dataset.csv`, puis lancer les cinq étapes :

```bash
python -m src.main
```

Chaque étape se lance aussi seule, par exemple `python -m src.models.train_classifier`.

## Docker et supervision

`docker compose up -d` construit le pipeline et démarre Prometheus (port 9090), Grafana (3001), cAdvisor (8080) et Node Exporter (9100). Ces outils suivent les machines et les conteneurs, pas la qualité des prédictions. Un job Kubernetes est décrit dans [kubernetes/job.yaml](kubernetes/job.yaml).

## Qualité

GitHub Actions vérifie le style (flake8) et la construction de l'image. Il n'y a pas encore de tests unitaires.

## Limites

- Pas d'API : le projet est un traitement par lots.
- Les scores viennent d'un seul découpage, sans validation croisée ni score par classe enregistré.
- Le jeu de données doit être fourni par la personne qui relance le projet.
