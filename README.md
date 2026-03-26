# Projet F1 – IA Générative

Ce projet propose un assistant intelligent dédié à la Formule 1, développé avec **Streamlit**.  
L’application combine :

- un module **RAG** pour répondre aux questions sur la réglementation FIA,
- une **API sportive** pour les standings, résultats et prochaines courses,
- un système de **planification** pour sélectionner les bonnes actions avant de générer la réponse finale.

---

## Liens utiles

- **Dépôt GitHub du projet** : [projet_F1](https://github.com/Prometherasu/projet_F1)
- **Dossier Google Drive (video)** : [Accéder au dossier Drive](https://drive.google.com/drive/folders/1LRy6y9vFe8CtvC5bwBYhysMfFWDuvWNU?usp=sharing)

---

## Lancement du projet

### 1. Activer l’environnement virtuel

Sous Windows :

```bash
.\.venv\Scripts\activate
```

### 2. Générer la base vectorielle Chroma

Avant de lancer l’application, il faut exécuter le script d’ingestion pour :

récupérer les documents sources,
les découper en chunks,
créer les embeddings,
indexer le tout dans la base Chroma.

Commande :
```bash
python ingest.py
```

### 3. Lancer l’application Streamlit
```bash
streamlit run app.py
```
Fichier de test

Un fichier question.txt est fourni avec un ensemble de questions permettant de tester le modèle.

Il contient :

des requêtes qui fonctionnent correctement,
ainsi que des cas plus ambigus ou plus difficiles, qui illustrent certaines des limites décrites dans le rapport.

Ce fichier permet donc de tester rapidement :

les questions sur la réglementation,
les standings pilotes et constructeurs,
les prochaines courses,
les résumés de saisons ou de Grands Prix.

### Remarque

Le système reste sensible à certaines formulations ambiguës, aux références temporelles implicites et à certaines variations de langue.
Ces limites sont détaillées dans le rapport du projet.
