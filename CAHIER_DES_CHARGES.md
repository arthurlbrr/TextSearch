# TextSearch : cahier des charges

## 1. Présentation du projet

**Nom :** TextSearch

**Type :** moteur de recherche de texte en Python.

**Objectif :** développer un moteur qui reçoit des documents et une question,
transforme le texte en vecteurs avec TF-IDF, puis renvoie les documents les
plus pertinents.

C'est la suite de VectorLab : les vecteurs ne sont plus écrits à la main, ils
sont calculés à partir du texte.

L'application devra être capable de :

- découper un texte en mots ;
- construire un vocabulaire à partir d'une collection de documents ;
- transformer un texte en vecteur TF-IDF ;
- comparer la question avec chaque document ;
- afficher les K meilleurs résultats ;
- détecter et gérer les entrées invalides.

**Contrainte principale :** les calculs sont implémentés à la main en Python,
sans NumPy ni bibliothèque spécialisée.

**Limite assumée :** le moteur compare des mots, pas du sens. « avion » et
« hélicoptère » n'auront aucun rapport pour lui.

## 2. Technologies imposées

- Python 3.11 ou supérieur.
- pytest pour les tests.
- Git et GitHub.
- Annotations de types.
- Docstrings courtes.

**Autorisé :** la bibliothèque standard (`re`, `unicodedata`, `math`,
`collections`, `dataclasses`), et pytest pour les tests.

**Interdit dans `src/` :** NumPy, SciPy, scikit-learn, NLTK, spaCy, PyTorch.

scikit-learn est autorisé uniquement dans le script de vérification.

## 3. Architecture

### Arborescence

```text
textsearch/
├── src/
│   ├── __init__.py
│   ├── tokenizer.py         # texte -> mots
│   ├── tfidf.py             # mots -> vecteurs
│   ├── similarity.py        # similarité cosinus
│   └── search_engine.py     # recherche et classement
├── tests/
│   ├── __init__.py
│   ├── test_tokenizer.py
│   ├── test_tfidf.py
│   ├── test_similarity.py
│   └── test_search_engine.py
├── examples/
│   ├── demo.py
│   └── compare_with_sklearn.py
├── README.md
├── requirements.txt         # pytest
├── requirements-dev.txt     # requirements.txt + scikit-learn
├── .gitignore
└── LICENSE
```

### Circulation des données

```text
PRÉPARATION (une seule fois)
documents -> tokenize -> vocabulaire + idf -> un vecteur par document

RECHERCHE (à chaque question)
question -> tokenize -> vecteur (même vocabulaire, mêmes idf)
         -> cosinus avec chaque document -> tri -> K meilleurs
```

### Dépendances entre les fichiers

`search_engine.py` utilise les trois autres. `tokenizer.py`, `tfidf.py` et
`similarity.py` sont indépendants les uns des autres.

## 4. Fonctionnalités obligatoires

### Mission 1 : découper le texte (`tokenizer.py`)

`tokenize(text: str) -> list[str]`

1. Mettre en minuscules.
2. Remplacer `œ` par `oe` et `æ` par `ae`.
3. Retirer les accents avec `unicodedata`.
4. Extraire les suites de lettres et de chiffres avec `re`.
5. Retirer les mots vides.

Liste de départ des mots vides, écrits sans accents, à mettre dans une
constante `STOP_WORDS` :

```text
a au aux avec ce ces d dans de des du elle en est et il ils j je l la le les
leur lui m ma mais me mes mon n ne nos notre nous on ou par pas pour qu que
qui s sa se ses son sont sur t ta te tes toi ton tu un une vos votre vous y
```

Exemples :

| Entrée | Résultat attendu |
| --- | --- |
| `"Le chat, l'été !"` | `["chat", "ete"]` |
| `"Ma sœur a 2 chiens."` | `["soeur", "2", "chiens"]` |
| `""` | `[]` |
| `"le la les"` | `[]` |

Une entrée qui n'est pas une chaîne lève `TypeError`.

### Mission 2 : calculer TF-IDF (`tfidf.py`)

Notations : `N` = nombre de documents, `df(mot)` = nombre de documents qui
contiennent le mot au moins une fois.

```text
tf(mot, doc) = occurrences du mot dans doc / nombre de mots de doc
idf(mot)     = ln((1 + N) / (1 + df(mot))) + 1
poids        = tf × idf
```

Fonctions à écrire :

| Fonction | Rôle |
| --- | --- |
| `term_frequency(tokens)` | Dictionnaire `mot -> tf` |
| `build_vocabulary(documents)` | Liste triée des mots, sans doublons |
| `inverse_document_frequency(documents)` | Dictionnaire `mot -> idf` |
| `vectorize(tokens, vocabulary, idf)` | Liste de poids, une case par mot du vocabulaire |

Ici, `documents` est une liste de listes de mots.

Règles :

- les mots absents du vocabulaire sont ignorés ;
- une liste de mots vide donne un vecteur de zéros ;
- `idf` est calculé sur les documents seulement, jamais sur la question.

### Mission 3 : similarité cosinus (`similarity.py`)

`cosine_similarity(a, b) -> float`

```text
cos(a, b) = (a · b) / (‖a‖ × ‖b‖)
```

Réécris-la sans regarder VectorLab, c'est un bon exercice. Des dimensions
différentes, des vecteurs vides ou un vecteur nul lèvent `ValueError`.

### Mission 4 : le moteur (`search_engine.py`)

```text
SearchEngine(documents: list[str])
SearchEngine.search(query: str, k: int = 3) -> list[SearchResult]
```

`SearchResult` contient le texte du document et son score.

- La préparation (mots, vocabulaire, idf, vecteurs) se fait une seule fois, à
  la création du moteur.
- Les résultats sont triés du meilleur score au moins bon.
- Les documents de score 0 ne sont pas renvoyés.
- En cas d'égalité, l'ordre d'origine des documents est conservé.

### Mission 5 : validation des données

| Cas | Comportement attendu |
| --- | --- |
| `documents` n'est pas une liste | `TypeError` |
| Un document ou la question n'est pas une chaîne | `TypeError` |
| Collection vide | `ValueError` |
| Document vide ou composé de mots vides | `ValueError` |
| `k` n'est pas un entier | `TypeError` |
| `k` inférieur à 1 | `ValueError` |
| `k` plus grand que le nombre de résultats | tous les résultats |
| Question vide ou avec des mots inconnus | liste vide, sans erreur |

Attention : une question inconnue donne un vecteur nul. Il faut le traiter
avant d'appeler la similarité cosinus.

### Mission 6 : tests

Avec `assert`, `pytest.raises`, `pytest.approx` et `pytest.mark.parametrize`,
tester :

- le découpage : majuscules, accents, ponctuation, mots vides ;
- le vocabulaire : ordre et doublons ;
- tf, idf et les vecteurs, avec des valeurs calculées à la main ;
- la similarité : identiques, orthogonaux, nul, dimensions différentes ;
- le classement, `k` et les égalités ;
- tous les cas de la mission 5.

### Mission 7 : démonstration (`examples/demo.py`)

- Au moins 15 courts documents sur 3 thèmes (animaux, transports, cuisine).
- Afficher le nombre de documents et la taille du vocabulaire.
- Demander une question avec `input()`, en boucle.
- Afficher le rang, le score et le texte de chaque résultat.
- Afficher un message clair s'il n'y a aucun résultat.
- Une ligne vide permet de quitter.

Exemple d'affichage (le score est illustratif) :

```text
Question : chat

1. (0.58) Le chat dort sur le canapé
```

### Mission 8 : vérification avec scikit-learn

Dans `examples/compare_with_sklearn.py`, comparer tes scores avec :

```python
TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
```

Calcule ensuite la similarité cosinus entre la question et les documents. Les
scores doivent être identiques aux tiens, avec une tolérance numérique. Les
vecteurs eux-mêmes diffèrent, car scikit-learn les normalise, mais cela ne
change pas le cosinus.

## 5. Exemple à calculer à la main

| Document | Texte | Mots |
| --- | --- | --- |
| D1 | "Le chat dort" | chat, dort |
| D2 | "Le chien court" | chien, court |
| D3 | "La voiture roule vite" | voiture, roule, vite |

Résultats attendus, à utiliser dans tes tests :

- vocabulaire : `chat, chien, court, dort, roule, vite, voiture` ;
- chaque mot apparaît dans un seul document : `idf = ln(4/2) + 1 ≈ 1.693` ;
- dans D1 : `tf = 0.5`, donc le poids de « chat » et de « dort » vaut `≈ 0.847` ;
- la question `"chat"` renvoie uniquement D1, avec un score `≈ 0.707`.

Refais ces calculs sur papier avant de coder.

## 6. Documentation README

En anglais technique simple :

- présentation et objectifs ;
- formules (TF, IDF, cosinus) ;
- prérequis et installation ;
- exemple d'utilisation et de résultat ;
- instructions pour les tests ;
- structure du projet ;
- limites ;
- pistes d'amélioration.

## 7. Planning et étapes

| Jour | Travail | Commit |
| --- | --- | --- |
| 1 | Dépôt, environnement, arborescence | `chore: initialize project` |
| 1 | Mission 1 et ses tests | `feat: add tokenizer` |
| 2 | Calcul à la main, puis mission 2 et ses tests | `feat: add tf-idf vectorizer` |
| 2 | Mission 3 et ses tests | `feat: add cosine similarity` |
| 3 | Missions 4, 5 et leurs tests | `feat: add search engine` |
| 4 | Mission 7 | `feat: add interactive demo` |
| 4 | Mission 8 | `test: compare scores with scikit-learn` |
| 4 | README et licence | `docs: add README and license` |

Ne commite que lorsque les tests passent.

Mise en place :

```powershell
git init -b main
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install pytest
```

Le `.gitignore` doit contenir au moins :

```text
.venv/
__pycache__/
.pytest_cache/
```

Commandes du quotidien, depuis la racine :

```powershell
python -m pytest
python examples/demo.py
```

Pour que `demo.py` puisse importer `src`, lance-le avec
`python -m examples.demo`, ou ajoute la racine du projet à `sys.path`.

## 8. Critères de validation

- Toutes les fonctions sont opérationnelles.
- L'exemple de la section 5 donne les valeurs attendues.
- Les cas limites sont traités.
- Tous les tests réussissent.
- Le code est typé et documenté.
- La démo répond à des questions tapées au clavier.
- La comparaison avec scikit-learn concorde.
- Le README permet à une autre personne d'installer et d'utiliser le projet.
- Le dépôt GitHub est propre.

## 9. Fonctionnalités bonus

Seulement après les missions obligatoires :

- charger les documents depuis des fichiers `.txt` ;
- afficher les mots qui expliquent un résultat ;
- réduire les mots à leur racine (chiens -> chien) ;
- ajouter un index inversé (`mot -> documents`) pour ne comparer que les
  documents utiles ;
- remplacer TF-IDF par BM25 ;
- ajouter une petite API et la relier à une interface web.

## 10. Questions de compréhension

1. Comment un texte devient-il un vecteur ?
2. Que représente chaque dimension de ce vecteur ?
3. Pourquoi un mot rare pèse-t-il plus qu'un mot courant ?
4. Pourquoi diviser par la longueur du document ?
5. Pourquoi retirer les mots vides ?
6. Pourquoi la plupart des cases d'un vecteur valent-elles 0 ?
7. Pourquoi la question doit-elle utiliser le même vocabulaire et les mêmes
   idf que les documents ?
8. Pourquoi « chien » et « toutou » ont-ils une similarité nulle, et que
   changent les embeddings ?

## 11. Consigne pédagogique

Écris le code toi-même, sans copier une implémentation existante. Calcule les
exemples à la main avant de les coder. Demande une relecture ou un indice quand
tu bloques, plutôt qu'une solution complète.

Le but n'est pas seulement de terminer : tu dois pouvoir reconstruire le projet
et l'expliquer en entretien.
