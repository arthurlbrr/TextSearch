"""Interactive search demo.

Run: python examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.search_engine import SearchEngine

DOCUMENTS = [
    # animals
    "Le chat dort sur le canapé",
    "Le chien court dans le jardin",
    "Un oiseau chante sur la branche",
    "Le poisson rouge nage dans son bocal",
    "La vache mange de l'herbe dans le pré",
    "Le cheval galope dans la prairie",
    # transport
    "La voiture roule vite sur l'autoroute",
    "Le train arrive à la gare à midi",
    "L'avion décolle de l'aéroport",
    "Le vélo est un moyen de transport propre",
    "Le bateau quitte le port au matin",
    "Le bus transporte les élèves à l'école",
    # cooking
    "La soupe de légumes mijote dans la casserole",
    "Le boulanger cuit le pain au four",
    "Une tarte aux pommes pour le dessert",
    "Les pâtes cuisent dans l'eau salée",
    "Le chef prépare une sauce à la tomate",
    "Un gâteau au chocolat sort du four",
]


def main() -> None:
    """Ask questions until an empty line."""
    engine = SearchEngine(DOCUMENTS)
    print(f"Documents : {engine.document_count}")
    print(f"Taille du vocabulaire : {engine.vocabulary_size}")
    print("Ligne vide pour quitter.")

    while True:
        try:
            query = input("\nQuestion : ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            break

        results = engine.search(query)
        if not results:
            print("\nAucun résultat : aucun mot de la question n'est connu.")
            continue

        print()
        for rank, result in enumerate(results, start=1):
            print(f"{rank}. ({result.score:.2f}) {result.text}")


if __name__ == "__main__":
    main()
