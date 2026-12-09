"""Documents and questions with known good answers.

Relevance is judged on the meaning, not on the words: a document can be a good
answer even if it shares no word with the question.

The questions were written, with their answers, before running the vector
search, and must not be changed after seeing its results. Each question has a
category:

- "sens": synonyms and rewordings, few words in common with the answers
- "mot exact": proper names, references, numbers
- "mixte": both
"""

DOCUMENTS = [
    "Le chat dort toute la journée sur le canapé du salon",
    "Les chats chassent les souris la nuit",
    "Le chien aboie quand le facteur sonne à la porte",
    "Promener son chien deux fois par jour le garde en bonne santé",
    "Les chiens de berger surveillent le troupeau de moutons",
    "Le cheval galope dans la prairie au lever du soleil",
    "Les chevaux de course s'entraînent sur l'hippodrome",
    "Le poisson rouge tourne en rond dans son bocal",
    "Les oiseaux migrateurs partent vers le sud en automne",
    "La vache donne du lait que l'on transforme en fromage",
    "Le train à grande vitesse relie Paris à Lyon en deux heures",
    "Les trains régionaux sont souvent en retard en hiver",
    "Le métro est le moyen le plus rapide pour traverser la ville",
    "Le bus de nuit circule jusqu'à cinq heures du matin",
    "L'avion décolle de l'aéroport avec une heure de retard",
    "Les vols low cost proposent des billets d'avion bon marché",
    "Le vélo électrique remplace la voiture pour aller au travail",
    "Les voitures électriques se rechargent sur des bornes",
    "Le bateau traverse la Manche entre Calais et Douvres",
    "Les bateaux de pêche rentrent au port le soir",
    "La soupe de légumes mijote doucement dans la casserole",
    "Le boulanger cuit le pain au four chaque matin",
    "La tarte aux pommes se sert tiède avec de la crème",
    "Les pâtes cuisent dix minutes dans l'eau bouillante salée",
    "Le gâteau au chocolat sort du four après trente minutes",
    "Une sauce tomate maison avec de l'ail et du basilic",
    "Le fromage de chèvre se marie bien avec le miel",
    "Les crêpes se mangent avec du sucre ou de la confiture",
    "Couper les légumes en dés avant de les faire revenir",
    "Le poulet rôti cuit une heure au four avec des pommes de terre",
    "Le match de football se termine par une victoire à domicile",
    "Les joueurs de football s'entraînent tous les jours",
    "Le marathon de Paris attire des milliers de coureurs",
    "Courir le matin améliore l'endurance",
    "La piscine municipale propose des cours de natation",
    "Le cycliste gagne l'étape de montagne du Tour de France",
    "L'équipe de rugby prépare la finale du championnat",
    "Le tennis se joue en simple ou en double",
    "Promotion : four électrique, four à pain, four à pizza, mini four, tous nos fours sont en solde",
    "Le chef prépare une recette de poisson grillé au citron",
    
    "L'Airbus A380 peut transporter plus de cinq cents passagers",
    "Le Boeing 747 a longtemps été le plus gros avion de ligne",
    "Le ferry pour Douvres part du port de Calais toutes les deux heures",
    "L'Eurostar passe sous la Manche par le tunnel et rejoint Londres",
    "La ligne 14 du métro parisien roule sans conducteur",
    "Le tramway de Bordeaux est alimenté par le sol dans le centre historique",
    "Le covoiturage permet de partager les frais d'essence",
    "La trottinette électrique est interdite sur les trottoirs",
    "Le TER Marseille-Nice longe la côte méditerranéenne",
    "Les embouteillages du périphérique font perdre une heure chaque jour",
    
    "Le labrador est un compagnon doux et patient avec les enfants",
    "Il remue la queue et rapporte la balle dès que je la lance",
    "Le matou du quartier se faufile sous les voitures garées",
    "Les abeilles butinent les fleurs et fabriquent le miel",
    "Le vétérinaire vaccine le chiot contre la rage",
    "Le perroquet gris du Gabon imite la voix humaine",
    "Les dauphins communiquent entre eux par des sifflements",
    "Nourrir son félin avec des croquettes adaptées à son âge",
    "La recette du bœuf bourguignon demande trois heures de cuisson",
    "Laisser lever la pâte à pizza pendant deux heures",
    
    "La ratatouille mélange courgettes, aubergines et poivrons",
    "Le camembert de Normandie est un fromage au lait cru",
    "Préchauffer le four à 180 degrés avant d'enfourner",
    "Une mousse au chocolat légère avec des blancs montés en neige",
    "La quiche lorraine contient des lardons, des œufs et de la crème",
    "Mettre les restes au réfrigérateur pour les conserver",
    "Le repas du soir doit rester léger pour bien dormir",
    "La baguette tradition est pétrie à la main",
    "Zinédine Zidane a marqué deux buts en finale de la Coupe du monde 1998",
    "Usain Bolt a couru le 100 mètres en 9,58 secondes",
    
    "Roland-Garros se joue sur terre battue au printemps",
    "Le XV de France affronte l'Angleterre au Tournoi des Six Nations",
    "Faire du yoga le soir aide à se détendre",
    "Les Jeux olympiques de 2024 ont eu lieu à Paris",
    "Monter les escaliers à pied est une bonne activité physique",
    "Le ballon rond passionne des millions de supporters",
    "Nager le crawl fait travailler tout le corps",
    "Le randonneur gravit le Mont Blanc en deux jours",
    "Le gardien arrête un penalty à la dernière minute",
    "La boulangerie ouvre à 7 heures le dimanche",
]

EVALUATION = {
    "transport en commun": ("sens", {10, 11, 12, 13, 43, 44, 45, 48}),
    "toutou": ("sens", {2, 3, 4, 50, 51, 54}),
    "minou": ("sens", {0, 1, 52, 57}),
    "se déplacer sans polluer": ("sens", {16, 17, 47}),
    "quelque chose de sucré pour finir le repas": ("sens", {22, 24, 27, 63}),
    "sport collectif avec un ballon": ("sens", {30, 31, 36, 68, 71, 75, 78}),
    "animal qui vit dans l'eau": ("sens", {7, 56}),
    "plat qui mijote longtemps": ("sens", {20, 58}),
    "bouchons sur la route": ("sens", {49}),
    "se relaxer après une journée": ("sens", {72}),
    "rester en forme": ("sens", {3, 33, 74, 76}),
    "insecte qui produit quelque chose de sucré": ("sens", {53}),
    "soigner son animal": ("sens", {54, 57}),
    "aller en Angleterre": ("sens", {18, 42, 43}),
    
    "A380": ("mot exact", {40}),
    "Douvres": ("mot exact", {18, 42}),
    "180 degrés": ("mot exact", {62}),
    "Boeing 747": ("mot exact", {41}),
    "ligne 14": ("mot exact", {44}),
    "Zidane": ("mot exact", {68}),
    "9,58 secondes": ("mot exact", {69}),
    "Roland-Garros": ("mot exact", {70}),
    "Six Nations": ("mot exact", {71}),
    "Jeux olympiques 2024": ("mot exact", {73}),
    "Mont Blanc": ("mot exact", {77}),
    "camembert": ("mot exact", {61}),
    "Eurostar": ("mot exact", {43}),
    "labrador": ("mot exact", {50}),
    
    "chien qui garde les moutons": ("mixte", {4}),
    "train en retard": ("mixte", {11}),
    "pain du boulanger": ("mixte", {21, 67}),
    "fromage de Normandie": ("mixte", {61}),
    "avion pas cher": ("mixte", {15}),
    "cuire au four": ("mixte", {21, 24, 29, 62}),
    "record de course à pied": ("mixte", {69}),
    "tennis sur terre battue": ("mixte", {70}),
    "rugby contre l'Angleterre": ("mixte", {71}),
    "chat qui chasse": ("mixte", {1}),
    "recette italienne": ("mixte", {23, 25, 59}),
    "voiture électrique à recharger": ("mixte", {17}),
    "oiseau qui parle": ("mixte", {55}),
    "piscine pour apprendre à nager": ("mixte", {34}),
}

CATEGORIES = ("sens", "mot exact", "mixte")

QUERIES = {question: relevant for question, (_, relevant) in EVALUATION.items()}
CATEGORY = {question: category for question, (category, _) in EVALUATION.items()}
