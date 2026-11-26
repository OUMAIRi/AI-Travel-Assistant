# AI Travel Assistant

Assistant de voyage basé sur un LLM local (Gemma via Ollama) qui répond aux questions des voyageurs en choisissant automatiquement entre deux sources : une **base documentaire (RAG)** pour les règles et procédures, et des **outils** pour les informations dynamiques (statut de vol, réservation, aéroport, recherche de vols). Il sait combiner les deux, demander une précision quand il manque un paramètre, et se souvenir de la conversation.

> Les outils utilisent des **données fictives** et la documentation fournie est un **document de démonstration** (compagnie fictive « Demo Air »). Le champ `is_simulated` de la réponse signale ce cas.

## Ce qui a été construit

| Partie | Contenu |
|---|---|
| RAG | extraction PDF, découpage, embeddings E5 et mLateOn, Qdrant, rerank, génération Gemma |
| Outils | `search_flights`, `get_flight_status`, `get_airport_info`, `get_booking` (données fictives) |
| Routage | règles déterministes, avec le LLM en repli |
| Workflow | graphe LangGraph |
| Mémoire | checkpointer LangGraph et règles métier |
| API | `POST /chat` et `GET /health` (FastAPI) |
| Tests | tests automatiques : outils, routage, graphe, mémoire, API |

```mermaid
graph TD;
	__start__([start]) --> route;
	route -.-> clarify;
	route -.-> rag;
	route -.-> tools;
	tools -.-> rag;
	tools -.-> compose;
	rag -.-> rescue;
	rag -.-> compose;
	rescue -.-> clarify;
	rescue -.-> compose;
	clarify --> __end__([end]);
	compose --> __end__;
```

| Nœud | Rôle |
|---|---|
| `route` | décide `rag`, `tools`, `both` ou `clarify` et extrait les paramètres (en tenant compte de la mémoire) |
| `tools` | appelle les outils choisis |
| `rag` | recherche documentaire et génération |
| `rescue` | filet de sécurité : si le RAG ne trouve rien, le LLM vérifie si la question visait un vol, une réservation ou un aéroport précis |
| `clarify` | demande le paramètre manquant (numéro de vol, date…) |
| `compose` | construit la réponse finale et le champ `source` |

Pipeline RAG : `PDF → extraction (pypdf) → passages → embeddings → Qdrant`, puis `question → recherche dense (E5) → reranking multivecteur (mLateOn / MaxSim) → Gemma → réponse + sources`.

## Les choix et leur justification

### 1. Un RAG en deux étapes, construit avant l'agent
Recherche dense (E5), reranking multivecteur (mLateOn/MaxSim dans Qdrant), puis génération. C'est plus qu'un RAG minimal. Il a été validé sur un document simulé avant de toucher à l'orchestration, pour ne pas avoir à le reconstruire ensuite.

### 2. LangGraph pour les décisions
Un graphe seul ne rend pas un système « agentique » : ce sont les décisions qui lui donnent ce comportement. Le graphe porte donc des choix concrets : quelle source, quel outil, faut-il demander une précision, faut-il combiner. Séparation stricte :
- `router.py` décide (fonctions pures, testables sans graphe) ;
- `graph.py` orchestre (nœuds, aiguillages, état) ;
- `compose.py` formate les réponses ; `memory.py` gère le contexte.

### 3. Un routage mixte : règles d'abord, LLM en dernier recours
Gemma e2b est un petit modèle ; on ne lui laisse pas la décision principale.
- **Les règles** (regex, mots-clés) extraient numéro de vol, référence de réservation, codes d'aéroport, dates (« demain », « vendredi ») et tranchent dans les cas clairs. Elles sont rapides, déterministes et testables sans LLM.
- **Le LLM ne fait que classer** quand aucune règle ne s'applique. Il ne fournit **jamais** de valeur de paramètre : il dit quoi demander, pas quel numéro de vol utiliser. Cela évite qu'un petit modèle invente un identifiant.
- **Filet `rescue`** : si une question part au RAG par défaut et que celui-ci répond « indisponible », le LLM vérifie si elle visait en fait un vol, une réservation ou un aéroport précis, et l'assistant demande alors l'identifiant.

### 4. Éviter les appels inutiles
- Statut de vol : outil seul, pas de RAG. Bagages : RAG seul, pas d'outil de vol.
- Paramètre manquant : **aucun appel**, on pose la question.
- Question hypothétique (« si mon vol est annulé… ») sans numéro : RAG seul.
- Le repli LLM et le `rescue` ne tournent que lorsque les règles ne suffisent pas, et jamais deux fois sur la même question.

### 5. Limiter les hallucinations
- Les outils renvoient `found: false` et un message plutôt que d'inventer. Leurs réponses sont **mises en forme par du code**, pas par un LLM.
- Le RAG produit un JSON validé (`answer` / `unavailable` / `clarification`), avec contrôle que les sources citées existent.
- Dans le cas combiné, la synthèse LLM reçoit les faits réels de l'outil et doit corriger l'utilisateur s'ils le contredisent. Les données fictives s'y prêtent : `AH1235` est **retardé**, pas annulé, donc l'assistant doit rectifier « mon vol AH1235 est annulé ». Si le LLM échoue, on renvoie les deux résultats bruts.
- Sans numéro de vol, « Mon vol est annulé, quelles sont mes options ? » donne une **clarification** plutôt qu'un appel d'outil avec une valeur inventée. C'est un écart assumé par rapport à l'énoncé, qui suggérait outil + RAG.

### 6. Mémoire : checkpointer LangGraph et règles, pas un historique brut
Garder seulement les messages ne sert à rien si personne ne les lit. Faire réécrire chaque question par le LLM à partir de l'historique est plus simple, mais risque de produire un numéro de vol que l'utilisateur n'a jamais donné. Le contrôle est donc gardé :
- **Clarification en attente** : après « quel numéro de vol ? », la réponse `AH1235` complète la question d'origine.
- **Entités récentes** : le dernier vol, la dernière réservation ou le dernier aéroport **trouvés par un outil** remplacent « mon vol », avec une mention explicite (« Je reprends le vol AH1235… »). Un vol introuvable n'est jamais mémorisé.
- **Suivi documentaire** : « et pour le tarif Light ? » est réécrit en question autonome avant le RAG, avec repli sur une concaténation.
- La persistance (`thread_id`, `MemorySaver`) est gérée par LangGraph ; l'historique est une fenêtre glissante de 6 messages.

### 7. Outils simulés, mais découplés
L'énoncé ne fournit pas d'API : les outils utilisent des données fictives (`app/tools/data.py`). Leurs signatures sont celles de l'énoncé. Remplacer la source ne demande de modifier que `app/tools/`. Une base de données aurait ajouté du code sans rien montrer de ce qui est évalué.

### 8. Simulé ou réel, marqué par dossier
Le champ `is_simulated` est posé à l'ingestion : un PDF dans `data/raw/simulated/` est fictif, les autres sont réels. Toute réponse qui utilise un outil est aussi marquée simulée, puisque les outils sont des mocks. Il n'y a pas d'endpoint d'envoi de documents : l'énoncé ne demande que `/chat`.

### 9. API et exécution
Un seul worker et un verrou : Qdrant en mode local n'accepte qu'un processus, et le client Ollama n'est pas conçu pour des appels concurrents. Les modèles se chargent une fois au démarrage.

## Défis rencontrés

| Problème | Cause | Réponse |
|---|---|---|
| Une question qui devait déclencher un outil ou une clarification finissait au RAG avec « information indisponible » (ex. « à quelle heure **par** mon vol ? », faute de frappe) | les règles reposent sur des mots-clés : une formulation ou une faute imprévue n'est pas reconnue, et le RAG est la destination par défaut | repli LLM dans le routeur (classement de l'intention) et nœud `rescue` après un RAG « indisponible », qui demande alors l'identifiant manquant |
| « À quelle heure part mon vol ? » partait au RAG | aucun mot-clé de statut dans les règles | mots « faibles » (`heure`, `part`, `arrive`…) valables seulement sans mot documentaire |
| « Comment annuler ma réservation ? » demandait une référence | « réservation » seul déclenchait la clarification | mots documentaires ajoutés |
| « Mon vol AH1235 est annulé, que dois-je faire ? » n'appelait pas le RAG | « que dois-je faire » absent des mots documentaires | formulations « que faire » ajoutées |
| Le LLM renvoyait une réponse vide | les tokens de réflexion consomment `num_predict` (hypothèse) | `think=False` et budgets augmentés |
| Les résultats d'un tour fuyaient dans le suivant | le checkpointer conserve tout l'état | remise à zéro dans `route_node` |
| Objets Python dans l'état | non sérialisables pour le checkpoint et l'API | résultat du RAG converti en dictionnaire simple |
| `KeyError: today` dans Studio | Studio n'envoie que la `question` | `today` optionnel, par défaut `date.today()` |
| Erreur Qdrant dans Studio | Qdrant local verrouillé par un autre processus | un seul processus à la fois |

## Résultats

**Vérifié**
- Les tests automatiques passent : les 6 scénarios de l'énoncé au niveau du routage et leurs variantes (casse, espaces, « AH 1235 », dates relatives), les 4 outils, le graphe, la mémoire sur plusieurs tours, l'API (contrat, `422`, `500` sans trace). Ils tournent sans Ollama ni modèles (faux RAG, faux LLM).
- Ingestion : un document simulé donne 4 passages, indexés dans Qdrant.

**Non vérifié de bout en bout**
- La qualité du RAG sur de vrais documents.
- L'hypothèse sur les tokens de réflexion.

## Limites

- **Corpus minuscule** : un document de démonstration (4 passages) qui couvre 3 thèmes sur les 7 de l'énoncé.
- **Pas de seuil de pertinence** : le RAG renvoie toujours ses meilleurs passages, c'est le LLM qui juge s'ils suffisent.
- **Règles écrites pour le français** : une formulation inhabituelle dépend du repli LLM. La liste de mots ne sera jamais exhaustive ; c'est un compromis (trop peu de mots, on rate un appel RAG ; trop, on fait des appels inutiles).
- **Petit LLM local** : Gemma e2b peut mal classer ou mal synthétiser ; chaque appel annexe a un repli déterministe.
- **Données fictives** : tous les vols opèrent tous les jours, la date n'est qu'une entrée validée.
- **Mémoire volatile** : `MemorySaver` est en mémoire, tout est perdu au redémarrage.
- **Débit limité** : un worker, une requête à la fois.
- Pas de streaming, pas d'interface, observabilité limitée aux logs d'erreurs et à LangGraph Studio.

## Installation et utilisation

Prérequis : Python 3.11+ et [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull gemma4:e2b

# 1. Préparer la base documentaire (PDF dans data/raw/, fictifs dans data/raw/simulated/)
python -m scripts.ingest --recreate

# 2. Lancer l'API (un seul worker)
uvicorn app.main:app --port 8000

# 3. Tests (sans Ollama ni modèles)
pytest

# 4. Graphe interactif (optionnel)
langgraph dev
```

`ingest` est à relancer quand les documents changent ; `--recreate` reconstruit toute la collection. Qdrant local n'accepte qu'un processus : fermer l'API avant de lancer Studio, et inversement.

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Quel est le statut du vol AH1235 ?"}'
```

Documentation interactive : `http://127.0.0.1:8000/docs`.

### API

`POST /chat` : `message` (obligatoire), `session_id` (facultatif ; généré et renvoyé s'il est absent, le réutiliser active la mémoire).

| Champ de réponse | Contenu |
|---|---|
| `answer` | réponse en français |
| `source` | `rag`, le nom de l'outil, `get_flight_status+rag` ou `clarification` |
| `session_id` | identifiant de la conversation |
| `is_simulated` | `true` si la réponse repose sur des données fictives |
| `sources` | références documentaires (`chunk_id`, fichier, page) quand le RAG est utilisé |

Codes : `200` succès, `422` requête invalide, `500` erreur interne (sans trace de pile). Une panne d'Ollama pendant la recherche documentaire n'est pas une erreur HTTP : la réponse l'indique en clair et les résultats des outils sont conservés. `GET /health` renvoie `{"status": "ok"}`.

### Outils (données fictives, `app/tools/data.py`)

| Outil | Paramètres |
|---|---|
| `search_flights` | `origin`, `destination`, `departure_date` |
| `get_flight_status` | `flight_number`, `date` |
| `get_airport_info` | `airport_code` |
| `get_booking` | `booking_reference` |

Vols `AH1235` (retardé de 45 min), `AH1236` (annulé), `AH1009` (à l'heure), `AH1010` ; réservations `ABC123` (vol AH1235) et `XYZ789` (vol AH1236) ; aéroports CDG, ORY, ALG, ORN.

### Scénarios

| Question | Chemin |
|---|---|
| Trouve-moi un vol Paris-Alger demain. | `search_flights` |
| Quel est le statut du vol AH1235 ? | `get_flight_status` |
| Quels sont les bagages autorisés en cabine ? | RAG |
| Donne-moi les informations de la réservation ABC123. | `get_booking` |
| Mon vol AH1235 est annulé. Puis-je demander un remboursement ? | `get_flight_status` + RAG |
| Donne-moi des informations sur l'aéroport CDG. | `get_airport_info` |
| Mon vol est annulé, quelles sont mes options ? | clarification (numéro de vol manquant) |

## Structure du projet

```
app/
  config.py   router.py   memory.py   graph.py   state.py   compose.py
  studio.py   main.py
  rag/        extract, chunk, embed, index, search, generate, pipeline, resources
  tools/      flights, airports, bookings, registry, data
scripts/ingest.py
tests/        test_tools, test_routing, test_graph, test_memory, test_api
data/raw/     documents sources (PDF) ; simulated/ = documents fictifs
```
