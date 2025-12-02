## Prérequis

Assurez-vous d'avoir Python 3.8+ et `pip` installés.

**Téléchargement du Modèle (Crucial) :**

Le fichier modèle (`cnn_cats_dogs_microsoft.h5`) n'est pas inclus dans ce dépôt GitHub en raison de sa taille. Vous devez le télécharger et le placer à la racine du projet pour que `app.py` puisse le charger.

[Ajoutez ici un lien de téléchargement direct vers votre fichier .h5, par exemple via Google Drive ou Dropbox]

## Installation et Démarrage

1.  **Clonez le dépôt :**
    ```bash
    git clone https://github.com/Emrane23/cnn.git
    cd Flask-Cats-Dogs-Classifier
    ```

2.  **Créez et activez l'environnement virtuel :**
    ```bash
    python -m venv venv
    source venv/bin/activate   # Linux/macOS
    # ou venv\Scripts\activate # Windows
    ```

3.  **Installez les dépendances :**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Démarrez l'application Flask :**
    ```bash
    python app.py
    ```

L'application sera accessible à l'adresse suivante : **`http://127.0.0.1:5000/`**

## Remarques sur le Déploiement

Ce déploiement utilise le modèle de classification par défaut. La logique d'intégration permet de reconstruire l'architecture du CNN directement dans `app.py` et de charger ses poids enregistrés, garantissant la portabilité du modèle même si l'objet Keras n'était pas sérialisé correctement.