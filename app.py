# app.py
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
from datetime import datetime

# Import des couches Keras nécessaires pour la reconstruction
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input 

app = Flask(__name__)
CORS(app)

# =========================================================================
# ⚙️ CONFIGURATION DU MODÈLE ET FICHIERS
# =========================================================================
# PARAMÈTRES DU MODÈLE (Doivent correspondre à l'entraînement)
IMAGE_SIZE = 150
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)
# 🎯 FICHIER H5 COMPLET ORIGINAL, contenant les poids
WEIGHTS_FILE = 'cnn_cats_dogs_microsoft.h5' 

# Configurations Flask
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
# =========================================================================


# =========================================================================
# 🧠 DÉFINITION DE L'ARCHITECTURE (Correction de l'erreur 'batch_shape')
# =========================================================================
def create_cnn_model():
    """
    Crée l'architecture exacte du CNN Simple pour garantir la compatibilité
    avec la version Keras de votre PC.
    """
    model = Sequential([
        # Définition explicite de l'Input Layer, sans le 'batch_shape' obsolète
        Input(shape=INPUT_SHAPE, name='input_layer'), 
        
        Conv2D(32, (3, 3), activation='relu', name='conv1'),
        MaxPooling2D((2, 2), name='pool1'),
        
        Conv2D(64, (3, 3), activation='relu', name='conv2'),
        MaxPooling2D((2, 2), name='pool2'),
        
        Conv2D(128, (3, 3), activation='relu', name='conv3'),
        MaxPooling2D((2, 2), name='pool3'),
        
        Conv2D(128, (3, 3), activation='relu', name='conv4'),
        MaxPooling2D((2, 2), name='pool4'),
        
        Flatten(),
        Dropout(0.5, name='dropout1'),
        Dense(512, activation='relu', name='dense1'),
        Dense(1, activation='sigmoid', name='output') 
    ], name="CNN_Reconstructed")
    
    return model
# =========================================================================


# =========================================================================
# ⚡ CHARGEMENT DU MODÈLE (Reconstruction + chargement des poids H5 complets)
# =========================================================================
print("⚡ Chargement du modèle CNN...")
try:
    # 1. Créer l'architecture vide et compatible
    model = create_cnn_model()
    
    # 2. Charger les poids depuis le fichier H5 complet (qui a les poids)
    model.load_weights(WEIGHTS_FILE)
    
    print(f"✅ Modèle chargé avec succès depuis {WEIGHTS_FILE} !")

except Exception as e:
    print(f"❌ ERREUR FATALE LORS DU CHARGEMENT : {e}")
    print(f"Vérifiez que le fichier {WEIGHTS_FILE} est dans le dossier racine.")
    # On arrête l'application si le modèle ne charge pas
    exit() 
# =========================================================================


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image_bytes):
    """Prétraiter l'image pour le modèle"""
    img = Image.open(io.BytesIO(image_bytes))
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Utilisation de la variable globale IMAGE_SIZE
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE)) 
    
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  
    
    return img_array

@app.route('/')
def index():
    """Page d'accueil"""
    # NOTE : Assurez-vous d'avoir un fichier 'templates/index.html'
    return render_template('index.html')

@app.route('/api/health')
def health_check():
    """Vérifier que l'API fonctionne"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """API de prédiction"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'Aucun fichier fourni'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'success': False, 'error': 'Aucun fichier sélectionné'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Format de fichier non supporté. Utilisez JPG, PNG ou GIF'}), 400
        
        image_bytes = file.read()
        
        # Sauvegarder l'image pour l'affichage
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"upload_{timestamp}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        with open(filepath, 'wb') as f:
            f.write(image_bytes)
        
        # Prétraiter l'image
        img_array = preprocess_image(image_bytes)
        
        # Faire la prédiction
        prediction = model.predict(img_array, verbose=0)
        score = float(prediction[0][0])
        
        # Interpréter les résultats
        is_dog = score > 0.5
        confidence = abs(score - 0.5) * 2 * 100
        
        if is_dog:
            class_name = "Chien"
            class_emoji = "🐶"
            class_color = "danger"
            explanation = "Le modèle détecte les caractéristiques d'un chien"
        else:
            class_name = "Chat"
            class_emoji = "🐱"
            class_color = "success"
            explanation = "Le modèle détecte les caractéristiques d'un chat"
        
        return jsonify({
            'success': True,
            'prediction': {
                'score': score,
                'class': class_name,
                'emoji': class_emoji,
                'color': class_color,
                'confidence': confidence,
                'explanation': explanation,
                'image_url': f"/{filepath.replace(os.path.sep, '/')}" # Correction du chemin pour l'URL
            }
        })
        
    except Exception as e:
        # Afficher l'erreur dans la console du serveur pour le débogage
        print(f"Erreur lors du traitement de la requête: {e}") 
        return jsonify({
            'success': False,
            'error': f'Erreur lors de la prédiction: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Le 'host='0.0.0.0'' permet d'accéder à l'application depuis votre réseau local
    app.run(debug=True, host='0.0.0.0', port=5000)