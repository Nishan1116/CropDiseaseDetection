from flask import Flask, render_template, request, redirect, url_for, session
import mysql.connector
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
import cv2
import os
from datetime import datetime
from uuid import uuid4


app = Flask(__name__)
app.secret_key = "your_secret_key_here"

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


db = mysql.connector.connect(
    host="localhost",
    user="root",        
    password="morty",   
    database="cropguard"   
)
cursor = db.cursor()


cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    password VARCHAR(100) NOT NULL
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) NOT NULL,
    image_path VARCHAR(255),
    prediction VARCHAR(255),
    confidence FLOAT,
    treatment TEXT,
    timestamp DATETIME
)
""")


model = load_model("crop_disease_model.h5")


class_labels = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___healthy',
    'Not a leaf. Please make sure you upload a proper leaf image.',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___healthy',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___healthy',
    
]


treatments = {
    'Apple___Apple_scab': 'Remove fallen leaves, prune for air circulation and apply fungicides like captan or mancozeb at early signs.',
    'Apple___Black_rot': 'Remove infected fruit and apply fungicides such as thiophanate-methyl.',
    'Apple___healthy': 'No treatment needed. Maintain regular monitoring.',
    'Cherry_(including_sour)___Powdery_mildew': 'Apply sulfur or potassium bicarbonate-based fungicides.',
    'Cherry_(including_sour)___healthy': 'No action needed. Continue preventive care.',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 'Rotate crops and use fungicides like strobilurins.',
    'Corn_(maize)___Common_rust_': 'Use resistant hybrids and apply fungicides with strobilurin and triazole if severe.',
    'Corn_(maize)___healthy': 'All good! Maintain proper soil and irrigation.',
    'Grape___Black_rot': 'Remove mummified grapes and apply myclobutanil fungicide.',
    'Grape___Esca_(Black_Measles)': 'No chemical cure. Remove infected vines and improve drainage.',
    'Grape___healthy': 'No issues found. Keep vines pruned and spaced.',
    'Peach___Bacterial_spot': 'Use copper-based bactericides and plant resistant varieties.',
    'Peach___healthy': 'Everything’s fine. Inspect regularly.',
    'Tomato___Bacterial_spot': 'Apply copper sprays and avoid overhead irrigation.',
    'Tomato___Septoria_leaf_spot': 'Use fungicides like chlorothalonil and remove infected leaves.',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Control whiteflies and use resistant seeds.',
    'Tomato___healthy': 'No disease detected. Keep monitoring weekly.',
}


def model_predict(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    index = int(np.argmax(preds))
    confidence = float(np.max(preds))
    if index < 0 or index >= len(class_labels):
        label = 'Unknown'
    else:
        label = class_labels[index]
    return label, confidence



@app.route('/')
def home():
    return redirect(url_for('index'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    msg = ""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        cursor.execute("SELECT * FROM users WHERE username=%s AND password=%s", (username, password))
        user = cursor.fetchone()

        if user:
            session['username'] = username
            return redirect(url_for('index'))
        else:
            msg = "Invalid username or password!"
    return render_template('login.html', msg=msg)

@app.route('/register', methods=['GET', 'POST'])
def register():
    msg = ""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        try:
            cursor.execute("INSERT INTO users (username, password) VALUES (%s, %s)", (username, password))
            db.commit()
            return redirect(url_for('login'))
        except mysql.connector.Error:
            msg = "Username already exists!"
    return render_template('register.html', msg=msg)

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('index'))

@app.route('/index', methods=['GET', 'POST'])
def index():
    username = session.get('username', "Guest")

    if request.method == 'POST':
        file = request.files.get('image')
        if file:
            ext = os.path.splitext(file.filename)[1]
            filename = f"{uuid4().hex}{ext}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            try:
                label, confidence = model_predict(file_path)
            except Exception as e:
                return render_template('index.html', prediction=None, username=username, error=str(e))

          
            if label == "Not a leaf. Please make sure you upload a proper leaf image.":
                treatment = None
            else:
                treatment = treatments.get(label, "No treatment recommendation available.")

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

           
            if username != "Guest":
                confidence_pct = round(confidence * 100, 2)
                cursor.execute("""
                    INSERT INTO history (username, image_path, prediction, confidence, treatment, timestamp)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, (username, filename, label, confidence_pct, treatment, timestamp))
                db.commit()

            return render_template(
                'index.html',
                prediction=label,
                confidence=round(confidence * 100, 2),
                treatment=treatment,
                image=filename,
                timestamp=timestamp,
                username=username
            )
    return render_template('index.html', prediction=None, username=username)

@app.route('/history')
def history():
    if 'username' not in session:
        return redirect(url_for('login'))

    cursor.execute("SELECT image_path, prediction, confidence, treatment, timestamp FROM history WHERE username=%s ORDER BY timestamp DESC", (session['username'],))
    records = cursor.fetchall()

    return render_template('history.html', records=records, username=session['username'])

if __name__ == '__main__':
    app.run(debug=True)
