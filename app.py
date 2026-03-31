from flask import Flask, render_template, Response, request, redirect, session, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from ultralytics import YOLO
import cv2
import requests
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "secret123"

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

# -------------------------------
# Database Model
# -------------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

# -------------------------------
# Load YOLO Model
# -------------------------------
model = YOLO("yolov8n.pt")

# -------------------------------
# Camera Control
# -------------------------------
camera_running = False
cap = None

def generate_frames():
    global cap, camera_running

    cap = cv2.VideoCapture(0)

    while camera_running:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                label = f"{model.names[cls]} {conf:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    if cap:
        cap.release()

# -------------------------------
# Routes
# -------------------------------

@app.route('/')
def home():
    return redirect('/login')

# Register
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = bcrypt.generate_password_hash(request.form['password']).decode('utf-8')

        user = User(username=username, password=password)
        db.session.add(user)
        db.session.commit()
        return redirect('/login')

    return render_template('register.html')

# Login
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()

        if user and bcrypt.check_password_hash(user.password, request.form['password']):
            session['user'] = user.username
            return redirect('/dashboard')

    return render_template('login.html')

# Dashboard
@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect('/login')
    return render_template('dashboard.html', user=session['user'])

# Start Camera
@app.route('/start_camera')
def start_camera():
    global camera_running
    camera_running = True
    return ('', 204)

# Stop Camera
@app.route('/stop_camera')
def stop_camera():
    global camera_running
    camera_running = False
    return ('', 204)

# Video Feed
@app.route('/video')
def video():
    if not camera_running:
        return "Camera Off"
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# Upload Image
@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    os.makedirs("static", exist_ok=True)

    filepath = "static/upload.jpg"
    file.save(filepath)

    img = cv2.imread(filepath)
    results = model(img)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = f"{model.names[cls]} {conf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    output_path = "static/output.jpg"
    cv2.imwrite(output_path, img)

    return render_template('dashboard.html', user=session['user'], img_path=output_path)

# URL Detection
@app.route('/detect_url', methods=['POST'])
def detect_url():
    url = request.form['image_url']

    resp = requests.get(url)
    img_array = np.asarray(bytearray(resp.content), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    results = model(img)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            label = f"{model.names[cls]} {conf:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    output_path = "static/url_output.jpg"
    cv2.imwrite(output_path, img)

    return render_template('dashboard.html', user=session['user'], img_path=output_path)

# Logout
@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/login')

# Run App
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)