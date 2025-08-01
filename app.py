from flask import Flask, request, jsonify, render_template, send_file, url_for
import os
from docx import Document
import cohere
import numpy as np
import torch
import torch.nn as nn
import joblib
import pennylane as qml
import json
# Import required modules
import os
import cv2
from PIL import Image
from ultralytics import YOLO
import pytesseract
import fitz  # PyMuPDF
import io
import joblib
import pandas as pd
from docx import Document
from docx.shared import Inches
import cohere
import torch
import sys
import types
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file, session
from werkzeug.utils import secure_filename
import uuid
import json

# Workaround for torch.classes issue
if not isinstance(torch.classes, types.ModuleType):
    sys.modules['torch.classes'] = types.SimpleNamespace()

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png', 'pdf'}

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

co = cohere.Client("WIArC8GebX86Vj6SxyRkQVc7VcEfKTe2Dt3BFAV0")  

document_text = ""
chat_history = []

# Load scaler and PCA
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

# Quantum setup
n_qubits = 6
dev = qml.device("default.qubit", wires=n_qubits)

def quantum_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(n_qubits), rotation='Y')
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (6, n_qubits, 3)}
qnode = qml.QNode(quantum_circuit, dev, interface="torch", diff_method="backprop")

class HybridQNN(nn.Module):
    def __init__(self):
        super(HybridQNN, self).__init__()
        self.fc1 = nn.Linear(6, n_qubits)
        self.q_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
        self.fc2 = nn.Linear(n_qubits, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.q_layer(x)
        x = self.fc2(x)
        return self.sigmoid(x)
    
# Load trained model
model = HybridQNN()
model.load_state_dict(torch.load("model_state.pth"))
model.eval()

# Main routes
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/llm')
def llm():
    return render_template("llm.html")

# Doctor routes
@app.route('/doctor')
def doctor_dashboard():
    return render_template("Doc_dashboard.html")

@app.route('/doctor/about')
def doctor_about():
    return render_template("about.html")

@app.route('/doctor/blog')
def doctor_blog():
    return render_template("blog.html")

@app.route('/doctor/contact')
def doctor_contact():
    return render_template("contact.html")

@app.route('/doctor/services')
def doctor_services():
    return render_template("services.html")

# Signup routes
@app.route('/signup/doctor')
def doctor_signup():
    return render_template("Doc_signup.html")

@app.route('/signup/user')
def user_signup():
    return render_template("User_signup.html")

# User routes
@app.route('/user')
def user_dashboard():
    return render_template("dashboard.html")

# LLM functionality routes (existing)
@app.route('/upload', methods=['POST'])
def upload():
    global document_text, chat_history
    chat_history = []  
    file = request.files['doc']
    if file.filename.endswith('.docx'):
        doc = Document(file)
        text = "\n".join([para.text for para in doc.paragraphs if para.text.strip() != ""])
        document_text = text
        return jsonify({"success": True})
    return jsonify({"success": False})

@app.route('/summary', methods=['GET'])
def get_summary():
    global document_text
    if not document_text:
        return jsonify({"summary": "No document uploaded."})

    response = co.summarize(
        text=document_text,
        model="summarize-xlarge",
        length="medium",
        format="paragraph",
        extractiveness="medium"
    )
    return jsonify({"summary": response.summary})

@app.route('/ask', methods=['POST'])
def ask():
    global document_text, chat_history
    question = request.json['question']
    chat_history.append(f"User: {question}")

    response = co.chat(
        message=question,
        documents=[{"title": "report", "text": document_text}]
    )
    answer = response.text
    chat_history.append(f"AI: {answer}")
    return jsonify({"answer": answer})

@app.route('/download-chat')
def download_chat():
    with open("chat.txt", "w", encoding="utf-8") as f:
        for entry in chat_history:
            f.write(entry + "\n")
    return send_file("chat.txt", as_attachment=True)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Input features
        form_data = request.form
        input_features = [
            int(form_data["gender"]),
            int(form_data["age"]),
            int(form_data["smoking"]),
            int(form_data["yellow_fingers"]),
            int(form_data["chronic_disease"]),
            int(form_data["fatigue"]),
            int(form_data["wheezing"]),
            int(form_data["coughing"]),
            int(form_data["shortness_of_breath"]),
            int(form_data["swallowing_difficulty"]),
            int(form_data["chest_pain"])
        ]

        # Preprocess
        features_scaled = scaler.transform([input_features])
        features_pca = pca.transform(features_scaled)
        features_tensor = torch.tensor(features_pca, dtype=torch.float32)

        # Predict
        with torch.no_grad():
            pred = model(features_tensor).item()
        result = round(pred)

        message = "Unlikely to have Lung Cancer" if result == 1 else "Likely to have Lung Cancer"
        print(message)
        # Generate explanation using Cohere
        prompt = (
    f"The input features were: Gender={input_features[0]}, Age={input_features[1]}, "
    f"Smoking={input_features[2]}, Yellow fingers={input_features[3]}, Chronic disease={input_features[4]}, "
    f"Fatigue={input_features[5]}, Wheezing={input_features[6]}, Coughing={input_features[7]}, "
    f"Shortness of breath={input_features[8]}, Swallowing difficulty={input_features[9]}, "
    f"Chest pain={input_features[10]}. Based on these, the AI model predicted: '{message}'. "
    f"Give a clear and simple explanation of this prediction in three numbered points. provide a HTML markup with a div of unordered list and points as list elements so that i can easily integrate with html app, "
    f"with proper spacing between them. The explanation should be easy to understand and should recommend following a healthy lifestyle explain everything brief in three points."
)


        cohere_response = co.generate(
            model='command-r-plus',
            prompt=prompt,
            max_tokens=300,
            temperature=0.7
        )
        explanation = cohere_response.generations[0].text.strip()

        return jsonify({
    "message": message,
    "explanation": explanation,
    "input_data": form_data
})


    except Exception as e:
        return f"Error occurred: {e}"


# Check if Tesseract is installed
def is_tesseract_installed():
    try:
        pytesseract.get_tesseract_version()
        return True
    except pytesseract.TesseractNotFoundError:
        return False
    except Exception:
        return False

app.config['TESSERACT_INSTALLED'] = is_tesseract_installed()

# === Initialize Cohere ===
cohere_api_key = "WIArC8GebX86Vj6SxyRkQVc7VcEfKTe2Dt3BFAV0"
co = cohere.Client(cohere_api_key)

# === Load Models and Encoders ===
yolo_model = YOLO(r"./best.pt")
best_model = joblib.load(r"./model_treatment_plan1.pkl")
label_encoders = joblib.load(r"./label_encoders1.pkl")
target_encoder = joblib.load(r"./target_encoders1.pkl")

pixel_to_cm = 0.07

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def classify_tumor_stage(size_cm):
    if size_cm <= 3:
        return "T1"
    elif size_cm <= 5:
        return "T2"
    elif size_cm <= 7:
        return "T3"
    else:
        return "T4"

def analyze_tumor(image_path):
    results = yolo_model.predict(image_path, imgsz=640, conf=0.25)
    original_image = cv2.imread(image_path)
    height, width, _ = original_image.shape
    detection_data = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        box_width_px = x2 - x1
        box_height_px = y2 - y1
        area_px = box_width_px * box_height_px
        center_x = x1 + box_width_px / 2

        cv2.rectangle(original_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

        width_cm = box_width_px * pixel_to_cm
        height_cm = box_height_px * pixel_to_cm
        area_cm2 = width_cm * height_cm
        size_cm = max(width_cm, height_cm)

        side = "Left Lung" if center_x < width / 2 else "Right Lung"
        confidence = box.conf[0].item()
        stage = classify_tumor_stage(size_cm)

        detection_data.append({
            "tumor_location": side,
            "tumor_size_cm": round(size_cm, 2),
            "tumor_area_cm2": round(area_cm2, 2),
            "tumor_stage": stage,
            "confidence": round(confidence * 100, 2)
        })

    annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], "annotated_" + os.path.basename(image_path))
    cv2.imwrite(annotated_path, original_image)
    return detection_data, annotated_path

def extract_biomarker_results_from_pdf(pdf_path):
    biomarkers = ['EGFR', 'ALK', 'KRAS', 'PD-L1', 'BRAF']
    result_dict = {}

    try:
        with open(pdf_path, 'rb') as file:
            pdf_bytes = file.read()
            doc = fitz.open("pdf", pdf_bytes)
            first_page = doc.load_page(0)
            pix = first_page.get_pixmap(dpi=300)
            image_bytes = pix.tobytes("png")
            image = Image.open(io.BytesIO(image_bytes))

            try:
                text = pytesseract.image_to_string(image)
                
                for line in text.splitlines():
                    for biomarker in biomarkers:
                        if biomarker in line:
                            parts = line.split()
                            if len(parts) >= 2 and parts[0] == biomarker:
                                value = parts[1].capitalize()
                                if value in ["Positive", "Negative"]:
                                    result_dict[biomarker] = value
            except pytesseract.TesseractNotFoundError:
                raise Exception("Tesseract is not installed or it's not in your PATH. See README file for more information.")
            except Exception as e:
                raise Exception(f"Error processing text with Tesseract: {str(e)}")
    except Exception as e:
        raise Exception(f"Error processing PDF: {str(e)}")

    return result_dict

def prepare_model_input(tumor_features, cancer_type, chronic_conditions, biomarkers):
    # Ensure biomarker values are properly formatted
    def format_biomarker(value):
        if value == 0 or value not in ["Positive", "Negative"]:
            return "Negative"  # Default to Negative for missing or invalid values
        return value
        
    return {
        "tumor_location": tumor_features["tumor_location"],
        "tumor_size_cm": tumor_features["tumor_size_cm"],
        "tumor_area_cm2": tumor_features["tumor_area_cm2"],
        "tumor_stage": tumor_features["tumor_stage"],
        "cancer_type": cancer_type,
        "chronic_condition": ", ".join(chronic_conditions),
        "EGFR": format_biomarker(biomarkers.get("EGFR", "Negative")),
        "ALK": format_biomarker(biomarkers.get("ALK", "Negative")),
        "KRAS": format_biomarker(biomarkers.get("KRAS", "Negative")),
        "PD-L1": format_biomarker(biomarkers.get("PD-L1", "Negative")),
        "BRAF": format_biomarker(biomarkers.get("BRAF", "Negative")),
    }

def encode_sample_input(sample_input, encoders):
    df = pd.DataFrame([sample_input])
    for column, le in encoders.items():
        if column in df.columns:
            # Check if values are in the encoder's classes
            # If not, default to the first class (usually 'Negative' for biomarkers)
            if df[column].iloc[0] not in le.classes_:
                print(f"Warning: Value '{df[column].iloc[0]}' not in encoder classes for {column}. Using default value.")
                df[column] = le.classes_[0]
            df[column] = le.transform(df[column])
    return df

def generate_summary_with_cohere(tumor_data, biomarkers, cancer_type, chronic_condition, treatment_plan):
    prompt = f"""Generate a detailed medical report in simple, human-understandable language based on the following:
Tumor Location: {tumor_data['tumor_location']}
Tumor Size (cm): {tumor_data['tumor_size_cm']}
Tumor Area (cm²): {tumor_data['tumor_area_cm2']}
Tumor Stage: {tumor_data['tumor_stage']}
Cancer Type: {cancer_type}
Chronic Conditions: {', '.join(chronic_condition)}
Biomarkers: {', '.join([f"{k}: {v}" for k, v in biomarkers.items()])}
Recommended Treatment Plan: {treatment_plan}

Write a professional but easy-to-read summary that can be shared with the patient and medical staff. dont give patient overview Dont give small summary para only All words should be of same size Warning: dont use ## and * symbols
"""

    response = co.generate(
        model="command-r-plus",
        prompt=prompt,
        max_tokens=500,
        temperature=0.7,
    )
    return response.generations[0].text.strip()

def generate_word_report(tumor_data, biomarkers, cancer_type, chronic_condition, treatment_plan, image_path, summary_text):
    doc = Document()
    doc.add_heading("Lung Cancer Report", level=1)

    doc.add_heading("Generated Summary", level=2)
    doc.add_paragraph(summary_text)

    doc.add_heading("Tumor Analysis", level=2)
    for k, v in tumor_data.items():
        doc.add_paragraph(f"{k.replace('_', ' ').capitalize()}: {v}")

    doc.add_heading("Biomarkers", level=2)
    for k, v in biomarkers.items():
        doc.add_paragraph(f"{k}: {v}")

    doc.add_heading("Patient Info", level=2)
    doc.add_paragraph(f"Cancer Type: {cancer_type}")
    doc.add_paragraph(f"Chronic Conditions: {', '.join(chronic_condition)}")

    doc.add_heading("Recommended Treatment Plan", level=2)
    doc.add_paragraph(treatment_plan)

    doc.add_heading("Tumor Detection Image", level=2)
    doc.add_picture(image_path, width=Inches(5))

    output_path = os.path.join(app.config['UPLOAD_FOLDER'], f"Lung_Cancer_Report_{uuid.uuid4().hex[:8]}.docx")
    doc.save(output_path)
    return output_path

# Routes
@app.route('/doctor/detect', methods=['GET', 'POST'])
def detect():
    if request.method == 'POST':
        if 'ct_image' not in request.files:
            return jsonify({'message': 'No file part'}), 400
        
        file = request.files['ct_image']
        
        if file.filename == '':
            return jsonify({'message': 'No selected file'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            try:
                tumor_data, annotated_image_path = analyze_tumor(file_path)
                
                if tumor_data:
                    # Store in session
                    session['tumor'] = tumor_data[0]
                    session['annotated_image_path'] = annotated_image_path
                    return jsonify({'success': True})
                else:
                    return jsonify({'message': 'No tumor detected in the image'}), 400
                    
            except Exception as e:
                return jsonify({'message': f'Error analyzing image: {str(e)}'}), 500
        
        return jsonify({'message': 'Invalid file type'}), 400
    
    # GET request - render the detection page
    return render_template('detection.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'ct_image' not in request.files:
        flash('No file part')
        return redirect(url_for('index'))
    
    file = request.files['ct_image']
    
    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        try:
            tumor_data, annotated_image_path = analyze_tumor(file_path)
            
            if tumor_data:
                # Store in session
                session['tumor'] = tumor_data[0]
                session['annotated_image_path'] = annotated_image_path
                
                # Add active_tab to indicate which tab should be active
                return render_template('detection.html', 
                                    tumor=tumor_data[0], 
                                    annotated_image=os.path.basename(annotated_image_path),
                                    active_tab='analysis')
            else:
                flash('No tumor detected in the image')
                return redirect(url_for('index'))
                
        except Exception as e:
            flash(f'Error analyzing image: {str(e)}')
            return redirect(url_for('index'))
    
    flash('Invalid file type')
    return redirect(url_for('index'))

@app.route('/treatment', methods=['GET', 'POST'])
def treatment():
    if 'tumor' not in session:
        flash('Please analyze a CT scan first')
        return redirect(url_for('index'))
    
    # Check if Tesseract is installed and warn the user if it's not
    if not app.config['TESSERACT_INSTALLED']:
        flash('Warning: Tesseract OCR is not installed. You will not be able to process biomarker reports. See README file for installation instructions.')
    
    if request.method == 'POST':
        if 'biomarker_pdf' not in request.files:
            flash('No file part')
            return redirect(url_for('index'))
        
        file = request.files['biomarker_pdf']
        cancer_type = request.form.get('cancer_type')
        chronic_conditions = request.form.getlist('chronic_conditions')
        
        if not cancer_type or not chronic_conditions:
            flash('Please fill all required fields')
            return redirect(url_for('index'))
        
        if file.filename == '':
            flash('No selected file')
            return redirect(url_for('index'))
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            try:
                biomarkers = extract_biomarker_results_from_pdf(file_path)
                session['biomarkers'] = biomarkers
                
                model_input = prepare_model_input(
                    session['tumor'],
                    cancer_type,
                    chronic_conditions,
                    biomarkers
                )
                
                encoded_input = encode_sample_input(model_input, label_encoders)
                prediction = best_model.predict(encoded_input)
                treatment_plan = target_encoder.inverse_transform(prediction)[0]
                
                summary = generate_summary_with_cohere(
                    session['tumor'],
                    biomarkers,
                    cancer_type,
                    chronic_conditions,
                    treatment_plan
                )
                
                report_path = generate_word_report(
                    session['tumor'],
                    biomarkers,
                    cancer_type,
                    chronic_conditions,
                    treatment_plan,
                    session['annotated_image_path'],
                    summary
                )
                
                session['treatment_plan'] = treatment_plan
                session['summary'] = summary
                session['report_path'] = report_path
                
                return render_template('detection.html',
                                    tumor=session['tumor'],
                                    biomarkers=biomarkers,
                                    cancer_type=cancer_type,
                                    chronic_conditions=chronic_conditions,
                                    treatment_plan=treatment_plan,
                                    summary=summary,
                                    annotated_image=os.path.basename(session['annotated_image_path']),
                                    active_tab='results')
                
            except Exception as e:
                flash(f'Error processing data: {str(e)}')
                return redirect(url_for('index'))
    
    return render_template('detection.html', tumor=session.get('tumor'), active_tab='treatment')

@app.route('/download_report')
def download_report():
    if 'report_path' not in session:
        flash('No report available')
        return redirect(url_for('index'))
    
    return send_file(session['report_path'], as_attachment=True)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))


if __name__ == "__main__":
    app.run(debug=True)