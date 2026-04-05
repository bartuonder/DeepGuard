from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from transformers import pipeline
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
import io
import torch
import json
import os
from datetime import datetime

app = FastAPI()

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

print(f"Loading PyTorch models onto {device}...")

emotion_classifier = pipeline("image-classification", model="dima806/facial_emotions_image_detection",
                              device=0 if torch.cuda.is_available() else -1)
age_classifier = pipeline("image-classification", model="nateraw/vit-age-classifier",
                          device=0 if torch.cuda.is_available() else -1)


mtcnn = MTCNN(keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

LOG_FILE = "logs.json"


def init_logs_file():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)


init_logs_file()


def write_log(log_entry):
    with open(LOG_FILE, "r+", encoding="utf-8") as f:
        try:
            logs = json.load(f)
        except json.JSONDecodeError:
            logs = []
        logs.insert(0, log_entry)
        f.seek(0)
        json.dump(logs, f, indent=4)


def get_face_embedding(image: Image.Image):
    face = mtcnn(image)
    if face is None:
        return None

    face_input = face.unsqueeze(0).to(device)
    embedding = resnet(face_input)
    return embedding


@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/logs")
async def get_logs():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            try:
                logs = json.load(f)
                return logs[:5]
            except Exception:
                return []
    return []


@app.post("/analyze")
async def analyze_face(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        target_embedding = get_face_embedding(image)

        if target_embedding is None:
            return {"status": "error", "message": "No face detected in the image."}


        match_percentage = 0.0
        auth_status = "UNAUTHORIZED"

        ref_path = "reference.jpg"
        if os.path.exists(ref_path):
            ref_img = Image.open(ref_path).convert("RGB")
            ref_embedding = get_face_embedding(ref_img)

            if ref_embedding is not None:

                cos_sim = torch.nn.functional.cosine_similarity(target_embedding, ref_embedding).item()
                match_percentage = round(((cos_sim + 1) / 2) * 100, 2)

                if match_percentage >= 80.0:
                    auth_status = "AUTHORIZED"
            else:
                return {"status": "error", "message": "No face detected in reference.jpg"}
        else:
            return {"status": "error", "message": "reference.jpg not found for identity verification."}


        emotion_results = emotion_classifier(image)
        age_results = age_classifier(image)

        top_emotion = emotion_results[0]['label'].lower()
        top_age = age_results[0]['label']


        risk_level = "LOW"
        if top_emotion in ["angry", "fear"]:
            risk_level = "HIGH"



        blocked_age_ranges = ["0-2", "3-9", "10-19"]
        if top_age in blocked_age_ranges:
            auth_status = "UNAUTHORIZED (AGE RESTRICTION)"




        result = {
            "status": "success",
            "auth_status": auth_status,
            "match_percentage": match_percentage,
            "risk_level": risk_level,
            "age": top_age,
            "emotion": top_emotion,
            "timestamp": datetime.now().isoformat()
        }


        write_log(result)

        return result

    except Exception as e:
        return {"status": "error", "message": str(e)}