import json
import os
import tempfile
from pathlib import Path

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.model import NoteCNN
from backend.audio_utils import (
    preprocess_audio,
    split_audio_into_segments,
    preprocess_audio_array
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_note_model.pth"
IDX_TO_CLASS_PATH = BASE_DIR / "idx_to_class.json"
TEMP_DIR = BASE_DIR / "temp"
TEMP_DIR.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Note Recognition API")



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
idx_to_class = None


@app.on_event("startup")
def load_model():
    global model, idx_to_class

    if not os.path.exists(MODEL_PATH):
        print("Model weights not found yet.")
        return

    if not os.path.exists(IDX_TO_CLASS_PATH):
        print("idx_to_class.json not found yet.")
        return

    with open(IDX_TO_CLASS_PATH, "r", encoding="utf-8") as f:
        idx_to_class = json.load(f)

    num_classes = len(idx_to_class)

    model = NoteCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    print("Model loaded successfully.")


@app.get("/")
def root():
    return {"message": "Note Recognition API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global model, idx_to_class

    if model is None or idx_to_class is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
    fd, temp_path = tempfile.mkstemp(suffix=suffix, dir=TEMP_DIR)
    os.close(fd)

    contents = await file.read()
    with open(temp_path, "wb") as f:
        f.write(contents)

    try:
        x = preprocess_audio(temp_path).to(device)

        with torch.no_grad():
            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            confidence = float(probs[0, pred_idx].item())

        note = idx_to_class[str(pred_idx)]

        return {
            "note": note,
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except PermissionError:
                print(f"Temporary file is still in use, skipped deletion: {temp_path}")
         
         
 
@app.post("/predict-sequence")
async def predict_sequence(file: UploadFile = File(...)):
    global model, idx_to_class

    if model is None or idx_to_class is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    suffix = os.path.splitext(file.filename)[1] if file.filename else ".webm"

    fd, temp_path = tempfile.mkstemp(suffix=suffix, dir=TEMP_DIR)
    os.close(fd)

    try:
        contents = await file.read()
        with open(temp_path, "wb") as f:
            f.write(contents)

        segments = split_audio_into_segments(temp_path)

        results = []

        for segment in segments:
            x = preprocess_audio_array(segment).to(device)

            with torch.no_grad():
                outputs = model(x)
                probs = torch.softmax(outputs, dim=1)
                pred_idx = int(torch.argmax(probs, dim=1).item())
                confidence = float(probs[0, pred_idx].item())

            note = idx_to_class[str(pred_idx)]

            results.append({
                "note": note,
                "confidence": round(confidence, 4)
            })

        filtered_results = []

        for item in results:
            if not filtered_results:
                filtered_results.append(item)
            else:
                if item["note"] != filtered_results[-1]["note"]:
                    filtered_results.append(item)
                else:
                    if item["confidence"] > filtered_results[-1]["confidence"]:
                        filtered_results[-1] = item

        return {
            "notes": filtered_results,
            "count": len(filtered_results)
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except PermissionError:
                print(f"Temporary file is still in use, skipped deletion: {temp_path}")
 
                
