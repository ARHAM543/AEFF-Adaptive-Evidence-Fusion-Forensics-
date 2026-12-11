import io
import os
import random
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch
import torchvision.transforms as transforms
import uvicorn
import pandas as pd

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import CHECKPOINTS_DIR, SPLITS_DIR, IMG_SIZE, NORM_MEAN, NORM_STD, DEVICE
from model import get_gan_detector, get_diffusion_detector

app = FastAPI(title="AEFF AI-Generated Image Detector UI", description="Dual-Model Forensic Evaluator for GAN & Diffusion Images")

# Preprocessing transform
transform_pipeline = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
])

# Global model containers
models = {}


def load_models():
    print(f"Loading models onto device: {DEVICE}...")
    
    gan_path = CHECKPOINTS_DIR / "GANDetector_best.pth"
    diff_path = CHECKPOINTS_DIR / "DiffusionDetector_best.pth"

    if not gan_path.exists() or not diff_path.exists():
        raise FileNotFoundError(f"Checkpoints not found in {CHECKPOINTS_DIR}. Please run training first.")

    # Load GANDetector
    gan_model = get_gan_detector(pretrained=False)
    gan_ckpt = torch.load(gan_path, map_location=DEVICE, weights_only=False)
    gan_model.load_state_dict(gan_ckpt["model_state_dict"])
    gan_model.to(DEVICE)
    gan_model.eval()
    models["GANDetector"] = gan_model

    # Load DiffusionDetector
    diff_model = get_diffusion_detector(pretrained=False)
    diff_ckpt = torch.load(diff_path, map_location=DEVICE, weights_only=False)
    diff_model.load_state_dict(diff_ckpt["model_state_dict"])
    diff_model.to(DEVICE)
    diff_model.eval()
    models["DiffusionDetector"] = diff_model

    print("All detector models loaded successfully!")


@app.on_event("startup")
def startup_event():
    load_models()


def predict_image_tensor(img_tensor: torch.Tensor):
    img_tensor = img_tensor.unsqueeze(0).to(DEVICE)
    results = {}
    
    with torch.no_grad():
        for name, model in models.items():
            start_t = time.time()
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
            pred_class = int(torch.argmax(outputs, dim=1).item())
            inf_time = (time.time() - start_t) * 1000.0

            real_prob = float(probs[0]) * 100.0
            fake_prob = float(probs[1]) * 100.0

            results[name] = {
                "prediction": "Real" if pred_class == 0 else "Fake",
                "label": pred_class,
                "confidence": round(max(real_prob, fake_prob), 2),
                "real_probability": round(real_prob, 2),
                "fake_probability": round(fake_prob, 2),
                "inference_time_ms": round(inf_time, 2)
            }

    # Cross-detector agreement analysis
    gan_pred = results["GANDetector"]["prediction"]
    diff_pred = results["DiffusionDetector"]["prediction"]
    
    if gan_pred == diff_pred:
        agreement_status = "Consensus Agreement"
        if gan_pred == "Real":
            analysis = "Both detectors classify this image as authentic Real (No generator artifacts detected)."
        else:
            analysis = "Both detectors classify this image as Fake / AI-Generated."
    else:
        agreement_status = "Cross-Family Disagreement (Domain Blindspot)"
        if gan_pred == "Fake" and diff_pred == "Real":
            analysis = "GANDetector flagged GAN-specific frequency/upsampling artifacts, whereas DiffusionDetector did not identify diffusion noise traces."
        else:
            analysis = "DiffusionDetector flagged diffusion residual noise signatures, whereas GANDetector missed it due to lack of GAN grid artifacts."

    return {
        "models": results,
        "agreement_status": agreement_status,
        "forensic_analysis": analysis
    }


@app.post("/api/predict")
async def api_predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        img_tensor = transform_pipeline(image)
        prediction_data = predict_image_tensor(img_tensor)
        return JSONResponse(content=prediction_data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image processing error: {str(e)}")


@app.get("/api/get_sample_path")
def get_sample_path(domain: str, label_type: str):
    prefix = "gan" if domain.lower() == "gan" else "diffusion"
    csv_file = SPLITS_DIR / f"{prefix}_test.csv"
    if not csv_file.exists():
        raise HTTPException(status_code=404, detail="Test split CSV not found")
    
    df = pd.read_csv(csv_file)
    target_label = 0 if label_type.lower() == "real" else 1
    subset = df[df["label"] == target_label]
    if subset.empty:
        raise HTTPException(status_code=404, detail="No samples found")
    
    sample_row = subset.sample(n=1, random_state=random.randint(1, 999999)).iloc[0]
    return {
        "filepath": sample_row["filepath"],
        "filename": Path(sample_row["filepath"]).name,
        "domain": domain,
        "true_label": "Real" if target_label == 0 else "Fake"
    }


@app.get("/api/serve_image")
def serve_image(path: str):
    file_path = Path(path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)


@app.post("/api/predict_sample")
def predict_sample(path: str):
    file_path = Path(path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    image = Image.open(file_path).convert("RGB")
    img_tensor = transform_pipeline(image)
    return predict_image_tensor(img_tensor)


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AEFF: Dual AI-Generated Image Detector</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0e17;
            --bg-secondary: #121826;
            --card-bg: rgba(22, 30, 49, 0.75);
            --card-border: rgba(255, 255, 255, 0.08);
            --accent-cyan: #00d4ff;
            --accent-purple: #7928ca;
            --accent-green: #00f090;
            --accent-red: #ff3366;
            --accent-orange: #ff9900;
            --text-primary: #f0f4fc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        body {
            background-color: var(--bg-primary);
            background-image: 
                radial-gradient(circle at 15% 15%, rgba(0, 212, 255, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(121, 40, 202, 0.08) 0%, transparent 40%);
            color: var(--text-primary);
            min-height: 100vh;
            padding: 2rem 1.5rem;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .container {
            width: 100%;
            max-width: 1100px;
        }

        header {
            text-align: center;
            margin-bottom: 2rem;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            background: rgba(0, 212, 255, 0.12);
            border: 1px solid rgba(0, 212, 255, 0.3);
            border-radius: 999px;
            color: var(--accent-cyan);
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            margin-bottom: 0.8rem;
        }

        .badge-dot {
            width: 6px;
            height: 6px;
            background: var(--accent-cyan);
            border-radius: 50%;
            box-shadow: 0 0 8px var(--accent-cyan);
        }

        h1 {
            font-size: 2.4rem;
            font-weight: 800;
            background: linear-gradient(135deg, #ffffff 30%, var(--accent-cyan) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            letter-spacing: -0.5px;
        }

        .subtitle {
            color: var(--text-secondary);
            font-size: 1rem;
            max-width: 680px;
            margin: 0 auto;
            line-height: 1.5;
        }

        /* Main Grid */
        .workspace-grid {
            display: grid;
            grid-template-columns: 1fr 1.3fr;
            gap: 1.5rem;
            margin-bottom: 2rem;
        }

        @media (max-width: 868px) {
            .workspace-grid {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 1.5rem;
            backdrop-filter: blur(16px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.36);
        }

        .card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1.2rem;
        }

        .card-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Upload Area */
        .dropzone {
            border: 2px dashed rgba(255, 255, 255, 0.15);
            border-radius: 12px;
            padding: 2rem 1.5rem;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s ease;
            background: rgba(10, 14, 23, 0.5);
            position: relative;
            overflow: hidden;
            min-height: 220px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }

        .dropzone:hover, .dropzone.dragover {
            border-color: var(--accent-cyan);
            background: rgba(0, 212, 255, 0.04);
        }

        .dropzone-icon {
            font-size: 2.5rem;
            margin-bottom: 0.8rem;
            color: var(--text-secondary);
        }

        .dropzone-text {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.3rem;
        }

        .dropzone-subtext {
            font-size: 0.8rem;
            color: var(--text-muted);
        }

        .image-preview {
            max-width: 100%;
            max-height: 240px;
            border-radius: 10px;
            object-fit: contain;
            display: none;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.5);
        }

        /* Quick Samples */
        .samples-section {
            margin-top: 1.2rem;
        }

        .samples-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.6rem;
        }

        .samples-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.5rem;
        }

        .sample-btn {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--card-border);
            border-radius: 8px;
            padding: 8px 10px;
            color: var(--text-secondary);
            font-size: 0.8rem;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .sample-btn:hover {
            background: rgba(0, 212, 255, 0.1);
            border-color: rgba(0, 212, 255, 0.4);
            color: #ffffff;
            transform: translateY(-1px);
        }

        .sample-tag {
            font-size: 0.7rem;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 700;
        }

        .tag-real { background: rgba(0, 240, 144, 0.15); color: var(--accent-green); }
        .tag-fake { background: rgba(255, 51, 102, 0.15); color: var(--accent-red); }

        /* Output Column */
        .results-container {
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }

        .detector-card {
            background: rgba(10, 14, 23, 0.6);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 1.2rem;
            position: relative;
            transition: all 0.3s ease;
        }

        .detector-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.8rem;
        }

        .detector-name {
            font-size: 1rem;
            font-weight: 700;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .model-chip {
            font-size: 0.75rem;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
        }

        .pred-badge {
            padding: 6px 16px;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 800;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
        }

        .pred-real {
            background: linear-gradient(135deg, rgba(0, 240, 144, 0.2), rgba(0, 240, 144, 0.05));
            border: 1px solid var(--accent-green);
            color: var(--accent-green);
        }

        .pred-fake {
            background: linear-gradient(135deg, rgba(255, 51, 102, 0.25), rgba(255, 51, 102, 0.05));
            border: 1px solid var(--accent-red);
            color: var(--accent-red);
        }

        .pred-pending {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: var(--text-muted);
        }

        /* Meter Bars */
        .meter-container {
            margin-top: 0.8rem;
        }

        .meter-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-bottom: 0.3rem;
            font-weight: 600;
        }

        .meter-bar {
            height: 10px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 999px;
            overflow: hidden;
            display: flex;
        }

        .meter-fill-real {
            background: var(--accent-green);
            transition: width 0.5s ease;
            box-shadow: 0 0 10px rgba(0, 240, 144, 0.5);
        }

        .meter-fill-fake {
            background: var(--accent-red);
            transition: width 0.5s ease;
            box-shadow: 0 0 10px rgba(255, 51, 102, 0.5);
        }

        /* Agreement Banner */
        .agreement-box {
            background: rgba(121, 40, 202, 0.12);
            border: 1px solid rgba(121, 40, 202, 0.3);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            display: none;
            animation: fadeIn 0.3s ease;
        }

        .agreement-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--accent-cyan);
            margin-bottom: 0.3rem;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .agreement-desc {
            font-size: 0.85rem;
            color: var(--text-secondary);
            line-height: 1.4;
        }

        /* Spinner */
        .spinner {
            border: 3px solid rgba(255, 255, 255, 0.1);
            border-top: 3px solid var(--accent-cyan);
            border-radius: 50%;
            width: 28px;
            height: 28px;
            animation: spin 0.8s linear infinite;
            display: none;
            margin: 1rem auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        footer {
            margin-top: auto;
            text-align: center;
            font-size: 0.8rem;
            color: var(--text-muted);
            padding-top: 1rem;
        }
    </style>
</head>
<body>

<div class="container">
    <header>
        <div class="badge">
            <span class="badge-dot"></span>
            Dual-Backbone Forensic Inference Active (RTX 3050 CUDA)
        </div>
        <h1>AI-Generated Image Detector</h1>
        <p class="subtitle">
            Evaluate images simultaneously across <strong>GANDetector</strong> and <strong>DiffusionDetector</strong> (EfficientNet-B0) to observe cross-generator generalization behavior in real-time.
        </p>
    </header>

    <div class="workspace-grid">
        <!-- Upload Card -->
        <div class="card">
            <div class="card-header">
                <div class="card-title">
                    <span>Input Image</span>
                </div>
                <span id="image-info" class="model-chip">Ready</span>
            </div>

            <div class="dropzone" id="dropzone" onclick="document.getElementById('file-input').click()">
                <div id="dropzone-prompt">
                    <div class="dropzone-icon">&#8682;</div>
                    <div class="dropzone-text">Click to upload or drag & drop</div>
                    <div class="dropzone-subtext">Supports JPG, PNG, WEBP</div>
                </div>
                <img id="image-preview" class="image-preview" alt="Preview">
                <input type="file" id="file-input" accept="image/*" style="display: none;" onchange="handleFileUpload(event)">
            </div>

            <div class="samples-section">
                <div class="samples-title">Or Test with Balanced Holdout Samples</div>
                <div class="samples-grid">
                    <button class="sample-btn" onclick="loadSample('GAN', 'real')">
                        <span>GAN Sample</span>
                        <span class="sample-tag tag-real">Real</span>
                    </button>
                    <button class="sample-btn" onclick="loadSample('GAN', 'fake')">
                        <span>GAN Sample</span>
                        <span class="sample-tag tag-fake">Fake (GAN)</span>
                    </button>
                    <button class="sample-btn" onclick="loadSample('Diffusion', 'real')">
                        <span>Diffusion Sample</span>
                        <span class="sample-tag tag-real">Real</span>
                    </button>
                    <button class="sample-btn" onclick="loadSample('Diffusion', 'fake')">
                        <span>Diffusion Sample</span>
                        <span class="sample-tag tag-fake">Fake (Diffusion)</span>
                    </button>
                </div>
            </div>
            
            <div class="spinner" id="loading-spinner"></div>
        </div>

        <!-- Prediction Outputs -->
        <div class="card">
            <div class="card-header">
                <div class="card-title">Forensic Predictions</div>
                <span id="latency-chip" class="model-chip">Awaiting Image</span>
            </div>

            <div class="results-container">
                <!-- GANDetector Card -->
                <div class="detector-card" id="card-gan">
                    <div class="detector-header">
                        <div>
                            <div class="detector-name">
                                <span>GANDetector</span>
                            </div>
                            <div class="model-chip">Trained on GAN Generator Artifacts</div>
                        </div>
                        <div class="pred-badge pred-pending" id="badge-gan">Pending</div>
                    </div>

                    <div class="meter-container">
                        <div class="meter-labels">
                            <span id="gan-real-lbl">Real: 0%</span>
                            <span id="gan-fake-lbl">Fake: 0%</span>
                        </div>
                        <div class="meter-bar">
                            <div class="meter-fill-real" id="gan-bar-real" style="width: 50%;"></div>
                            <div class="meter-fill-fake" id="gan-bar-fake" style="width: 50%;"></div>
                        </div>
                    </div>
                </div>

                <!-- DiffusionDetector Card -->
                <div class="detector-card" id="card-diff">
                    <div class="detector-header">
                        <div>
                            <div class="detector-name">
                                <span>DiffusionDetector</span>
                            </div>
                            <div class="model-chip">Trained on Diffusion Residual Noise</div>
                        </div>
                        <div class="pred-badge pred-pending" id="badge-diff">Pending</div>
                    </div>

                    <div class="meter-container">
                        <div class="meter-labels">
                            <span id="diff-real-lbl">Real: 0%</span>
                            <span id="diff-fake-lbl">Fake: 0%</span>
                        </div>
                        <div class="meter-bar">
                            <div class="meter-fill-real" id="diff-bar-real" style="width: 50%;"></div>
                            <div class="meter-fill-fake" id="diff-bar-fake" style="width: 50%;"></div>
                        </div>
                    </div>
                </div>

                <!-- Agreement & Forensic Analysis -->
                <div class="agreement-box" id="agreement-box">
                    <div class="agreement-title" id="agreement-title">
                        <span>&#128300;</span> Consensus Analysis
                    </div>
                    <div class="agreement-desc" id="agreement-desc"></div>
                </div>
            </div>
        </div>
    </div>

    <footer>
        AEFF Mid-Sem Evaluation &bull; EfficientNet-B0 Binary Detectors &bull; PyTorch CUDA Acceleration
    </footer>
</div>

<script>
    const dropzone = document.getElementById('dropzone');
    const dropzonePrompt = document.getElementById('dropzone-prompt');
    const imagePreview = document.getElementById('image-preview');
    const spinner = document.getElementById('loading-spinner');
    const latencyChip = document.getElementById('latency-chip');
    const imageInfo = document.getElementById('image-info');

    // Drag and drop handlers
    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            processFile(e.dataTransfer.files[0]);
        }
    });

    function handleFileUpload(event) {
        if (event.target.files && event.target.files[0]) {
            processFile(event.target.files[0]);
        }
    }

    function showImagePreview(src) {
        imagePreview.src = src;
        imagePreview.style.display = 'block';
        dropzonePrompt.style.display = 'none';
    }

    async function processFile(file) {
        const reader = new FileReader();
        reader.onload = (e) => showImagePreview(e.target.result);
        reader.readAsDataURL(file);

        imageInfo.innerText = `${file.name.substring(0, 16)}... (${(file.size/1024).toFixed(1)} KB)`;
        spinner.style.display = 'block';
        latencyChip.innerText = 'Inferencing...';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const startT = performance.now();
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();
            const clientLatency = Math.round(performance.now() - startT);
            renderResults(data, clientLatency);
        } catch (err) {
            alert('Error running inference: ' + err);
        } finally {
            spinner.style.display = 'none';
        }
    }

    async function loadSample(domain, labelType) {
        spinner.style.display = 'block';
        latencyChip.innerText = 'Fetching sample...';
        
        try {
            const sampleRes = await fetch(`/api/get_sample_path?domain=${domain}&label_type=${labelType}`);
            const sampleData = await sampleRes.json();
            
            showImagePreview(`/api/serve_image?path=${encodeURIComponent(sampleData.filepath)}`);
            imageInfo.innerText = `Sample: ${sampleData.domain} ${sampleData.true_label}`;

            const predRes = await fetch(`/api/predict_sample?path=${encodeURIComponent(sampleData.filepath)}`, {
                method: 'POST'
            });
            const predData = await predRes.json();
            renderResults(predData, predData.models.GANDetector.inference_time_ms + predData.models.DiffusionDetector.inference_time_ms);
        } catch (err) {
            alert('Error loading sample: ' + err);
        } finally {
            spinner.style.display = 'none';
        }
    }

    function renderResults(data, latency) {
        latencyChip.innerText = `Inference: ${Math.round(latency)}ms`;

        const gan = data.models.GANDetector;
        const diff = data.models.DiffusionDetector;

        // GAN UI
        updateDetectorUI('gan', gan);
        // Diffusion UI
        updateDetectorUI('diff', diff);

        // Agreement Box
        const agreeBox = document.getElementById('agreement-box');
        const agreeTitle = document.getElementById('agreement-title');
        const agreeDesc = document.getElementById('agreement-desc');

        agreeBox.style.display = 'block';
        agreeTitle.innerHTML = `<span>&#128300;</span> ${data.agreement_status}`;
        agreeDesc.innerText = data.forensic_analysis;
    }

    function updateDetectorUI(prefix, result) {
        const badge = document.getElementById(`badge-${prefix}`);
        const realLbl = document.getElementById(`${prefix}-real-lbl`);
        const fakeLbl = document.getElementById(`${prefix}-fake-lbl`);
        const barReal = document.getElementById(`${prefix}-bar-real`);
        const barFake = document.getElementById(`${prefix}-bar-fake`);

        const isReal = result.prediction === 'Real';
        badge.className = `pred-badge ${isReal ? 'pred-real' : 'pred-fake'}`;
        badge.innerText = `${result.prediction} (${result.confidence}%)`;

        realLbl.innerText = `Real: ${result.real_probability}%`;
        fakeLbl.innerText = `Fake: ${result.fake_probability}%`;

        barReal.style.width = `${result.real_probability}%`;
        barFake.style.width = `${result.fake_probability}%`;
    }
</script>

</body>
</html>
"""
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
