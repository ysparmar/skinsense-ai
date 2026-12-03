---
title: SkinSenseAI API
emoji: ✨
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# SkinSenseAI — Personalized Skincare Guide & Assistant

SkinSenseAI is a web application that helps users understand their skin, explore suitable skincare products, build a daily morning and night routine, and ask follow-up skincare questions safely.

---

## What It Does

1. **Private Photo Check (Optional):** Detects your face locally and estimates acne severity (**Mild**, **Moderate**, **Severe**, or **Very Severe**) along with an optional skin tone estimate. Your photo stays on your computer and is never sent to external AI.
2. **Skin Questionnaire:** Collects your skin type, main skin concerns, sensitivity level, known ingredient allergies, product preferences, and optional budget in ₹ (INR).
3. **Allergy-Safe Product Matches:** Ranks over 700 cleaned skincare products, filters out your selected allergens, applies your INR budget where Indian prices are available, and shows product links (including Nykaa and Amazon India search links).
4. **Daily AM / PM Routine & Ingredient Guide:** Builds a morning and evening routine with clear explanations and helpful ingredient guidance for each concern.
5. **Skincare Q&A Assistant & "Why This Product?":** Answers questions strictly from reviewed skincare guides and your allergy-filtered product matches, displays visible sources, says *"I don't know"* when information is not available, and advises seeing a dermatologist for severe symptoms.

---

## Windows Setup & Run Guide

### 1. Set Up Python Environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Add Your Free API Key
Copy `.env.example` to `.env` and paste your free-tier key:
```powershell
copy .env.example .env
```
*(Never share or upload `.env`.)*

### 3. Prepare Product Data & Skincare Index
```powershell
.venv\Scripts\python.exe ML\preprocessing\preprocess_products.py
.venv\Scripts\python.exe ML\rag\index_chromadb.py
```

### 4. Start the Application
**Terminal 1 (Backend):**
```powershell
.venv\Scripts\python.exe backend\app.py
```
**Terminal 2 (Frontend):**
```powershell
cd frontend
npm install
npm start
```
Open **http://localhost:3000** in your browser.

### 5. Run Tests
```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe tests\eval_rag.py
```

---

## Disclaimer

SkinSenseAI is built for educational and informational purposes only. It does **not** provide medical diagnoses or replace a licensed dermatologist.
