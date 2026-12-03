"""
app.py — Root entry point for Hugging Face Spaces (Gradio SDK).
Mounts the Flask REST API at /api/* alongside a Gradio status page at /.
"""

import os
import sys
import pathlib

# Disable Gradio SSR mode on Hugging Face Spaces so it doesn't collide with uvicorn on port 7860
os.environ["GRADIO_SSR_MODE"] = "false"

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Import spaces before torch when running on Hugging Face ZeroGPU
try:
    import spaces

    @spaces.GPU
    def gpu_status_check():
        return "GPU runtime ready"
except ImportError:
    def gpu_status_check():
        return "CPU runtime ready"

import torch  # Load torch before numpy/cv2
import gradio as gr
import uvicorn
from fastapi import FastAPI
from a2wsgi import WSGIMiddleware

from backend.app import create_app
from backend.services.rag_service import RAGService


class RestoreApiPrefix:
    """Restore /api prefix stripped by FastAPI sub-application mount."""

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        environ["PATH_INFO"] = "/api" + environ.get("PATH_INFO", "")
        return self.wsgi_app(environ, start_response)


flask_app = create_app()
try:
    RAGService.get_instance()._ensure_loaded()
except Exception as exc:
    print(f"[STARTUP] Deferred ChromaDB initialization: {exc}")

api = FastAPI(title="SkinSenseAI API")
api.mount("/api", WSGIMiddleware(RestoreApiPrefix(flask_app)))

with gr.Blocks(title="SkinSenseAI Backend") as demo:
    gr.Markdown(
        "# SkinSenseAI Backend API\n"
        "Flask + PyTorch + ChromaDB + Gemini API is running.\n\n"
        "- Health check: [`/api/health`](/api/health)\n"
        "- Endpoints: `/api/analyze-image`, `/api/build-profile`, `/api/recommendations`, `/api/treatments`, `/api/chat`"
    )
    with gr.Row():
        check_btn = gr.Button("Check Runtime")
        status_out = gr.Textbox(label="Status", interactive=False)
        check_btn.click(fn=gpu_status_check, inputs=None, outputs=status_out)

app = gr.mount_gradio_app(api, demo, path="/", ssr_mode=False)

if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
