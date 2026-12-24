"""Modal.com backend deployment entrypoint for SHSMS (FastAPI + CUDA GPU).

Deploy:
    .\\.venv\\Scripts\\python.exe -m modal deploy modal_app.py

Dev preview (with live logs):
    .\\.venv\\Scripts\\python.exe -m modal serve modal_app.py
"""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
APP_NAME = "shsms"
VOLUME_NAME = "shsms-data"
SECRET_NAME = "shsms-secrets"

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install_from_requirements(str(ROOT / "backend" / "requirements.txt"))
    .env(
        {
            "PYTHONPATH": "/app",
            "YOLO_CONFIG_DIR": "/tmp/ultralytics",
            "SHSMS_DATA_DIR": "/data",
        }
    )
    .add_local_dir(
        str(ROOT / "backend"),
        remote_path="/app/backend",
        ignore=["__pycache__", "*.pyc", "tests"],
    )
    .add_local_dir(str(ROOT / "models"), remote_path="/app/models")
)


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=8192,
    max_containers=1,
    scaledown_window=300,
    timeout=3600,
    volumes={"/data": data_volume},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="shsms")
def web():
    from backend.app.main import app as fastapi_app

    return fastapi_app
