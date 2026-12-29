# Web prototype

You classify steel defects yourself, then the model does, and a Grad-CAM heatmap shows where it looked.

![Home](../assets/home.png)

- `backend/` FastAPI + PyTorch, serves `/api/meta` and `/api/predict` (prediction + Grad-CAM)
- `frontend/` Next.js, proxies `/api/*` to the backend. The game images are in `frontend/public/presets/`

The backend reads the weights from `../pretrained` (see the main README for the downloads).
Only `custom_cnn_seed42.pt` is in the repo, the other two models need their files from the release.

## Backend (http://127.0.0.1:8000)

```bash
cd web/backend
python3 -m venv .venv
# CPU-only PyTorch, the default wheel pulls the CUDA libraries
.venv/bin/pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn main:app --reload --port 8000
```

## Frontend (http://localhost:3000)

```bash
cd web/frontend
npm install
npm run dev
```

Set `BACKEND_URL` if the backend is not on `http://127.0.0.1:8000`.
