# Running AIRA Option 3 — Kaggle Notebook GPU (`qwen2.5:14b`)

This lets you run a **much stronger model than Qwen 3.5 2B** on Kaggle's free **GPU T4 x2 (32 GB VRAM)** with **0 MB of phone LLM RAM**.

## 1. Create a Kaggle Notebook
1. Go to https://www.kaggle.com → **Create → New Notebook**.
2. Open **Settings** (right sidebar):
   - **Accelerator**: **GPU T4 x2**
   - **Internet**: **ON**

## 2. Paste & Run This Cell (Ollama + `qwen2.5:14b` + ngrok)

```bash
# Install Ollama + pyngrok
!curl -fsSL https://ollama.com/install.sh | sh
!pip install -q pyngrok

import os, subprocess, time
from pyngrok import ngrok

# Paste your free ngrok authtoken from https://dashboard.ngrok.com/get-started/your-authtoken
NGROK_TOKEN = "PASTE_YOUR_NGROK_TOKEN_HERE"
MODEL = "qwen2.5:14b"   # Better than Qwen 3.5 2B; use "qwen2.5:7b" if you want faster speed

# Start Ollama server in background
env = os.environ.copy()
env["OLLAMA_HOST"] = "0.0.0.0:11434"
env["OLLAMA_NUM_PARALLEL"] = "2"
subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(5)

# Pull and warm up the model on Kaggle GPU
!ollama pull {MODEL}
!curl -s http://127.0.0.1:11434/api/chat -d '{{"model":"'"$MODEL"'","keep_alive":-1,"messages":[{{"role":"user","content":"hi"}}]}}' > /dev/null

# Start ngrok tunnel
ngrok.set_auth_token(NGROK_TOKEN)
tunnel = ngrok.connect(11434, "http")
print("==============================================")
print("PASTE THIS URL INTO AIRA -> Kaggle Notebook GPU:")
print(f"{tunnel.public_url}/v1")
print(f"MODEL NAME: {MODEL}")
print("==============================================")

# Keep the notebook alive while you use AIRA
while True:
    time.sleep(60)
```

## 3. Connect Inside AIRA App
1. Open **AIRA → Setup (sliders icon)**.
2. Scroll to **Kaggle Notebook GPU**.
3. Paste the printed URL (`https://xxxx.ngrok-free.app/v1`).
4. Select **`qwen2.5:14b`** (or **`qwen2.5:7b`** / **`llama3.1:8b`**).
5. Tap **Test** → then **Save & Activate**.
6. You will see **3. Kaggle Notebook GPU** selected under **Active Local AI Engine** (and AIRA automatically frees Gemma/Qwen weights from your phone RAM).

> **Note:** Each time you restart the Kaggle notebook, ngrok gives a new URL—just paste the new URL in AIRA Setup and tap **Save & Activate**.

