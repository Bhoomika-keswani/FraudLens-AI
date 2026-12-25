import os
import sys
import time
import threading
from pathlib import Path

os.environ["FRAUDLENS_CLOUD_MODE"] = "1"
os.environ["FRAUDLENS_API_URL"] = "http://127.0.0.1:18765"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests
import uvicorn

def start_backend():
    config = uvicorn.Config(
        "api.main:app",
        host="127.0.0.1",
        port=18765,
        log_level="info",
        access_log=False
    )

    server = uvicorn.Server(config)

    thread = threading.Thread(
        target=server.run,
        daemon=True
    )

    thread.start()

    for _ in range(180):
        if not thread.is_alive():
            break

        if server.started:
            try:
                response = requests.get(
                    "http://127.0.0.1:18765/health",
                    timeout=3
                )
                if response.ok and response.json()["status"] == "healthy":
                    return server, thread
            except requests.RequestException:
                pass

        time.sleep(1)

    server.should_exit = True
    raise RuntimeError("FraudLens backend failed to start.")

if "--check-api" in sys.argv:
    server, thread = start_backend()
    print("STANDALONE CLOUD BACKEND: PASSED")
    server.should_exit = True
    thread.join(timeout=15)
else:
    import streamlit as st

    cached_start = st.cache_resource(
        show_spinner=False
    )(start_backend)

    server, thread = cached_start()

    app_path = ROOT / "dashboard" / "app.py"

    exec(
        compile(
            app_path.read_text(encoding="utf-8-sig"),
            str(app_path),
            "exec"
        ),
        {
            "__name__": "__main__",
            "__file__": str(app_path)
        }
    )


    # CLOUD_HEADER_SPACING
    st.html("""
    <style>
        [data-testid="stMain"] [data-testid="stMainBlockContainer"],
        [data-testid="stMain"] .block-container {
            padding-top: 5.75rem !important;
        }
    </style>
    """)
