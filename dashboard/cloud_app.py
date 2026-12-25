"""Streamlit cloud entry point; keeps the existing local dashboard unchanged."""
import os
import runpy
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

try:
    api_url = str(st.secrets["FRAUDLENS_API_URL"]).strip().rstrip("/")
except (KeyError, FileNotFoundError):
    st.error("Set FRAUDLENS_API_URL in Streamlit Cloud app secrets.")
    st.stop()

parsed = urlparse(api_url)
if parsed.scheme != "https" or not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
    st.error("FRAUDLENS_API_URL must be the HTTPS backend base URL, without /docs or /health.")
    st.stop()

os.environ["FRAUDLENS_API_URL"] = api_url
os.environ["FRAUDLENS_CLOUD_MODE"] = "1"

runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
