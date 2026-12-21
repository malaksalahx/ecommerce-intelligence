#!/usr/bin/env bash
cd "$(dirname "$0")"
python -m streamlit run app/app.py "$@"
