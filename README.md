# Agentic KV Cache — Read/Write Explorer

Interactive Streamlit tool for modeling KV cache I/O in orchestrator + sub-agent architectures.

## Features

- **Interactive Calculator** — single-configuration analysis with donut charts, per-turn R:W ratio sawtooth, and bandwidth sizing profiles
- **Sweep Heatmaps** — parameter sweeps across turns × sub-agent count showing R:W ratios and I/O share breakdowns
- **Compaction modeling** — optional context compression with configurable L_max and compression ratio
- **Auto-scaling OSL** — orchestrator output sequence length scales with sub-agent count

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect the repo, set main file to `app.py`
4. Deploy

---

Copyright 2025-2026 Micron Technology, Inc. All Rights Reserved.