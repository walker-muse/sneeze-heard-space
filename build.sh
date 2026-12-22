#!/usr/bin/env bash
set -euo pipefail
python3 sneeze_model.py
pdflatex -interaction=nonstopmode sneeze_heard_space.tex
pdflatex -interaction=nonstopmode sneeze_heard_space.tex
