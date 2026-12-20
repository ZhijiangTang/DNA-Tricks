#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python dataset/select.py
python run.py
