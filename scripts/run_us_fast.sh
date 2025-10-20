#!/usr/bin/env bash
set -e
python -m src.main --dataset us_accidents --compute_mode fast --out_dir results/us_fast
