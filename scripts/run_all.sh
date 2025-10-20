#!/usr/bin/env bash
set -e
python -m src.main --dataset hotel --compute_mode standard --out_dir results/hotel_standard
python -m src.main --dataset us_accidents --compute_mode standard --out_dir results/us_standard
