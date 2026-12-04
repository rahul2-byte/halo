"""Real-data SensorBench items: slices of public sensor datasets + deterministic templates with two independent oracles.

Datasets: bdg2 (building meters), beijing (air quality), pleia (smart building), opsd (grid, held-out dataset).
Build: python -m sensorbench.generator.real.build --split train_real|eval_real|heldout_real --n N --seed S --out DIR
Raw data: python -m sensorbench.scripts.fetch_real
"""
