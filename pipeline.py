

import time, sys, os, importlib
sys.path.insert(0, os.path.dirname(__file__))

STEPS = [
    ('01_data_cleaning',       'Step 1: Data Cleaning'),
    ('02_feature_engineering', 'Step 2: Feature Engineering & Merging'),
    ('03_eda_visualization',   'Step 3: EDA & Visualization'),
    ('04_model',               'Step 4: Linear Regression & Evaluation'),
]

def run_step(module_name, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.time()
    mod = importlib.import_module(module_name)
    mod.main()
    print(f"\n  Done in {time.time()-t0:.1f}s")

def main():
    print("\n" + "="*60)
    print("  NJ HOUSING & WATER QUALITY — FULL PIPELINE")
    print("  CS 210 Final Project — Sriya Sadhu")
    print("="*60)
    t0 = time.time()
    for module_name, label in STEPS:
        run_step(module_name, label)
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {time.time()-t0:.1f}s")
    print(f"  Plots:       outputs/*.png")
    print(f"  Results:     outputs/model_results.txt")
    print(f"  Dashboard:   dashboard/index.html  (open in browser)")
    print("="*60 + "\n")

if __name__ == '__main__':
    main()
