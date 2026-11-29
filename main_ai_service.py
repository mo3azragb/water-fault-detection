"""Live test: runs NEW random days through the simulator and the trained model.

These days were never used in training (different seed)."""
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from wntr_simulator import (CLASS_NAMES, STEP, label_at, random_episode,
                            read_sensors, run_episode)

N_DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
DELAY = 0.15          # seconds between readings (0 = run instantly)
SEED = 2026           # training used seed 42

bundle = joblib.load('models/hydraulic_rf_model.pkl')
model, features = bundle['model'], bundle['features']

rng = np.random.default_rng(SEED)
actual, predicted = [], []

for day in range(N_DAYS):
  while True:
    ep = random_episode(rng)
    try:
      p_df, f_df = run_episode(ep)
      break
    except Exception:
      continue                      # solver did not converge, draw another day

  print(f'\n--- Day {day + 1} ---')
  for t in p_df.index:
    reading = read_sensors(p_df, f_df, t, rng)
    x = pd.DataFrame([reading])[features]
    pred = int(model.predict(x)[0])
    true = label_at(t, ep['schedule'])
    actual.append(true)
    predicted.append(pred)

    clock = f'{int(t) // 3600:02d}:{int(t) % 3600 // 60:02d}'
    mark = 'OK ' if pred == true else 'XX '
    print(f'{clock} | P_J1 {reading["P_J1"]:5.1f} | P_J3 {reading["P_J3"]:5.1f}'
          f' | Flow {reading["Flow_Inlet"]:7.1f} | {mark}'
          f'real: {CLASS_NAMES[true]:<14} AI: {CLASS_NAMES[pred]}')
    time.sleep(DELAY)

print(f'\nAccuracy over {len(actual)} readings: '
      f'{accuracy_score(actual, predicted) * 100:.1f}%')
print('Confusion matrix (rows = actual, cols = predicted):')
print(confusion_matrix(actual, predicted, labels=[0, 1, 2, 3]))