import os
import numpy as np
import pandas as pd
from wntr_simulator import random_episode, run_episode, read_sensors, label_at

NUM_EPISODES = 400
SEED = 42

os.makedirs('dataset', exist_ok=True)
rng = np.random.default_rng(SEED)
rows = []
skipped = 0

for episode in range(NUM_EPISODES):
  ep = random_episode(rng)
  try:
    p_df, f_df = run_episode(ep)
  except Exception:  # the solver sometimes fails to converge
    skipped += 1
    continue
  for t in p_df.index:
    row = read_sensors(p_df, f_df, t, rng)
    row['Fault_Category'] = label_at(t, ep['schedule'])
    row['episode'] = episode
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv('dataset/hydraulic_4class_dataset.csv', index=False)
print(f'Saved {len(df)} rows from {df["episode"].nunique()} episodes '
      f'(skipped: {skipped})')
print(df['Fault_Category'].value_counts(normalize=True).sort_index().round(3))