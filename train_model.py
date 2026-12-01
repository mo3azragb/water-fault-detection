import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

FEATURES = ['Hour', 'P_J1', 'P_J2', 'P_J3', 'P_J4', 'Flow_Inlet']
TARGET = 'Fault_Category'
CSV_FILE = 'dataset/hydraulic_4class_dataset.csv'

os.makedirs('models', exist_ok=True)
if not os.path.exists(CSV_FILE):
  raise SystemExit(f'Dataset not found: {CSV_FILE}')

df = pd.read_csv(CSV_FILE)

# Cleaning
n_before = len(df)
df = df.drop_duplicates().dropna()
df['Hour'] = df['Hour'] % 24   # hour 24 (end of day) is the same as hour 0
for col in ['P_J1', 'P_J2', 'P_J3', 'P_J4', 'Flow_Inlet']:
  df = df[df[col] >= 0]
df = df.reset_index(drop=True)
print(f'Cleaning: kept {len(df)} of {n_before} rows')

# Split by episode: a whole day is either in train or in test
splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(splitter.split(df, groups=df['episode']))
train, test = df.iloc[train_idx], df.iloc[test_idx]

model = RandomForestClassifier(n_estimators=200, max_depth=10,
                               class_weight='balanced', random_state=42)
model.fit(train[FEATURES], train[TARGET])

pred = model.predict(test[FEATURES])
names = ['Normal', 'Leak', 'Blockage', 'Failure']
print(classification_report(test[TARGET], pred, target_names=names, digits=2))
print('Confusion matrix (rows = actual, cols = predicted):')
print(confusion_matrix(test[TARGET], pred))

joblib.dump({'model': model, 'features': FEATURES},
            'models/hydraulic_rf_model.pkl')
print('Model saved to models/hydraulic_rf_model.pkl')