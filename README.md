# Water Network Fault Detection (AI Core)

A Random Forest model that classifies the state of a small water distribution
network from sensor readings:

| Code | Status |
|------|--------|
| 0 | Normal |
| 1 | Leak |
| 2 | Blockage |
| 3 | System failure |

The training data is **simulated** with [WNTR](https://github.com/USEPA/WNTR)
(open-source water network simulator). This is a proof of concept, not a
system validated on real field data.

## Project structure

```
wntr_simulator.py     Network model, fault injection, sensor noise
generate_data.py      Builds the dataset (dataset/hydraulic_4class_dataset.csv)
train_model.py        Trains and evaluates the model (models/hydraulic_rf_model.pkl)
main_ai_service.py    Live test: runs new simulated days through the model
inference.py          predict() function for the backend
models/               Trained model
```

## Setup

```
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run

```
python generate_data.py        # create the dataset
python train_model.py          # train + print evaluation
python main_ai_service.py 3    # live test on 3 new simulated days
```

## Using the model (backend)

```python
from inference import predict

result = predict({
    'Hour': 9,            # hour of day, 0-23
    'P_J1': 60.0,         # pressure at node J1 (PSI)
    'P_J2': 57.0,         # pressure at node J2 (PSI)
    'P_J3': 53.0,         # pressure at node J3 (PSI)
    'P_J4': 59.0,         # pressure at node J4 (PSI)
    'Flow_Inlet': 300.0,  # inlet flow (L/min)
})
# {'code': 0, 'status': 'Normal'}
```

Input: one reading, 6 values (names above). Readings are taken every 30 minutes.
Output: `code` (0-3) and `status` text.
The model must be loaded with the same scikit-learn version it was trained with.

## Simulated network

Reservoir -> J1 -> J2 -> J3, with a branch J1 -> J4 (4 junctions, 4 pipes).
Realism features: daily demand pattern (morning and evening peaks), noisy
sensors, random fault timing and location, faults that grow gradually
(leak and blockage), 1 to 3 faults per simulated day.

Faults: leak (random node and size), blockage (random pipe, reduced
roughness), system failure (source pressure collapse).

## Evaluation

Data: 400 simulated days (19,600 readings). The test set is split **by day**,
so no day appears in both training and testing.

| Class | Precision | Recall |
|-------|-----------|--------|
| Normal | 0.93 | 0.91 |
| Leak | 0.99 | 0.94 |
| Blockage | 0.39 | 0.51 |
| System failure | 1.00 | 1.00 |

Overall accuracy: 88.6%. Accuracy alone is misleading because 72% of readings
are normal, so per-class results matter more.

## Limitations

- **Simulated data and a very small network.** Results on a real network will
  differ and the model would need retraining on real data.
- **Blockage is the weakest class.** Its effect is small in low-flow branch
  pipes (especially at night) and is hidden by sensor noise. The first
  readings of a gradual fault are also easy to miss.
- **Noise levels were chosen by us** (1.5 PSI for pressure, 12 L/min for flow),
  not measured from real sensors.
- **Single-reading model.** It does not use previous readings, so it cannot
  see trends.
- **Class weighting trade-off.** `class_weight='balanced'` raises blockage
  recall but also produces false blockage alarms.
- The `Hour` input is needed because normal pressure and flow change during
  the day.