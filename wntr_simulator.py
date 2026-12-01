"""Small water network simulator (WNTR) with random fault injection.

Network (R = reservoir, J = junctions, P = pipes):

    R1 --P1-- J1 --P2-- J2 --P3-- J3
               |
               +--P4-- J4

Sensors: pressure at J1, J2, J3, J4 and flow at the inlet pipe P1.
"""
import warnings

import numpy as np
import wntr
from wntr.network.controls import Control, ControlAction, SimTimeCondition

STEP = 1800                      # seconds per reading (30 min)
N_STEPS = 48                     # 24 hours
LABELS = {'leak': 1, 'block': 2, 'fail': 3}
CLASS_NAMES = {0: 'Normal', 1: 'Leak', 2: 'Blockage', 3: 'System failure'}

# Typical daily demand shape (morning and evening peaks), one value per hour
DAILY_PATTERN = [0.5, 0.45, 0.4, 0.4, 0.5, 0.8, 1.3, 1.5, 1.3, 1.1, 1.0, 1.0,
                 1.1, 1.0, 0.9, 0.9, 1.0, 1.2, 1.5, 1.4, 1.2, 0.9, 0.7, 0.6]

PSI_PER_METER = 1.42233
LMIN_PER_M3S = 60000
RAMP = [1 / 3, 2 / 3, 1.0]       # faults grow over the first 3 readings

# Average demand of each junction (a fixed property of the network, m3/s)
NOMINAL_DEMANDS = np.array([0.0012, 0.0016, 0.0020, 0.0014])


def random_episode(rng):
  """Draws all random parameters of one 24h scenario."""
  kinds = ['leak', 'block', 'fail']
  rng.shuffle(kinds)
  chosen = kinds[: int(rng.integers(1, 4))]          # 1 to 3 faults per day
  occupied = np.zeros(N_STEPS, dtype=bool)
  schedule = {}
  for kind in chosen:
    for _ in range(50):
      dur = int(rng.integers(4, 11))                  # 2 to 5 hours
      start = int(rng.integers(2, N_STEPS - dur))     # first readings normal
      if not occupied[max(0, start - 2): start + dur + 2].any():
        occupied[start: start + dur] = True
        schedule[kind] = (start * STEP, (start + dur) * STEP)
        break
  return {
      'schedule': schedule,
      'base_head': rng.uniform(52.0, 58.0),
      'demands': NOMINAL_DEMANDS * rng.uniform(0.9, 1.1, size=4),
      'pattern_jitter': rng.uniform(0.9, 1.1, size=24),
      'leak_node': str(rng.choice(['J2', 'J3', 'J4'])),
      'leak_area': rng.uniform(0.0002, 0.0015),
      'block_pipe': str(rng.choice(['P1', 'P2', 'P3', 'P4'])),
      'block_roughness': rng.uniform(8, 35),
      'fail_head': rng.uniform(12.0, 25.0),
  }


def label_at(t, schedule):
  for kind, (start, end) in schedule.items():
    if start <= t < end:
      return LABELS[kind]
  return 0


def _ctl(wn, name, t, obj, attr, value):
  wn.add_control(name, Control(SimTimeCondition(wn, '=', t),
                               ControlAction(obj, attr, value)))

def run_episode(ep):
  """Builds the network, injects the faults in ep, runs WNTR."""
  wn = wntr.network.WaterNetworkModel()
  wn.add_pattern('daily', list(np.array(DAILY_PATTERN) * ep['pattern_jitter']))

  elev = {'J1': 10.0, 'J2': 12.0, 'J3': 15.0, 'J4': 11.0}
  for (name, e), d in zip(elev.items(), ep['demands']):
    wn.add_junction(name, base_demand=d, demand_pattern='daily', elevation=e)
  wn.add_reservoir('R1', base_head=ep['base_head'])

  wn.add_pipe('P1', 'R1', 'J1', length=500, diameter=0.20, roughness=100)
  wn.add_pipe('P2', 'J1', 'J2', length=450, diameter=0.15, roughness=100)
  wn.add_pipe('P3', 'J2', 'J3', length=500, diameter=0.15, roughness=100)
  wn.add_pipe('P4', 'J1', 'J4', length=550, diameter=0.15, roughness=100)

  wn.options.time.duration = N_STEPS * STEP
  wn.options.time.hydraulic_timestep = STEP
  wn.options.time.report_timestep = STEP
  wn.options.hydraulic.demand_model = 'PDD'
  wn.options.hydraulic.required_pressure = 20.0
  wn.options.hydraulic.minimum_pressure = 0.0

  sched = ep['schedule']

  if 'leak' in sched:       # leak that grows over the first 3 readings
    s, e = sched['leak']
    node = ep['leak_node']
    area = ep['leak_area'] / len(RAMP)
    wn.get_node(node).add_leak(wn, area=area, start_time=s, end_time=e)
    for i in (1, 2):        # extra leak points = leak area growing in steps
      extra = f'{node}_leak{i}'
      wn.add_junction(extra, base_demand=0.0, elevation=elev[node])
      wn.add_pipe(f'{extra}_pipe', node, extra, length=1, diameter=0.3,
                  roughness=130)
      wn.get_node(extra).add_leak(wn, area=area, start_time=s + i * STEP,
                                  end_time=e)

  if 'block' in sched:      # roughness drops gradually (more friction)
    s, e = sched['block']
    pipe = wn.get_link(ep['block_pipe'])
    for i, frac in enumerate(RAMP):
      value = 100 - frac * (100 - ep['block_roughness'])
      _ctl(wn, f'B{i}', s + i * STEP, pipe, 'roughness', value)
    _ctl(wn, 'B_end', e, pipe, 'roughness', 100)

  if 'fail' in sched:       # source head collapses suddenly
    s, e = sched['fail']
    res = wn.get_node('R1')
    _ctl(wn, 'F1', s, res, 'base_head', ep['fail_head'])
    _ctl(wn, 'F2', e, res, 'base_head', ep['base_head'])

  with warnings.catch_warnings():
    warnings.simplefilter('error')   # non-converged runs raise -> skipped
    results = wntr.sim.WNTRSimulator(wn).run_sim()
  return results.node['pressure'], results.link['flowrate']

def read_sensors(p_df, f_df, t, rng, noise_p=1.5, noise_f=12.0):
  """Noisy sensor readings at time t (same function for training and live)."""
  def psi(node):
    return max(0.0, p_df.loc[t, node] * PSI_PER_METER + rng.normal(0, noise_p))
  flow = abs(f_df.loc[t, 'P1']) * LMIN_PER_M3S + rng.normal(0, noise_f)
  return {
      'Hour': int(t) // 3600 % 24,
      'P_J1': round(psi('J1'), 2),
      'P_J2': round(psi('J2'), 2),
      'P_J3': round(psi('J3'), 2),
      'P_J4': round(psi('J4'), 2),
      'Flow_Inlet': round(max(0.0, flow), 2),
  }