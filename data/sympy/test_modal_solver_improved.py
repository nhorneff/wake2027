"""Run `python test_modal_solver_improved.py [modal_solver_improved.yaml]`.

Uses the saved 200 s VF–HAWC2 node velocities; no flow solver or GPU is needed.
Writes both predictions and fails unless all five errors are at most 1% and
the improved solver beats MR86 in each quantity.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import cumulative_trapezoid
import yaml

from helpers import FrozenRotor, ImprovedRitz, MR86Ritz, capture_snapshot


#%% The report outputs are used only for scoring, never to determine the loads
started = perf_counter()
folder = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('inputs', nargs='?', default=str(folder/'modal_solver_improved.yaml'))
parser.add_argument('--capture', action='store_true', help='Refresh the frozen snapshot from the configured completed VF–H2 run')
arguments = parser.parse_args()
input_file = Path(arguments.inputs).resolve()
settings = yaml.load(input_file.read_text(), Loader=yaml.CSafeLoader)
paths = {key: (input_file.parent / value).resolve() for key, value in settings['paths'].items()}
document = yaml.load(paths['turbine'].read_text(), Loader=yaml.CSafeLoader)
reference = yaml.load(paths['reference'].read_text(), Loader=yaml.CSafeLoader)
case = next(c for c in reference['cases'] if c['configuration']['wind_speed'] == settings['wind_speed_in_m_s'])
distributed = case['outputs']['distributed']
report_targets = np.array([distributed['blade_translation_deflection_x_pitching']['values'][-1],
    distributed['blade_translation_deflection_y_pitching']['values'][-1],
    distributed['blade_rotation_deflection_z_pitching']['values'][-1],
    case['outputs']['integrated']['mechanical_power'], case['outputs']['integrated']['rotor_thrust']])


#%% Hold absolute section velocities fixed in the rotating blade-root frames
if arguments.capture:
    capture_snapshot(paths, case['configuration'], settings['snapshot_time_in_s'])
snapshot = np.load(paths['snapshot'])
targets = snapshot['native_vf_h2_prediction']
assert float(snapshot['time_in_s']) == settings['snapshot_time_in_s']
inputs = json.loads(str(snapshot['inputs_json']))
rotors = []
for velocity in snapshot['velocity_root_in_m_s']:
    rotor = FrozenRotor(document, json.loads(str(snapshot['configuration_json'])), velocity, settings, inputs, snapshot)
    induction = snapshot['native_induction_RP_m_s']
    corrected = velocity + induction[:,1,None]*rotor.axis - induction[:,0,None]*rotor.pitch_rotation[:,1]
    rotor.velocities = np.column_stack([np.interp(rotor.section_arc, snapshot['span_in_m'], component)
                                       for component in corrected.T])
    rotors.append(rotor)
print(f"Frozen VF–H2: {snapshot['source_run_id']}, t={float(snapshot['time_in_s']):g} s; three blades.")
print('The recorded HAWC2 smearing correction is held fixed with the VF velocities.')


#%% Every model sees identical polars, operation, velocity samples and correction
results = {}
names = ('flap_m', 'edge_m', 'torsion_deg', 'power_W', 'thrust_N')
for label, solver in (('mr86', MR86Ritz), ('improved', ImprovedRitz)):
    predictions, residuals, profiles = [], [], []
    model = solver(rotors[0])
    for rotor in rotors:
        model.rotor = rotor
        prediction, residual = model.solve()
        predictions.append(prediction)
        residuals.append(residual)
        profiles.append(dict(span_in_m=rotor.sections.tolist(), force_root_N_m=model.force.tolist(),
                             moment_root_Nm_m=model.moment.tolist(), alpha_deg=model.alpha.tolist()))
    # Tip criteria use blade 1; rotor power and thrust sum all three blades.
    prediction = np.r_[predictions[0][:3], np.sum(predictions, axis=0)[3:]]
    errors = abs(prediction-targets)/abs(targets)
    results[label] = dict(prediction=dict(zip(names, prediction.tolist())),
        relative_error=dict(zip(names, errors.tolist())), equilibrium_residual=residuals, blade_profiles=profiles)


#%% Preserve diagnostics even when the requested accuracy has not been reached
summary = dict(reference='VF–HAWC2 at the frozen velocity sample', targets=dict(zip(names, targets.tolist())),
    secondary_report=str(paths['reference']), report_targets=dict(zip(names, report_targets.tolist())),
    snapshot=str(paths['snapshot']), source_run_id=str(snapshot['source_run_id']),
    snapshot_time_in_s=float(snapshot['time_in_s']), results=results, elapsed_seconds=perf_counter()-started)
mr_error = np.array(list(results['mr86']['relative_error'].values()))
new_error = np.array(list(results['improved']['relative_error'].values()))
summary['passed'] = bool(np.all(new_error <= settings['relative_tolerance']) and np.all(new_error < mr_error))
paths['results'].write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
print(f"{'quantity':<14} {'reference':>13} {'MR86':>13} {'improved':>13} {'MR86 err':>10} {'new err':>10}")
for i, name in enumerate(names):
    print(f"{name:<14} {targets[i]:13.6g} {results['mr86']['prediction'][name]:13.6g} "
          f"{results['improved']['prediction'][name]:13.6g} {100*mr_error[i]:9.3f}% {100*new_error[i]:9.3f}%")
print(f"Elapsed: {summary['elapsed_seconds']:.2f} s. Results: {paths['results']}")
assert np.all(new_error < mr_error), 'The improved solver must beat MR86 in all five criteria'
assert np.all(new_error <= settings['relative_tolerance']), 'The five 1% accuracy criteria are not yet satisfied'
