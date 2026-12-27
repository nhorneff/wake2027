"""Run `python test_modal_solver_improved.py [modal_solver_improved.yaml]`.

Add --capture to refresh the saved 200 s VF–HAWC2 inputs. No flow solver or
GPU is needed. JSON results and the comparison PNG are saved before checking the five 1% criteria and
the aggregate improvement over MR86.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys

workspace = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(workspace),str(workspace/'reference_repos/eddyson/src')]

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml
from eddyson.plot import settings as plot_settings
from eddyson.plot.figures import layout_paper_figure
from wake2027.post import post_settings as plot_style

started = perf_counter()
from helpers import FrozenRotor, ImprovedRitz, MR86Ritz, capture_snapshot, hawc2_blade


#%% The report outputs are used only for scoring, never to determine the loads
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
assert str(snapshot['source_turbine_sha256']) == sha256(paths['turbine'].read_bytes()).hexdigest()
inputs = json.loads(str(snapshot['inputs_json']))
native_document = hawc2_blade(document,snapshot)
blade = document['components']['blade']
blade.update(reference_length=blade['reference_axis']['z']['values'][-1],frame_reference_axis=blade['reference_axis'])
documents = dict(mr86=document,improved=native_document)
print(f"Frozen VF–H2: {snapshot['source_run_id']}, t={float(snapshot['time_in_s']):g} s; three blades.")
print('The recorded HAWC2 smearing correction is held fixed with the VF velocities.')


#%% Every model sees identical polars, operation, velocity samples and correction
results = {}
names = ('flap_m', 'edge_m', 'torsion_deg', 'power_W', 'thrust_N')
for label, solver in (('mr86', MR86Ritz), ('improved', ImprovedRitz)):
    predictions, residuals, profiles = [], [], []
    rotors = []
    for velocity in snapshot['velocity_root_in_m_s']:
        rotor = FrozenRotor(documents[label],json.loads(str(snapshot['configuration_json'])),velocity,settings,inputs,snapshot)
        induction = snapshot['native_induction_RP_m_s']
        corrected = velocity+induction[:,1,None]*rotor.axis-induction[:,0,None]*rotor.pitch_rotation[:,1]
        rotor.velocities = np.column_stack([np.interp(rotor.section_arc,snapshot['span_in_m'],component) for component in corrected.T])
        rotors.append(rotor)
    model = solver(rotors[0])
    for rotor in rotors:
        model.rotor = rotor
        prediction, residual = model.solve()
        predictions.append(prediction)
        residuals.append(residual)
        profiles.append(dict(span_in_m=rotor.sections.tolist(), force_root_N_m=model.force.tolist(),
            arc_in_m=rotor.section_arc.tolist(),
            normal_N_m=(model.force@rotor.axis).tolist(),
            tangential_N_m=(model.force@rotor.pitch_rotation[:,1]).tolist(),
            moment_root_Nm_m=model.moment.tolist(), alpha_deg=model.alpha.tolist(),
            displacement_root_m=model.displacement.tolist(),torsion_deg=model.torsion.tolist()))
        if len(profiles)==1:
            predicted_loads = np.column_stack((model.force@rotor.axis,model.force@rotor.pitch_rotation[:,1]))
            native_loads = np.column_stack([np.interp(rotor.section_arc,snapshot['span_in_m'],snapshot[key])
                for key in ('native_normal_N_m','native_tangential_N_m')])
            load_error = np.sqrt(np.sum(rotor.widths[:,None]*(predicted_loads-native_loads)**2,axis=0)
                                 /np.sum(rotor.widths[:,None]*native_loads**2,axis=0))
    # Tip criteria use blade 1; rotor power and thrust sum all three blades.
    prediction = np.r_[predictions[0][:3], np.sum(predictions, axis=0)[3:]]
    errors = abs(prediction-targets)/abs(targets)
    results[label] = dict(prediction=dict(zip(names, prediction.tolist())),
        relative_error=dict(zip(names, errors.tolist())), equilibrium_residual=residuals, blade_profiles=profiles,
        load_profile_relative_L2=dict(zip(('normal','tangential'),load_error.tolist())))


#%% Preserve diagnostics even when the requested accuracy has not been reached
summary = dict(reference='VF–HAWC2 at the frozen velocity sample', targets=dict(zip(names, targets.tolist())),
    secondary_report=str(paths['reference']), report_targets=dict(zip(names, report_targets.tolist())),
    snapshot=str(paths['snapshot']), source_run_id=str(snapshot['source_run_id']),
    source_diagnostics=str(snapshot['source_path']), source_diagnostics_sha256=str(snapshot['source_diagnostics_sha256']),
    snapshot_time_in_s=float(snapshot['time_in_s']), results=results, elapsed_seconds=perf_counter()-started)
mr_error = np.array(list(results['mr86']['relative_error'].values()))
new_error = np.array(list(results['improved']['relative_error'].values()))
summary['passed'] = bool(np.all(new_error <= settings['relative_tolerance']) and np.linalg.norm(new_error)<np.linalg.norm(mr_error))
summary['within_tolerance'] = dict(zip(names,(new_error<=settings['relative_tolerance']).tolist()))
summary['improves_each_quantity'] = dict(zip(names,(new_error<mr_error).tolist()))
summary['inflow'] = 'Native VF node velocities plus the frozen blade-1 HAWC2 correction, applied to all three blades.'
summary['code_sha256'] = {name:sha256((folder/name).read_bytes()).hexdigest()
    for name in ('sympy_ritz6.py','helpers.py','test_modal_solver_improved.py')}
summary['inputs_sha256'] = sha256(input_file.read_bytes()).hexdigest()
summary['reference_profiles'] = dict(structural_span_in_m=snapshot['native_structural_span_in_m'].tolist(),
    deflections=snapshot['native_deflections'].tolist(),load_span_in_m=snapshot['span_in_m'].tolist(),
    normal_N_m=snapshot['native_normal_N_m'].tolist(),tangential_N_m=snapshot['native_tangential_N_m'].tolist())
summary['plot'] = str(paths['plot'])
paths['results'].write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


#%% Always save the comparison before the accuracy gate, including failing runs
reference_curves = dict(flap_m=snapshot['native_deflections'][:,0],edge_m=snapshot['native_deflections'][:,1],
    torsion_deg=snapshot['native_deflections'][:,2],axial_m=snapshot['native_deflections'][:,3],
    normal_N_m=snapshot['native_normal_N_m'],tangential_N_m=snapshot['native_tangential_N_m'])
model_curves = {}
for label in ('mr86','improved'):
    profile = results[label]['blade_profiles'][0]
    displacement = np.asarray(profile['displacement_root_m'])
    model_curves[label] = dict(flap_m=displacement[:,0],edge_m=displacement[:,1],axial_m=displacement[:,2],
        torsion_deg=np.asarray(profile['torsion_deg']),normal_N_m=np.asarray(profile['normal_N_m']),
        tangential_N_m=np.asarray(profile['tangential_N_m']))
with plt.rc_context(plot_style.rc_params):
    fig,axes = plt.subplots(3,3,squeeze=False)
    for ax,key,title,ylabel,scale in zip(axes.flat[:6],
            ('flap_m','edge_m','torsion_deg','normal_N_m','tangential_N_m','axial_m'),
            ('Flapwise','Edgewise','Torsion','Normal load','Tangential load','Axial'),
            (r'$u_f$ [m]',r'$u_e$ [m]',r'$\theta$ [deg]',r'$p_n$ [kN/m]',r'$p_t$ [kN/m]',r'$u_s$ [m]'),
            (1,1,1,1000,1000,1)):
        span = snapshot['span_in_m'] if key.endswith('N_m') else snapshot['native_structural_span_in_m']
        ax.plot(span,reference_curves[key]/scale,**plot_style.modal_comparison_styles['reference'])
        ax.plot(results['mr86']['blade_profiles'][0]['arc_in_m'],model_curves['mr86'][key]/scale,**plot_style.modal_comparison_styles['mr86'])
        ax.plot(results['improved']['blade_profiles'][0]['arc_in_m'],model_curves['improved'][key]/scale,**plot_style.modal_comparison_styles['improved'])
        ax.set(title=title,xlabel='Span [m]',ylabel=ylabel,box_aspect=1)
        ax.grid(alpha=.25)
        ax.locator_params(nbins=3)
    for ax,key,title,ylabel in zip(axes[2,:2],('power_W','thrust_N'),('Power','Thrust'),('Power [MW]','Thrust [MN]')):
        ax.bar(0,summary['targets'][key]/1e6,color=plot_style.modal_comparison_styles['reference']['color'])
        ax.bar(1,results['mr86']['prediction'][key]/1e6,color=plot_style.modal_comparison_styles['mr86']['color'])
        ax.bar(2,results['improved']['prediction'][key]/1e6,color=plot_style.modal_comparison_styles['improved']['color'])
        ax.set(title=title,ylabel=ylabel,xticks=[],box_aspect=1)
        ax.grid(axis='y',alpha=.25)
        ax.set_axisbelow(True)
        ax.locator_params(axis='y',nbins=3)
    axes[2,2].set_axis_off()
    axes[2,2].legend(*axes[0,0].get_legend_handles_labels(),loc='center',frameon=False)
    margins,gaps = plot_style.modal_comparison_margins,plot_style.modal_comparison_gaps
    height = (plot_settings.column_width-margins['left']-margins['right']-2*gaps['horizontal'])/3
    layout_paper_figure(fig,axes,width=plot_settings.column_width,aspect=1,height=height,margins=margins,gaps=gaps)
    fig.savefig(paths['plot'],dpi=plot_style.modal_comparison_dpi)
    plt.close(fig)
print(f"Comparison plot: {paths['plot']}",flush=True)


#%% Report and enforce the original acceptance criteria
print(f"{'quantity':<14} {'reference':>13} {'MR86':>13} {'improved':>13} {'MR86 err':>10} {'new err':>10}")
for i, name in enumerate(names):
    print(f"{name:<14} {targets[i]:13.6g} {results['mr86']['prediction'][name]:13.6g} "
          f"{results['improved']['prediction'][name]:13.6g} {100*mr_error[i]:9.3f}% {100*new_error[i]:9.3f}%")
print(f"Elapsed: {summary['elapsed_seconds']:.2f} s. Results: {paths['results']}")
print('Load-profile relative L2:',{k:v['load_profile_relative_L2'] for k,v in results.items()},flush=True)
assert np.linalg.norm(new_error)<np.linalg.norm(mr_error), 'Aggregate error must be below MR86'
assert np.all(new_error <= settings['relative_tolerance']), 'The five 1% accuracy criteria are not yet satisfied'
