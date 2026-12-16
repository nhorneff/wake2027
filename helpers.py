"""Shared WiFi-Flex setup and native output extraction for wake2027."""

import json
from pathlib import Path
import subprocess
import shutil

import cupy as cp
import numpy as np
import sympy as sp
import tables
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from dynamiks.wind_turbines.wifi_windturbine import WiFIWindTurbines
from wiFI.controller.base_controller import ConstantController
from wiFI.logger import Logger, LoggerConfig, LogVariable
from wiFI.turbine import create_turbine_from_windio
from wiFI.turbine_geometry import Geometry
from wiFI.utils.common import make_empty_gpu_vector, make_empty_vector


class CouplingDiagnostics:
    """Record native sampled velocities and applied SI point forces at exchanges."""

    def __init__(self, filename, native_force_integral=None):
        self.filename = filename
        self.native_force_integral = native_force_integral
        self.samples = {key: [] for key in (
            "time_in_s", "point_position_in_m", "point_force_on_fluid_in_N",
            "section_velocity_in_m_s", "hub_velocity_in_m_s")}
        if native_force_integral is not None:
            self.samples["native_integrated_force_in_N"] = []

    def __call__(self, flow):
        rotor, sections = flow.windTurbines.get_aerosection_positions()
        forces = -np.asarray(flow.windTurbines.get_aerosection_forces()) * flow.section_widths[None, ...]
        sample = dict(time_in_s=flow.time, point_position_in_m=(rotor[:, :, None, None] + sections).copy(),
                      point_force_on_fluid_in_N=forces.copy(),
                      section_velocity_in_m_s=np.asarray(flow.tuvw[2]).copy(),
                      hub_velocity_in_m_s=np.asarray(flow.tuvw[1]).copy())
        if self.native_force_integral is not None:
            sample['native_integrated_force_in_N'] = self.native_force_integral()
        for key, value in sample.items():
            self.samples[key].append(value)

    def close(self):
        np.savez_compressed(self.filename, **{key: np.asarray(value) for key, value in self.samples.items()})


class ElasticRootMoments:
    """Elastic EI curvature/GJ twist-gradient reactions, including residual modes."""

    def __init__(self, force, loads, geometry):
        from wiFI.aeroelastics.flex_rotor import generate_bardell_functions

        self.force, self.loads, self.geometry = force, loads, geometry
        model = force.modal_model
        count = model.n_analysis_functions
        x, length = sp.symbols('x L')
        bending = generate_bardell_functions(list(range(3, 3 + count)), x, length)
        torsion = generate_bardell_functions(list(range(2, 2 + count)), x, length)
        curvature = np.array([float(sp.diff(f, x, 2).subs({x: 0, length: force.beam.shape_data.length})) for f in bending])
        gradient = np.array([float(sp.diff(f, x).subs({x: 0, length: force.beam.shape_data.length})) for f in torsion])
        root = np.zeros((4 * count, 3))
        root[:count, 0] = force.beam.stiffness_data.flap.data[0] * curvature
        root[count:2 * count, 1] = force.beam.stiffness_data.edge.data[0] * curvature
        root[3 * count:, 2] = force.beam.stiffness_data.torsion.data[0] * gradient
        modes = np.concatenate([model.flap_modes, model.edge_modes, model.axial_modes, model.torsion_modes])
        self.modal = cp.asarray(modes.T @ root, dtype=force.current_state.dtype)
        self.residual = force.kernel_matrices[6] @ cp.asarray(root, dtype=force.current_state.dtype)
        self.gravity = force.kernel_matrices[7] @ cp.asarray(root, dtype=force.current_state.dtype)

    def get_moments(self, *, on_gpu=False):
        force, loads = self.force, self.loads
        angle = cp.asarray(force.turbine_model.get_blade_twists()) + cp.deg2rad(self.geometry.get_pitches(on_gpu=True))[..., None]
        normal = loads.get_normal_blade_loads(on_gpu=True)
        tangent = loads.get_tangential_blade_loads(on_gpu=True)
        flap = cp.cos(angle) * normal - cp.sin(angle) * tangent
        edge = cp.sin(angle) * normal + cp.cos(angle) * tangent
        moment = loads.get_blade_moments(on_gpu=True) - force.lift_moment_arms * flap
        result = force.current_state[..., :force.modal_model.n_modes] @ self.modal
        for index, values in enumerate((flap, edge, moment)):
            result += values @ self.residual[index]
        azimuth = self.geometry.get_blade_azimuths(on_gpu=True)
        result += cp.cos(azimuth)[..., None] * self.gravity[0] + self.gravity[1]
        gravity_flap = -cp.sin(angle) * force.gravity_line_loads
        gravity_edge = cp.cos(angle) * force.gravity_line_loads
        result += cp.sin(azimuth)[..., None] * (gravity_flap @ self.residual[0] + gravity_edge @ self.residual[1])
        return result if on_gpu else result.get()


class SmearingVelocities:
    def __init__(self, loads):
        self.loads = loads

    def get_normal(self, *, on_gpu=False):
        values = self.loads.nw_vn_history
        return values if on_gpu else values.get()

    def get_tangential(self, *, on_gpu=False):
        values = self.loads.nw_vt_history
        return values if on_gpu else values.get()


def setup_wifi_flex(paths, turbine, operation, coupling, coupled_path, smearing_width):
    from eddyson.io.json import write_json
    from wiFI.aerodynamics import AerodynamicLoads, VortexBasedSmearingCorrection
    from wiFI.aeroelastics import FlexRotor

    hubs = make_empty_vector((1,))
    hubs.x[:], hubs.y[:], hubs.z[:] = turbine['origin_in_m']
    model = create_turbine_from_windio(
        paths['wifi_model'], hubs, turbine['aerodynamic_sections_per_blade'],
        turbine['wifi']['tower_points'], turbine['wifi']['hub_points'], use_gpu=True, load_data=True,
    )
    model.tilt = np.deg2rad(turbine['tilt_in_deg'])
    model.cone = np.deg2rad(turbine['cone_in_deg'])
    config = dict(flex_rotor=dict(file=str(paths['wifi_model']), **turbine['wifi']['flex_rotor']))
    shutil.copyfile(Path(__file__), coupled_path / 'helpers.py')
    shutil.copyfile(Path(__file__).parents[1] / 'dynamiks/dynamiks/wind_turbines/wifi_windturbine.py',
                    coupled_path / 'wifi_windturbine.py')
    config_file = coupled_path / 'flex_rotor.json'
    write_json(config_file, config)
    speed = operation['rotor_speed'] * 2 * np.pi / 60
    geometry = Geometry(model, initial_rotor_speeds=np.array([speed]),
                        initial_azimuths=np.deg2rad([turbine['wifi']['initial_azimuth_in_deg']]),
                        initial_yaws=np.deg2rad([turbine['yaw_in_deg']]))
    geometry.pitches[:] = operation['pitch']
    if turbine['wifi']['smearing_correction'] == 'vortex':
        loads = VortexBasedSmearingCorrection(model, density=turbine['density_in_kg_m3'],
                                              smearing_width=smearing_width)
    else:
        loads = AerodynamicLoads(model, density=turbine['density_in_kg_m3'])
    force = FlexRotor(model, rotor_speed=speed, density=turbine['density_in_kg_m3'],
                      config_file=config_file, gravity=turbine['gravity_in_m_s2'],
                      fixed_bending_frame=turbine['wifi']['fixed_bending_frame'])
    controller = ConstantController(model, regions=[], initial_pitches=operation['pitch'])
    logger = Logger(LoggerConfig('coupled', coupled_path, start_time_instantaneous=0.,
                                  period_instantaneous=coupling.dt_turbine_in_s))
    turbines = WiFIWindTurbines(model, load_provider=loads, force_provider=force,
                               geometry_provider=geometry, torque_and_pitch_provider=controller,
                               logger=logger, coupling=coupling, orientation=np.asarray(turbine['wifi_orientation']))
    for name, unit, callback in (
        ('blade_force', 'N', force.get_blade_forces),
        ('blade_velocity', 'm/s', turbines.velocity_provider.get_blade_velocities),
        ('blade_displacement', 'm', force.get_blade_point_displacements),
        ('blade_point_velocity', 'm/s', force.get_blade_point_velocities),
        ('blade_dynamic_twist', 'rad', force.get_blade_dynamic_twists),
        ('blade_twist_rate', 'rad/s', force.get_blade_dynamic_twist_velocities),
        ('normal_load', 'N/m', loads.get_normal_blade_loads),
        ('tangential_load', 'N/m', loads.get_tangential_blade_loads),
        ('blade_moment', 'Nm/m', loads.get_blade_moments),
        ('pitch', 'deg', geometry.get_pitches),
        ('root_elastic_moment', 'Nm', ElasticRootMoments(force, loads, geometry).get_moments),
    ):
        logger.add_log(LogVariable(name, unit, callback))
    if turbine['wifi']['smearing_correction'] == 'vortex':
        corrections = SmearingVelocities(loads)
        logger.add_log(LogVariable('normal_velocity_correction', 'm/s', corrections.get_normal))
        logger.add_log(LogVariable('tangential_velocity_correction', 'm/s', corrections.get_tangential))
    turbines.simulation.add_rotor_logging(logger, instantaneous=True)
    turbines.simulation.calculate_new_velocities(0., coupling.dt_turbine_in_s)
    turbines.simulation.calculate_new_aerodynamic_loads(0., coupling.dt_turbine_in_s)
    # Compile force kernels without advancing the structural clock.
    turbines.simulation.calculate_new_forces(0., 0.)
    coordinates = make_empty_gpu_vector(model.get_blade_array_shape())
    geometry.transform_coords_blade_to_global_frame(geometry.get_blade_coordinates(on_gpu=True), coordinates)
    coordinates = coordinates.get()
    local_sections = turbines.xyz_mapper.xyz2enh(np.stack((coordinates.x, coordinates.y, coordinates.z)))
    radius = model.get_blade_radii()
    write_json(coupled_path / 'geometry.json', dict(
        radius_in_m=radius, root_radius_in_m=model.blade_root_radius,
        span_in_m=radius - model.blade_root_radius, rotor_radius_in_m=model.blade_tip_radius,
        segment_width_in_m=model.get_blade_segment_widths(), twist_in_rad=model.get_blade_twists(),
        chord_in_m=model.get_blade_chords(), elastic_axis=model.get_blade_elastic_axes(),
        fixed_bending_frame=turbine['wifi']['fixed_bending_frame'],
        smearing_correction=turbine['wifi']['smearing_correction'],
        modal_frequencies_in_hz=np.sqrt(np.diag(force.modal_model.modal_stiffness)) / (2 * np.pi),
        root_moment_convention='Elastic EI curvature and GJ twist gradient at the shear centre, including residual flexibility; structural damping excluded.',
        actuator_geometry='MR 86 native undeformed actuator coordinates; elastic velocity and twist feed back to the aerodynamic loads.',
    ))
    repo = Path(__file__).resolve().parents[1] / 'reference_repos/wifi-flex'
    write_json(coupled_path / 'wifi_source.json', dict(
        merge_request='https://source.coderefinery.org/Hkorb/wifi/-/merge_requests/86',
        commit=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        branch=subprocess.check_output(['git', '-C', str(repo), 'branch', '--show-current'], text=True).strip(),
        gravity_in_m_s2=turbine['gravity_in_m_s2'],
        structural_reference=str(Path(__file__).parents[1] / 'mylibrary/coupling/verification/sa2026lbmaeroelasticmodel.pdf'),
        structural_reference_sections='2.2.7-2.3.3; MR 86 uses Bardell functions for torsion',
    ))
    (coupled_path / 'wifi_local.patch').write_text(subprocess.check_output(['git', '-C', str(repo), 'diff'], text=True))
    return turbines, 2 * model.blade_tip_radius, turbines.rotor_positions_east_north, local_sections


def read_wifi_output(run_path):
    path = Path(run_path) / 'turbine'
    geometry = json.loads((path / 'geometry.json').read_text())
    with tables.open_file(path / 'coupled.h5') as store:
        data = {group._v_name: group.instantaneous.data[:] for group in store.root}
        times = store.root.azimuth.instantaneous.times[:]
    inputs = yaml.safe_load((Path(run_path) / 'inputs.yaml').read_text())
    dt = inputs['coupling']['dt_coupling_in_s'] / inputs['coupling']['n_turbine_steps_per_coupling']
    data['time_in_s'] = times + dt
    data['geometry'] = geometry
    # Loads use the structural state at the beginning of each native step.
    relative = data['blade_velocity'].copy()
    relative[1:] -= data['blade_point_velocity'][:-1]
    old_twist = np.concatenate((np.zeros_like(data['blade_dynamic_twist'][:1]), data['blade_dynamic_twist'][:-1]))
    old_twist_rate = np.concatenate((np.zeros_like(data['blade_twist_rate'][:1]), data['blade_twist_rate'][:-1]))
    if 'normal_velocity_correction' in data:
        relative[:, 0] += data['normal_velocity_correction']
        relative[:, 1] -= data['tangential_velocity_correction']
    speed = np.hypot(relative[:, 0], relative[:, 1])
    data['alpha_in_deg'] = np.rad2deg(
        np.arctan2(relative[:, 0], relative[:, 1]) - np.asarray(geometry['twist_in_rad'])
        - np.deg2rad(data['pitch'])[..., None] - old_twist
        - .5 * np.asarray(geometry['chord_in_m']) * (.5 - np.asarray(geometry['elastic_axis']))
        * old_twist_rate / np.maximum(speed, 1e-6))
    # Pitching blade-root axes exclude the undeformed spanwise twist.
    angle = np.deg2rad(data['pitch'])[..., None]
    displacement = data['blade_displacement']
    data['flapwise_in_m'] = np.cos(angle) * displacement[:, 0] - np.sin(angle) * displacement[:, 1]
    data['edgewise_in_m'] = np.sin(angle) * displacement[:, 0] + np.cos(angle) * displacement[:, 1]
    return data


def solver_legend(ax, style, handles, labels, *, point_only=False, **kwargs):
    """Place the common key above VF-based and H2-based legend columns."""
    entries = dict(zip(labels, handles))
    for label in entries.keys() & set(style.comparison_order):
        handle = entries[label]
        if isinstance(handle, Line2D):
            entries[label] = Line2D([], [], color=handle.get_color(),
                                    linestyle="none" if point_only else "-",
                                    marker=handle.get_marker() if point_only else None)
        else:
            entries[label] = Rectangle((0, 0), 1, 1, facecolor=handle.patches[0].get_facecolor())
    columns = []
    for (flexibility, line), (header, models) in zip(style.flexibility_linestyles.items(),
                                                    style.solver_legend_groups.items()):
        key = Line2D([], [], color=style.legend_key_color, linestyle=line,
                     marker="o" if point_only else None,
                     markerfacecolor=style.flexibility_markerfaces[flexibility])
        column = [(key, flexibility)]
        if style.labels["reference"] in entries:
            column.append((entries[style.labels["reference"]], style.labels["reference"])
                          if not columns else (Line2D([], [], visible=False), ""))
        column.append((Line2D([], [], visible=False), ""))
        column.append((Line2D([], [], visible=False), header))
        column.extend((entries[label], label) for label in models if label in entries)
        columns.append(column)
    rows = max(map(len, columns))
    for column in columns:
        column.extend((Line2D([], [], visible=False), "") for _ in range(rows - len(column)))
    extras = [label for label in entries if label not in (*style.comparison_order, style.labels["reference"])]
    columns[0].extend((entries[label], style.solver_legend_footer_labels.get(label, label)) for label in extras)
    columns[1].extend((Line2D([], [], visible=False), "") for _ in extras)
    legend_entries = [entry for column in columns for entry in column]
    legend = ax.legend([handle for handle, label in legend_entries],
                       [label for handle, label in legend_entries],
                       **style.solver_legend_options, **kwargs)
    for text in legend.get_texts():
        if text.get_text() in style.solver_legend_groups:
            text.set_weight(style.solver_legend_header_weight)
    return legend
