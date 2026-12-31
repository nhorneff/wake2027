"""Shared turbine setup, output extraction, run storage and publication archiving."""

import atexit
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import distributions
import json
import os
import re
import stat
import sys
from pathlib import Path
import subprocess
import shutil

import cupy as cp
import numpy as np
import sympy as sp
import tables
import yaml
import xarray as xr
from scipy.ndimage import map_coordinates
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from pyfluids.builder import GridRefinement

from dynamiks.wind_turbines.wifi_windturbine import WiFIWindTurbines
from wiFI.controller.base_controller import ConstantController
from wiFI.logger import Logger, LoggerConfig, LogVariable
from wiFI.turbine import create_turbine_from_windio
from wiFI.turbine_geometry import Geometry
from wiFI.utils.common import make_empty_gpu_vector, make_empty_vector


def flow_grid(flow, rotor_center):
    """Convert rotor-relative boxes to SI and number levels from outer to inner."""
    diameter = flow["reference_diameter_in_m"]
    dx_fine = diameter / flow["nodes_per_diameter"]
    boxes = np.asarray(flow["refinement_extents_in_D"]).reshape(-1, 2, 3)
    boxes = boxes * diameter + rotor_center
    add_outer_level = "outer_refinement_padding_in_D" in flow and len(boxes) > 0
    dx_coarse = dx_fine * 2**(len(boxes) + add_outer_level)
    minimum, maximum = np.asarray(flow["domain_bounds_in_D"]) * diameter
    minimum = np.floor(minimum / dx_coarse) * dx_coarse
    maximum = np.ceil(maximum / dx_coarse) * dx_coarse

    if add_outer_level:
        padding = flow["outer_refinement_padding_in_D"] * diameter
        outlet_buffer = flow["outer_refinement_outlet_clearance_in_D"] * diameter
        boxes[0, 1, 0] = maximum[0] - outlet_buffer - padding
        outer = boxes[0] + np.array([-padding, padding])[:, None]
        boxes = np.concatenate((outer[None, :, :], boxes))

    regions = [
        GridRefinement(
            level=level,
            min_x=lower[0], min_y=lower[1], min_z=lower[2],
            max_x=upper[0], max_y=upper[1], max_z=upper[2],
        )
        for level, (lower, upper) in enumerate(np.clip(boxes, minimum, maximum), 1)
    ]
    return dx_fine, dx_coarse, minimum, maximum, regions


def openlb_refinement_boxes(regions, origin, dx_coarse, *, slip_bottom):
    """Snap the shared bounds to the background lattice used by OpenLB."""
    boxes = [
        {
            "level": region.level,
            **{
                face: origin[axis] + round((getattr(region, face) - origin[axis]) / dx_coarse) * dx_coarse
                for axis, name in enumerate("xyz")
                for face in (f"min_{name}", f"max_{name}")
            },
        }
        for region in regions
    ]
    # A one-cell strip between a refinement face and the slip wall leaves
    # OpenLB's boundary stencil without enough cells.
    parent_bottom = origin[2]
    for box in boxes:
        if slip_bottom and parent_bottom == origin[2] and box["min_z"] == origin[2] + dx_coarse:
            box["min_z"] = origin[2]
        parent_bottom = box["min_z"]
    return boxes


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
        mixed = force.beam.stiffness_data.flap_edge.data[0] if getattr(force, 'include_bending_coupling', False) else 0.
        stiffness = np.array([[force.beam.stiffness_data.flap.data[0], -mixed],
                              [-mixed, force.beam.stiffness_data.edge.data[0]]])
        if getattr(model, 'section_twists_at_points', None) is not None:
            angle = force.beam.shape_data.twist.data[0]
            rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
            stiffness = rotation @ stiffness @ rotation.T
        root[:count, 0], root[count:2 * count, 0] = stiffness[0, 0] * curvature, stiffness[0, 1] * curvature
        root[:count, 1], root[count:2 * count, 1] = stiffness[1, 0] * curvature, stiffness[1, 1] * curvature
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


def setup_wifi_flex(paths, turbine, operation, coupling, coupled_path, smearing_width, *, structure='k45'):
    from eddyson.io.json import write_json
    from wiFI.aerodynamics import AerodynamicLoads, VortexBasedSmearingCorrection

    hubs = make_empty_vector((1,))
    hubs.x[:], hubs.y[:], hubs.z[:] = turbine['origin_in_m']
    model = create_turbine_from_windio(
        paths['wifi_model'], hubs, turbine['aerodynamic_sections_per_blade'],
        turbine['wifi']['tower_points'], turbine['wifi']['hub_points'], use_gpu=True, load_data=True,
    )
    model.tilt = np.deg2rad(turbine['tilt_in_deg'])
    # HAWC2's positive cone points upstream. WiFI's positive cone points downstream.
    cone = -turbine['cone_in_deg'] if structure == 'ritz6' else turbine['cone_in_deg']
    model.cone = np.deg2rad(cone)
    structural_settings = turbine['wifi']['ritz6' if structure == 'ritz6' else 'flex_rotor'].copy()
    fixed_bending_frame = None
    modal_options = {}
    if structure == 'mr86':
        structural_settings.pop('include_bending_coupling', None)
        structural_settings.pop('include_geometric_torsion', None)
        fixed_bending_frame = turbine['wifi']['fixed_bending_frame']
        modal_options['fixed_bending_frame'] = fixed_bending_frame
    elif structure == 'k45':
        fixed_bending_frame = turbine['wifi']['fixed_bending_frame']
        modal_options['fixed_bending_frame'] = fixed_bending_frame
    config = dict(flex_rotor=dict(file=str(paths['wifi_model']), **structural_settings))
    shutil.copyfile(Path(__file__), coupled_path / 'helpers.py')
    shutil.copyfile(Path(__file__).parents[2] / 'dynamiks/dynamiks/wind_turbines/wifi_windturbine.py',
                    coupled_path / 'wifi_windturbine.py')
    config_file = coupled_path / 'flex_rotor.json'
    write_json(config_file, config)
    speed = operation['rotor_speed'] * 2 * np.pi / 60
    geometry_type = Geometry
    if structure == 'ritz6':
        from wiFI.aeroelastics.ritz6 import Ritz6Geometry

        geometry_type = Ritz6Geometry
    geometry = geometry_type(model, initial_rotor_speeds=np.array([speed]),
                             initial_azimuths=np.deg2rad([turbine['wifi']['initial_azimuth_in_deg']]),
                             initial_yaws=np.deg2rad([turbine['yaw_in_deg']]))
    geometry.pitches[:] = operation['pitch']
    if turbine['wifi']['smearing_correction'] == 'vortex':
        loads = VortexBasedSmearingCorrection(model, density=turbine['density_in_kg_m3'],
                                              smearing_width=smearing_width)
    else:
        loads = AerodynamicLoads(model, density=turbine['density_in_kg_m3'])
    if structure == 'ritz6':
        from wiFI.aeroelastics import Ritz6

        force = Ritz6(model, config_file=config_file, density=turbine['density_in_kg_m3'],
                      gravity=turbine['gravity_in_m_s2'])
        root_moments = force.get_root_elastic_moments
        structural_metadata = dict(
            root_moment_convention='Elastic sectional bending and torsional resultants at the clamped pitch axis.',
            reference_equations='wake2027/data/sympy/sympy_ritz6.py',
        )
        source_files = ('aeroelastics/ritz6.py', 'aeroelastics/helpers.py')
    else:
        from wiFI.aeroelastics import FlexRotor

        force = FlexRotor(model, rotor_speed=speed, density=turbine['density_in_kg_m3'],
                          config_file=config_file, gravity=turbine['gravity_in_m_s2'],
                          **modal_options)
        root_moments = ElasticRootMoments(force, loads, geometry).get_moments
        structural_metadata = dict(
            modal_frequencies_in_hz=np.sqrt(np.diag(force.modal_model.modal_stiffness)) / (2 * np.pi),
            root_moment_convention='Elastic EI curvature and GJ twist gradient at the shear centre, including residual flexibility; structural damping excluded.',
            reference_equations='IFASD 2026 paper 0219, sections 2.2.7–2.3.3; MR86 uses Bardell functions for torsion',
        )
        source_files = ('aeroelastics/flex_rotor.py', 'cuda_modules/flex_rotor.cu')
    controller = ConstantController(model, regions=[], initial_pitches=operation['pitch'])
    logger = Logger(LoggerConfig('coupled', coupled_path, start_time_instantaneous=0.,
                                  period_instantaneous=coupling.dt_turbine_in_s))
    turbines = WiFIWindTurbines(model, load_provider=loads, force_provider=force,
                               geometry_provider=geometry, torque_and_pitch_provider=controller,
                               logger=logger, coupling=coupling, orientation=np.asarray(turbine['wifi_orientation']))
    if structure == 'ritz6':
        substeps = turbines.simulation.get_number_of_substeps(coupling.dt_turbine_in_s)
        logger.config.period_instantaneous = coupling.dt_turbine_in_s / substeps
        structural_metadata['structural_timestep_in_s'] = logger.config.period_instantaneous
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
        ('root_elastic_moment', 'Nm', root_moments),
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
        fixed_bending_frame=fixed_bending_frame,
        smearing_correction=turbine['wifi']['smearing_correction'],
        structure=structure, **structural_metadata,
        actuator_geometry=('Deformed aerodynamic centres on the curved blade for Ritz6.' if structure == 'ritz6'
                           else 'WiFi native actuator coordinates.'),
    ))
    repo = Path(sys.modules['wiFI'].__file__).resolve().parents[2]
    write_json(coupled_path / 'wifi_source.json', dict(
        source_path=str(repo),
        structure=structure,
        flex_rotor=config['flex_rotor'],
        merge_request='https://source.coderefinery.org/Hkorb/wifi/-/merge_requests/86',
        commit=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        branch=subprocess.check_output(['git', '-C', str(repo), 'branch', '--show-current'], text=True).strip(),
        gravity_in_m_s2=turbine['gravity_in_m_s2'],
        structural_reference=str(Path(__file__).parent / 'data/sympy/sa2026lbmaeroelasticmodel.pdf'),
        structural_reference_sections=structural_metadata['reference_equations'],
    ))
    for relative in source_files:
        filename = 'wifi_ritz6_helpers.py' if relative == 'aeroelastics/helpers.py' else Path(relative).name
        shutil.copy2(repo / 'src/wiFI' / relative, coupled_path / filename)
    (coupled_path / 'wifi_local.patch').write_text(subprocess.check_output(['git', '-C', str(repo), 'diff', 'HEAD'], text=True))
    return turbines, 2 * model.blade_tip_radius, turbines.rotor_positions_east_north, local_sections


def read_wifi_output(run_path):
    path = Path(run_path) / 'turbine'
    geometry = json.loads((path / 'geometry.json').read_text())
    with tables.open_file(path / 'coupled.h5') as store:
        data = {group._v_name: group.instantaneous.data[:] for group in store.root}
        times = store.root.azimuth.instantaneous.times[:]
    inputs = yaml.safe_load((Path(run_path) / 'inputs.yaml').read_text())
    dt = inputs['coupling']['dt_coupling_in_s'] / inputs['coupling']['n_turbine_steps_per_coupling']
    data['time_in_s'] = times + geometry.get('structural_timestep_in_s', dt)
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


def apply_terminal_overrides(settings, args):
    """Apply supplied CLI values, retaining their original YAML values."""
    overrides = {}
    for name, section in (("raw", "paths"), ("dt_coupling_in_s", "coupling"),
                          ("n_flow_steps_per_coupling", "coupling"),
                          ("n_turbine_steps_per_coupling", "coupling"),
                          ("time_stop_in_s", "simulation")):
        value = getattr(args, name)
        if value is not None:
            overrides[name] = dict(target=f"{section}.{name}", yaml_value=settings[section][name],
                                   terminal_value=value)
            settings[section][name] = value
    return overrides


def log_terminal_overrides(storage, overrides):
    """Keep terminal selections in the run log and permanent provenance."""
    lines = [f"Run ID: {storage.record['run_id']}", f"Run directory: {storage.raw_path}"]
    lines += [f"Terminal override --{name}: {item['terminal_value']!r} "
              f"(YAML {item['target']}={item['yaml_value']!r})" for name, item in overrides.items()]
    if not overrides:
        lines.append("No terminal overrides; using input YAML values.")
    message = "\n".join(lines) + "\n"
    (storage.raw_path / "run.log").write_text(message)
    (storage.raw_path / "terminal_overrides.json").write_text(json.dumps(overrides, indent=2) + "\n")
    storage.record['terminal_overrides'] = overrides
    storage.save()
    print(message, end='', flush=True)


def retain_run_metadata(raw_path, metadata_path):
    """Keep configurations, scripts, logs and summary records outside raw output."""
    raw_path, metadata_path = Path(raw_path), Path(metadata_path)
    metadata_path.mkdir(parents=True, exist_ok=True)
    for source in raw_path.rglob('*'):
        if source.is_file() and not source.is_symlink() and source.suffix in {
            '.json', '.yaml', '.yml', '.py', '.htc', '.log', '.csv'}:
            destination = metadata_path / 'files' / source.relative_to(raw_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


class RunStorage:
    """One disposable case directory, permanent provenance, and a writer lock."""

    def __init__(self, raw_path, script_path, solver, run_id):
        from eddyson.io.files import remove_directory_contents, write_text

        self.project = Path(script_path).resolve().parent
        raw_root = self.project / 'raw'
        self.raw_path = Path(raw_path).absolute()
        case = self.raw_path.relative_to(raw_root)
        if not case.parts or self.raw_path.resolve() != self.raw_path:
            raise ValueError(f'Cleanup requires a real case directory below {raw_root}')
        self.metadata_path = self.project / 'runs' / case / run_id
        if self.metadata_path.exists():
            raise FileExistsError(self.metadata_path)
        lock_path = self.project / 'runs/.locks' / case / 'writer.lock'
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = lock_path.open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Shared inflows must be archived before replacing their working data.
        for manifest in raw_root.rglob('precursor.yaml'):
            if manifest == raw_root / 'precursor.yaml':
                continue
            if self.raw_path not in manifest.parents and str(self.raw_path) + '/' in manifest.read_text():
                raise RuntimeError(f'Archive the shared precursor before rerunning: {manifest}')
        if self.raw_path.exists() and not any(self.raw_path.iterdir()):
            write_text(self.raw_path / '.solver-raw.json', json.dumps(dict(kind='solver_raw', solver=solver)))
        if self.raw_path.exists():
            info_path = self.raw_path / 'raw_info.json'
            if info_path.is_file():
                previous = json.loads(info_path.read_text())
                previous_metadata = (self.project / previous['metadata_path']).resolve()
                if self.project / 'runs' not in previous_metadata.parents:
                    raise ValueError('Metadata destination must stay below runs/')
                retain_run_metadata(self.raw_path, previous_metadata)
            remove_directory_contents(self.raw_path, raw_root, solver=solver)
        self.raw_path.mkdir(parents=True, exist_ok=True)
        write_text(self.raw_path / '.solver-raw.json', json.dumps(dict(kind='solver_raw', solver=solver)))
        self.metadata_path.mkdir(parents=True)
        revision = subprocess.check_output(['git', '-C', str(self.project), 'rev-parse', 'HEAD'], text=True).strip()
        self.record = dict(run_id=run_id, case=str(case), solver=solver, raw_path=str(self.raw_path),
                           metadata_path=str(self.metadata_path.relative_to(self.project)), status='running',
                           started_utc=datetime.now(timezone.utc).isoformat(), code_revision=revision,
                           command=sys.argv, dependencies={d.metadata['Name']: d.version for d in distributions()})
        for source in (Path(script_path), Path(__file__), Path(__file__).with_name('settings.py')):
            shutil.copy2(source, self.metadata_path / source.name)
        self.save()
        self.original_hook = sys.excepthook
        def record_failure(exc_type, error, traceback):
            self.record.update(status='failed', error=f'{exc_type.__name__}: {error}')
            self.close()
            self.original_hook(exc_type, error, traceback)
        self.failure_hook = record_failure
        sys.excepthook = self.failure_hook
        atexit.register(self.close)

    def save(self):
        from eddyson.io.files import write_text
        write_text(self.raw_path / 'raw_info.json', json.dumps(self.record, indent=2) + '\n')
        write_text(self.metadata_path / 'record.json', json.dumps(self.record, indent=2) + '\n')
        retain_run_metadata(self.raw_path, self.metadata_path)

    def complete(self):
        self.record['status'] = 'completed'
        self.close()

    def close(self):
        if self.lock.closed:
            return
        if self.record['status'] == 'running':
            self.record['status'] = 'interrupted'
        self.save()
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()
        if sys.excepthook is self.failure_hook:
            sys.excepthook = self.original_hook


def archive_checksums(directory):
    """Record all payload files and links without following links outside the archive."""

    records = {}
    for path in sorted(Path(directory).rglob('*')):
        if path.name in {'manifest.json', 'checksums.json'} and path.parent == Path(directory):
            continue
        relative = str(path.relative_to(directory))
        if path.is_symlink():
            records[relative] = dict(symlink=os.readlink(path))
        elif path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b''):
                    digest.update(block)
            records[relative] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
    return records


def archive_run(project, raw_path, *, purpose, figures=(), move=False, replacements=None, snapshot=None):
    """Freeze a completed case; moving preserves disk space on the same filesystem."""
    from eddyson.io.files import check_directory_idle, write_text

    project, raw_path = Path(project).resolve(), Path(raw_path).absolute()
    if raw_path.resolve() != raw_path:
        raise ValueError('Archive a real raw directory, not a symlink')
    case = raw_path.relative_to(project / 'raw')
    info_path = raw_path / 'raw_info.json'
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    run_id = info.get('run_id', raw_path.name)
    if not re.fullmatch(r'\d{8}[tT]\d{6}_\d{6}[zZ]', run_id):
        raise ValueError('A recorded run ID is required')
    if raw_path.name == run_id:
        case = case.parent
    if info and info['status'] != 'completed':
        raise ValueError('Only completed runs can be archived')
    if not info and (raw_path / 'run.json').is_file():
        if json.loads((raw_path / 'run.json').read_text()).get('status') != 'completed':
            raise ValueError('Only completed runs can be archived')
    lock_path = project / 'runs/.locks' / case / 'writer.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_directory_idle(raw_path)
        destination = project / 'archieve' / case / run_id
        destination.mkdir(parents=True)
        payload = destination / 'raw'
        metadata = destination / 'metadata'
        retain_run_metadata(raw_path, metadata)
        if info:
            shutil.copytree(project / info['metadata_path'], metadata / 'run_record')
        original_checksums = archive_checksums(raw_path)
        if move:
            raw_path.rename(payload)
        else:
            shutil.copytree(raw_path, payload, symlinks=True)
        # Check the transfer before intentionally adjusting recorded paths.
        if archive_checksums(payload) != original_checksums:
            raise RuntimeError(f'Archive transfer verification failed: {destination}')
        mapping = dict(replacements or {})
        mapping[str(raw_path)] = str(payload)
        for source in payload.rglob('*'):
            if source.is_symlink():
                target = os.readlink(source)
                for before, after in sorted(mapping.items(), key=lambda item: -len(item[0])):
                    target = target.replace(before + '/', after + '/')
                source.unlink()
                source.symlink_to(os.path.relpath(target, source.parent))
            elif source.is_file() and source.suffix in {'.json', '.yaml', '.yml', '.htc', '.py'}:
                text = source.read_text()
                for before, after in sorted(mapping.items(), key=lambda item: -len(item[0])):
                    text = text.replace(before + '/', after + '/').replace('"' + before + '"', '"' + after + '"')
                # Explicit identity survives the new archive directory layout.
                if source.name == 'precursor.yaml':
                    values = yaml.safe_load(text)
                    precursor_id = re.search(r'/precursor/(\d{8}[tT]\d{6}_\d{6}[zZ])/', values['parameters_json'])
                    values['run_id'] = precursor_id.group(1) if precursor_id else values.get('run_id', run_id)
                    text = yaml.safe_dump(values, sort_keys=False)
                source.write_text(text)
        checksums = archive_checksums(destination)
        write_text(destination / 'checksums.json', json.dumps(checksums, indent=2) + '\n')
        manifest = dict(run_id=run_id, case=str(case), purpose=purpose, figures=list(figures),
                        archived_utc=datetime.now(timezone.utc).isoformat(), original_raw_path=str(raw_path),
                        payload='raw', metadata='metadata', analysis_snapshot=snapshot,
                        transfer_verified=True, backup_status='local_only', checksums='checksums.json',
                        code_revision=info.get('code_revision'),
                        archive_code_revision=subprocess.check_output(['git', '-C', str(project), 'rev-parse', 'HEAD'], text=True).strip())
        write_text(destination / 'manifest.json', json.dumps(manifest, indent=2) + '\n')
        if archive_checksums(destination) != checksums:
            raise RuntimeError(f'Archive checksum verification failed: {destination}')
        for path in destination.rglob('*'):
            if not path.is_symlink():
                path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)
        destination.chmod(0o555)
        # Consumers of shared precursors must reference this immutable copy.
        for path in (project / 'raw').rglob('precursor.yaml'):
            text = path.read_text()
            if str(raw_path) + '/' in text:
                for before, after in sorted(mapping.items(), key=lambda item: -len(item[0])):
                    text = text.replace(before + '/', after + '/')
                values = yaml.safe_load(text)
                values['run_id'] = run_id if str(payload) in text else values.get('run_id')
                write_text(path, yaml.safe_dump(values, sort_keys=False))
        return destination


class OpenLBPrecursorInflow:
    """Interpolate recorded total velocities onto the native inlet cells."""

    def __init__(self, simulation, filename):
        self.simulation = simulation
        field = xr.load_dataarray(filename, decode_times=False).sel(uvw=list('uvw')).transpose('uvw', 'time', 'y', 'z')
        self.values = np.ascontiguousarray(field.values)
        self.interval = float(field.time[1] - field.time[0])
        points = simulation.inflow_points()
        self.y = (points[:, 1] - field.y[0].item()) / float(field.y[1] - field.y[0])
        self.z = np.clip((points[:, 2] - field.z[0].item()) / float(field.z[1] - field.z[0]), 0, field.sizes['z'] - 1)

    def __call__(self, time, initialize=False):
        indices = np.vstack((np.full(len(self.y), time / self.interval), self.y, self.z))
        velocity = np.column_stack([map_coordinates(component, indices, order=1, mode='grid-wrap', prefilter=False)
                                    for component in self.values])
        self.simulation.set_inflow(velocity, initialize=initialize)


class OpenLBProbeRecorder:
    """Record native velocities with the existing box-probe input convention."""

    def __init__(self, simulation, probes, dx, origin, output_path):
        self.simulation = simulation
        self.output_path = Path(output_path)
        self.probes = []
        for spec in probes:
            box = spec['box_definition']
            axes = [origin[i] + dx * np.arange(
                np.ceil((box['origin_' + axis] - origin[i]) / dx),
                np.floor((box['origin_' + axis] + box['length_' + axis] - origin[i]) / dx) + 1)
                for i, axis in enumerate('xyz')]
            points = np.column_stack([component.ravel() for component in np.meshgrid(*axes, indexing='ij')])
            self.probes.append(dict(spec=spec, points=points, times=[], samples=[], mean=np.zeros_like(points), count=0))

    def __call__(self, flow):
        for probe in self.probes:
            spec = probe['spec']
            interval = spec['sample_interval']
            if flow.time < spec['averaging_start'] or not np.isclose(flow.time / interval, round(flow.time / interval)):
                continue
            values = self.simulation.sample_velocity(probe['points']).astype(float)
            probe['count'] += 1
            probe['mean'] += (values - probe['mean']) / probe['count']
            if not spec['output_timeseries']:
                probe['samples'].clear()
                probe['times'].clear()
            probe['times'].append(flow.time)
            probe['samples'].append(values)

    def close(self):
        self.output_path.mkdir(parents=True, exist_ok=True)
        for probe in self.probes:
            spec = probe['spec']
            samples = np.asarray(probe['samples'])
            data = {'v' + axis: (('time', 'station'), samples[:, :, i]) for i, axis in enumerate('xyz')}
            if 'mean' in spec['statistics']:
                data.update({'v' + axis + '_mean': (('time', 'station'), probe['mean'][None, :, i])
                             for i, axis in enumerate('xyz')})
            dataset = xr.Dataset(data, coords={
                'time': probe['times'], **{axis: ('station', probe['points'][:, i]) for i, axis in enumerate('xyz')},
            }, attrs={'solver': 'OpenLB', 'probe': spec['name'],
                      'averaging_start_in_s': spec['averaging_start'], 'sample_count': probe['count']})
            for variable in data:
                dataset[variable].attrs['units'] = 'm s-1'
            dataset.to_netcdf(self.output_path / (spec['name'] + '.nc'))
        self.simulation = None
