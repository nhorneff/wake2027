#%% Imports
"""Run: python3 wake2027/04_run_sheared_turbulent.py --solver=VF-H2 --blade=flex.
Inputs: 04_inputs_sheared_turbulent.yaml, or --inputs=/path/to/inputs.yaml.
Use --help for supported solver and blade names. Add --verify for the verification case.
"""

import argparse
from datetime import datetime, timezone
from dataclasses import asdict
from importlib.machinery import ModuleSpec
import json
from os.path import relpath
from pathlib import Path
import shutil
import sys
from time import perf_counter

from settings import blade_options, case_blades, case_solvers, solver_options, turbulent_solver_cases

script_path = Path(__file__).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--solver", required=True, choices=case_solvers["sheared_turbulent"])
parser.add_argument("--blade", required=True, choices=blade_options)
parser.add_argument('--verify', action='store_true', help='Run the configured 50-second verification case')
parser.add_argument('--inputs', type=Path, default=script_path.with_name('04_inputs_sheared_turbulent.yaml'))
parser.add_argument("--wifi-structure", choices=("k45", "ritz6"), default="k45")
args = parser.parse_args()
if args.blade not in case_blades["sheared_turbulent"][args.solver]:
    parser.error(args.solver + " supports --blade=" + ", ".join(case_blades["sheared_turbulent"][args.solver]) + " for this case")
vars(args).update(solver_options[args.solver])
args.blade_flexibility = blade_options[args.blade]
if args.wifi_structure == "ritz6" and (args.turbine != "wifi" or args.blade != "flex"):
    parser.error("--wifi-structure ritz6 requires a flexible WiFi case")
import yaml

if args.turbine == "wifi":
    wifi_inputs = yaml.safe_load(args.inputs.resolve().read_text())
    source_key = "wifi_ritz6_source" if args.wifi_structure == "ritz6" else "wifi_source"
    wifi_source = (args.inputs.resolve().parent / wifi_inputs["paths"][source_key]).resolve()
    sys.path.insert(0, str(wifi_source / "src"))

from helpers import RunStorage
if args.flow_solver == 'openlb':
    from pyopenlb import SimulationConfig as OpenLBConfig
    from dynamiks.openlb import OpenLBFlowSimulation
    from helpers import OpenLBPrecursorInflow, OpenLBProbeRecorder

if args.flow_solver == 'walberla':
    from walberla_wind import SimulationConfig as WaLBerlaConfig, GridRefinement as WaLBerlaRefinement, LogLawProfile, RoughWall
    from dynamiks.walberla import WaLBerla_MPI_FlowSimulation
    from dynamiks.walberla.helpers import PrecursorInflow, WaLBerlaProbeRecorder

import numpy as np
from hipersim import Bounds
from pyfluids import logger
from pyfluids.builder import (
    BCVariantsSpec, BoxDefinition, BoxProbeSpec, DomainSpec, ExternalFarmSpec,
    GridRefinement, LBMParameters, OutputSpec, PrecursorBC, PressureBC,
    SGSParameters, SimulationConfig, SlipBC, StressBC, PerturbedLogLawIC,
)
from wetb import gtsdf
from wetb.hawc2.htc_file import HTCFile
from wetb.hawc2.mainbody import HAWC2BladeSpan
from wetb.hawc2.htc_extensions import HAWC2ModelLayout, HAWC2TurbineModel

from dynamiks.couplings.parameters import SerialCouplingParameters
from dynamiks.dwm import DWMFlowSimulation
from dynamiks.dwm.particle_deficit_profiles import jDWMAinslieGenerator
from dynamiks.utils.geometry import XYZMapper
from dynamiks.virtualfluids.helpers import ActuatorFarmArgs
from dynamiks.virtualfluids.turbulence_fields import VirtualFluidsTurbulenceField
from dynamiks.virtualfluids.virtualfluids_flow_simulation import VirtualFluids_MPI_FlowSimulation
from dynamiks.wind_turbines.hawc2_standalone import HAWC2Standalone
from dynamiks.wind_turbines.hawc2_windturbine import ALCoupling, FreeWindCoupling, HAWC2WindTurbines

# H2Lib workers import their library entry point without rerunning this cell script.
sys.modules['__main__'].__spec__ = ModuleSpec('__main__', loader=None)

#%% Inputs and provenance

workspace = script_path.parents[1]
sys.path.insert(0, str(workspace / 'reference_repos/eddyson/src'))

solver = turbulent_solver_cases[args.solver] + ("-stiff" if args.blade == "stiff" else "")
if args.wifi_structure == "ritz6":
    solver += "-ritz6"
input_path = args.inputs.resolve()
settings = yaml.safe_load(input_path.read_text())
settings["turbine"]["blade_flexibility"] = args.blade_flexibility
paths = {name: (input_path.parent / value).resolve() for name, value in settings['paths'].items()}
manifest = yaml.safe_load(paths['precursor_manifest'].read_text())
precursor_config = json.loads(Path(manifest['parameters_json']).read_text())
coupling = SerialCouplingParameters(**settings['coupling'])
flow, turbine, operation = settings['flow'], settings['turbine'], settings['operation']
time_stop = settings['simulation']['verification_time_in_s' if args.verify else 'time_stop_in_s']
run_id = datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%S_%fz')
storage = RunStorage(paths['raw'] / solver / ('verify' if args.verify else 'production'),
                     script_path, args.flow_solver or 'dwm', run_id)
run_path = storage.raw_path
turbine_path = run_path / 'turbine'
turbine_path.mkdir(parents=True, exist_ok=True)
(run_path / "inputs.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
shutil.copyfile(script_path, run_path / script_path.name)
shutil.copyfile(script_path.with_name("settings.py"), run_path / "settings.py")
shutil.copyfile(paths['precursor_manifest'], run_path / 'precursor.yaml')
print('Run directory:', run_path, flush=True)

#%% Prescribed operation, selected blades and rigid remaining bodies
if args.turbine == 'wifi':
    from helpers import setup_wifi_flex

    turbines, diameter, local_rotor, local_sections = setup_wifi_flex(
        paths, turbine, dict(rotor_speed=operation['omega_rpm'], pitch=operation['pitch_in_deg']), coupling, turbine_path,
        flow['smearing_width_in_m'], structure=args.wifi_structure)
else:
    model_path = paths['hawc2_model']
    model = HAWC2TurbineModel(
        model_path=model_path, case_name='turbulent_' + solver,
        time_stop=time_stop, time_step=coupling.dt_turbine_in_s,
        wind_speed=settings['simulation']['wind_speed_in_m_s'],
        density=turbine['density_in_kg_m3'], omega_rpm=operation['omega_rpm'],
        pitch_in_deg=operation['pitch_in_deg'], tilt_in_deg=turbine['tilt_in_deg'],
        yaw_in_deg=turbine['yaw_in_deg'], cone_in_deg=turbine['cone_in_deg'],
        gravity_in_m_s2=turbine['gravity_in_m_s2'],
        aerodynamic_sections_per_blade=turbine['aerodynamic_sections_per_blade'],
        output_filename=turbine_path / 'loads', logfile=turbine_path / 'hawc2.log',
        radial_output_filename=turbine_path / 'radial',
        **{**turbine['hawc2'], 'rigid': turbine['blade_flexibility'] == 'stiff'},
    )
    htc = HTCFile.from_master(model, HAWC2ModelLayout.iea_22mw)
    htc.simulation.solvertype = turbine['hawc2_solver_type']
    htc.simulation.solvertype.comments = '(all-sparse Newmark)'
    for body in htc.new_htc_structure:
        if body.name_ == 'main_body':
            body.rigid = int(body.name[0] not in turbine['blade_bodies'] or model.rigid)
    for blade in turbine['blade_bodies']:
        htc.output.add_sensor('mbdy', 'momentvec', [blade, 1, 1, blade],
                              comment=f'{blade} root: Mx flapwise, My edgewise, Mz torsion [kNm]')
        htc.output.add_sensor('mbdy', 'statevec_new', [blade, 'c2def', blade, 'elastic', HAWC2BladeSpan(body=blade, fraction=1.).positions(htc)[0], 1, 0, 0])
    htc.output.add_sensor('aero', 'azimuth', [1])
    htc.output.add_sensor('constraint', 'bearing3', ['shaft_rot', 1])
    if args.standalone:
        htc = HAWC2Standalone(tiploss_method=settings['standalone']['tiploss_method']).configure_htc(htc, model.wind_speed, turbine_path)
        turbine_coupling = FreeWindCoupling(settings['inflow']['windfield_update_interval_in_s'])
    else:
        turbine_coupling = ALCoupling(epsilon_smearing=flow['smearing_width_in_m'])
        # AL mode bypasses HAWC2's native wind field. Record the hub velocities
        # supplied by ALCoupling through its existing general-variable sensors.
        for sensor in list(htc.output.sensors):
            if sensor.type == 'wind' and sensor.sensor == 'free_wind_center_pos0':
                sensor.delete()
        for index in (1, 2, 3):
            htc.output.add_sensor('general', 'variable', [index, 0])
    htc.save(str(run_path / 'turbine.htc'))
    transform = XYZMapper(offset=turbine['origin_in_m'], orientation=turbine['h2_orientation'])
    turbines = HAWC2WindTurbines(
        x=[turbine['origin_in_m'][0]], y=[turbine['origin_in_m'][1]], z=[turbine['origin_in_m'][2]],
        htc_lst=[htc], case_name='../' + relpath(turbine_path, model_path),
        orientation=transform.orientation, coupling=turbine_coupling,
        preserve_output_paths=True, suppress_output=True, ghosts=int(args.standalone),
    )
local_rotor = turbines.rotor_positions_east_north
flow_transform = XYZMapper(offset=local_rotor[:, 0] - np.array(flow['rotor_center_in_m']),
                            orientation=np.eye(3))

#%% Native BEM receives the same site through the H2Lib wind-field interface
if args.standalone:
    field = VirtualFluidsTurbulenceField.from_netcdf(
        manifest['velocity_netcdf'], manifest['advection_speed'],
        [Bounds.Repeat, Bounds.Repeat, Bounds.Error],
    )
    # Match the VF inlet plane's ENU origin. Startup repeats the box while
    # the nominal rotor sampling time is before the first inlet record.
    site = field.to_site(wd=settings['simulation']['wind_direction_in_deg'],
                         turbulence_offset=flow_transform.offset)
    sim = DWMFlowSimulation(
        site, turbines, particleDeficitGenerator=jDWMAinslieGenerator(),
        dt=coupling.dt_coupling_in_s, n_particles=settings['standalone']['n_particles'],
        d_particle=settings['standalone']['particle_spacing_in_D'], addedTurbulenceModel=None,
    )
else:
    #%% Existing native VF velocity replay, as in 05_UsePrecursor_Wakes_DELs
    vf_path = run_path / args.flow_solver
    vf_path.mkdir()
    if args.flow_solver == 'virtualfluids':
        logger.Logger.change_log_path(str(vf_path) + '/')
        logger.Logger.initialize_logger()
    finest_level = len(flow['refinement_extents_in_D'])
    rotor = flow_transform.enh2xyz(local_rotor)
    if args.turbine == 'hawc2':
        local_sections = transform.xyz2enh(np.moveaxis(turbines.h2.get_aerosections_position(), -1, 0))
        local_sections += turbines.positions_east_north[:, :, None, None]
    sections = flow_transform.enu2xyz(local_sections - local_rotor[:, :, None, None])
    refinements = []
    for level, (lower, upper) in enumerate(flow['refinement_extents_in_D'], 1):
        lower_m = rotor[:, 0] + np.array(lower) * flow['reference_diameter_in_m']
        upper_m = rotor[:, 0] + np.array(upper) * flow['reference_diameter_in_m']
        refinements.append(GridRefinement(level=level, min_x=lower_m[0], min_y=lower_m[1], min_z=lower_m[2],
                                          max_x=upper_m[0], max_y=upper_m[1], max_z=upper_m[2]))
    minimum, maximum = np.array(flow['domain_bounds_in_m'])
    wake = settings['post']['wake']
    wake_start = wake['verification_start_in_s' if args.verify else 'time_start_in_s']
    dx_fine = flow['dx_coarse_in_m'] / 2**finest_level
    wake_probes = []
    for distance in wake['downstream_positions_in_D']:
        y_range = rotor[1, 0] + np.array(wake['lateral_range_in_D']) * flow['reference_diameter_in_m']
        wake_probes.append(BoxProbeSpec(
            name=f'wake_{distance:g}D',
            box_definition=BoxDefinition(
                origin_x=rotor[0, 0] + distance * flow['reference_diameter_in_m'] - dx_fine,
                origin_y=y_range[0], origin_z=rotor[2, 0] - dx_fine,
                length_x=2 * dx_fine, length_y=y_range[1] - y_range[0], length_z=2 * dx_fine),
            statistics=['instant'], output_timeseries=True,
            averaging_start=wake_start, sample_interval=wake['sample_interval_in_s'],
            output_start=wake_start, output_interval=time_stop, output_formats=['netcdf'],
        ))

    # Full cross-sections and rotor-centre slices: running vector means plus
    # one synchronized final snapshot, using the existing native probe API.
    maps = settings['post']['maps']
    z_lower, z_upper = maps['cross_section_z_range_in_m']
    x_lower, x_upper = maps['longitudinal_x_range_in_m']
    map_probes = []
    for distance in wake['downstream_positions_in_D']:
        map_probes.append(BoxProbeSpec(
            name=f'cross_{distance:g}D',
            box_definition=BoxDefinition(
                origin_x=rotor[0, 0] + distance * flow['reference_diameter_in_m'] - dx_fine,
                origin_y=y_range[0], origin_z=z_lower,
                length_x=2 * dx_fine, length_y=y_range[1] - y_range[0], length_z=z_upper - z_lower),
            statistics=['instant', 'mean'], averaging_start=wake_start,
            sample_interval=wake['sample_interval_in_s'], output_start=time_stop,
            output_interval=time_stop, output_formats=['netcdf'],
        ))
    map_probes += [
        BoxProbeSpec(
            name='rotor_horizontal', box_definition=BoxDefinition(
                origin_x=x_lower, origin_y=y_range[0], origin_z=rotor[2, 0] - dx_fine,
                length_x=x_upper - x_lower, length_y=y_range[1] - y_range[0], length_z=2 * dx_fine),
            statistics=['instant', 'mean'], averaging_start=wake_start,
            sample_interval=wake['sample_interval_in_s'], output_start=time_stop,
            output_interval=time_stop, output_formats=['netcdf']),
        BoxProbeSpec(
            name='rotor_vertical', box_definition=BoxDefinition(
                origin_x=x_lower, origin_y=rotor[1, 0] - dx_fine, origin_z=z_lower,
                length_x=x_upper - x_lower, length_y=2 * dx_fine, length_z=z_upper - z_lower),
            statistics=['instant', 'mean'], averaging_start=wake_start,
            sample_interval=wake['sample_interval_in_s'], output_start=time_stop,
            output_interval=time_stop, output_formats=['netcdf']),
    ]

    probes = [
            BoxProbeSpec(name='hub', box_definition=BoxDefinition(
                origin_x=rotor[0, 0] - 5, origin_y=rotor[1, 0] - 5, origin_z=rotor[2, 0] - 5,
                length_x=10, length_y=10, length_z=10), statistics=['instant'],
                output_timeseries=True, averaging_start=0., sample_interval=flow['probe_interval_in_s'],
                output_start=0., output_interval=time_stop, output_formats=['netcdf']),
    ] + wake_probes + map_probes
    if args.flow_solver == 'virtualfluids':
        if 'velocity_directory' in manifest:
            replay_directory, replay_name = manifest['velocity_directory'], manifest['velocity_name']
            replay_variant = 'PrecursorNonReflectiveCompressible'
        else:
            replay_directory, replay_name = manifest['population_directory'], manifest['population_name']
            replay_variant = 'PrecursorDistributions'
        config = SimulationConfig(
            lbm_params=LBMParameters(
                dx=flow['dx_coarse_in_m'], dt=coupling.dt_flow_in_s, time_step_level=finest_level,
                reference_velocity=settings['simulation']['wind_speed_in_m_s'], density=turbine['density_in_kg_m3'],
                viscosity=flow['viscosity_in_m2_s'], quadric_limiter_p=flow['quadric_limiter'],
                quadric_limiter_d=flow['quadric_limiter'], quadric_limiter_m=flow['quadric_limiter'],
            ),
            domain=DomainSpec(min_x=minimum[0], min_y=minimum[1], min_z=minimum[2],
                              max_x=maximum[0], max_y=maximum[1], max_z=maximum[2],
                              periodic_x=False, periodic_y=True, periodic_z=False),
            grid_refinements=refinements, t_end=time_stop,
            initial_condition=PerturbedLogLawIC(**{k: v for k, v in precursor_config['initial_condition'].items() if k != 'type'}),
            boundary_conditions=[
                StressBC(**{k: v for k, v in precursor_config['boundary_conditions'][0].items() if k != 'type'}),
                SlipBC(side='PZ', normal_x=0., normal_y=0., normal_z=-1.),
                PrecursorBC(side='MX', precursor_directory=replay_directory,
                            precursor_file_name=replay_name, periodic_y=True),
                PressureBC(side='PX'),
            ],
            bc_variants=BCVariantsSpec(precursor=replay_variant,
                                      stress='StressBounceBackCompressible', slip='SlipCompressible'),
            pressure_forcing=precursor_config['pressure_forcing'],
            sgs_params=SGSParameters(**precursor_config['sgs_params']),
            wind_farm=ExternalFarmSpec(coupling_package='dynamiks.virtualfluids.helpers',
                                       package_params=ActuatorFarmArgs(
                                           diameter=float(turbines.diameter()[0]), rotor=rotor.tolist(),
                                           sections=sections.tolist(), smearing_width=flow['smearing_width_in_m'],
                                           level=finest_level)),
            output=OutputSpec(prefix='successor', output_path=vf_path, probes=probes, domain=None),
        )
        (run_path / 'parameters.json').write_text(config.model_dump_json(indent=2))
        sim = VirtualFluids_MPI_FlowSimulation(
            turbines, vf_config=config, coupling=coupling, offset=flow_transform.offset,
            wind_direction=settings['simulation']['wind_direction_in_deg'],
        )
        sim.vf.parameter.set_timestep_out(0)

    elif args.flow_solver == 'openlb':
        pressure = precursor_config['pressure_forcing']
        openlb_settings = flow['openlb'].copy()
        openlb_settings['acceleration'] = (np.array(openlb_settings['acceleration'])
                                         + [pressure['acceleration_x'], pressure['acceleration_y'], 0.0]).tolist()
        config = OpenLBConfig(
            origin=minimum.tolist(),
            shape=(np.rint((maximum - minimum) / dx_fine).astype(int) + [1, 0, 1]).tolist(),
            periodic=(False, True, False), dx=dx_fine, dt=coupling.dt_flow_in_s,
            density=turbine['density_in_kg_m3'], viscosity=flow['viscosity_in_m2_s'],
            reference_velocity=settings['simulation']['wind_speed_in_m_s'],
            velocity=(settings['simulation']['wind_speed_in_m_s'], 0.0, 0.0),
            smearing_width=flow['smearing_width_in_m'], t_end=time_stop, **openlb_settings,
        )
        (run_path / 'parameters.json').write_text(config.model_dump_json(indent=2))
        try:
            sim = OpenLBFlowSimulation(
                turbines, openlb_config=config, coupling=coupling,
                offset=flow_transform.offset, orientation=flow_transform.orientation,
                wind_direction=settings['simulation']['wind_direction_in_deg'],
            )
            sim.inflow = OpenLBPrecursorInflow(sim.openlb, manifest['velocity_netcdf'])
            sim.inflow(0.0, initialize=True)
            recorder = OpenLBProbeRecorder(
                sim.openlb, [probe.model_dump() for probe in probes], dx_fine, minimum, vf_path / 'probes')
            sim.add_step_handlers(recorder)
        except BaseException:
            turbines.close()
            raise

    else:
        initial = {key: value for key, value in precursor_config['initial_condition'].items() if key != 'type'}
        wall = precursor_config['boundary_conditions'][0]
        pressure = precursor_config['pressure_forcing']
        config = WaLBerlaConfig(
            dx=dx_fine, dt=coupling.dt_flow_in_s, density=turbine['density_in_kg_m3'],
            viscosity=flow['viscosity_in_m2_s'], reference_velocity=settings['simulation']['wind_speed_in_m_s'],
            smearing_width=flow['smearing_width_in_m'], t_end=time_stop,
            minimum=minimum.tolist(), maximum=maximum.tolist(), periodic=(False, True, False),
            cells_per_block=flow['walberla_cells_per_block'],
            grid_refinements=[WaLBerlaRefinement(
                level=region.level, minimum=(region.min_x, region.min_y, region.min_z),
                maximum=(region.max_x, region.max_y, region.max_z)) for region in refinements],
            initial_velocity=(settings['simulation']['wind_speed_in_m_s'], 0.0, 0.0),
            inflow_velocity=(settings['simulation']['wind_speed_in_m_s'], 0.0, 0.0),
            log_law=LogLawProfile(**initial),
            rough_wall=RoughWall(z0=wall['z0'], von_karman_constant=wall['von_karman_constant'],
                                 sampling_offset=wall['sampling_offset']),
            pressure_acceleration=(pressure['acceleration_x'], pressure['acceleration_y'], 0.0),
            sgs_model=precursor_config['sgs_params']['sgs_model'],
            sgs_constant=precursor_config['sgs_params']['sgs_constant'],
            quadric_limiter=flow['quadric_limiter'], gpu_index=flow['walberla_gpu_index'],
        )
        (run_path / 'parameters.json').write_text(json.dumps(asdict(config), indent=2))
        sim = WaLBerla_MPI_FlowSimulation(
            turbines, walberla_config=config, coupling=coupling, offset=flow_transform.offset,
            wind_direction=settings['simulation']['wind_direction_in_deg'],
        )
        sim.inflow = PrecursorInflow(sim.walberla, manifest['velocity_netcdf'])
        sim.inflow(0.0)
        recorder = WaLBerlaProbeRecorder(sim.walberla, [probe.model_dump() for probe in probes], dx_fine, vf_path / 'probes')
        sim.add_step_handlers(recorder)

#%% Record the exchanged velocities and fluid reactions
if not args.standalone:
    from helpers import CouplingDiagnostics

    diagnostics = CouplingDiagnostics(
        run_path / "coupling_diagnostics.npz",
        native_force_integral=sim.kynema.integrated_force if args.flow_solver == "kynema" else None,
    )
    # Record before turbine handlers advance to the next load/geometry state.
    sim.step_handlers.insert(0, ((0.0, settings["debug"]["coupling_sample_interval_in_s"]), diagnostics))

#%% Run and flush native blade-root time series
metadata = dict(solver=solver, solver_name=args.solver, blade_flexibility=args.blade_flexibility, flow_solver=args.flow_solver, turbine=args.turbine, standalone=args.standalone,
                time_stop_in_s=time_stop, operating_point=operation,
                precursor=manifest, replay_lead_in_s=0.,
                nominal_rotor_record_start_in_s=manifest['recording_start_in_s']
                - flow['rotor_center_in_m'][0] / manifest['advection_speed'],
                recommended_del_start_in_s=settings['simulation']['del_start_in_s'],
                flow_offset_in_m=flow_transform.offset.tolist(),
                root_moments=dict(sensor='mbdy momentvec bladeN 1 1 bladeN',
                                  components=['Mx flapwise', 'My edgewise', 'Mz torsional'], units='kNm'),
                status='running')
(run_path / 'run.json').write_text(json.dumps(metadata, indent=2))
(run_path / 'latest.json').write_text(json.dumps(dict(run_path=str(run_path)), indent=2))
started = perf_counter()
try:
    sim.run(time_stop, verbose=1)
finally:
    try:
        sim.close()
    finally:
        if not args.standalone:
            diagnostics.close()
    if not args.standalone and args.flow_solver in ('walberla', 'openlb'):
        recorder.close()

#%% Verify native HAWC2 output and retain a compact completion record
if args.turbine == 'wifi':
    from helpers import read_wifi_output

    output_file = turbine_path / 'coupled.h5'
    output = read_wifi_output(run_path)
    times = output['time_in_s']
    moments = output['root_elastic_moment']
    assert np.isfinite(moments).all(), 'Nonfinite WiFi elastic root reactions'
    assert np.isclose(times[-1], time_stop), times[-1]
    assert np.all(np.std(moments, axis=0) > 0), 'Constant WiFi elastic root reaction'
    metadata.update(status='completed', wall_time_in_s=perf_counter() - started,
                    final_time_in_s=float(times[-1]), samples=len(times), output_file=str(output_file),
                    root_moments=dict(sensor='root_elastic_moment', units='Nm',
                                      components=['flapwise', 'edgewise', 'torsional'],
                                      convention=output['geometry']['root_moment_convention']))
    (run_path / 'run.json').write_text(json.dumps(metadata, indent=2))
    print('Completed and verified:', run_path, flush=True)
else:
    output_file = next(turbine_path.glob('*_wt0.hdf5'))
    times, data, info = gtsdf.load(str(output_file))
    root_channels = [index for index, name in enumerate(info['attribute_names'])
                     if str(name).startswith(('Mx coo: blade', 'My coo: blade', 'Mz coo: blade'))]
    assert len(root_channels) == 9, info['attribute_names']
    assert np.isfinite(data).all(), 'Nonfinite HAWC2 output'
    assert np.isclose(times[-1], time_stop), times[-1]
    assert np.all(np.std(data[:, root_channels], axis=0) > 0), 'Constant blade-root channel'
    metadata.update(status='completed', wall_time_in_s=perf_counter() - started,
                    final_time_in_s=float(times[-1]), samples=len(times), output_file=str(output_file),
                    root_channels=[dict(index=index, name=str(info['attribute_names'][index]),
                                        unit=str(info['attribute_units'][index]),
                                        std=float(data[:, index].std())) for index in root_channels])
    (run_path / 'run.json').write_text(json.dumps(metadata, indent=2))
    print('Completed and verified:', run_path, flush=True)

storage.complete()
