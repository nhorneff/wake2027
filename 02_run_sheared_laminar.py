#%% Imports
"""Run: python3 wake2027/02_run_sheared_laminar.py --solver=VF-H2 --blade=flex.
Inputs: 02_inputs_sheared_laminar.yaml, or --inputs=/path/to/inputs.yaml.
Use --help for supported solver and blade names.
"""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib.machinery import ModuleSpec
from os.path import relpath
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from settings import blade_options, case_blades, case_solvers, solver_options

# H2Lib uses spawn. Treat this cell script like an interactive entry point so
# workers import their library target without executing the simulation again.
script_path = Path(__file__).resolve()
workspace = script_path.parents[1]
sys.modules["__main__"].__spec__ = ModuleSpec("__main__", loader=None)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--solver", required=True, choices=case_solvers["sheared_laminar"])
parser.add_argument("--blade", required=True, choices=blade_options)
parser.add_argument("--inputs", type=Path, default=script_path.with_name("02_inputs_sheared_laminar.yaml"))
parser.add_argument("--wifi-structure", choices=("mr86", "k45", "ritz6"), default="k45")
parser.add_argument("--raw", help="Override paths.raw; relative to the input YAML")
parser.add_argument("--dt_coupling_in_s", "--dt-coupling-in-s", type=float)
parser.add_argument("--n_flow_steps_per_coupling", "--n-flow-steps-per-coupling", type=int)
parser.add_argument("--n_turbine_steps_per_coupling", "--n-turbine-steps-per-coupling", type=int)
parser.add_argument("--time_stop_in_s", "--time-stop-in-s", type=float)
args = parser.parse_args()
if args.blade not in case_blades["sheared_laminar"][args.solver]:
    parser.error(args.solver + " supports --blade=" + ", ".join(case_blades["sheared_laminar"][args.solver]) + " for this case")
vars(args).update(solver_options[args.solver])
args.blade_flexibility = blade_options[args.blade]
if args.wifi_structure in ("mr86", "ritz6") and (args.turbine != "wifi" or args.blade != "flex"):
    parser.error(f"--wifi-structure {args.wifi_structure} requires a flexible WiFi case")
import yaml

if args.turbine == "wifi":
    wifi_inputs = yaml.safe_load(args.inputs.resolve().read_text())
    source_key = f"wifi_{args.wifi_structure}_source" if args.wifi_structure in ("mr86", "ritz6") else "wifi_source"
    wifi_source = (args.inputs.resolve().parent / wifi_inputs["paths"][source_key]).resolve()
    sys.path.insert(0, str(wifi_source / "src"))


if args.flow_solver == "openlb":
    from pyopenlb import SimulationConfig as OpenLBConfig
    from dynamiks.openlb import OpenLBFlowSimulation

if args.flow_solver == "walberla":
    from walberla_wind import SimulationConfig as WaLBerlaConfig, GridRefinement as WaLBerlaRefinement, PowerLawProfile
    from dynamiks.walberla import WaLBerla_MPI_FlowSimulation

if args.flow_solver == "kynema":
    from kynema_sgf import (
        GridRefinement as KynemaRefinement, PowerLawProfile as KynemaPowerLaw, SimulationConfig as KynemaConfig,
    )
    from dynamiks.kynema import Kynema_MPI_FlowSimulation

import cupy as cp
import numpy as np
from h2lib import H2Lib
from pyfluids import logger
from pyfluids.builder import (
    DomainSpec, ExternalFarmSpec, LBMParameters, OutputSpec,
    PowerLawIC, PowerLawVelocityBC, PressureBC, SimulationConfig, SlipBC,
)
from wetb.hawc2.mainbody import HAWC2BladeSpan, MainBody
from wetb.hawc2.htc_file import HTCFile
from wetb.hawc2.htc_extensions import HAWC2ModelLayout, HAWC2TurbineModel
from dynamiks.couplings.parameters import SerialCouplingParameters
from dynamiks.utils.geometry import XYZMapper
from dynamiks.virtualfluids.helpers import ActuatorFarmArgs
from dynamiks.virtualfluids.virtualfluids_flow_simulation import VirtualFluids_MPI_FlowSimulation
from dynamiks.wind_turbines.hawc2_standalone import HAWC2Standalone, HAWC2StandaloneFlowSimulation
from dynamiks.wind_turbines.hawc2_windturbine import ALCoupling, HAWC2WindTurbines

sys.path[:0] = [str(workspace), str(workspace / "reference_repos/eddyson/src")]
from eddyson.io.json import write_json
from eddyson.performance.cpu import cpu_energy_meter
from eddyson.performance.gpu import gpu_energy_meter
from eddyson.performance.metrics import compute_metrics
from eddyson.performance.timer import timer
from helpers import (
    RunStorage, apply_terminal_overrides, flow_grid, log_terminal_overrides, openlb_refinement_boxes,
)


#%% Terminal selection and shared inputs
inputs_file = args.inputs.resolve()
settings = yaml.safe_load(inputs_file.read_text())
terminal_overrides = apply_terminal_overrides(settings, args)
settings["turbine"]["blade_flexibility"] = args.blade_flexibility
paths = {name: (inputs_file.parent / value).resolve() for name, value in settings["paths"].items()}
coupling = SerialCouplingParameters(**settings["coupling"])
flow = settings["flow"]
uses_gpu = not args.standalone and (args.flow_solver != "openlb" or
                                    flow["openlb"]["backend"] == "gpu" or args.turbine == "wifi")
turbine = settings["turbine"]
blade_flexibility = turbine["blade_flexibility"]
run_key = args.turbine + ("_standalone" if args.standalone else "") + "_" + blade_flexibility
if args.wifi_structure in ("mr86", "ritz6"):
    run_key += f"_{args.wifi_structure}"
if not args.standalone and args.flow_solver != "virtualfluids":
    run_key = args.flow_solver + "_" + run_key
time_stop = settings["simulation"]["time_stop_in_s"]
reference_cases = yaml.safe_load(paths["reference"].read_text())["cases"]
reference_case = next(case for case in reference_cases
                      if case["configuration"]["wind_speed"] == settings["simulation"]["wind_speed_in_m_s"])
operation = reference_case["configuration"]

#%% Prescribed power law
wind_speed = settings["simulation"]["wind_speed_in_m_s"]
hub_height = flow["power_law"]["reference_height_in_m"]
shear_exponent = flow["power_law"]["alpha"]

#%% Run directories and provenance
run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S_%fz")
storage = RunStorage(paths["raw"] / run_key, script_path, args.flow_solver or "standalone", run_id)
run_path = storage.raw_path
coupled_path = run_path / "turbine"
coupled_path.mkdir(parents=True, exist_ok=True)
(run_path / "inputs.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
shutil.copyfile(inputs_file, run_path / "inputs_source.yaml")
log_terminal_overrides(storage, terminal_overrides)
shutil.copyfile(script_path, run_path / script_path.name)
shutil.copyfile(script_path.with_name("settings.py"), run_path / "settings.py")
shutil.copyfile(paths["reference"], run_path / "reference.yaml")
if not args.standalone and args.flow_solver == "virtualfluids":
    paths["vf_scratch"].mkdir(parents=True, exist_ok=True)
    vf_directory = TemporaryDirectory(prefix=args.turbine + "_", dir=paths["vf_scratch"])
    vf_path = Path(vf_directory.name)
    logger.Logger.change_log_path(str(vf_path) + "/")
    logger.Logger.initialize_logger()
clock = timer()

#%% Turbine providers and geometry (setup is outside the measurement interval)
with clock.time("initialization"):
    if args.turbine == "wifi":
        from helpers import setup_wifi_flex

        epsilon = flow["smearing_width_per_dx_fine"] * flow["reference_diameter_in_m"] / flow["nodes_per_diameter"]
        turbines, diameter, local_rotor, local_sections = setup_wifi_flex(
            paths, turbine, operation, coupling, coupled_path, epsilon, structure=args.wifi_structure)
        native_model = {"mr86": "wiFI MR86", "k45": "wiFI FlexRotor", "ritz6": "wiFI Ritz6"}[args.wifi_structure]
    else:
        model_path = paths["hawc2_model"]
        turbine_model = HAWC2TurbineModel(
            model_path=model_path,
            case_name="sheared_hawc2",
            time_stop=time_stop,
            time_step=coupling.dt_turbine_in_s,
            wind_speed=wind_speed,
            density=turbine["density_in_kg_m3"],
            omega_rpm=operation["rotor_speed"],
            pitch_in_deg=operation["pitch"],
            tilt_in_deg=turbine["tilt_in_deg"],
            yaw_in_deg=turbine["yaw_in_deg"],
            cone_in_deg=turbine["cone_in_deg"],
            gravity_in_m_s2=turbine["gravity_in_m_s2"],
            aerodynamic_sections_per_blade=turbine["aerodynamic_sections_per_blade"],
            output_filename=coupled_path / "coupled",
            radial_output_filename=coupled_path / "coupled_radial",
            logfile=coupled_path / "coupled.log",
            **{**turbine["hawc2"], "rigid": blade_flexibility == "stiff"},
        )
        htc = HTCFile.from_master(turbine_model, HAWC2ModelLayout.iea_22mw)
        htc.simulation.solvertype = turbine["hawc2_solver_type"]
        htc.simulation.solvertype.comments = "(all-sparse Newmark)"
        for body in htc.new_htc_structure:
            if body.name_ == "main_body":
                body.rigid = int(body.name[0] not in turbine["blade_bodies"] or blade_flexibility == "stiff")
        blade_body = turbine["hawc2_deflection_body"]
        for span in HAWC2BladeSpan(body=blade_body).positions(htc):
            htc.output.add_sensor("mbdy", "statevec_new",
                                  [blade_body, "c2def", blade_body, "elastic", span, 1, 0, 0])
        # Aero sensors use blade arc length, not distance from the rotor centre.
        blade = MainBody(htc, blade_body)
        blade_span = blade.span_positions
        radius = flow["reference_diameter_in_m"] / 2
        root_radius = radius - blade.c2def[-1, 2]
        selected_z = settings["post"]["section_radius_fraction"] * radius - root_radius
        selected_span = float(np.interp(selected_z, blade.c2def[:, 2], blade_span))
        htc.output.add_sensor("aero", "azimuth", [1])
        htc.output.add_sensor("aero", "alfa", [1, selected_span], comment="$name(alpha_section) $unit(deg)")
        htc.output.add_sensor("aero", "secforce", [1, 2, selected_span, 4])
        htc.output.add_sensor("aero", "secforce", [1, 1, selected_span, 4])
        htc.output.add_sensor("mbdy", "statevec_new",
                              [blade_body, "c2def", blade_body, "elastic", selected_span, 1, 0, 0])
        additional_spans = np.asarray(settings["post"]["additional_blade_span_fractions"]) * blade_span[-1]
        for fraction, span in zip(settings["post"]["additional_blade_span_fractions"], additional_spans):
            htc.output.add_sensor("aero", "alfa", [1, float(span)],
                                  comment=f"$name(alpha_span{round(100 * fraction)}) $unit(deg)")
            htc.output.add_sensor("aero", "secforce", [1, 2, float(span), 4])
            htc.output.add_sensor("aero", "secforce", [1, 1, float(span), 4])
            htc.output.add_sensor("mbdy", "statevec_new",
                                  [blade_body, "c2def", blade_body, "elastic", float(span), 1, 0, 0])
        turbine_transform = XYZMapper(orientation=np.asarray(turbine["h2_orientation"]),
                                      offset=turbine["origin_in_m"])
        geometry_htc = htc.copy()
        for name in list(geometry_htc.contents):
            if name.startswith("output"):
                geometry_htc[name].delete()
        geometry_htc.simulation.logfile = relpath(coupled_path / "geometry.log", model_path)
        geometry_htc.save(str(run_path / "geometry.htc"))
        with H2Lib(suppress_output=True) as h2:
            h2.init(str(run_path / "geometry.htc"), str(model_path))
            diameter = float(np.atleast_1d(h2.get_diameter())[0])
            native_rotor_xyz = h2.get_rotor_position()
        native_rotor = turbine_transform.xyz2enh(np.asarray(native_rotor_xyz)) + np.asarray(turbine["origin_in_m"])
        # Align the model's physical hub with the power-law reference height.
        height_shift = hub_height - native_rotor[2]
        htc.new_htc_structure.orientation.base.inipos[2] -= float(height_shift)
        native_rotor[2] = hub_height
        htc.wind.center_pos0 = [float(native_rotor_xyz[0]), float(native_rotor_xyz[1]), -hub_height]
        write_json(run_path / "geometry.json", dict(
            blade_span_in_m=blade_span, radial_position_in_m=blade.c2def[:, 2] + root_radius,
            rotor_radius_in_m=radius, section_span_in_m=selected_span,
            section_radius_fraction=settings["post"]["section_radius_fraction"],
            native_hub_height_in_m=float(native_rotor[2]),
            structural_height_shift_in_m=float(height_shift),
            additional_sections=[dict(blade_span_fraction=fraction, span_in_m=float(span),
                                      nominal_radius_fraction=float((np.interp(span, blade_span, blade.c2def[:, 2]) + root_radius) / radius))
                                 for fraction, span in zip(settings["post"]["additional_blade_span_fractions"], additional_spans)],
        ))
        if args.standalone:
            hawc2_coupling = HAWC2Standalone(**settings["standalone"])
            htc = hawc2_coupling.configure_htc(htc, wind_speed, coupled_path)
            htc.wind.shear_format = [3, shear_exponent]
        else:
            epsilon = flow["smearing_width_per_dx_fine"] * flow["reference_diameter_in_m"] / flow["nodes_per_diameter"]
            hawc2_coupling = ALCoupling(epsilon_smearing=epsilon, general_variable_uvw=[1, 2, 3])
        htc.save(str(run_path / "turbine.htc"))
        turbines = HAWC2WindTurbines(
            preserve_output_paths=True,
            x=[turbine["origin_in_m"][0]], y=[turbine["origin_in_m"][1]], z=[turbine["origin_in_m"][2]],
            htc_lst=[htc], types=0,
            case_name="../" + relpath(coupled_path, model_path), suppress_output=True,
            coupling=hawc2_coupling,
            orientation=turbine_transform.orientation,
        )
        if args.standalone:
            diameter = float(np.atleast_1d(turbines.diameter())[0])
        local_rotor = turbine_transform.xyz2enh(
            np.moveaxis(turbines.h2.get_rotor_position(), -1, 0)
        ) + turbines.positions_east_north
        local_sections = turbine_transform.xyz2enh(
            np.moveaxis(turbines.h2.get_aerosections_position(), -1, 0)
        ) + turbines.positions_east_north[:, :, None, None]
        print(f"Physical hub height: {local_rotor[2, 0]:.6f} m; power-law reference: {hub_height:.6f} m", flush=True)
        native_model = "HAWC2 " + ("standalone BEM " if args.standalone else "") + blade_flexibility

#%% Initialize the standalone clock or the coupled flow solver
if args.standalone:
    with clock.time("initialization"):
        sim = HAWC2StandaloneFlowSimulation(
            turbines, velocity=wind_speed, dt=coupling.dt_coupling_in_s,
            time_stop=time_stop, wind_direction=settings["simulation"]["wind_direction_in_deg"],
        )
else:
    #%% Position the rotor in the common flow domain
    grid_diameter = flow["reference_diameter_in_m"]
    rotation = np.asarray(turbine["flow_orientation"])
    rotor_center = np.asarray(flow["rotor_center_in_D"]) * grid_diameter
    rotor_center[2] = hub_height
    flow_transform = XYZMapper(
        orientation=rotation,
        offset=tuple(local_rotor[:, 0] - rotation @ rotor_center),
    )
    rotor = flow_transform.enh2xyz(local_rotor)
    sections = flow_transform.enu2xyz(local_sections - local_rotor[:, :, None, None])

    #%% Grid, laminar shear and actuator-line coupling
    dx_fine, dx_coarse, minimum, maximum, refinement_regions = flow_grid(flow, rotor[:, 0])
    finest_level = len(refinement_regions)
    if args.flow_solver == "virtualfluids":
        profile = PowerLawIC(reference_speed=wind_speed, reference_height=hub_height, exponent=shear_exponent)
        config = SimulationConfig(
            lbm_params=LBMParameters(
                dx=dx_coarse, dt=coupling.dt_flow_in_s, time_step_level=finest_level,
                reference_velocity=wind_speed, density=turbine["density_in_kg_m3"],
                viscosity=flow["viscosity_in_m2_s"],
                quadric_limiter_p=flow["quadric_limiter"], quadric_limiter_d=flow["quadric_limiter"],
                quadric_limiter_m=flow["quadric_limiter"],
            ),
            domain=DomainSpec(
                min_x=minimum[0], min_y=minimum[1], min_z=minimum[2],
                max_x=maximum[0], max_y=maximum[1], max_z=maximum[2],
                periodic_x=flow["periodic_x"], periodic_y=flow["periodic_y"], periodic_z=flow["periodic_z"],
            ),
            grid_refinements=refinement_regions, t_end=time_stop,
            initial_condition=profile,
            boundary_conditions=[
                PowerLawVelocityBC(side="MX", profile=profile),
                PressureBC(side="PX"),
                SlipBC(side="MZ", normal_x=0.0, normal_y=0.0, normal_z=1.0),
                SlipBC(side="PZ", normal_x=0.0, normal_y=0.0, normal_z=1.0),
            ],
            wind_farm=ExternalFarmSpec(
                coupling_package="dynamiks.virtualfluids.helpers",
                package_params=ActuatorFarmArgs(
                    diameter=diameter, rotor=rotor.tolist(), sections=sections.tolist(),
                    smearing_width=epsilon, level=finest_level,
                ),
            ),
            output=OutputSpec(prefix="sheared_" + args.turbine, output_path=vf_path, probes=[], domain=None),
        )

        #%% Initialize VirtualFluids before measuring stepping
        try:
            with clock.time("initialization"):
                sim = VirtualFluids_MPI_FlowSimulation(
                    turbines, vf_config=config, coupling=coupling,
                    offset=flow_transform.offset, orientation=flow_transform.orientation,
                    wind_direction=settings["simulation"]["wind_direction_in_deg"],
                )
                sim.vf.parameter.set_timestep_out(0)
                cp.cuda.runtime.deviceSynchronize()
        except BaseException:
            turbines.close()
            raise

    elif args.flow_solver == "openlb":
        config = OpenLBConfig(
            origin=minimum.tolist(),
            shape=(np.rint((maximum - minimum) / dx_coarse).astype(int)
                   + np.logical_not([flow["periodic_x"], flow["periodic_y"], flow["periodic_z"]])).tolist(),
            periodic=[flow["periodic_x"], flow["periodic_y"], flow["periodic_z"]],
            dx=dx_coarse, dt=coupling.dt_flow_in_s, density=turbine["density_in_kg_m3"],
            grid_refinements=openlb_refinement_boxes(
                refinement_regions, minimum, dx_coarse,
                slip_bottom=flow["openlb"].get("slip_bottom") and not flow["periodic_z"],
            ),
            viscosity=flow["viscosity_in_m2_s"], reference_velocity=wind_speed,
            velocity=(wind_speed, 0.0, 0.0), smearing_width=epsilon, t_end=time_stop,
            **flow["openlb"],
        )
        (run_path / "parameters.json").write_text(config.model_dump_json(indent=2))
        try:
            with clock.time("initialization"):
                sim = OpenLBFlowSimulation(
                    turbines, openlb_config=config, coupling=coupling,
                    offset=flow_transform.offset, orientation=flow_transform.orientation,
                    wind_direction=settings["simulation"]["wind_direction_in_deg"],
                )
                points = sim.openlb.inflow_points()
                velocity = np.zeros_like(points)
                velocity[:, 0] = wind_speed * (np.maximum(points[:, 2], 0.0) / hub_height)**shear_exponent
                sim.openlb.set_inflow(velocity, initialize=True)
        except BaseException:
            turbines.close()
            raise

    elif args.flow_solver == "walberla":
        config = WaLBerlaConfig(
            dx=dx_fine, dt=coupling.dt_flow_in_s, density=turbine["density_in_kg_m3"],
            viscosity=flow["viscosity_in_m2_s"], reference_velocity=wind_speed,
            smearing_width=epsilon, t_end=time_stop,
            minimum=minimum.tolist(), maximum=maximum.tolist(),
            periodic=[flow["periodic_x"], flow["periodic_y"], flow["periodic_z"]],
            cells_per_block=flow["walberla_cells_per_block"],
            grid_refinements=[WaLBerlaRefinement(
                level=region.level, minimum=(region.min_x, region.min_y, region.min_z),
                maximum=(region.max_x, region.max_y, region.max_z),
            ) for region in refinement_regions],
            initial_velocity=(wind_speed, 0.0, 0.0), inflow_velocity=(wind_speed, 0.0, 0.0),
            power_law=PowerLawProfile(reference_speed=wind_speed, reference_height=hub_height, exponent=shear_exponent),
            sgs_model="none", sgs_constant=flow["walberla_sgs_constant"],
            quadric_limiter=flow["quadric_limiter"], gpu_index=settings["performance"]["gpu_index"],
        )
        try:
            with clock.time("initialization"):
                sim = WaLBerla_MPI_FlowSimulation(
                    turbines, walberla_config=config, coupling=coupling,
                    offset=flow_transform.offset, orientation=flow_transform.orientation,
                    wind_direction=settings["simulation"]["wind_direction_in_deg"],
                )
        except BaseException:
            turbines.close()
            raise

    else:
        config = KynemaConfig(
            dx=dx_fine, dt=coupling.dt_flow_in_s, density=turbine["density_in_kg_m3"],
            viscosity=flow["viscosity_in_m2_s"], reference_velocity=wind_speed,
            smearing_width=epsilon, t_end=time_stop,
            minimum=minimum.tolist(), maximum=maximum.tolist(),
            periodic=[flow["periodic_x"], flow["periodic_y"], flow["periodic_z"]],
            grid_refinements=[KynemaRefinement(
                level=region.level, minimum=(region.min_x, region.min_y, region.min_z),
                maximum=(region.max_x, region.max_y, region.max_z),
            ) for region in refinement_regions],
            initial_velocity=(wind_speed, 0.0, 0.0), inflow_velocity=(wind_speed, 0.0, 0.0),
            power_law=KynemaPowerLaw(reference_height=hub_height, exponent=shear_exponent),
            output_path=run_path / "kynema",
            gpu_index=settings["performance"]["gpu_index"],
            **flow["kynema"],
        )
        try:
            with clock.time("initialization"):
                sim = Kynema_MPI_FlowSimulation(
                    turbines, kynema_config=config, coupling=coupling,
                    offset=flow_transform.offset, orientation=flow_transform.orientation,
                    wind_direction=settings["simulation"]["wind_direction_in_deg"],
                )
        except BaseException:
            turbines.close()
            raise

#%% Record the exchanged velocities and fluid reactions
if not args.standalone:
    from helpers import CouplingDiagnostics

    diagnostics = CouplingDiagnostics(
        run_path / "coupling_diagnostics.npz",
        native_force_integral=sim.kynema.integrated_force if args.flow_solver == "kynema" else None,
    )
    # Record before turbine handlers advance to the next load/geometry state.
    sim.step_handlers.insert(0, ((0.0, settings["debug"]["coupling_sample_interval_in_s"]), diagnostics))

#%% Record hardware context and step the simulation
hardware_info = dict(hardware_type="cpu")
if uses_gpu:
    hardware = subprocess.check_output([
        "nvidia-smi", "-i", str(settings["performance"]["gpu_index"]),
        "--query-gpu=name,uuid,driver_version", "--format=csv,noheader",
    ], text=True).strip()
    gpu_processes = subprocess.check_output([
        "nvidia-smi", "-i", str(settings["performance"]["gpu_index"]),
        "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader",
    ], text=True).strip()
    hardware_info = dict(hardware_type="cpu + gpu", gpu=hardware, compute_processes_at_start=gpu_processes)
measurement = settings["performance"]
cpu_meter = cpu_energy_meter(
    sample_interval_s=measurement["sample_interval_in_s"],
    allow_sudo_fallback=measurement["allow_sudo_rapl_read"], output_path=run_path / "power_cpu.csv",
)
gpu_meter = None if not uses_gpu else gpu_energy_meter(
    gpu_index=measurement["gpu_index"], sample_interval_s=measurement["sample_interval_in_s"],
    output_path=run_path / "power_gpu.csv",
)
steps = round(sim.time_stop / coupling.dt_coupling_in_s)
print(f"{native_model}: {steps} exchanges; raw output: {run_path}", flush=True)
try:
    with cpu_meter, (gpu_meter if uses_gpu else nullcontext()):
        with clock.time("stepping"):
            sim.run(sim.time_stop, verbose=1)
            if uses_gpu:
                cp.cuda.runtime.deviceSynchronize()
finally:
    # Native output flushing and solver destruction are outside both meters.
    try:
        sim.close()
    finally:
        if not args.standalone:
            diagnostics.close()

#%% Retain flow logs and discard the temporary initialization grid
if not args.standalone and args.flow_solver == "virtualfluids":
    shutil.copytree(vf_path, run_path / "virtualfluids",
                    ignore=shutil.ignore_patterns("*.vtu", "*.pvtu", "*.pvd"))
    vf_directory.cleanup()

#%% Save measured time and energy, then publish the completed run pointer
clock.write(run_path / "timings.json")
gpu_energy = gpu_meter.energy_kwh if uses_gpu else 0.0
performance = dict(
    t2s_in_s=clock.samples["stepping"][0],
    simulated_time_in_s=sim.time_stop,
    number_of_iterations=steps,
    e2s_in_kwh=cpu_meter.energy_kwh + gpu_energy,
    cpu_energy_in_kwh=cpu_meter.energy_kwh,
    gpu_energy_in_kwh=gpu_energy,
    initialization_in_s=sum(clock.samples["initialization"]),
    timing_scope=("DYNAMIKS step loop" + (" and final GPU synchronization" if uses_gpu else "")
                  + "; excludes initialization and finalization."),
    energy_scope=("CPU packages (RAPL)" + (" + GPU board (sampled power)" if uses_gpu else "")
                  + ", including idle and other processes; meters bracket the timed loop."),
)
result = dict(
    run_id=run_id, solver_name=args.solver, turbine=args.turbine, flow_solver=args.flow_solver, standalone=args.standalone, blade_flexibility=blade_flexibility, native_model=native_model,
    run_path=str(run_path), inputs=settings, operating_point=operation,
    shear=dict(reference_velocity_in_m_s=wind_speed, reference_height_in_m=hub_height,
               alpha=shear_exponent),
    geometry=(dict(diameter_in_m=diameter) if args.standalone else dict(diameter_in_m=diameter, grid_reference_diameter_in_m=grid_diameter, dx_fine_in_m=dx_fine, smearing_width_in_m=epsilon)),
    hardware=hardware_info,
    performance=performance,
)
result["metrics"] = compute_metrics(result)
write_json(run_path / "performance.json", result)
write_json(paths["raw"] / run_key / "latest.json", dict(run_path=str(run_path)))
print(f"T2S = {performance['t2s_in_s']:.3f} s; E2S = {result['metrics']['e2s_wh']:.4f} Wh")

storage.complete()
