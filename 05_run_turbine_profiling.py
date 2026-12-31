#%% Imports
"""Run: python3 wake2027/05_turbine_profiling.py [--iterations=1000].
Inputs: inputs_turbine_profiling.yaml, referencing 01_inputs_uniform.yaml;
select another profiling YAML with --inputs=/path/to/inputs.yaml.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from importlib.machinery import ModuleSpec
from os.path import relpath
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

script_path = Path(__file__).resolve()
sys.modules["__main__"].__spec__ = ModuleSpec("__main__", loader=None)
workspace = script_path.parents[1]
sys.path[:0] = [str(workspace), str(workspace / "reference_repos/eddyson/src")]

import yaml

#%% Profiling inputs and operating point
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inputs", type=Path, default=script_path.with_name("05_inputs.yaml"))
parser.add_argument("--iterations", type=int, help="Override the number of measured kernel calls")
parser.add_argument("--model", help=argparse.SUPPRESS)
parser.add_argument("--run-path", type=Path, help=argparse.SUPPRESS)
args = parser.parse_args()
inputs_file = args.inputs.resolve()
profile = yaml.safe_load(inputs_file.read_text())
if args.iterations is not None:
    profile["simulation"]["iterations"] = args.iterations
base_file = (inputs_file.parent / profile["base_inputs"]).resolve()
settings = yaml.safe_load(base_file.read_text())
paths = {name: (base_file.parent / value).resolve() for name, value in settings["paths"].items()}
if args.model is not None and args.model.startswith("wifi"):
    structure = profile["models"][args.model]["structure"]
    source_key = "wifi_source" if args.model == "wifi" else f"wifi_{structure}_source"
    sys.path.insert(0, str(paths[source_key] / "src"))

import cupy as cp
import numpy as np
from openfast_toolbox.io.fast_input_file import FASTInputFile
from wetb.hawc2.htc_file import HTCFile
from wetb.hawc2.htc_extensions import HAWC2ModelLayout, HAWC2TurbineModel

from dynamiks.couplings.parameters import SerialCouplingParameters
from dynamiks.flow_simulation import DummyFlowSimulation
from dynamiks.sites._site import UniformSite
from dynamiks.wind_turbines.hawc2_windturbine import ALCoupling, HAWC2WindTurbines
from dynamiks.wind_turbines.openfast_model import OpenFASTTurbineModel
from dynamiks.wind_turbines.openfast_windturbine import OpenFASTWindTurbines
from eddyson.io.json import read_json, write_json
from eddyson.performance.cpu import cpu_energy_meter
from eddyson.performance.gpu import gpu_energy_meter
from eddyson.performance.metrics import compute_metrics
from wake2027.utils.helpers import RunStorage, setup_wifi_flex
from tqdm.auto import tqdm

raw_path = (inputs_file.parent / profile["raw_path"]).resolve()
reference_cases = yaml.safe_load(paths["reference"].read_text())["cases"]
operation = next(case["configuration"] for case in reference_cases
                 if case["configuration"]["wind_speed"] == settings["simulation"]["wind_speed_in_m_s"])
turbine = settings["turbine"]
flow = settings["flow"]
epsilon = flow["smearing_width_per_dx_fine"] * flow["reference_diameter_in_m"] / flow["nodes_per_diameter"]
iterations = profile["simulation"]["iterations"]
warmup_time = profile["simulation"]["warmup_in_s"]
# Only the parent owns storage replacement and completion. Workers write one model result.
if args.model is None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S_%fz")
    storage = RunStorage(raw_path, script_path, "standalone", run_id)
    run_path = storage.raw_path
    shutil.copyfile(script_path, run_path / script_path.name)
    shutil.copyfile(base_file, run_path / "inputs_uniform.yaml")
    shutil.copyfile(inputs_file, run_path / "inputs_turbine_profiling.yaml")
    shutil.copyfile(paths["reference"], run_path / "reference.yaml")
else:
    run_path = args.run_path
    run_id = read_json(run_path / "raw_info.json")["run_id"]
hardware = dict(
    cpu=platform.processor(), platform=platform.platform(),
    gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True).strip(),
    gpu_processes_at_start=subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], text=True).strip(),
)
results = dict(run_id=run_id, run_path=str(run_path), inputs=profile, base_inputs=settings,
               operating_point=operation, hardware=hardware, models={})

#%% Each WiFi variant needs its own process: the worktrees share the wiFI module name.
if args.model is None:
    for model_name in profile["models"]:
        subprocess.run([
            sys.executable, str(script_path), "--inputs", str(inputs_file),
            "--iterations", str(iterations), "--model", model_name, "--run-path", str(run_path),
        ], check=True)
        results["models"][model_name] = read_json(run_path / model_name / "profiling.json")
        write_json(run_path / "profiling.json", results)
    reference = results["models"][profile["reference_model"]]["kernel_wall_seconds_per_simulated_second"]
    for result in results["models"].values():
        result["relative_kernel_cost"] = result["kernel_wall_seconds_per_simulated_second"] / reference
        result["relative_kernel_cost_std"] = result["std_kernel_wall_seconds_per_simulated_second"] / reference
    write_json(run_path / "profiling.json", results)
    write_json(raw_path / "latest.json", dict(run_path=str(run_path)))
    storage.complete()
    print(f"Completed profiling: {run_path}")
    raise SystemExit

#%% Flexible turbine providers, from established solvers to the modal model
for model_name, model_inputs in ((args.model, profile["models"][args.model]),):
    coupling = SerialCouplingParameters(**model_inputs["coupling"])
    warmup_steps = round(warmup_time / coupling.dt_coupling_in_s)
    measured_time = iterations * coupling.dt_coupling_in_s
    time_stop = round((warmup_steps + iterations) * coupling.dt_coupling_in_s, 12)
    coupled_path = run_path / model_name / "turbine"
    coupled_path.mkdir(parents=True)
    initialization_start = perf_counter()

    if model_name == "hawc2":
        model_path = paths["hawc2_model"]
        turbine_model = HAWC2TurbineModel(
            model_path=model_path, case_name="profiling_hawc2", time_stop=time_stop,
            time_step=coupling.dt_turbine_in_s, wind_speed=operation["wind_speed"],
            density=turbine["density_in_kg_m3"], omega_rpm=operation["rotor_speed"],
            pitch_in_deg=operation["pitch"], tilt_in_deg=turbine["tilt_in_deg"],
            yaw_in_deg=turbine["yaw_in_deg"], cone_in_deg=turbine["cone_in_deg"],
            gravity_in_m_s2=turbine["gravity_in_m_s2"], rigid=False,
            aerodynamic_sections_per_blade=turbine["aerodynamic_sections_per_blade"],
            output_filename=coupled_path / "coupled", logfile=coupled_path / "coupled.log",
            **turbine["hawc2"],
        )
        htc = HTCFile.from_master(turbine_model, HAWC2ModelLayout.iea_22mw)
        htc.simulation.solvertype = turbine["hawc2_solver_type"]
        for body in htc.new_htc_structure:
            if body.name_ == "main_body":
                body.rigid = int(body.name[0] not in turbine["blade_bodies"])
        for name in list(htc.contents):
            if name.startswith("output_at_time"):
                htc[name].delete()
        htc.output.time = [time_stop - coupling.dt_turbine_in_s, time_stop]
        htc.save(str(coupled_path.parent / "turbine.htc"))
        turbines = HAWC2WindTurbines(
            preserve_output_paths=True, htc_lst=[htc], types=0,
            x=[turbine["origin_in_m"][0]], y=[turbine["origin_in_m"][1]], z=[turbine["origin_in_m"][2]],
            case_name="../" + relpath(coupled_path, model_path), suppress_output=True,
            coupling=ALCoupling(epsilon_smearing=epsilon, general_variable_uvw=[1, 2, 3]),
            orientation=np.asarray(turbine["h2_orientation"]),
        )
        native_dt = coupling.dt_turbine_in_s
        structural_dt = native_dt
        native_model = "HAWC2 flexible blades"
    elif model_name == "openfast":
        native_settings = turbine["openfast"].copy()
        substeps = native_settings.pop("substeps_per_turbine_step")
        native_dt = coupling.dt_turbine_in_s / substeps
        structural_dt = native_dt
        turbine_model = OpenFASTTurbineModel(
            model_path=paths["openfast_model"], case_name="coupled", time_stop=time_stop,
            time_step=native_dt, wind_speed=operation["wind_speed"],
            density=turbine["density_in_kg_m3"], omega_rpm=operation["rotor_speed"],
            pitch_in_deg=operation["pitch"], tilt_in_deg=turbine["tilt_in_deg"],
            yaw_in_deg=turbine["yaw_in_deg"], cone_in_deg=turbine["cone_in_deg"],
            gravity_in_m_s2=turbine["gravity_in_m_s2"], rigid=False,
            aerodynamic_sections_per_blade=turbine["aerodynamic_sections_per_blade"],
            **native_settings,
        )
        input_file = turbine_model.write(coupled_path / "model", external_inflow=True)
        deck = FASTInputFile(input_file)
        deck["TStart"] = time_stop
        deck["DT_Out"] = coupling.dt_coupling_in_s
        deck.write(input_file)
        turbines = OpenFASTWindTurbines(
            paths["openfast_library"], [turbine_model], [input_file],
            x=[turbine["origin_in_m"][0]], y=[turbine["origin_in_m"][1]], z=[turbine["origin_in_m"][2]],
            orientation=np.asarray(turbine["openfast_orientation"]),
        )
        native_model = "OpenFAST BeamDyn flexible blades"
    elif model_name.startswith("wifi"):
        structure = model_inputs["structure"]
        turbine = deepcopy(turbine)
        if model_name == "wifi_k45":
            turbine["wifi"]["flex_rotor"].update(turbine["wifi"]["k45_comparison"])
        turbines, diameter, local_rotor, local_sections = setup_wifi_flex(
            paths, turbine, operation, coupling, coupled_path, epsilon, structure=structure)
        log_config = turbines.simulation.logger.config
        log_config.start_time_instantaneous = time_stop
        log_config.sample_start_time_statistics = time_stop
        log_config.log_start_time_statistics = time_stop
        native_dt = coupling.dt_turbine_in_s
        maximum_dt = turbine["wifi"]["ritz6" if structure == "ritz6" else "flex_rotor"]["maximum_structural_timestep"]
        structural_dt = native_dt / int(np.ceil(native_dt / maximum_dt))
        native_model = "wiFI " + {"mr86": "MR86", "k45": "K45", "ritz6": "RITZ6"}[structure]

    #%% Dummy clock and prescribed section velocities; no induction from a flow solver
    site = UniformSite(ws=operation["wind_speed"], ti=0,
                       wd=settings["simulation"]["wind_direction_in_deg"])
    sim = DummyFlowSimulation(site, turbines, dt=coupling.dt_coupling_in_s, time_stop=time_stop)
    blades, sections = turbines.get_aerosection_dimensions()
    velocity = np.array([np.cos(np.deg2rad(270 - site.wind_direction)),
                         np.sin(np.deg2rad(270 - site.wind_direction)), 0.0]) * operation["wind_speed"]
    hub_velocities = np.broadcast_to(velocity[:, None], (3, turbines.N)).copy()
    section_velocities = np.broadcast_to(velocity[:, None, None, None],
                                         (3, turbines.N, blades, sections)).copy()
    sim.tuvw = (0.0, hub_velocities, section_velocities)
    # Exclude DYNAMIKS sensor logging from the profiling loop.
    sim.step_handlers = [turbines.step]
    cp.cuda.runtime.deviceSynchronize()
    initialization_time = perf_counter() - initialization_start
    durations = []
    print(f"{native_model}: warmup {warmup_steps} calls, profile {iterations} calls ({measured_time:g} s)", flush=True)
    try:
        sim.run(round(warmup_steps * sim.dt, 12))
        cp.cuda.runtime.deviceSynchronize()
        measurement = profile["performance"]
        cpu_meter = cpu_energy_meter(
            sample_interval_s=measurement["sample_interval_in_s"],
            allow_sudo_fallback=measurement["allow_sudo_rapl_read"],
            output_path=coupled_path.parent / "power_cpu.csv",
        )
        gpu_meter = None if not model_name.startswith("wifi") else gpu_energy_meter(
            gpu_index=measurement["gpu_index"], sample_interval_s=measurement["sample_interval_in_s"],
            output_path=coupled_path.parent / "power_gpu.csv",
        )
        with cpu_meter, (nullcontext() if gpu_meter is None else gpu_meter):
            progress = tqdm(range(iterations), desc=model_name)
            stepping_start = perf_counter()
            # Synchronize wiFI per exchange so device work is included in wall time.
            for _ in progress:
                sim.time = np.round(sim.time + sim.dt, 6)
                sim.tuvw = (sim.time, hub_velocities, section_velocities)
                start = perf_counter()
                turbines.step(sim)
                if model_name.startswith("wifi"):
                    cp.cuda.runtime.deviceSynchronize()
                durations.append(perf_counter() - start)
            stepping_time = perf_counter() - stepping_start
        final_power = turbines.power()
        final_forces = turbines.get_aerosection_forces()
    finally:
        sim.close()

    #%% Save absolute costs and timestep metadata before normalizing across models
    total = sum(durations)
    result = dict(
        native_model=native_model, blade_flexibility="flexible", flow_solver="dummy",
        initialization_in_s=initialization_time, warmup_in_s=warmup_steps * sim.dt,
        simulated_time_in_s=measured_time, final_time_in_s=sim.time,
        turbine_final_time_in_s=float(turbines.time),
        coupling=deepcopy(model_inputs["coupling"]), native_dt_in_s=native_dt,
        structural_dt_in_s=structural_dt, number_of_exchanges=len(durations),
        kernel_total_in_s=total, kernel_wall_seconds_per_simulated_second=total / measured_time,
        mean_kernel_per_exchange_in_s=float(np.mean(durations)),
        std_kernel_per_exchange_in_s=float(np.std(durations, ddof=1)),
        std_kernel_wall_seconds_per_simulated_second=float(np.std(durations, ddof=1)) / sim.dt,
        median_kernel_per_exchange_in_s=float(np.median(durations)),
        p95_kernel_per_exchange_in_s=float(np.percentile(durations, 95)),
        kernel_duration_per_exchange_in_s=durations,
        final_power_in_W=final_power, maximum_final_section_force_in_N_m=float(np.max(np.abs(final_forces))),
    )
    if model_name.startswith("wifi"):
        result["wifi_structure"] = structure
        result["wifi_source"] = str(paths[source_key])
    gpu_energy = 0.0 if gpu_meter is None else gpu_meter.energy_kwh
    result["hardware"] = dict(hardware_type="cpu" if gpu_meter is None else "cpu + gpu")
    result["performance"] = dict(
        t2s_in_s=stepping_time, simulated_time_in_s=measured_time,
        number_of_iterations=len(durations),
        mean_t2s_per_exchange_in_s=stepping_time / len(durations),
        mean_e2s_per_exchange_in_kwh=(cpu_meter.energy_kwh + gpu_energy) / len(durations),
        e2s_in_kwh=cpu_meter.energy_kwh + gpu_energy,
        cpu_energy_in_kwh=cpu_meter.energy_kwh, gpu_energy_in_kwh=gpu_energy,
        timing_scope="Turbine step loop, including dummy-clock updates, progress and GPU synchronization; excludes setup, warmup and finalization.",
        energy_scope="CPU packages (RAPL)" + (" + GPU board (sampled power)" if gpu_meter is not None else "")
                     + "; includes idle and other processes, without idle subtraction; meters bracket the timed loop.",
    )
    result["metrics"] = compute_metrics(result)
    write_json(coupled_path.parent / "profiling.json", result)
    print(f"{model_name}: mean {np.mean(durations):.6g} +/- {np.std(durations, ddof=1):.6g} s/call; "
          f"{total / measured_time:.4f} wall s / simulated s", flush=True)

