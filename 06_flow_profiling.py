#%% Imports
"""Run: python3 wake2027/04_flow_profiling.py [--iterations=1000].
Inputs: inputs_flow_profiling.yaml, referencing inputs_uniform.yaml;
select another profiling YAML with --inputs=/path/to/inputs.yaml.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

script_path = Path(__file__).resolve()
workspace = script_path.parents[1]
sys.path[:0] = [str(workspace), str(workspace / "reference_repos/eddyson/src")]

import cupy as cp
import numpy as np
import yaml
from kynema_sgf import (
    GridRefinement as KynemaRefinement, SimulationBuilder as KynemaBuilder,
    SimulationConfig as KynemaConfig,
)
from pyfluids import logger
from pyfluids.builder import (
    DomainSpec, GridRefinement, LBMParameters, OutputSpec, PressureBC,
    SGSParameters, SimulationBuilder, SimulationConfig, UniformIC, VelocityBC,
)
from tqdm.auto import tqdm
from walberla_wind import (
    GridRefinement as WaLBerlaRefinement, SimulationBuilder as WaLBerlaBuilder,
    SimulationConfig as WaLBerlaConfig,
)

from dynamiks.couplings.parameters import SerialCouplingParameters
from eddyson.io.json import write_json
from eddyson.performance.cpu import cpu_energy_meter
from eddyson.performance.gpu import gpu_energy_meter
from eddyson.performance.metrics import compute_metrics
from helpers import RunStorage

#%% Profiling inputs and common uniform grid
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inputs", type=Path, default=script_path.with_name("inputs_flow_profiling.yaml"))
parser.add_argument("--iterations", type=int, help="Override the number of measured kernel calls")
args = parser.parse_args()
inputs_file = args.inputs.resolve()
profile = yaml.safe_load(inputs_file.read_text())
if args.iterations is not None:
    profile["simulation"]["iterations"] = args.iterations
base_file = (inputs_file.parent / profile["base_inputs"]).resolve()
settings = yaml.safe_load(base_file.read_text())
paths = {name: (base_file.parent / value).resolve() for name, value in settings["paths"].items()}
reference_cases = yaml.safe_load(paths["reference"].read_text())["cases"]
operation = next(case["configuration"] for case in reference_cases
                 if case["configuration"]["wind_speed"] == settings["simulation"]["wind_speed_in_m_s"])
flow = settings["flow"]
turbine = settings["turbine"]
iterations = profile["simulation"]["iterations"]
warmup_time = profile["simulation"]["warmup_in_s"]
measurement = profile["performance"]
cp.cuda.Device(measurement["gpu_index"]).use()
diameter = flow["reference_diameter_in_m"]
finest_level = len(flow["refinement_extents_in_D"])
coarse_steps = 2**finest_level
dx_fine = diameter / flow["nodes_per_diameter"]
dx_coarse = dx_fine * coarse_steps
epsilon = flow["smearing_width_per_dx_fine"] * dx_fine
minimum, maximum = np.asarray(flow["domain_bounds_in_D"]) * diameter
minimum = np.floor(minimum / dx_coarse) * dx_coarse
maximum = np.ceil(maximum / dx_coarse) * dx_coarse
rotor = np.asarray(flow["rotor_center_in_D"]) * diameter
refinement_regions = []
for level, (lower, upper) in enumerate(flow["refinement_extents_in_D"], 1):
    lower_m = rotor + np.asarray(lower) * diameter
    upper_m = rotor + np.asarray(upper) * diameter
    refinement_regions.append(GridRefinement(
        level=level, min_x=lower_m[0], min_y=lower_m[1], min_z=lower_m[2],
        max_x=upper_m[0], max_y=upper_m[1], max_z=upper_m[2],
    ))

#%% Run directories and hardware context
raw_path = (inputs_file.parent / profile["raw_path"]).resolve()
run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S_%fz")
storage = RunStorage(raw_path, script_path, ("virtualfluids", "walberla", "kynema"), run_id)
run_path = storage.raw_path
shutil.copyfile(script_path, run_path / script_path.name)
shutil.copyfile(base_file, run_path / "inputs_uniform.yaml")
shutil.copyfile(inputs_file, run_path / "inputs_flow_profiling.yaml")
shutil.copyfile(paths["reference"], run_path / "reference.yaml")
hardware = dict(
    cpu=platform.processor(), platform=platform.platform(),
    gpu=subprocess.check_output([
        "nvidia-smi", "-i", str(measurement["gpu_index"]),
        "--query-gpu=name,uuid,driver_version", "--format=csv,noheader",
    ], text=True).strip(),
    gpu_processes_at_start=subprocess.check_output([
        "nvidia-smi", "-i", str(measurement["gpu_index"]),
        "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader",
    ], text=True).strip(),
)
results = dict(run_id=run_id, run_path=str(run_path), inputs=profile, base_inputs=settings,
               operating_point=operation, hardware=hardware, models={})

#%% Native flow solvers, without turbines or actuator exchange
for model_name, model_inputs in profile["models"].items():
    coupling = SerialCouplingParameters(**model_inputs["coupling"])
    dt = coupling.dt_flow_in_s
    warmup_steps = round(warmup_time / dt)
    measured_time = iterations * dt
    total_steps = warmup_steps + iterations
    completed_steps = (total_steps + coarse_steps - 1) // coarse_steps * coarse_steps
    time_stop = round(completed_steps * dt, 12)
    model_path = run_path / model_name
    model_path.mkdir()
    initialization_start = perf_counter()

    if model_name == "virtualfluids":
        scratch_path = (inputs_file.parent / profile["scratch_path"]).resolve()
        scratch_path.mkdir(parents=True, exist_ok=True)
        vf_directory = TemporaryDirectory(prefix="profiling_", dir=scratch_path)
        vf_path = Path(vf_directory.name)
        logger.Logger.change_log_path(str(vf_path) + "/")
        logger.Logger.initialize_logger()
        config = SimulationConfig(
            lbm_params=LBMParameters(
                dx=dx_coarse, dt=dt, time_step_level=finest_level,
                reference_velocity=operation["wind_speed"], density=turbine["density_in_kg_m3"],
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
            initial_condition=UniformIC(velocity_x=operation["wind_speed"]),
            boundary_conditions=[
                VelocityBC(side="MX", velocity_x=operation["wind_speed"], velocity_y=0.0, velocity_z=0.0),
                PressureBC(side="PX"),
            ],
            sgs_params=SGSParameters(sgs_model="QR", sgs_constant=flow["sgs_constant"]),
            output=OutputSpec(prefix="flow_profiling", output_path=vf_path, probes=[], domain=None),
        )
        write_json(model_path / "parameters.json", config.model_dump(mode="json"))
        solver = SimulationBuilder(config).build()
        solver.parameter.set_timestep_out(0)
        solver.init_timers()
        native_model = "VirtualFluids"
    elif model_name == "walberla":
        config = WaLBerlaConfig(
            dx=dx_fine, dt=dt, density=turbine["density_in_kg_m3"],
            viscosity=flow["viscosity_in_m2_s"], reference_velocity=operation["wind_speed"],
            smearing_width=epsilon, t_end=time_stop,
            minimum=minimum.tolist(), maximum=maximum.tolist(),
            periodic=[flow["periodic_x"], flow["periodic_y"], flow["periodic_z"]],
            cells_per_block=flow["walberla_cells_per_block"],
            grid_refinements=[WaLBerlaRefinement(
                level=region.level,
                minimum=(region.min_x, region.min_y, region.min_z),
                maximum=(region.max_x, region.max_y, region.max_z),
            ) for region in refinement_regions],
            initial_velocity=(operation["wind_speed"], 0.0, 0.0),
            inflow_velocity=(operation["wind_speed"], 0.0, 0.0),
            quadric_limiter=flow["quadric_limiter"], sgs_constant=flow["sgs_constant"],
            gpu_index=measurement["gpu_index"],
        )
        write_json(model_path / "parameters.json", asdict(config))
        solver = WaLBerlaBuilder(config).build()
        native_model = "waLBerla"
    elif model_name == "kynema":
        config = KynemaConfig(
            dx=dx_fine, dt=dt, density=turbine["density_in_kg_m3"],
            viscosity=flow["viscosity_in_m2_s"], reference_velocity=operation["wind_speed"],
            smearing_width=epsilon, t_end=time_stop,
            minimum=minimum.tolist(), maximum=maximum.tolist(),
            periodic=[flow["periodic_x"], flow["periodic_y"], flow["periodic_z"]],
            grid_refinements=[KynemaRefinement(
                level=region.level,
                minimum=(region.min_x, region.min_y, region.min_z),
                maximum=(region.max_x, region.max_y, region.max_z),
            ) for region in refinement_regions],
            initial_velocity=(operation["wind_speed"], 0.0, 0.0),
            inflow_velocity=(operation["wind_speed"], 0.0, 0.0),
            output_path=model_path / "kynema", gpu_index=measurement["gpu_index"],
            **flow["kynema"],
        )
        write_json(model_path / "parameters.json", asdict(config))
        solver = KynemaBuilder(config).build()
        native_model = "Kynema"

    cp.cuda.runtime.deviceSynchronize()
    initialization_time = perf_counter() - initialization_start
    durations = []
    step = 0
    print(f"{native_model}: warmup {warmup_steps} calls, profile {iterations} calls ({measured_time:g} s)", flush=True)
    try:
        for step in range(1, warmup_steps + 1):
            if model_name == "virtualfluids":
                solver.calculate_fine_timestep(step)
            else:
                solver.advance()
        cp.cuda.runtime.deviceSynchronize()
        cpu_meter = cpu_energy_meter(
            sample_interval_s=measurement["sample_interval_in_s"],
            allow_sudo_fallback=measurement["allow_sudo_rapl_read"],
            output_path=model_path / "power_cpu.csv",
        )
        gpu_meter = gpu_energy_meter(
            gpu_index=measurement["gpu_index"], sample_interval_s=measurement["sample_interval_in_s"],
            output_path=model_path / "power_gpu.csv",
        )
        with cpu_meter, gpu_meter:
            progress = tqdm(range(warmup_steps + 1, total_steps + 1), desc=model_name)
            stepping_start = perf_counter()
            for step in progress:
                start = perf_counter()
                if model_name == "virtualfluids":
                    solver.calculate_fine_timestep(step)
                else:
                    solver.advance()
                cp.cuda.runtime.deviceSynchronize()
                durations.append(perf_counter() - start)
            stepping_time = perf_counter() - stepping_start
    finally:
        # Finish pending parent levels outside the measured interval.
        if model_name in ("virtualfluids", "walberla"):
            while step % coarse_steps:
                step += 1
                if model_name == "virtualfluids":
                    solver.calculate_fine_timestep(step)
                else:
                    solver.advance()
        if model_name == "virtualfluids":
            solver.finalize()
            for source in vf_path.rglob("*"):
                if source.is_file() and source.suffix in (".log", ".yaml", ".yml", ".txt"):
                    destination = model_path / "virtualfluids" / source.relative_to(vf_path)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
            vf_directory.cleanup()
        else:
            solver.close()

    #%% Save each duration and the statistics used by the comparison plots
    total = sum(durations)
    result = dict(
        native_model=native_model, flow_solver=model_name, turbine_model="none",
        initialization_in_s=initialization_time, warmup_in_s=warmup_steps * dt,
        simulated_time_in_s=measured_time, final_time_in_s=total_steps * dt,
        finalized_time_in_s=step * dt,
        coupling=model_inputs["coupling"], native_dt_in_s=dt,
        number_of_exchanges=len(durations), kernel_total_in_s=total,
        kernel_wall_seconds_per_simulated_second=total / measured_time,
        mean_kernel_per_exchange_in_s=float(np.mean(durations)),
        std_kernel_per_exchange_in_s=float(np.std(durations, ddof=1)),
        std_kernel_wall_seconds_per_simulated_second=float(np.std(durations, ddof=1)) / dt,
        median_kernel_per_exchange_in_s=float(np.median(durations)),
        p95_kernel_per_exchange_in_s=float(np.percentile(durations, 95)),
        kernel_duration_per_exchange_in_s=durations,
        hardware=dict(hardware_type="cpu + gpu"),
        geometry=dict(dx_fine_in_m=dx_fine, grid_reference_diameter_in_m=diameter,
                      finest_level=finest_level),
    )
    result["performance"] = dict(
        t2s_in_s=stepping_time, simulated_time_in_s=measured_time,
        number_of_iterations=len(durations),
        mean_t2s_per_exchange_in_s=stepping_time / len(durations),
        mean_e2s_per_exchange_in_kwh=(cpu_meter.energy_kwh + gpu_meter.energy_kwh) / len(durations),
        e2s_in_kwh=cpu_meter.energy_kwh + gpu_meter.energy_kwh,
        cpu_energy_in_kwh=cpu_meter.energy_kwh, gpu_energy_in_kwh=gpu_meter.energy_kwh,
        timing_scope="Native flow step loop, including progress and per-call GPU synchronization; excludes setup, warmup, turbine work, actuator exchange and finalization.",
        energy_scope="CPU packages (RAPL) + GPU board (sampled power); includes idle and other processes, without idle subtraction; meters bracket the timed loop.",
    )
    result["metrics"] = compute_metrics(result)
    results["models"][model_name] = result
    write_json(run_path / "profiling.json", results)
    print(f"{model_name}: mean {np.mean(durations):.6g} +/- {np.std(durations, ddof=1):.6g} s/call; "
          f"{total / measured_time:.4f} wall s / simulated s", flush=True)
    del solver

#%% Publish only the completed comparison
reference = results["models"][profile["reference_model"]]["kernel_wall_seconds_per_simulated_second"]
for result in results["models"].values():
    result["relative_kernel_cost"] = result["kernel_wall_seconds_per_simulated_second"] / reference
    result["relative_kernel_cost_std"] = result["std_kernel_wall_seconds_per_simulated_second"] / reference
write_json(run_path / "profiling.json", results)
write_json(raw_path / "latest.json", dict(run_path=str(run_path)))
print(f"Completed profiling: {run_path}")

storage.complete()
