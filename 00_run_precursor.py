#%% Imports
"""Run with the DYNAMIKS/VirtualFluids Python environment:
python wake2027/run_precursor.py
Inputs: inputs_precursor.yaml beside this script, or --inputs=/path/to/inputs.yaml.
"""

import argparse
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import shutil
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import TypeAdapter
import xarray as xr
import yaml
from hipersim import Bounds
from pyfluids import logger
from pyfluids.builder import SimulationBuilder, load_results
from scipy.signal import welch

from dynamiks.views import XZView
from dynamiks.visualizers import Flow2DVisualizer
from dynamiks.virtualfluids.helpers import VirtualFluidsProbeFlow
from dynamiks.virtualfluids.precursor_parameters import PrecursorInputs
from dynamiks.virtualfluids.turbulence_fields import VirtualFluidsTurbulenceField

#%% Read the notebook's typed inputs and the hub-height parameter
script_path = Path(__file__).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inputs", type=Path, default=script_path.with_name("inputs_precursor.yaml"))
args = parser.parse_args()
input_path = args.inputs.resolve()
settings = yaml.safe_load(input_path.read_text())
hub_height = settings.pop("hub_height_in_m")
inputs_adapter = TypeAdapter(PrecursorInputs)
inputs = inputs_adapter.validate_python(settings)
config = inputs.simulation.model_copy(deep=True)

#%% Output paths and provenance
run_id = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S_%fz")
output_path = (input_path.parent / config.output.output_path).resolve() / run_id
raw_path = output_path / "raw" / config.output.prefix
post_path = output_path / "post" / config.output.prefix
plots_path = input_path.parent / "post/plots"
vf_log_path = raw_path / "log/virtualfluids"
config.output.output_path = raw_path
for directory in (vf_log_path, post_path, plots_path, raw_path / "planes"):
    directory.mkdir(parents=True, exist_ok=True)
shutil.copyfile(input_path, raw_path / input_path.name)
shutil.copyfile(script_path, raw_path / script_path.name)
print("Run directory:", output_path, flush=True)
print("Post directory:", post_path, flush=True)

#%% Native derived quantities, as in 04_RunPrecursor.ipynb
lbm = config.lbm_params
domain = config.domain
probes = config.output.probes
derived = config.derived_lbm
dx_coarse = lbm.dx
dt_coarse = derived.dt_level0
end_s = derived.effective_times["t_end"]
boundary_layer_height = domain.max_z - domain.min_z
reference_height = hub_height
reference_velocity = inputs.post.reference_velocity_in_m_s
profile_index = next(i for i, probe in enumerate(probes) if probe.name == inputs.post.profile_probe)
hub_probe = next(probe for probe in probes if probe.name == inputs.post.hub_probe)
monitor_probe = next(probe for probe in probes if probe.name == inputs.monitor.probe_name)
velocity_writer_index = next(i for i, probe in enumerate(probes) if probe.name == inputs.export.velocity_writer)
velocity_writer = probes[velocity_writer_index]
population_writer = next(probe for probe in probes if probe.name == inputs.export.population_writer)
statistics_start_s = derived.effective_times[f"output.probes.{profile_index}.temporal_averaging_start"]
monitor_steps = config.seconds_to_timesteps(monitor_probe.output_interval, "monitor.output_interval", positive=True)
monitor_y = inputs.monitor.y_in_m
reference_position = np.array([hub_probe.box_definition.origin_x, hub_probe.box_definition.origin_y, reference_height])
print(f"Target U({reference_height:g} m) = {reference_velocity:g} m/s; initial u* = {config.initial_condition.u_star:.6f} m/s")
print(f"dx = {dx_coarse:g} m; dt = {dt_coarse:.10f} s; steps = {derived.n_timesteps}")
print(f"Lattice units: Uref = {derived.velocity_lb:.10g}; viscosity = {derived.viscosity_lb:.10g}")
print(f"Fixed a_x = {config.pressure_forcing.acceleration_x:.10g} m/s²")
print(f"Averaging and recording {statistics_start_s:.3f}–{end_s:.3f} s", flush=True)

#%% Build the simulation
logger.Logger.change_log_path(str(vf_log_path) + "/")
logger.Logger.initialize_logger()
(raw_path / "parameters.json").write_text(config.model_dump_json(indent=2))
vf = SimulationBuilder(config).build()

#%% Run and save central y-plane monitoring images
monitor_x = np.arange(domain.min_x + dx_coarse / 2, domain.max_x, dx_coarse)
monitor_z = np.arange(domain.min_z + dx_coarse / 2, domain.max_z, dx_coarse)
monitor_fig, monitor_ax = plt.subplots(figsize=(12, 2.7))
monitor_fig.subplots_adjust(left=0.07, right=0.9, bottom=0.22, top=0.8)
monitor_flow = VirtualFluidsProbeFlow(vf, inputs.monitor.probe_name)
monitor_view = XZView(
    x=monitor_x, y=monitor_y, z=monitor_z, adaptive=False, ax=monitor_ax,
    flowVisualizer=False,
    visualizers=[Flow2DVisualizer(
        uvw="uvw", levels=np.linspace(*inputs.monitor.velocity_limits_in_m_s, inputs.monitor.velocity_levels),
    )],
)
monitor_view.interactive = True
vf.parameter.set_timestep_out(monitor_steps)
vf.init_timers()
started = perf_counter()
try:
    for step in range(1, derived.n_timesteps + 1):
        vf.calculate_timestep(step)
        if step % monitor_steps == 0:
            snapshot = monitor_flow.update()
            title = f"IEA 22 MW precursor: y = {monitor_y:g} m, t = {snapshot.time:.2f} s"
            monitor_view.ax_init_kwargs["title"] = title
            if monitor_view.visualizers_initialized:
                monitor_view.visualizers[0].title = title
            monitor_view(monitor_flow)
            monitor_fig.savefig(plots_path / "00_precursor_monitor_y_plane.png",
                                dpi=inputs.monitor.png_dpi)
            print(f"Completed {snapshot.time:.2f} / {end_s:.2f} s", flush=True)
finally:
    vf.finalize()
wall_time_s = perf_counter() - started
plt.close(monitor_fig)
print(f"Simulated {end_s:g} s in {wall_time_s:.1f} s", flush=True)

#%% Read native planar statistics and the nearest hub time series
results = load_results(raw_path)
mean_result = results.plane(
    Path(inputs.post.profile_probe).name, **inputs.post.velocity_selection.model_dump(),
).profile(**inputs.post.profile_selection.model_dump())
height = mean_result.coordinate
mean_velocity = mean_result.values
with xr.open_dataset(results.plane.files[Path(inputs.post.profile_probe).name][0], decode_times=False) as dataset:
    profile_record = dataset.isel(time=-1).load()
order = np.argsort(profile_record.z.values)
stresses = {
    component: profile_record[native + "_spatioTemporalMean"].values[order]
    for component, native in (("uu", "vxvx"), ("vv", "vyvy"), ("ww", "vzvz"), ("uw", "vxvz"))
}
mean_speed = np.linalg.norm(mean_velocity, axis=1)
tke = (stresses["uu"] + stresses["vv"] + stresses["ww"]) / 2
ti = 100 * np.sqrt(2 * tke / 3) / mean_speed
hub_mean_velocity = float(np.interp(reference_height, height, mean_velocity[:, 0]))
with xr.open_dataset(results.plane.files[Path(inputs.post.hub_probe).name][0], decode_times=False) as dataset:
    hub_grid = dataset[["vx", "vy", "vz", "x", "y", "z"]].set_index(station=["x", "y", "z"]).unstack("station")
    hub_column = hub_grid.sel(x=reference_position[0], y=reference_position[1], method="nearest")
    hub_series = hub_column.sel(z=reference_height, method="nearest").load()
hub_window = hub_series.sel(time=slice(statistics_start_s, end_s))
hub_dt = float(np.diff(hub_window.time.values).mean())
hub_u = hub_window.vx.values
advection_velocity = float(hub_u.mean())
print(f"Achieved planar U({reference_height:g} m): {hub_mean_velocity:.3f} m/s; target {reference_velocity:g} m/s")
print(f"Local hub time-series mean: {advection_velocity:.3f} m/s; sampled z = {float(hub_series.z):g} m", flush=True)

#%% Hub spectrum and profile plots
post = inputs.post
frequency, frequency_density = welch(
    hub_u - hub_u.mean(), fs=1 / hub_dt,
    window=post.spectrum_window, detrend=post.spectrum_detrend,
    nperseg=post.spectrum_segment_samples,
    noverlap=round(post.spectrum_segment_samples * post.spectrum_overlap_fraction),
)
wavenumber = 2 * np.pi * frequency[1:] / reference_velocity
energy_density = frequency_density[1:] * reference_velocity / (2 * np.pi)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
axes[0].plot(mean_velocity[:, 0], height, label="Planar mean")
axes[0].axvline(reference_velocity, color="0.4", linestyle="--", label="Rated speed")
axes[0].set(xlabel="Mean streamwise velocity [m/s]", ylabel="Height [m]")
axes[0].legend()
axes[1].plot(ti, height)
axes[1].set(xlabel="TI = sqrt(2k/3) / U [%]", ylabel="Height [m]")
for ax in axes[:2]:
    ax.set_ylim(0, boundary_layer_height)
    for z in (post.rotor_tip_heights_in_m[0], reference_height, post.rotor_tip_heights_in_m[1]):
        ax.axhline(z, color="0.6", linestyle=":", linewidth=0.8)
axes[2].loglog(wavenumber, energy_density)
axes[2].set(xlabel="Wavenumber [rad/m]", ylabel="E(k) [(m²/s²)/(rad/m)]")
for ax in axes:
    ax.grid(alpha=0.2)
fig.savefig(plots_path / "00_precursor_profiles_spectrum.png", dpi=inputs.monitor.png_dpi)
plt.close(fig)
fig, axes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
for ax, component in zip(axes.flat, ("uu", "vv", "ww", "uw")):
    ax.plot(stresses[component], height)
    ax.set(xlabel=f"<{component[0]}'{component[1]}'> [m²/s²]", ylabel="Height [m]",
           ylim=(0, boundary_layer_height))
    ax.grid(alpha=0.2)
fig.savefig(plots_path / "00_precursor_reynolds_stresses.png", dpi=inputs.monitor.png_dpi)
plt.close(fig)
summary = {
    "inputs": inputs_adapter.dump_python(inputs, mode="json"),
    "native_config": config.model_dump(mode="json"),
    "hub_height_in_m": reference_height,
    "target_velocity_in_m_s": reference_velocity,
    "hub_planar_mean_velocity_in_m_s": hub_mean_velocity,
    "hub_speed_offset_in_m_s": hub_mean_velocity - reference_velocity,
    "hub_local_mean_velocity_in_m_s": advection_velocity,
    "hub_sample_height_in_m": float(hub_series.z),
    "hub_available_heights_in_m": hub_column.z.values.tolist(),
    "hub_sample_interval_in_s": hub_dt,
    "profile_time_in_s": mean_result.time,
    "height_in_m": height.tolist(),
    "mean_velocity_in_m_s": mean_velocity.tolist(),
    "mean_speed_in_m_s": mean_speed.tolist(),
    "ti_in_percent": ti.tolist(),
    "reynolds_stress_in_m2_s2": {name: values.tolist() for name, values in stresses.items()},
    "spectrum_advection_velocity_in_m_s": reference_velocity,
    "wavenumber_in_rad_m": wavenumber.tolist(),
    "energy_density_in_m3_s2": energy_density.tolist(),
    "wall_time_in_s": wall_time_s,
}
(post_path / "precursor_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

#%% Export the notebook's replay window and successor manifest
level = inputs.export.level
sample_interval = velocity_writer.n_timesteps * dt_coarse / 2**level
last_part = ceil(inputs.export.duration_in_s / sample_interval / velocity_writer.max_timesteps_per_file)
exchange_path = output_path / inputs.export.directory
velocity_directory = exchange_path / "velocity"
velocity_directory.mkdir(parents=True, exist_ok=True)
for source in (raw_path / velocity_writer.output_directory).glob(f"{velocity_writer.output_name}_lev_{level}_ID_*_File_*.bin.vti"):
    part = int(source.name.split("_File_")[1].split(".")[0])
    if part < last_part:
        destination = velocity_directory / source.name.replace(f"_lev_{level}_", "_lev_0_")
        destination.unlink(missing_ok=True)
        destination.symlink_to(source.resolve())
recording_start = derived.effective_times[f"output.probes.{velocity_writer_index}.t_start"]
field = VirtualFluidsTurbulenceField.from_vtk(
    velocity_directory, advection_velocity, [Bounds.Error] * 3,
    output_name=velocity_writer.output_name, level=0, recording_start_in_s=recording_start,
)
window = field.to_xarray().sel(time=slice(recording_start, recording_start + inputs.export.duration_in_s))
field = VirtualFluidsTurbulenceField(window, advection_velocity, [Bounds.Error] * 3)
velocity_file = exchange_path / "velocity.nc"
mean_velocity_file = exchange_path / "mean_velocity.nc"
field.to_netcdf(filename=velocity_file)
window.mean(("time", "y")).to_netcdf(mean_velocity_file)
precursor = dict(
    velocity_netcdf=str(velocity_file.resolve()), mean_velocity_netcdf=str(mean_velocity_file.resolve()),
    velocity_directory=str(velocity_directory.resolve()), velocity_name=velocity_writer.output_name,
    population_directory=str((raw_path / population_writer.output_directory).resolve()),
    population_name=population_writer.output_name,
    parameters_json=str((raw_path / "parameters.json").resolve()), original_level=level,
    recording_start_in_s=float(window.time[0]), sample_interval_in_s=sample_interval,
    duration_in_s=float(window.time[-1] - window.time[0]), advection_speed=advection_velocity,
    y_min_in_m=float(window.y[0]), y_max_in_m=float(window.y[-1]),
    z_min_in_m=float(window.z[0]), z_max_in_m=float(window.z[-1]),
    reference_position_x_in_m=velocity_writer.position_x,
    hub_height_in_m=reference_height, target_velocity_in_m_s=reference_velocity,
    hub_planar_mean_velocity_in_m_s=hub_mean_velocity,
)
manifest = yaml.safe_dump(precursor, sort_keys=False)
(exchange_path / "precursor.yaml").write_text(manifest)
(input_path.parent / inputs.export.successor_inputs).write_text(manifest)
print(manifest, flush=True)
