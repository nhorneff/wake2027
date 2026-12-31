"""Publication output readers, phase averages and precursor snapshot rendering."""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import re
import tables
import xarray as xr
import yaml
from eddyson.io.json import read_json
from eddyson.io.hawc2 import load_hawc2_history
from eddyson.io.loads import find_load_files, sectional_forces
from eddyson.plot import settings
from eddyson.plot.figures import layout_paper_figure
from eddyson.plot.animation.layout import save_gif_frame
from openfast_toolbox.io.fast_output_file import FASTOutputFile
from scipy.spatial.transform import Rotation
from wake2027.utils.settings import model_folders, model_labels, raw_data_folders
from wetb.hawc2.at_time_file import AtTimeFile


def plot_power_law_mach_regions(dt_fine, alpha, *, D, height, region_bottoms, region_tops,
                                dx_fine, reference_speed, z_hub, mach_limit, output_path, style):
    """Compute and plot the power law and local Mach for a finest timestep and shear exponent."""
    velocity = reference_speed * (height / z_hub)**alpha
    region_colors = style.numerical_region_colors
    region_index = np.minimum(np.searchsorted(region_tops, height, side="right"), 2)
    local_dx = dx_fine * 2**region_index
    local_dt = dt_fine * 2**region_index
    mach = np.sqrt(3) * velocity * local_dt / local_dx
    critical_velocity = mach_limit * dx_fine / (np.sqrt(3) * dt_fine)
    critical_height = z_hub * (critical_velocity / reference_speed)**(1 / alpha)
    first_violation = None
    if critical_height <= region_tops[-1]:
        first_violation = dict(height_in_m=float(critical_height), velocity_in_m_s=float(critical_velocity))
        print(f"Fine dt = {dt_fine:g} s, alpha = {alpha:g}: Ma reaches {mach_limit:g} at z = {critical_height:.3f} m "
              f"({critical_height/D:.3f}D), U = {critical_velocity:.3f} m/s.")
    else:
        print(f"Fine dt = {dt_fine:g} s, alpha = {alpha:g}: Ma stays below {mach_limit:g} throughout the domain; "
              f"maximum Ma = {mach.max():.4f}.")
    with plt.rc_context(style.rc_params):
        fig, axes = plt.subplots(1, 3, squeeze=False)
        velocity_ax, mach_ax, legend_ax = axes[0]
        for ax in (velocity_ax, mach_ax):
            ax.axhspan(region_bottoms[2]/D, region_tops[2]/D, color=region_colors[2], alpha=0.18, label="Coarsest grid")
            ax.axhspan(region_bottoms[1]/D, region_tops[1]/D, color=region_colors[1], alpha=0.25, label="Medium grid")
            ax.axhspan(region_bottoms[0]/D, region_tops[0]/D, color=region_colors[0], alpha=0.3, label="Fine grid")
            ax.axhline(region_tops[0]/D, color=region_colors[0], linewidth=0.8)
            ax.axhline(region_tops[1]/D, color=region_colors[1], linewidth=0.8)
            if first_violation is not None:
                ax.axhline(critical_height/D, color=style.legend_key_color, linestyle="--", label="First Ma = 0.1")
            ax.set(ylabel=r"Height $z/D$", ylim=(0, region_tops[-1]/D), box_aspect=1)
            ax.grid(alpha=0.2)
        velocity_ax.plot(velocity, height/D, color=style.legend_key_color, label="Prescribed power law")
        mach_ax.plot(mach, height/D, color=style.legend_key_color, label="Local LBM Mach")
        mach_ax.axvline(mach_limit, color=style.legend_key_color, linestyle=":", label="Ma limit = 0.1")
        velocity_ax.set(title=rf"Power law ($\alpha={alpha:g}$)", xlabel="Velocity [m/s]")
        mach_ax.set(title=rf"Fine $\Delta t={dt_fine:g}$ s", xlabel="LBM Mach number [−]")
        entries = {label: handle for ax in (velocity_ax, mach_ax)
                   for handle, label in zip(*ax.get_legend_handles_labels())}
        legend_ax.set_axis_off()
        legend_ax.legend(entries.values(), entries.keys(), **style.numerical_legend_options)
        layout_paper_figure(fig, axes, width=settings.text_width, aspect=1,
                            height=style.numerical_panel_height, margins=style.subplot_margins, gaps=style.subplot_gaps)
        fig.savefig(output_path, dpi=style.coupling_convergence_png_dpi)
        plt.show()
    return fig, dict(fine_dt_in_s=dt_fine, shear_exponent=alpha, height_in_m=height, velocity_in_m_s=velocity,
                     local_dx_in_m=local_dx, local_dt_in_s=local_dt, mach=mach,
                     first_mach_violation=first_violation, figure=str(output_path))


def publication_run_path(project, run_paths, case, model=None):
    """Resolve an explicitly selected publication run with its current or historical key."""
    keys = (case,) if model is None else (f"{case}/{model_folders[model]}", f"{case}/{model}")
    archive = project / "archieve"
    for key in keys:
        if key not in run_paths:
            continue
        path = project / run_paths[key]
        if path.is_dir():
            return path
        if path.is_relative_to(archive):
            legacy_path = project / "legacy/data" / path.relative_to(archive)
            if legacy_path.is_dir():
                return legacy_path
    return None


def case_archive_path(archive, case_runs, case, model):
    """Resolve a selected case payload inside its publication archive directory."""
    entry = case_runs[case].get(model)
    if entry is None:
        return None
    path = (archive / entry["path"]).resolve(strict=True)
    if not path.is_dir() or not path.is_relative_to(archive / case):
        raise ValueError(f"Invalid archived payload for {case}/{model}: {path}")
    return path


def latest_coupling_convergence_runs(project, case, group):
    """Resolve each setting's newest launch across current and former folder names."""
    project = Path(project)
    cases = ("sheared", "sheared_laminar") if case == "sheared_laminar" else (case,)
    records = []
    model = "hawc2_flexible"
    for case_name in cases:
        for folder in (model_folders[model], model):
            runs = project / "runs" / case_name / f"{group}_convergence"
            raw = project / "raw" / case_name / f"{group}_convergence"
            records.extend(runs.glob(f"*/{folder}/*/record.json"))
            records.extend(raw.glob(f"*/{folder}/raw_info.json"))
    latest = {}
    for record_path in records:
        info = read_json(record_path)
        folder = Path(info["case"]).parts[-2]
        prefix = "nf" if group == "flow" else "nt"
        count = re.search(rf"{prefix}_?(\d+)", folder).group(1)
        setting = f"{prefix}_{count}"
        if setting not in latest or info["started_utc"] > latest[setting]["started_utc"]:
            latest[setting] = info
    entries = {}
    for setting, info in latest.items():
        path = Path(info["raw_path"])
        print(case, group, setting, "latest launch:", info["run_id"], path)
        if info["status"] != "completed":
            print("Omitted latest launch:", info["status"])
            continue
        if not (path / "raw_info.json").is_file():
            print("Latest raw output unavailable; omitted:", path)
            continue
        current = read_json(path / "raw_info.json")
        if current["run_id"] != info["run_id"] or current["status"] != "completed":
            raise RuntimeError(f"Latest run changed during selection: {path}")
        entries[setting] = dict(run_path=str(path), turbine="hawc2", solver=model_labels[model], blade="flex",
                                run_id=info["run_id"], metadata_path=info["metadata_path"])
    return entries


def read_coupling_convergence_run(run_path, case, turbine, analysis=None):
    """Extract uniform snapshots or complete-turn shear profiles in native frames."""
    run_path = Path(run_path)
    quantities = ("alpha_in_deg", "pn_in_kN_m", "pt_in_kN_m",
                  "flapwise_in_m", "edgewise_in_m", "torsion_in_deg")
    result = dict(curves={}, conventions="Elastic pitching blade-root axes; blade 1.")
    if turbine != "hawc2":
        output = {"wifi": read_wifi_blade, "openfast": read_openfast_blade}[turbine](
            run_path, final_only=case == "uniform")
        result['source'] = output['source']
        if case == "uniform":
            result['time_in_s'] = float(output['time_in_s'][-1])
            for quantity in quantities:
                if quantity in output:
                    span = (output.get('structural_span_in_m', output['span_in_m'])
                            if quantity in quantities[3:] else output['span_in_m'])
                    result['curves'][quantity] = dict(coordinate=span, values=output[quantity][-1])
            return result
        geometry = output['geometry']
        blade_length = (geometry['rotor_radius_in_m'] - geometry['root_radius_in_m']
                        if turbine == 'wifi' else output['span_in_m'][-1])
        station = .9 * blade_length
        span = output['span_in_m']
        channels = {quantity: np.array([np.interp(station, span, row) for row in output[quantity]])
                    for quantity in quantities[:3] if quantity in output and span[0] <= station <= span[-1]}
        channels.update({quantity: output['tip_' + quantity] for quantity in quantities[3:]
                         if 'tip_' + quantity in output})
        time, azimuth = output['time_in_s'], output['azimuth_in_deg']
        result['station'] = dict(blade_span_fraction=.9, span_in_m=float(station), deflection='exact tip')
    else:
        native_files = sorted((run_path / 'turbine').glob('*_wt0.hdf5')) or sorted((run_path / 'turbine').glob('*_wt0.sel'))
        native_path = native_files[0]
        time, values, info = load_hawc2_history(native_path)
        result['source'] = str(native_path)
        names, units, descriptions = (info[key] for key in ('attribute_names', 'attribute_units', 'attribute_descriptions'))
        thrust_column = next(i for i, description in enumerate(descriptions)
                             if description.strip() == 'Aero rotor thrust')
        thrust_scale = {'N': 1e-6, 'kN': 1e-3, 'MN': 1}[units[thrust_column].strip()]
        result['thrust_history'] = dict(time_in_s=time, thrust_in_MN=values[:, thrust_column] * thrust_scale)
        if case == 'uniform':
            _, radial_path = find_load_files(run_path / 'turbine')
            snapshot_time, _ = sectional_forces(radial_path)
            radial = AtTimeFile(str(radial_path))
            result.update(time_in_s=float(snapshot_time), radial_source=str(radial_path))
            for quantity, channel in zip(quantities[:3], ('alfa', 'secfrc_rpy', 'secfrc_rpx')):
                result['curves'][quantity] = dict(coordinate=radial.radius_s(), values=getattr(radial, channel)())
            sample = np.abs(time - snapshot_time).argmin()
        channels = {}
        for quantity, component, sign in zip(quantities[3:], ('Dy', 'Dx', 'Rz'), (1, -1, 1)):
            stations = {}
            for column, description in enumerate(descriptions):
                match = re.match(rf'elastic (?:Deflection|Rotation) blade1 {component} Mbdy:blade1 s=\s*([-+0-9.eE]+)\[m\].*coo: blade1 center:c2def', description)
                if match and (case == 'uniform' or re.search(r's/S=\s*1\.0+\b', description)):
                    stations.setdefault(float(match[1]), column)
            if not stations:
                continue
            span, columns = zip(*sorted(stations.items()))
            scales = np.array([{'m': 1, 'deg': 1, 'rad': 180 / np.pi}[units[column].strip()] for column in columns])
            if case == 'uniform':
                result['curves'][quantity] = dict(coordinate=np.asarray(span), values=sign * values[sample, columns] * scales)
            else:
                channels[quantity] = sign * values[:, columns[-1]] * scales[-1]
        if case == 'uniform':
            return result
        geometry = read_json(run_path / 'geometry.json')
        station = next(item for item in geometry['additional_sections'] if np.isclose(item['blade_span_fraction'], .9))
        result['station'] = dict(**station, deflection='exact tip')
        alpha_column = next(i for i, name in enumerate(names) if str(name).strip() == 'alpha_span90')
        channels['alpha_in_deg'] = values[:, alpha_column] * {'deg': 1, 'rad': 180 / np.pi}[units[alpha_column].strip()]
        for quantity, component in (('pn_in_kN_m', 'Fy'), ('pt_in_kN_m', 'Fx')):
            column = next(i for i in (alpha_column + 1, alpha_column + 2)
                          if ' '.join(descriptions[i].split()).startswith(f'Aero force {component} of blade 1')
                          and 'r.coo' in descriptions[i].lower())
            channels[quantity] = values[:, column] * {'N/m': .001, 'kN/m': 1}[units[column].strip()]
        column = next(i for i, description in enumerate(descriptions) if description.strip() == 'Azimuth of blade 1')
        azimuth = values[:, column] * {'deg': 1, 'rad': 180 / np.pi}[units[column].strip()] + 180
        result['azimuth_convention'] = '0 deg blade up; native HAWC2 +180 deg.'
    profile = phase_average(time, azimuth, channels, analysis)
    result['phase_average'] = profile
    if profile:
        for quantity, data in profile['quantities'].items():
            result['curves'][quantity] = dict(coordinate=profile['azimuth_in_deg'], values=data['mean'])
    return result


def read_wifi_blade(run_path, *, final_only=False, organized=False):
    """Read blade 1 on the CPU; keep absent channels absent, including tip data."""
    run_path = Path(run_path)
    path = run_path / (raw_data_folders["turbine"] if organized else "turbine")
    inputs_path = run_path / raw_data_folders["meta"] if organized else run_path
    geometry = read_json(path / "geometry.json")
    inputs = yaml.safe_load((inputs_path / "inputs.yaml").read_text())
    selection = slice(-2, None) if final_only else slice(None)
    with tables.open_file(path / "coupled.h5") as store:
        data = {}
        for name in ("blade_velocity", "blade_point_velocity", "blade_displacement"):
            if name in store.root:
                data[name] = store.root[name].instantaneous.data[selection, :, 0, 0, :]
        for name in ("blade_dynamic_twist", "blade_twist_rate", "normal_load", "tangential_load",
                     "normal_velocity_correction", "tangential_velocity_correction"):
            if name in store.root:
                data[name] = store.root[name].instantaneous.data[selection, 0, 0, :]
        pitch = (store.root.pitch.instantaneous.data[selection, 0, 0][:, None]
                 if "pitch" in store.root else None)
        dt = inputs["coupling"]["dt_coupling_in_s"] / inputs["coupling"]["n_turbine_steps_per_coupling"]
        clock = store.root.azimuth if "azimuth" in store.root else next(iter(store.root))
        result = dict(
            source=str(path / "coupled.h5"), geometry=geometry,
            time_in_s=clock.instantaneous.times[selection] + dt,
            span_in_m=np.asarray(geometry["span_in_m"]),
        )
        if "azimuth" in store.root:
            result["azimuth_in_deg"] = np.rad2deg(store.root.azimuth.instantaneous.data[selection, 0])
        # Exact endpoints must be recorded explicitly; section centres are not tips.
        if "blade_tip_displacement" in store.root and pitch is not None:
            tip = store.root.blade_tip_displacement.instantaneous.data[selection, :, 0, 0]
            angle = np.deg2rad(pitch[:, 0])
            result["tip_flapwise_in_m"] = np.cos(angle) * tip[:, 0] - np.sin(angle) * tip[:, 1]
            result["tip_edgewise_in_m"] = np.sin(angle) * tip[:, 0] + np.cos(angle) * tip[:, 1]
        if "blade_tip_dynamic_twist" in store.root:
            result["tip_torsion_in_deg"] = -np.rad2deg(
                store.root.blade_tip_dynamic_twist.instantaneous.data[selection, 0, 0])
    if pitch is not None and {"blade_velocity", "blade_point_velocity", "blade_dynamic_twist", "blade_twist_rate"} <= data.keys():
        relative = data["blade_velocity"].copy()
        relative[1:] -= data["blade_point_velocity"][:-1]
        old_twist = np.concatenate((np.zeros_like(data["blade_dynamic_twist"][:1]), data["blade_dynamic_twist"][:-1]))
        old_rate = np.concatenate((np.zeros_like(data["blade_twist_rate"][:1]), data["blade_twist_rate"][:-1]))
        if "normal_velocity_correction" in data:
            relative[:, 0] += data["normal_velocity_correction"]
            relative[:, 1] -= data["tangential_velocity_correction"]
        speed = np.hypot(relative[:, 0], relative[:, 1])
        result["alpha_in_deg"] = np.rad2deg(
            np.arctan2(relative[:, 0], relative[:, 1]) - np.asarray(geometry["twist_in_rad"])
            - np.deg2rad(pitch) - old_twist
            - .5 * np.asarray(geometry["chord_in_m"]) * (.5 - np.asarray(geometry["elastic_axis"]))
            * old_rate / np.maximum(speed, 1e-6))
    for source, quantity, scale in (("normal_load", "pn_in_kN_m", .001),
                                     ("tangential_load", "pt_in_kN_m", -.001),
                                     ("blade_dynamic_twist", "torsion_in_deg", -180 / np.pi)):
        if source in data:
            result[quantity] = scale * data[source]
    if "blade_displacement" in data and pitch is not None:
        angle = np.deg2rad(pitch)
        displacement = data["blade_displacement"]
        result["flapwise_in_m"] = np.cos(angle) * displacement[:, 0] - np.sin(angle) * displacement[:, 1]
        result["edgewise_in_m"] = np.sin(angle) * displacement[:, 0] + np.cos(angle) * displacement[:, 1]
    if final_only:
        result = {key: value[-1:] if isinstance(value, np.ndarray) and key != "span_in_m" else value
                  for key, value in result.items()}
    return result


def read_openfast_blade(run_path, *, final_only=False, organized=False):
    """Read native blade-1 channels; BeamDyn spans must identify its output nodes."""
    run_path = Path(run_path)
    turbine_path = run_path / (raw_data_folders["turbine"] if organized else "turbine")
    geometry = read_json(turbine_path / "geometry.json")
    native_path = Path(geometry["native_output_file"])
    profile_path = run_path / raw_data_folders["profiling"] if organized else run_path
    performance_path = profile_path / "performance.json"
    if not native_path.is_relative_to(run_path) and performance_path.is_file():
        recorded_root = read_json(performance_path).get("run_path")
        if recorded_root and native_path.is_relative_to(recorded_root):
            relative_output = native_path.relative_to(recorded_root)
            if organized and relative_output.parts[0] == "turbine":
                native_path = turbine_path.joinpath(*relative_output.parts[1:])
            else:
                native_path = run_path / relative_output
    if not native_path.resolve().is_relative_to(run_path.resolve()):
        raise FileNotFoundError(2, "OpenFAST result is outside its run payload", str(native_path))
    frame = FASTOutputFile(str(native_path)).toDataFrame()
    if final_only:
        frame = frame.iloc[-1:]
    result = dict(source=str(native_path), geometry=geometry,
                  time_in_s=frame["Time_[s]"].to_numpy(), span_in_m=np.asarray(geometry["span_in_m"]))
    if "Azimuth_[deg]" in frame:
        result["azimuth_in_deg"] = frame["Azimuth_[deg]"].to_numpy()
    for quantity, suffix, scale in (("alpha_in_deg", "Alpha_[deg]", 1),
                                     ("pn_in_kN_m", "Fx_[N/m]", .001),
                                     ("pt_in_kN_m", "Fy_[N/m]", .001)):
        columns = [f"AB1N{node:03d}{suffix}" for node in range(1, len(result["span_in_m"]) + 1)]
        if set(columns) <= set(frame.columns):
            result[quantity] = frame[columns].to_numpy() * scale
    for quantity, channel in (("tip_flapwise_in_m", "B1TipTDxr_[m]"),
                              ("tip_edgewise_in_m", "B1TipTDyr_[m]")):
        if channel in frame:
            result[quantity] = frame[channel].to_numpy()
    tip_rotations = [f"B1TipRD{axis}r_[-]" for axis in "xyz"]
    if set(tip_rotations) <= set(frame.columns):
        # BeamDyn RD outputs are Wiener–Milenkovic parameters, not radians.
        result["tip_torsion_in_deg"] = Rotation.from_mrp(
            frame[tip_rotations].to_numpy() / 4).as_euler("xyz", degrees=True)[:, 2]
    if "structural_span_in_m" in geometry:
        span = np.asarray(geometry["structural_span_in_m"])
        result["structural_span_in_m"] = span
        for quantity, suffix in (("flapwise_in_m", "TDxr_[m]"), ("edgewise_in_m", "TDyr_[m]")):
            columns = [f"B1N{node:03d}{suffix}" for node in range(1, len(span) + 1)]
            if set(columns) <= set(frame.columns):
                result[quantity] = frame[columns].to_numpy()
        columns = [f"B1N{node:03d}RD{axis}r_[-]" for node in range(1, len(span) + 1) for axis in "xyz"]
        if set(columns) <= set(frame.columns):
            result["torsion_in_deg"] = Rotation.from_mrp(
                frame[columns].to_numpy().reshape(-1, 3) / 4
            ).as_euler("xyz", degrees=True)[:, 2].reshape(len(frame), len(span))
    return result


def phase_average(time, azimuth, channels, analysis):
    """Average complete rotations only, independently for each available channel."""
    phase = np.rad2deg(np.unwrap(np.deg2rad(azimuth)))
    start_time = analysis["averaging_start_in_s"]
    start = np.interp(start_time, time, phase)
    end = start + analysis["revolutions_to_average"] * 360
    if time[0] > start_time or time[-1] < start_time or end > phase[-1]:
        print("Skipped incomplete averaging window:", start_time, "s;", analysis["revolutions_to_average"], "turns")
        return {}
    grid = np.linspace(0, 360, analysis["azimuth_samples"])
    phases = np.array([start + 360 * turn + np.mod(grid - start, 360)
                       for turn in range(analysis["revolutions_to_average"])])
    result = dict(azimuth_in_deg=grid, time_start_in_s=float(start_time),
                  time_end_in_s=float(np.interp(end, phase, time)), quantities={})
    for quantity, values in channels.items():
        turns = np.array([np.interp(angles, phase, values) for angles in phases])
        result["quantities"][quantity] = dict(mean=turns.mean(axis=0), std=turns.std(axis=0), revolutions=turns)
    return result


def plot_precursor_snapshot(velocity_file, index, output_file, velocity_limits, colormap, dpi):
    with xr.open_dataset(velocity_file, decode_times=False) as dataset:
        plane = dataset.velocity.isel(time=index).load()
    magnitude = np.sqrt((plane**2).sum("uvw"))
    fig, axes = plt.subplots(1, 2, figsize=(settings.column_width, settings.column_width * 0.32),
                             width_ratios=(1, 0.035), layout="constrained")
    image = axes[0].pcolormesh(plane.y / 1000, plane.z / 1000, magnitude.transpose("z", "y"),
                               shading="auto", cmap=colormap, vmin=velocity_limits[0], vmax=velocity_limits[1])
    axes[0].set(xlabel="y [km]", ylabel="z [km]",
                title=f"x = {plane.attrs['position_x_in_m']:g} m; t = {float(plane.time):g} s")
    axes[0].set_aspect("equal", adjustable="box")
    fig.colorbar(image, cax=axes[1], label=r"$|\mathbf{u}|$ [m/s]")
    save_gif_frame(fig, output_file, {"dpi": dpi})
    plt.close(fig)
    return str(output_file)
