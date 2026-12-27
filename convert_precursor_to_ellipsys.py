"""Run: python wake2027/convert_precursor_to_ellipsys.py. Uses inputs_ellipsys_precursor.yaml, or --inputs=/path/to/inputs.yaml."""

#%% Read the conversion inputs and native DYNAMIKS velocity export
import argparse
import struct
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--inputs', type=Path, default=Path(__file__).with_name('inputs_ellipsys_precursor.yaml'))
args = parser.parse_args()
input_path = args.inputs.resolve()
inputs = yaml.safe_load(input_path.read_text())
manifest = yaml.safe_load((input_path.parent / inputs['precursor_manifest']).read_text())
source = Path(manifest['velocity_netcdf']).resolve()
output = (input_path.parent / inputs['output_directory']).resolve()
output.mkdir(parents=True, exist_ok=True)
velocity = xr.open_dataarray(source, decode_times=False).transpose('uvw', 'time', 'y', 'z')

#%% Write the legacy double-precision fparser direct-access records
nt, ncross, nvertical = [velocity.sizes[axis] for axis in ('time', 'y', 'z')]
duration = float(velocity.time.values[-1] - velocity.time.values[0])
cross = np.asarray(velocity.y.values - velocity.y.values[0], dtype='<f8')
vertical = np.asarray(velocity.z.values - velocity.z.values[0], dtype='<f8')
record_bytes = max(32, ncross * nvertical * 8)

for component, filename in inputs['components'].items():
    destination = output / filename
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    with temporary.open('wb') as stream:
        stream.truncate((nt + 4) * record_bytes)
        stream.write(struct.pack('<4i2d', nt, ncross, nvertical, 1, 0.0, duration))
        stream.seek(record_bytes)
        cross.tofile(stream)
        stream.seek(2 * record_bytes)
        vertical.tofile(stream)
        stream.seek(4 * record_bytes)
        for start in range(0, nt, inputs['planes_per_batch']):
            planes = velocity.sel(uvw=component).isel(time=slice(start, start + inputs['planes_per_batch']))
            np.asarray(planes.values, dtype='<f8').tofile(stream)
    temporary.replace(destination)
    print(f'{destination.name}: {nt} planes, {destination.stat().st_size} bytes', flush=True)

#%% Write the reference inlet placement and short usage instructions
hub = np.asarray(inputs['reference_rotor_center_in_m'])
rotation_center = [hub[1] - float(velocity.y.values[0]), hub[2] - float(velocity.z.values[0]), 0.0]
position = [inputs['reference_inlet_x_in_m'], hub[1], hub[2]]
attributes = ' '.join(str(value) for value in inputs['inlet_attributes'])
rotation = ' '.join(f'{value:g}' for value in rotation_center)
location = ' '.join(f'{value:g}' for value in position)
components = ' '.join(inputs['components'][component] for component in ('v', 'w', 'u'))
instructions = f'''EllipSys3D precursor inlet

Copy the three .fp files into your EL3D run folder and use them with
inlet_fparser. They contain TOTAL velocities in m/s, including the mean
and shear. Omit "sum" so existing velocities are replaced.

Reference input.dat fragment (x along flow, y transverse, z upward):

inlet_fparser {attributes} {components}
inlet_modfile rotcentre {rotation}
inlet_modfile pos {location}
inlet_modfile dir 1 0 0
inlet_modfile sdir 0 1 0
inlet_modfile scale 1 1 1
inlet_modfile tstart 0
inlet_modfile tshift 0

Adjust the inlet attribute range and placement to your actual EL3D mesh.
The fragment uses the reference flow coordinates, with the rotor at
{hub.tolist()} m and the inlet at x={inputs['reference_inlet_x_in_m']:g} m.
The local plane axes are cross-flow, vertical, normal, mapped to y,z,x.
Files are ordered lateral (v), vertical (w), streamwise (u).

Record: {nt} planes, dt={duration / (nt - 1):.12g} s, t=0..{duration:.12g} s.
Original coordinates: y={float(velocity.y.values[0]):g}..{float(velocity.y.values[-1]):g} m,
z={float(velocity.z.values[0]):g}..{float(velocity.z.values[-1]):g} m.
Native sample positions are retained; EL3D interpolates onto its inlet.
No velocity scaling, time reversal, cropping or resampling was applied.
The first plane is replay t=0; the finite record is not made periodic.
Keep the simulation within the supplied interval to avoid file recycling.
Use the same inlet-to-rotor delay and startup discard in each comparison.

Format: legacy fparser, little-endian float64, four header/grid records
followed by one record per time plane. Conversion checks are separate
from validation of an EL3D simulation with your mesh and solver version.
'''
(output / 'ELLIPSYS_INLET.txt').write_text(instructions)
velocity.close()
