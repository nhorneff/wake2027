# Precursor inflow

- The precursor data contains 1715 planes, at a timestep of Δt = 0.52486384 s,.
- The recorded inflow covers about 899.6 seconds. The flow at the end differs from the flow at the beginning, so repeating the record would cause a sudden, artificial change in inlet velocity. Keep the simulation within the recorded time interval.

## Files

- `el3d_version/`: binary fparser velocities, ordered lateral (`v`), vertical (`w`), streamwise (`u`).
- `net_cdf_version/velocity.nc`: original DYNAMIKS export for alternative conversion.
- Both contain total velocities [m/s], including mean and shear. No additional mean or scaling is required.

## EllipSys3D inlet

Copy the `.fp` files into the run directory. Adapt the boundary IDs and placement to your mesh:

```text
inlet_fparser 201 300 lateral.fp vertical.fp streamwise.fp
inlet_modfile rotcentre 2555 165 0
inlet_modfile pos 0 2560 170
inlet_modfile dir 1 0 0
inlet_modfile sdir 0 1 0
inlet_modfile scale 1 1 1
inlet_modfile tstart 0
inlet_modfile tshift 0
```

- Reference axes: x streamwise, y lateral, z upward; rotor centre [560, 2560, 170] m.
- The supplied velocities already include both the mean wind and the turbulent fluctuations. Use them directly as the inlet velocity. Do not add a separate mean wind, as this would count it twice and make the inflow too fast.
