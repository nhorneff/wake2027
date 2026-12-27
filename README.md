## run cases by:

```PowerShell
python3 01_run_uniform.py --solver=VF-H2 --blade=flex
```

solver-options:

* H2/OF/wiFI = HAWC2/OpenFAST/wiFI-flex standalone (i.e., BEM-based standalone tool)
* VF-H2/VF-OF/VF-wiFI = VirtualFluids-based aeroelastic runs
* VF-H2/wLB-H2/Kyn-H2 = HAWC2-based aeroelastic runs

blade flexibility

* stiff = blade is rigid (no movement)
* flex = blade is flexible and will deform under inflow2

## after the run, archieve it:

```PowerShell
python3 archive_run.py \
  --raw raw/uniform/hawc2_standalone_stiff \
  --purpose "htc_case_1"
```

## Rerun a shared precursor

- The guard prevents deleting a precursor still used by successor results. Archive it before rerunning.
- Run these commands from the `DYNAMIKS` root in the simulation environment.
- First confirm the old precursor has finished and its results are valid. Archive it:

```bash
python3 wake2027/archive_run.py \
  --raw raw/precursor \
  --purpose "Preserve inflow used by existing successor results"
```

- This moves the data into `archieve/`, checks the transfer, and updates dependent precursor references. Add `--copy` to keep the working copy too; this needs extra disk space.
- Verify the archive. Replace `<run_id>` with the ID printed by the archive command:

```bash
python3 wake2027/archive_run.py \
  --verify "archieve/precursor/<run_id>"
```

- In `03_inputs_precursor.yaml`, use the working output location:

```yaml
output_path: raw/precursor
```

- Then launch the new precursor:

```bash
python3 wake2027/03_run_precursor.py
```

- If the archive destination already exists without
- `manifest.json` and `checksums.json`, reconcile that copy first. A manually copied folder is not a verified archive. Keep the guard enabled.

# Run simulation in background

A **detached run** protects the simulation if your terminal closes or your SSH connection drops. Simply adding `&` backgrounds the process but doesn’t reliably protect it from terminal closure.

For your workstation, you can launch it with `nohup`:

```PowerShell
nohup python3 -u wake2027/03_run_precursor.py \
  > "wake2027/console_logs/precursor_$(date +%Y%m%d_%H%M%S).log" \
  2>&1 < /dev/null &

echo "Simulation PID: $!"
```

This keeps it running after terminal closure and saves console output—including Python errors—for diagnosis. The `-u` makes output appear promptly in the log.

**`tmux` is another good option** if you want to detach and later reconnect to the same interactive terminal.

Neither method protects against workstation sleep, shutdown, out-of-memory termination, or solver crashes. For long runs, disable automatic suspend while plugged in. For survival across reboots, you would need saved checkpoints and restart support.

We haven’t established what stopped the previous run, so detaching addresses a plausible cause, but doesn’t guarantee it won’t happen again.
