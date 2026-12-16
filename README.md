run cases by: 

```PowerShell
python3 01_run_uniform.py --solver=VF-H2 --blade=flex
```

solver-options:

* H2/OF/wiFI = HAWC2/OpenFAST/wiFI-flex standalone (i.e., BEM-based standalone tool)
* VF-H2/VF-OF/VF-wiFI = VirtualFluids-based aeroelastic runs
* VF-H2/wLB-H2/Kyn-H2 = HAWC2-based aeroelastic runs

blade flexibility

* stiff = blade is rigid (no movement)
* flex = blade is flexible and will deform under inflow
