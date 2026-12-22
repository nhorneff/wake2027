"""Shared solver names, supported case selections and result identifiers."""

# Solver names and comparison order are shared by runs and plots.
solver_abbreviations = {"hawc2": "H2", "openfast": "OF", "wifi": "wiFI",
                        "virtualfluids": "VF", "walberla": "wLB", "kynema": "Kyn", "openlb": "OLB", "ellipsys": "EL3D"}
solver_pairs = {"hawc2_standalone": ("hawc2",),
                "openfast_standalone": ("openfast",),
                "hawc2": ("virtualfluids", "hawc2"),
                "openfast": ("virtualfluids", "openfast"),
                "wifi": ("virtualfluids", "wifi"),
                "walberla_hawc2": ("walberla", "hawc2"),
                "kynema_hawc2": ("kynema", "hawc2"),
                "openlb_hawc2": ("openlb", "hawc2"),
                "openlb_openfast": ("openlb", "openfast"),
                "openlb_wifi": ("openlb", "wifi")}
model_order = tuple(model + "_" + flexibility for model in solver_pairs
                    for flexibility in ("stiff", "flexible"))
comparison_order = tuple("-".join(solver_abbreviations[solver] for solver in pair)
                         for pair in solver_pairs.values())
# Resolve public names to the existing simulation providers.
solver_options = {"-".join(solver_abbreviations[solver] for solver in pair):
                  dict(turbine=pair[-1], flow_solver=pair[0] if len(pair) == 2 else None,
                       standalone=len(pair) == 1)
                  for pair in solver_pairs.values()}
case_solvers = {"uniform": tuple(solver_options),
                "sheared_laminar": tuple(name for name, options in solver_options.items()
                                         if options["turbine"] != "openfast" and options["flow_solver"] != "kynema"),
                "sheared_turbulent": tuple(name for name, options in solver_options.items()
                                           if options["turbine"] != "openfast" and options["flow_solver"] != "kynema")}
blade_options = {"stiff": "stiff", "flex": "flexible"}
# The shear cases currently use the flexible wiFI adapter.
case_blades = {case: {name: tuple(blade_options) if case == "uniform" or options["turbine"] != "wifi"
                           else ("flex",)
                     for name, options in solver_options.items() if name in names}
               for case, names in case_solvers.items()}

# Preserve existing turbulent result identifiers for post-processing.
turbulent_case_names = {"hawc2_standalone": "hawc2", "hawc2": "vf-h2", "openfast": "vf-of",
                        "wifi": "vf-wifi-flex", "walberla_hawc2": "wb-h2", "kynema_hawc2": "kyn-h2",
                        "openlb_hawc2": "olb-h2", "openlb_openfast": "olb-of", "openlb_wifi": "olb-wifi-flex"}
turbulent_solver_cases = {"-".join(solver_abbreviations[solver] for solver in pair): turbulent_case_names[model]
                          for model, pair in solver_pairs.items() if model in turbulent_case_names}
turbulent_models = {case: model + "_flexible" for model, case in turbulent_case_names.items()}
turbulent_models.update({case + "-stiff": model + "_stiff"
                         for model, case in turbulent_case_names.items()})
