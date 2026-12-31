"""Shared solver names, supported case selections and result identifiers."""

raw_data_folders = {
    "meta": "meta",
    "turbine": "turbine",
    "flow": "flow",
    "hardware": "hardware",
    "profiling": "profiling",
}

solver_names = {
    "ellipsys": dict(name="EllipSys3D", folder_token="ellip", legend_tag="ES"),
    "virtualfluids": dict(name="VirtualFluids", folder_token="vf", legend_tag="VF"),
    "walberla": dict(name="waLBerla", folder_token="walberla", legend_tag="WB"),
    "kynema": dict(name="Kynema-sgs", folder_token="kynema", legend_tag="KY"),
    "openlb": dict(name="OpenLB", folder_token="openlb", legend_tag="OL"),
    "hawc2": dict(name="HAWC2", folder_token="hawc2", legend_tag="H2"),
    "openfast": dict(name="OpenFAST", folder_token="openfast", legend_tag="OF"),
    "wifi": dict(name="wiFI-Flex", folder_token="wifi", legend_tag="WF"),
}
legend_tags = {provider: names["legend_tag"] for provider, names in solver_names.items()}

# Flow adapters and the turbine models they actually support. None selects native BEM.
supported_turbines = {
    None: ("hawc2", "openfast"),
    "virtualfluids": ("hawc2", "openfast", "wifi"),
    "walberla": ("hawc2",),
    "kynema": ("hawc2",),
    "openlb": ("hawc2", "openfast", "wifi"),
}
blade_options = {"stiff": "stiff", "flex": "flexible"}
wifi_structures = ("mr86", "k45", "ritz6")
solver_options = {}
solver_labels = {}
model_labels = {}
model_folders = {}
for flow, turbines in supported_turbines.items():
    for turbine in turbines:
        providers = (turbine,) if flow is None else (flow, turbine)
        folder = "-".join(solver_names[provider]["folder_token"] for provider in providers)
        label = "–".join(legend_tags[provider] for provider in providers)
        # Preserve the standalone suffix to distinguish it from old coupled folder names.
        run_folder = f"{folder}_standalone" if flow is None else folder
        solver_options[folder] = dict(turbine=turbine, flow_solver=flow, standalone=flow is None,
                                      run_folder=run_folder)
        solver_labels[folder] = label

        # Publication records and plot styles use these historical model keys.
        if flow is None:
            model = f"{turbine}_standalone"
        elif flow == "virtualfluids":
            model = turbine
        else:
            model = f"{flow}_{turbine}"
        for flexibility in blade_options.values():
            model_key = f"{model}_{flexibility}"
            model_labels[model_key] = label
            model_folders[model_key] = f"{run_folder}_{flexibility}"

model_order = tuple(model_labels)
comparison_order = tuple(solver_labels.values())
for structure in wifi_structures:
    model_folders[f"wifi_flexible_{structure}"] = f"{model_folders['wifi_flexible']}_{structure}"

case_solvers = {
    "uniform": tuple(solver_options),
    "sheared_laminar": tuple(name for name, options in solver_options.items()
                             if options["turbine"] != "openfast"),
    "sheared_turbulent": tuple(name for name, options in solver_options.items()
                               if options["turbine"] != "openfast" and options["flow_solver"] != "kynema"),
}
# The shear cases currently use the flexible wiFI adapter.
case_blades = {case: {name: tuple(blade_options) if case == "uniform" or solver_options[name]["turbine"] != "wifi"
                     else ("flex",) for name in names} for case, names in case_solvers.items()}
