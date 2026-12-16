"""Shared publication styling; dimensions and typography come from eddyson."""

from eddyson.plot import settings
from eddyson.plot.style import parameters

# Solver names and comparison order are shared by every plot.
solver_abbreviations = {"hawc2": "H2", "openfast": "OF", "wifi": "wiFI",
                        "virtualfluids": "VF", "walberla": "wLB", "kynema": "Kyn", "ellipsys": "EL3D"}
solver_pairs = {"hawc2_standalone": ("hawc2",),
                "hawc2": ("virtualfluids", "hawc2"),
                "openfast": ("virtualfluids", "openfast"),
                "wifi": ("virtualfluids", "wifi"),
                "walberla_hawc2": ("walberla", "hawc2"),
                "kynema_hawc2": ("kynema", "hawc2")}
model_order = tuple(model + "_" + flexibility for model in solver_pairs
                    for flexibility in ("stiff", "flexible"))
comparison_order = tuple("-".join(solver_abbreviations[solver] for solver in pair)
                         for pair in solver_pairs.values())
flexibility_linestyles = {"rigid": "--", "flex": "-"}
flexibility_markerfaces = {"rigid": "none", "flex": "auto"}
legend_key_color = "0.3"

rc_params = parameters(tex=False)
colors = {"reference": "#666666", "wifi_stiff": "#70A9CF",
          "hawc2_standalone_flexible": "#70A9CF", "hawc2_stiff": "#DDA46F", "hawc2_flexible": "#DDA46F",
          "openfast_stiff": "#82B39A", "openfast_flexible": "#82B39A"}
labels = {"reference": "IEA report"}
labels.update({model + "_" + flexibility: "-".join(solver_abbreviations[solver] for solver in pair)
               for model, pair in solver_pairs.items() for flexibility in ("stiff", "flexible")})
reference_marker_size = 2.5
markers = {"wifi_stiff": "o", "hawc2_stiff": "s", "openfast_stiff": "D",
           "hawc2_flexible": "s", "openfast_flexible": "D"}
linestyles = {model: flexibility_linestyles["rigid" if model.endswith("stiff") else "flex"]
              for model in model_order}
markerfaces = {model: flexibility_markerfaces["rigid" if model.endswith("stiff") else "flex"]
               for model in model_order}
colors.update({"precursor": "#70A9CF", "power_law": "#DDA46F",
               "hub_height": "red", "rated_speed": "black"})
labels.update({"precursor": "Precursor", "power_law": "Power law",
               "hub_height": "Hub height", "rated_speed": "Rated speed"})
linestyles.update({"precursor": "-", "power_law": "--"})
subplot_margins = {"left": 0.48, "right": 0.08, "bottom": 0.40, "top": 0.22}
subplot_gaps = {"horizontal": 0.64, "vertical": 0.68}
subplot_height = (settings.column_width - subplot_margins["left"]
                  - subplot_margins["right"] - subplot_gaps["horizontal"]) / 2

# Paired flexible-blade shear comparison, ordered BEM before actuator line.
shear_labels = labels


# Turbulent inflow comparison; match the existing HAWC2/VF palette.
turbulent_colors = {"hawc2": colors["hawc2_standalone_flexible"],
                    "vf-h2": colors["hawc2_flexible"]}
turbulent_labels = {"hawc2": labels["hawc2_standalone_flexible"], "vf-h2": labels["hawc2_flexible"]}
turbulent_linestyles = {"hawc2": "-", "vf-h2": "-"}
turbulent_band_alpha = 0.25
turbulent_bar_width = 0.6
turbulent_errorbar_capsize = 2.0

turbulent_subplot_margins = {**subplot_margins, "bottom": 0.52}


# Spatial velocity maps use common SI limits and preserve physical aspect.
turbulent_map_cmap = "viridis"
turbulent_map_colorbar_bounds = (0.10, 0.42, 0.80, 0.13)
turbulent_plane_margins = {"left": 0.60, "right": 0.10, "bottom": 1.05, "top": 0.28}
turbulent_plane_gap = 0.62
turbulent_plane_colorbar_bottom = 0.40
turbulent_plane_colorbar_height = 0.08

turbulent_map_margins = {**turbulent_subplot_margins, "left": 0.60}
turbulent_map_subplot_width = (settings.column_width - turbulent_map_margins["left"]
                               - turbulent_map_margins["right"] - subplot_gaps["horizontal"]) / 2

turbulent_rotor_marker = {"color": "white", "linestyle": "--", "linewidth": 0.8}

# Present waLBerla coupling alongside the existing flexible HAWC2 cases.
colors["walberla_hawc2_flexible"] = "#B59ACB"

# WiFi-Flex uses the same style across all three inflow cases.
colors["wifi_flexible"] = colors["wifi_stiff"]
markers["wifi_flexible"] = markers["wifi_stiff"]
turbulent_colors["vf-wifi-flex"] = colors["wifi_flexible"]
turbulent_labels["vf-wifi-flex"] = labels["wifi_flexible"]
turbulent_linestyles["vf-wifi-flex"] = linestyles["wifi_flexible"]


turbulent_colors["wb-h2"] = colors["walberla_hawc2_flexible"]
turbulent_labels["wb-h2"] = labels["walberla_hawc2_flexible"]
turbulent_linestyles["wb-h2"] = linestyles["walberla_hawc2_flexible"]

markers["walberla_hawc2_flexible"] = "X"

colors["walberla_hawc2_stiff"] = colors["walberla_hawc2_flexible"]
markers["walberla_hawc2_stiff"] = markers["walberla_hawc2_flexible"]

# Kynema uses the same style for every uniform comparison panel.
for flexibility in ("stiff", "flexible"):
    key = "kynema_hawc2_" + flexibility
    colors[key] = "#CC9BB4"
    markers[key] = "p"

# Isolated flexible turbine costs; preserve each provider's publication color.
profiling_colors = {"hawc2": colors["hawc2_flexible"],
                    "openfast": colors["openfast_flexible"],
                    "wifi": colors["wifi_flexible"]}
profiling_labels = {model: solver_abbreviations[model] for model in ("hawc2", "openfast", "wifi")}
profiling_ticks = profiling_labels
profiling_bar_width = 0.65
profiling_errorbar_capsize = 2.0

profiling_markers = {"hawc2": markers["hawc2_flexible"],
                     "openfast": markers["openfast_flexible"],
                     "wifi": markers["wifi_flexible"]}

flow_profiling_colors = {"virtualfluids": colors["hawc2_flexible"],
                         "walberla": colors["walberla_hawc2_flexible"],
                         "kynema": colors["kynema_hawc2_flexible"]}
flow_profiling_labels = {model: solver_abbreviations[model] for model in ("virtualfluids", "walberla", "kynema")}
flow_profiling_ticks = flow_profiling_labels
flow_profiling_markers = {"virtualfluids": "s", "walberla": "X", "kynema": "p"}


# Uniform computational domains and rotor-plane grids.
domain_labels = (" / ".join(solver_abbreviations[key] for key in ("virtualfluids", "walberla", "kynema")), "EL3D-AL", "EL3D-BR")
domain_projection = ((1.0, 0.48, 0.0), (0.0, 0.40, 1.0))
domain_color = "#70A9CF"
domain_refinement_color = "#DDA46F"
domain_linewidth = 0.65
domain_br_hub = (0.0, 0.0, 0.0)
geometry_rotor_color = "#333333"
geometry_rotor_linewidth = 0.7
mesh_color = "#70A9CF"
mesh_linewidth = 0.18
mesh_window_D = (-1.25, 1.25)
mesh_plane_x_D = 0.0
mesh_stride = 2
geometry_margins = {"left": 0.44, "right": 0.06, "bottom": 0.58, "top": 0.48}
geometry_gaps = {"horizontal": 0.12, "vertical": 0.0}
geometry_panel_width = (settings.column_width - geometry_margins["left"]
                        - geometry_margins["right"] - 3 * geometry_gaps["horizontal"]) / 4
domain_panel_aspect = 1.0
geometry_panel_labels = ("\n".join(solver_abbreviations[key] for key in ("virtualfluids", "walberla", "kynema")), "EL3D-AL", "EL3D-BR")
geometry_legend_options = {"loc": "center", "frameon": False,
                           "handlelength": 0.7, "handletextpad": 0.3, "borderpad": 0.0}
mesh_node_size = 0.3
mesh_node_color = "#D62728"
mesh_node_stride = 4
mesh_ticks = (-1.0, 0.0, 1.0)


# Case 2 retains only the actuator-line layouts and the final legend panel.
case2_geometry_labels = ("\n".join(solver_abbreviations[key] for key in ("virtualfluids", "walberla")), "EL3D-AL")
case2_geometry_panel_width = (settings.column_width - geometry_margins["left"]
                              - geometry_margins["right"] - 2 * geometry_gaps["horizontal"]) / 3
case2_floor_color = "#666666"


# Boundary-condition schematic: side views, one panel per case.
bc_colors = {"inlet": "#70A9CF", "outlet": "#DDA46F", "periodic": "#666666",
             "slip": "#B59ACB", "wall": "#82B39A", "rotor": "#333333"}
bc_linestyles = {"periodic": "--", "slip": "-", "wall": "-"}
bc_titles = ("(a) Case 1\nUniform", "(b) Case 2\nLaminar shear", "(c) Case 3\nTurbulent")
bc_boundary_labels = {"periodic": "Periodic", "slip": "Slip", "wall": "Wall stress"}
bc_inlet_labels = (r"$U_0$", r"$U(z)$", "Precursor\n" + r"$u_i(t,y,z)$")
bc_margins = {"left": 0.06, "right": 0.06, "bottom": 0.32, "top": 0.36}
bc_gaps = {"horizontal": 0.18, "vertical": 0.0}
bc_panel_width = (settings.column_width - bc_margins["left"] - bc_margins["right"]
                  - 2 * bc_gaps["horizontal"]) / 3
bc_panel_aspect = 1.25
bc_linewidth = 1.2
bc_rotor_linewidth = 1.5
bc_arrow_style = {"arrowstyle": "->", "linewidth": 0.8, "mutation_scale": 5}


# Coordinate overview: two compact rows at the publication text width.
coordinate_colors = {"enu": colors["reference"], "turbine": colors["hawc2_flexible"],
                     "flow": colors["wifi_stiff"], "surface": "#D9DDE0"}
coordinate_margins = {"left": 0.07, "right": 0.07, "bottom": 0.12, "top": 0.30}
coordinate_gaps = {"horizontal": 0.12, "vertical": 0.46}
coordinate_panel_width = (settings.text_width - coordinate_margins["left"]
                          - coordinate_margins["right"]
                          - 5 * coordinate_gaps["horizontal"]) / 6
coordinate_camera = (-3.0, -4.0, 2.4)
coordinate_arrow_style = {"arrowstyle": "-|>", "linewidth": 0.8, "mutation_scale": 6}
coordinate_linewidth = 0.65
coordinate_triad_length = 0.40
coordinate_legend_options = {"loc": "lower left", "bbox_to_anchor": (0.05, 0.01),
                             "frameon": False, "borderaxespad": 0.0,
                             "labelspacing": 0.10}
coordinate_detail_scales_m = (50.0, 36.0, 30.0, 360.0, 22.0)
coordinate_detail_centers = ((0.43, 0.50), (0.43, 0.48), (0.43, 0.48),
                             (0.50, 0.49), (0.43, 0.48))
coordinate_detail_glyphs = ((0.51, 0.67), (0.51, 0.67), (0.52, 0.62),
                            (0.50, 0.49), (0.54, 0.54))
coordinate_detail_triad_length = 0.28


# Text-width uniform grid comparison, including native BR airfoil and tip details.
grid_detail_margins = {"left": 0.44, "right": 0.08, "bottom": 0.48, "top": 0.46}
grid_detail_gaps = {"horizontal": 0.40, "vertical": 0.0}
grid_detail_panel_width = (settings.text_width - grid_detail_margins["left"]
                           - grid_detail_margins["right"] - 5 * grid_detail_gaps["horizontal"]) / 6
br_section_span_fraction = 0.75
br_section_limits = (-0.8, 0.8)
br_tip_span_fraction = 0.99
br_tip_camera = (20.0, -70.0)
br_detail_face_color = "#F4F4F4"

coordinate_titles = ("(a) ENU\nReference", f"(b) {solver_abbreviations['hawc2']}\nTurbine global",
                     f"(c) {solver_abbreviations['openfast']} / {solver_abbreviations['wifi']}\nTurbine global",
                     f"(d) {solver_abbreviations['virtualfluids']} / {solver_abbreviations['walberla']}\n"
                     f"{solver_abbreviations['kynema']} / {solver_abbreviations['ellipsys']}-AL",
                     f"(e) {solver_abbreviations['ellipsys']}-BR\nNative flow", "(f) Exchange\nVia ENU")
