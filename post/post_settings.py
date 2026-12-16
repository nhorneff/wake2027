"""Shared publication styling; dimensions and typography come from eddyson."""

from eddyson.plot import settings
from eddyson.plot.style import parameters

rc_params = parameters(tex=False)
colors = {"reference": "#666666", "wifi_stiff": "#70A9CF",
          "hawc2_standalone_flexible": "#70A9CF", "hawc2_stiff": "#DDA46F", "hawc2_flexible": "#DDA46F",
          "openfast_stiff": "#82B39A", "openfast_flexible": "#82B39A"}
labels = {"reference": "IEA report", "hawc2_standalone_flexible": "HAWC2 flex.", "wifi_stiff": "VF–wiFI stiff",
          "hawc2_stiff": "VF–HAWC2 stiff", "hawc2_flexible": "VF–HAWC2",
          "openfast_stiff": "VF–OpenFAST stiff", "openfast_flexible": "VF–OpenFAST flex."}
reference_marker_size = 2.5
markers = {"wifi_stiff": "o", "hawc2_stiff": "s", "openfast_stiff": "D",
           "hawc2_flexible": "^", "openfast_flexible": "v"}
linestyles = {"hawc2_standalone_flexible": "--", "wifi_stiff": ":", "hawc2_stiff": "--", "openfast_stiff": "--",
              "hawc2_flexible": "-", "openfast_flexible": "-"}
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
shear_labels = {"hawc2_standalone_flexible": "HAWC2 BEM",
                "hawc2_flexible": "VF–HAWC2"}


# Turbulent inflow comparison; match the existing HAWC2/VF palette.
turbulent_colors = {"hawc2": colors["hawc2_standalone_flexible"],
                    "vf-h2": colors["hawc2_flexible"]}
turbulent_labels = {"hawc2": "HAWC2 BEM", "vf-h2": "VF–HAWC2"}
turbulent_linestyles = {"hawc2": "--", "vf-h2": "-"}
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
labels["walberla_hawc2_flexible"] = "waLBerla–HAWC2"
linestyles["walberla_hawc2_flexible"] = "-."

# WiFi-Flex uses the same style across all three inflow cases.
colors["wifi_flexible"] = colors["wifi_stiff"]
labels["wifi_flexible"] = "VF–WiFi-Flex"
linestyles["wifi_flexible"] = "-"
markers["wifi_flexible"] = "8"
shear_labels["wifi_flexible"] = labels["wifi_flexible"]
turbulent_colors["vf-wifi-flex"] = colors["wifi_flexible"]
turbulent_labels["vf-wifi-flex"] = labels["wifi_flexible"]
turbulent_linestyles["vf-wifi-flex"] = linestyles["wifi_flexible"]

shear_labels["walberla_hawc2_flexible"] = "waLBerla–HAWC2"

turbulent_colors["wb-h2"] = colors["walberla_hawc2_flexible"]
turbulent_labels["wb-h2"] = labels["walberla_hawc2_flexible"]
turbulent_linestyles["wb-h2"] = linestyles["walberla_hawc2_flexible"]

markers["walberla_hawc2_flexible"] = "X"

colors["walberla_hawc2_stiff"] = colors["walberla_hawc2_flexible"]
labels["walberla_hawc2_stiff"] = "waLBerla–HAWC2 stiff"
linestyles["walberla_hawc2_stiff"] = "--"
markers["walberla_hawc2_stiff"] = "h"

# Kynema uses the same style for every uniform comparison panel.
for flexibility, line, marker in (("stiff", "--", "P"), ("flexible", "-", "p")):
    key = "kynema_hawc2_" + flexibility
    colors[key] = "#CC9BB4"
    labels[key] = "Kynema–HAWC2" + (" stiff" if flexibility == "stiff" else "")
    linestyles[key] = line
    markers[key] = marker

# Isolated flexible turbine costs; preserve each provider's publication color.
profiling_colors = {"hawc2": colors["hawc2_flexible"],
                    "openfast": colors["openfast_flexible"],
                    "wifi": colors["wifi_flexible"]}
profiling_labels = {"hawc2": "HAWC2", "openfast": "OpenFAST", "wifi": "wiFI Flex"}
profiling_ticks = {"hawc2": "H2", "openfast": "OF", "wifi": "wiFI"}
profiling_bar_width = 0.65
