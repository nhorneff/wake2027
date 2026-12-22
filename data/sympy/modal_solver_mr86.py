"""Run with `python3 wake2027/data/sympy/modal_solver_mr86.py` (SymPy required).

No input YAML is needed. Execute the #%% cells in order to inspect the
derivation; running the script prints the equations and verifies identities.
"""

import sympy as sp


#%% Sources: the paper followed by the pristine wiFI MR 86 implementation
paper = "mylibrary/coupling/verification/sa2026lbmaeroelasticmodel.pdf"
merge_request = "https://source.coderefinery.org/Hkorb/wifi/-/merge_requests/86"
revision = "c51fd488980248f867e197d1fc6bf5d1239c6892"
# Read with: git -C reference_repos/wifi show <revision>:<source_file>
source_files = (
    "src/wiFI/aeroelastics/flex_rotor.py",
    "src/wiFI/cuda_modules/flex_rotor.cu",
)
# This is MR 86 itself. The modifications in the DYNAMIKS comparison are excluded.
equations = {}
identities = {}
half = sp.Rational(1, 2)
x, r, t = sp.symbols("x r t", real=True)
L, Omega, g = sp.symbols("L Omega g", positive=True)
root_radius = sp.Symbol("r_0", nonnegative=True)
mass = sp.Function("m")(x)  # mass per unit span, called rho*A in the paper
EA, EI_edge, EI_flap, GJ = (sp.Function(name)(x) for name in ("EA", "EI_edge", "EI_flap", "GJ"))


#%% Paper (1)-(8): integrate the von Karman strain energy over a section
# The paper's x is spanwise, v edgewise and w flapwise.
y, z = sp.symbols("y z", real=True)
u_x, v_x, w_x, v_xx, w_xx = sp.symbols("u_x v_x w_x v_xx w_xx", real=True)
strain = u_x - y * v_xx - z * w_xx + half * (v_x**2 + w_x**2)
equations["(1) von Karman strain"] = sp.Eq(sp.Symbol("epsilon_xx"), strain)
strain_energy_polynomial = sp.Poly(sp.expand(half * strain**2), y, z)
EI_yz = sp.Symbol("EI_yz", real=True)
# These moments include E. Vanishing first moments alone do NOT imply EI_yz=0.
section_moments = {
    (0, 0): EA, (1, 0): 0, (0, 1): 0,
    (2, 0): EI_edge, (0, 2): EI_flap, (1, 1): EI_yz,
}
section_energy = sp.expand(sum(
    coefficient * section_moments[powers]
    for powers, coefficient in strain_energy_polynomial.terms()
))
equations["Section-integrated energy, before the diagonal bending approximation"] = sp.Eq(
    sp.Symbol("U_section"), section_energy,
)
# Both the paper's final matrix and MR 86 neglect elastic cross-bending coupling.
section_energy_diagonal = section_energy.subs(EI_yz, 0)


#%% Derive the tangent energy about the straight, centrifugally stretched blade
epsilon = sp.Symbol("epsilon", real=True)
u0_x, du_x, dv_x, dw_x, dv_xx, dw_xx, dtheta_x = sp.symbols(
    "u0_x du_x dv_x dw_x dv_xx dw_xx dtheta_x", real=True,
)
perturbed_energy = section_energy_diagonal.subs({
    u_x: u0_x + epsilon * du_x,
    v_x: epsilon * dv_x, w_x: epsilon * dw_x,
    v_xx: epsilon * dv_xx, w_xx: epsilon * dw_xx,
}, simultaneous=True) + half * GJ * (epsilon * dtheta_x)**2
tangent_energy = sp.expand(sp.diff(perturbed_energy, epsilon, 2).subs(epsilon, 0) / 2)
N_c = sp.Function("N_c")(x)
tangent_energy = sp.simplify(tangent_energy.subs(u0_x, N_c / EA))
expected_tangent = half * (
    EA * du_x**2 + EI_edge * dv_xx**2 + EI_flap * dw_xx**2
    + GJ * dtheta_x**2 + N_c * (dv_x**2 + dw_x**2)
)
identities["Centrifugal tangent energy"] = sp.simplify(tangent_energy - expected_tangent)
equations["(8) Quadratic energy of increments about pre-stress"] = sp.Eq(
    sp.Symbol("U_tangent"), sp.Integral(tangent_energy, (x, 0, L)),
)
# Taking the second variation removes the cubic/quartic dynamic terms while
# preserving N_c times the squared bending slopes. No direct torsional Kg remains.


#%% Paper (11)-(18): axial equilibrium and the centrifugal-only LTI stiffness
psi_paper = sp.Function("psi_paper")(t)
body_axial_paper = mass * (Omega**2 * x - g * sp.sin(psi_paper))
N_full_paper = sp.Integral(body_axial_paper.subs(x, r), (r, x, L))
equations["(15)-(17) Axial equilibrium with a free tip"] = sp.Eq(
    sp.diff(sp.Function("N_x")(x, t), x), -body_axial_paper,
)
equations["(17) Centrifugal and gravitational pre-stress"] = sp.Eq(
    sp.Function("N_x")(x, t), N_full_paper,
)
# MR 86 measures x from the blade root and includes the hub/root radius.
centrifugal_tension = sp.Integral(mass.subs(x, r) * Omega**2 * (root_radius + r), (r, x, L))
equations["(18), MR 86: constant centrifugal pre-stress"] = sp.Eq(N_c, centrifugal_tension)
identities["Axial equilibrium"] = sp.simplify(
    sp.diff(centrifugal_tension, x) + mass * Omega**2 * (root_radius + x)
)
identities["Stress-free tip"] = centrifugal_tension.subs(x, L).doit()
# Gravity remains an external force. Coriolis and bending rotary-inertia terms
# are absent from this model's kinetic energy; they are not added here.


#%% MR 86 make_beam_from_windio_yaml: reference-axis and inertia conversions
# windIO section axes: flap=x, edge=y, span=z; the EA is the shear centre (SC).
K11, K22, K16, K26, K33, K44, K55, K66 = sp.symbols("K11 K22 K16 K26 K33 K44 K55 K66")
sc_f, sc_e, cg_f, cg_e = sp.symbols("s_f s_e c_f c_e", real=True)
m_section, I_pitch, I_EA = sp.symbols("m I_pitch I_EA", positive=True)
e_f, e_e = sp.symbols("e_f e_e", real=True)
equations["windIO shear centre"] = sp.Eq(sp.Matrix([sc_f, sc_e]), sp.Matrix([K26 / K22, -K16 / K11]))
equations["windIO diagonal rigidities (axial, flap, edge, torsion)"] = sp.Eq(
    sp.Matrix([sp.Symbol("EA"), sp.Symbol("EI_flap"), sp.Symbol("EI_edge"), sp.Symbol("GJ_SC")]),
    sp.Matrix([K33, K55, K44, K66 - K11 * sc_e**2 - K22 * sc_f**2]),
)
equations["CG offset relative to the EA"] = sp.Eq(
    sp.Matrix([e_f, e_e]), sp.Matrix([cg_f - sc_f, cg_e - sc_e]),
)
equations["Parallel-axis transfer from pitch axis to EA"] = sp.Eq(
    I_EA, I_pitch + m_section * ((cg_f - sc_f)**2 + (cg_e - sc_e)**2 - cg_f**2 - cg_e**2),
)


#%% Paper (20)-(21), MR 86 signs: derive the coupled sectional mass by a Hessian
# Here f=w and e=v. A positive nose-up rotation moves the CG by (-e_e, e_f)*theta.
f_dot, e_dot, u_dot, theta_dot = sp.symbols("f_dot e_dot u_dot theta_dot", real=True)
section_rates = sp.Matrix([f_dot, e_dot, u_dot, theta_dot])
I_cg = I_EA - m_section * (e_f**2 + e_e**2)
kinetic_density = sp.expand(half * (
    m_section * ((f_dot - e_e * theta_dot)**2 + (e_dot + e_f * theta_dot)**2 + u_dot**2)
    + I_cg * theta_dot**2
))
# I_EA already includes the offset. Adding m*(e_f**2+e_e**2) again double counts it.
section_mass = sp.hessian(kinetic_density, section_rates)
equations["Coupled sectional mass in order [flap, edge, axial, torsion]"] = sp.Eq(
    sp.MatrixSymbol("M_section", 4, 4), section_mass,
)
identities["Kinetic energy recovered from the mass Hessian"] = sp.simplify(
    (half * section_rates.T * section_mass * section_rates)[0] - kinetic_density
)


#%% Paper (22)-(29), MR 86 basis: 12 functions for each of the four fields
n_functions, n_retained = 12, 8
n_coordinates = 4 * n_functions
xi = 2 * x / L - 1
bardell = [
    half - sp.Rational(3, 4) * xi + sp.Rational(1, 4) * xi**3,
    (1 - xi - xi**2 + xi**3) / 8,
    half + sp.Rational(3, 4) * xi - sp.Rational(1, 4) * xi**3,
    (-1 - xi + xi**2 + xi**3) / 8,
]
for j in range(5, n_functions + 3):
    bardell.append(sum(
        (-1)**k * sp.factorial2(2 * j - 2 * k - 7) * xi**(j - 2 * k - 1)
        / (2**k * sp.factorial(k) * sp.factorial(j - 2 * k - 1))
        for k in range((j - 1) // 2 + 1)
    ))
bending_basis = sp.Matrix([[sp.expand(value) for value in bardell[2:2 + n_functions]]])
axial_basis = sp.Matrix([[sp.sin((2 * i - 1) * sp.pi * x / (2 * L)) for i in range(1, n_functions + 1)]])
# The paper writes sine functions for torsion. MR 86 instead uses N2,...,N13;
# this permits a root twist slope, enforcing only the essential condition theta(0)=0.
torsion_basis = sp.Matrix([[sp.expand(value) for value in bardell[1:1 + n_functions]]])
identities["Bending root displacement"] = bending_basis.subs(x, 0)
identities["Bending root slope"] = bending_basis.diff(x).subs(x, 0)
identities["Axial root displacement"] = axial_basis.subs(x, 0)
identities["Axial free-tip derivative"] = axial_basis.diff(x).subs(x, L)
identities["Torsion root displacement"] = torsion_basis.subs(x, 0)
equations["First three bending basis functions (MR 86)"] = sp.Eq(
    sp.MatrixSymbol("N_first", 1, 3), bending_basis[:, :3],
)
equations["First three torsion basis functions (MR 86)"] = sp.Eq(
    sp.MatrixSymbol("T_first", 1, 3), torsion_basis[:, :3],
)
# Free-tip bending moment/shear and torsional torque are natural conditions in
# the variational problem; do not constrain every Bardell function at the tip.
q_flap, q_edge, q_axial, q_torsion = (
    sp.MatrixSymbol(name, n_functions, 1) for name in ("q_f", "q_e", "q_u", "q_theta")
)
field_map = sp.BlockDiagMatrix(bending_basis, bending_basis, axial_basis, torsion_basis)
N_row, U_row, T_row = (sp.MatrixSymbol(name, 1, n_functions) for name in ("N(x)", "U(x)", "T(x)"))
q = sp.MatrixSymbol("q", n_coordinates, 1)
equations["Ritz coordinate ordering"] = sp.Eq(q, sp.BlockMatrix([[q_flap], [q_edge], [q_axial], [q_torsion]]))
equations["(22)-(25) Ritz fields, order [w, v, u, theta]"] = sp.Eq(
    sp.MatrixSymbol("fields", 4, 1), sp.BlockDiagMatrix(N_row, N_row, U_row, T_row) * q,
)


#%% Paper (2), (30)-(32): Hamilton -> Lagrange -> the global Ritz matrices
# Hessians of kinetic/strain energy yield M/K. Use generic i,j for legible entries.
Ni, Nj, Ui, Uj, Ti, Tj = (sp.Function(name)(x) for name in ("N_i", "N_j", "U_i", "U_j", "T_i", "T_j"))
offset_flap, offset_edge, polar_inertia = (sp.Function(name)(x) for name in ("e_f", "e_e", "I_EA"))
torsion_factor = sp.Symbol("s_theta", positive=True)
# Paper section 4.1 and MR 86: s_theta=1 for the full model; 10**10 for no torsion.
equations["Torsion stiffness scaling: full model / no torsion"] = sp.Eq(
    sp.Matrix(sp.symbols("s_theta_full s_theta_no_torsion")), sp.Matrix([1, 10**10]),
)
entry_integrands = {
    "M_b[i,j]": mass * Ni * Nj,
    "M_u[i,j]": mass * Ui * Uj,
    "M_theta[i,j]": polar_inertia * Ti * Tj,
    "M_f_theta[i,j]": -mass * offset_edge * Ni * Tj,
    "M_e_theta[i,j]": mass * offset_flap * Ni * Tj,
    "K_f[i,j]": EI_flap * sp.diff(Ni, x, 2) * sp.diff(Nj, x, 2),
    "K_e[i,j]": EI_edge * sp.diff(Ni, x, 2) * sp.diff(Nj, x, 2),
    "K_u[i,j]": EA * sp.diff(Ui, x) * sp.diff(Uj, x),
    "K_theta[i,j]": torsion_factor * GJ * sp.diff(Ti, x) * sp.diff(Tj, x),
    "K_g[i,j]": N_c * sp.diff(Ni, x) * sp.diff(Nj, x),
}
for name, integrand in entry_integrands.items():
    equations[name] = sp.Eq(sp.Symbol(name), sp.Integral(integrand, (x, 0, L)))
M_b, M_u, M_theta, M_ft, M_et, K_f, K_e, K_u, K_theta, K_g = (
    sp.MatrixSymbol(name, n_functions, n_functions)
    for name in ("M_b", "M_u", "M_theta", "M_ft", "M_et", "K_f", "K_e", "K_u", "K_theta", "K_g")
)
zero = sp.ZeroMatrix(n_functions, n_functions)
global_mass = sp.BlockMatrix([
    [M_b, zero, zero, M_ft], [zero, M_b, zero, M_et],
    [zero, zero, M_u, zero], [M_ft.T, M_et.T, zero, M_theta],
])
global_stiffness = sp.BlockDiagMatrix(K_f + K_g, K_e + K_g, K_u, K_theta)
M = sp.MatrixSymbol("M", n_coordinates, n_coordinates)
K = sp.MatrixSymbol("K", n_coordinates, n_coordinates)
equations["(31) Global mass"] = sp.Eq(M, global_mass)
equations["(32) Global stiffness"] = sp.Eq(K, global_stiffness)
# MR 86 uses linear property interpolation and trapezoidal integration on 400
# points; N_c is tabulated on 101 points using 300 integration points per value.
# No K45, material-twist rotation of stiffness or geometric-torsion correction.
q_time = sp.Function("q_j")(t)
qj_dot = sp.Symbol("qj_dot")
Mjj, Kjj = sp.symbols("M_jj K_jj")
lagrangian_one_term = half * Mjj * qj_dot**2 - half * Kjj * q_time**2
lagrange_one_term = (
    sp.diff(sp.diff(lagrangian_one_term, qj_dot).subs(qj_dot, q_time.diff(t)), t)
    - sp.diff(lagrangian_one_term, q_time)
)
equations["Hamilton's principle after time integration by parts (one coordinate)"] = sp.Eq(
    lagrange_one_term, sp.Function("F_j")(t),
)
q_dot, q_ddot = (sp.MatrixSymbol(name, n_coordinates, 1) for name in ("q_dot", "q_ddot"))
F = sp.MatrixSymbol("F", n_coordinates, 1)
C = sp.MatrixSymbol("C", n_coordinates, n_coordinates)
equations["Ritz kinetic energy"] = sp.Eq(sp.MatrixSymbol("T_Ritz", 1, 1), half * q_dot.T * M * q_dot)
equations["Ritz tangent potential energy"] = sp.Eq(sp.MatrixSymbol("U_Ritz", 1, 1), half * q.T * K * q)
equations["(10), (36) Assembled Lagrange equations with classical damping"] = sp.Eq(
    M * q_ddot + C * q_dot + K * q, F,
)


#%% Paper (34)-(40): mass normalization, modal truncation and residual flexibility
Phi = sp.MatrixSymbol("Phi", n_coordinates, n_coordinates)
Lambda = sp.MatrixSymbol("Lambda", n_coordinates, n_coordinates)  # diag(omega_k**2)
Phi_ret = sp.MatrixSymbol("Phi_r", n_coordinates, n_retained)
Phi_ign = sp.MatrixSymbol("Phi_i", n_coordinates, n_coordinates - n_retained)
Lambda_ret = sp.MatrixSymbol("Lambda_r", n_retained, n_retained)
Lambda_ign = sp.MatrixSymbol("Lambda_i", n_coordinates - n_retained, n_coordinates - n_retained)
equations["(34) Generalized eigenproblem"] = sp.Eq(K * Phi, M * Phi * Lambda)
equations["Mass-normalized eigenvectors"] = sp.Eq(Phi.T * M * Phi, sp.Identity(n_coordinates))
equations["Modal stiffness"] = sp.Eq(Phi.T * K * Phi, Lambda)
residual_flexibility = Phi_ign * Lambda_ign**-1 * Phi_ign.T
G_res = sp.MatrixSymbol("G_res", n_coordinates, n_coordinates)
equations["(35) Static residual flexibility"] = sp.Eq(G_res, residual_flexibility)
equations["Equivalent residual flexibility (complete Ritz eigensystem)"] = sp.Eq(
    G_res, K**-1 - Phi_ret * Lambda_ret**-1 * Phi_ret.T,
)
eta, eta_dot, eta_ddot = (sp.MatrixSymbol(name, n_retained, 1) for name in ("eta", "eta_dot", "eta_ddot"))
C_ret = sp.MatrixSymbol("C_r", n_retained, n_retained)
omega_k, zeta_k = sp.symbols("omega_k zeta_k", positive=True)
equations["Classical modal damping"] = sp.Eq(sp.Symbol("C_r[k,k]"), 2 * zeta_k * omega_k)
# MR 86 selects a mode's type by the largest diagonal-block kinetic energy,
# with zeta=(0.03,0.03,0.03,0.06) for flap, edge, axial and torsion. This is
# classical modal damping; these four ratios need not fit one Rayleigh pair.
equations["(39) Dry structural modal system"] = sp.Eq(
    eta_ddot + C_ret * eta_dot + Lambda_ret * eta, Phi_ret.T * F,
)
equations["(40) Retained dynamics plus static correction"] = sp.Eq(q, Phi_ret * eta + G_res * F)
equations["Exact dry static flexibility within the finite Ritz space"] = sp.Eq(
    Phi_ret * Lambda_ret**-1 * Phi_ret.T + G_res, K**-1,
)


#%% MR 86 make_kernel_matrices: point load and motion maps from virtual work
n_points = sp.Symbol("P", integer=True, positive=True)
B = sp.MatrixSymbol("B", n_points, n_functions)  # B[p,i] = N_i(x_p)
A = sp.MatrixSymbol("A_u", n_points, n_functions)  # U_i(x_p)
T = sp.MatrixSymbol("T", n_points, n_functions)  # torsion Bardell functions
W = sp.MatrixSymbol("W", n_points, n_points)  # diag(segment widths Delta_s_p)
point_zero = sp.ZeroMatrix(n_points, n_functions)
H_f = sp.BlockMatrix([[B, point_zero, point_zero, point_zero]])
H_e = sp.BlockMatrix([[point_zero, B, point_zero, point_zero]])
H_u = sp.BlockMatrix([[point_zero, point_zero, A, point_zero]])
H_theta = sp.BlockMatrix([[point_zero, point_zero, point_zero, T]])
Q_f, Q_e, Q_theta = H_f.T * W, H_e.T * W, H_theta.T * W
equations["Virtual work: integrated point loads -> Ritz coordinates"] = sp.Eq(
    sp.MatrixSymbol("Q_load", n_coordinates, 3 * n_points), sp.BlockMatrix([[Q_f, Q_e, Q_theta]]),
)
S_f = sp.MatrixSymbol("S_f", n_points, n_retained)
S_theta = sp.MatrixSymbol("S_theta", n_points, n_retained)
equations["Retained flap point shapes"] = sp.Eq(S_f, H_f * Phi_ret)
equations["Retained nose-up twist point shapes"] = sp.Eq(S_theta, H_theta * Phi_ret)


#%% MR 86 aerodynamic load arms, section rotation and gravity convention
beta, normal_load, tangential_load, moment_ac = sp.symbols("beta f_n f_t m_ac", real=True)
beta_twist, pitch = sp.symbols("beta_twist pitch", real=True)
rotation = sp.Matrix([[sp.cos(beta), -sp.sin(beta)], [sp.sin(beta), sp.cos(beta)]])
section_load = rotation * sp.Matrix([normal_load, tangential_load])
b = sp.Symbol("b", positive=True)  # half chord
a, ac_fraction = sp.symbols("a x_AC_over_c", real=True)
d = a * b  # mid-chord -> EA, positive towards the trailing edge
d_circ = (ac_fraction - half) * 2 * b - d  # EA -> AC
equations["Section angle (feather positive)"] = sp.Eq(beta, beta_twist + pitch)
equations["Normal/tangential -> section flap/edge loads"] = sp.Eq(
    sp.Matrix(sp.symbols("f_f f_e")), section_load,
)
equations["(43), MR 86 sign convention: aerodynamic moment at EA"] = sp.Eq(
    sp.Symbol("m_EA"), moment_ac - d_circ * section_load[0],
)
# Nose-up structural theta is opposite to wiFI's feather-positive dynamic twist.
# The code applies the arm to the full section flap load, and the moment to T.
gravity_section = rotation * sp.Matrix([0, -m_section * g])
equations["In-plane gravity amplitude, multiplied by sin(psi)"] = sp.Eq(
    sp.Matrix(sp.symbols("f_gf f_ge")), gravity_section,
)
equations["Axial gravity amplitude [cos(psi)]"] = sp.Eq(
    sp.Symbol("F_gu[i]"), sp.Integral(-mass * g * Ui, (x, 0, L)),
)
equations["Axial centrifugal force [constant]"] = sp.Eq(
    sp.Symbol("F_cu[i]"), sp.Integral(mass * Omega**2 * (root_radius + x) * Ui, (x, 0, L)),
)
# MR 86 uses cos(psi) for axial gravity and sin(psi) in-plane, a different phase
# from paper (9)/(17). It adds no eccentric gravity torque in the kernel.
F_aero, F_gsin, F_gcos, F_cent = (
    sp.MatrixSymbol(name, n_coordinates, 1) for name in ("F_aero", "F_gsin", "F_gcos", "F_cent")
)
line_f, line_e, line_m, gravity_f, gravity_e = (
    sp.MatrixSymbol(name, n_points, 1) for name in ("f_f", "f_e", "m_EA", "f_gf", "f_ge")
)
equations["Aerodynamic Ritz load"] = sp.Eq(F_aero, Q_f * line_f + Q_e * line_e + Q_theta * line_m)
equations["In-plane gravity Ritz amplitude"] = sp.Eq(F_gsin, Q_f * gravity_f + Q_e * gravity_e)
psi = sp.Symbol("psi", real=True)
held_force = F_aero + F_cent + F_gsin * sp.sin(psi) + F_gcos * sp.cos(psi)
equations["MR 86 physical forcing used for retained/residual response"] = sp.Eq(F, held_force)


#%% Paper (44)-(45) versus MR 86 NonCirculatoryCalculator
rho, V = sp.symbols("rho_air V_rel", positive=True)
h_dot, h_ddot, theta, theta_ddot = sp.symbols("h_dot h_ddot theta theta_ddot", real=True)
gamma_line = sp.pi * rho * b**2
equations["(44) Paper non-circulatory lift per span"] = sp.Eq(
    sp.Symbol("F_L_NC_paper"), gamma_line * (h_ddot + V * theta_dot - d * theta_ddot),
)
equations["(45) Paper non-circulatory moment, as printed"] = sp.Eq(
    sp.Symbol("M_NC_paper"), gamma_line * (V * (h_dot - d * theta_dot) + V**2 * theta - b**2 * theta_ddot / 8),
)
# The endpoint follows the MR's implemented elastic-centre loads, rather than
# silently substituting (45). In particular, its rate part has no V*h_dot or V^2*theta.
ds = sp.Symbol("Delta_s", positive=True)
f_ddot = sp.Symbol("f_ddot", real=True)
gamma = gamma_line * ds
point_NC = gamma * sp.Matrix([
    h_ddot - d * theta_ddot + V * theta_dot,
    d * h_ddot - (b**2 / 8 + d**2) * theta_ddot - V * (b / 2 - d) * theta_dot,
])
point_NC = point_NC.subs(h_ddot, -f_ddot)
point_accelerations = sp.Matrix([f_ddot, theta_ddot])
point_added_mass = -point_NC.jacobian(point_accelerations)
point_rate_force = sp.simplify(point_NC - point_NC.jacobian(point_accelerations) * point_accelerations)
equations["MR 86 integrated NC force and elastic-centre moment"] = sp.Eq(
    sp.Matrix(sp.symbols("F_NC M_NC_EA")), point_NC,
)
equations["Acceleration feedback moved to a constant point added mass"] = sp.Eq(
    sp.MatrixSymbol("M_a_point", 2, 2), point_added_mass,
)
equations["Remaining NC pitch-rate force"] = sp.Eq(
    sp.MatrixSymbol("f_rate_point", 2, 1), point_rate_force,
)
identities["Point added mass symmetry"] = sp.simplify(point_added_mass - point_added_mass.T)
identities["Point added mass determinant"] = sp.simplify(point_added_mass.det() - gamma**2 * b**2 / 8)


#%% Project NC acceleration/rate loads onto the retained dry modes, as in MR 86
# Gamma=diag(pi*rho*b_p^2*Delta_s_p), D=diag(a_p*b_p), J=diag(b_p^2/8).
Gamma, D, J, HalfChord, V_points = (
    sp.MatrixSymbol(name, n_points, n_points) for name in ("Gamma", "D", "J", "B_half", "V_points")
)
added_mass_modal = (
    S_f.T * Gamma * S_f + S_f.T * Gamma * D * S_theta
    + S_theta.T * Gamma * D * S_f + S_theta.T * Gamma * (J + D**2) * S_theta
)
M_a = sp.MatrixSymbol("M_a", n_retained, n_retained)
equations["NonCirculatoryCalculator.compute_added_mass"] = sp.Eq(M_a, added_mass_modal)
P_rate = sp.MatrixSymbol("P_rate", n_retained, n_points)
equations["compute_pitch_rate_force, transposed into column convention"] = sp.Eq(
    P_rate, S_f.T * Gamma - S_theta.T * Gamma * (HalfChord / 2 - D),
)
nc_switch = sp.Symbol("chi_NC", integer=True)  # 1 enabled, 0 disabled
M_eff = sp.MatrixSymbol("M_eff", n_retained, n_retained)
C_eff = sp.MatrixSymbol("C_eff", n_retained, n_retained)
equations["Wet retained modal mass"] = sp.Eq(M_eff, sp.Identity(n_retained) + nc_switch * M_a)
equations["Pitch-rate feedback moved to the left-hand side"] = sp.Eq(
    C_eff, C_ret - nc_switch * P_rate * V_points * S_theta,
)
# NC is projected through retained modal shapes only. The residual correction
# uses the circulatory/gravity/centrifugal load, as in the actual kernel.
# Dry modes decouple the structural system; added mass/rate terms recouple them.


#%% MR 86 endpoint: the actual first-order system advanced by flex_rotor.cu
equations["Implemented retained equation"] = sp.Eq(
    M_eff * eta_ddot + C_eff * eta_dot + Lambda_ret * eta, Phi_ret.T * held_force,
)
state = sp.MatrixSymbol("s", 2 * n_retained, 1)  # [eta, eta_dot]
state_matrix = sp.BlockMatrix([
    [sp.ZeroMatrix(n_retained, n_retained), sp.Identity(n_retained)],
    [-M_eff**-1 * Lambda_ret, -M_eff**-1 * C_eff],
])
force_matrix = sp.BlockMatrix([[sp.ZeroMatrix(n_retained, n_coordinates)], [M_eff**-1 * Phi_ret.T]])
equations["GPU state derivative"] = sp.Eq(
    sp.MatrixSymbol("s_dot", 2 * n_retained, 1), state_matrix * state + force_matrix * held_force,
)
# The above uses column vectors. make_kernel_matrices stores the equivalent
# row-vector maps, e.g. load_to_coordinates @ Phi_ret @ inv(M_eff).T.


#%% Paper 2.3.3, MR 86 RK4: held aerodynamics/relative speed, rotating gravity
Delta_t, max_dt, tau, sub_dt, psi_end = sp.symbols("Delta_t dt_max tau dt_s psi_end", positive=True)
# Paper section 4.1 and MR 86 resources/turbine_data/IEA15MW/SingleTurbine.json
# use dt_max=0.01 s. FlexRotor uses GRAVITY=9.81 m/s**2 in this pinned version.
n_substeps = sp.ceiling(Delta_t / max_dt)
equations["Number of structural substeps"] = sp.Eq(sp.Symbol("n_s"), n_substeps)
equations["Structural timestep"] = sp.Eq(sub_dt, Delta_t / n_substeps)
equations["Gravity azimuth at an RK stage (end-step azimuth supplied)"] = sp.Eq(
    psi, psi_end + (tau - Delta_t) * Omega,
)
# V_points is held from the sampled flow minus the previous point velocities.
# Only the state and gravity phase change at RK stages; the constant added mass
# avoids acceleration prediction/correction at each evaluation of the RHS.
k1, k2, k3, k4 = (sp.MatrixSymbol(name, 2 * n_retained, 1) for name in ("k1", "k2", "k3", "k4"))
stage_offsets = (0, sub_dt / 2, sub_dt / 2, sub_dt)
stage_states = (state, state + sub_dt * k1 / 2, state + sub_dt * k2 / 2, state + sub_dt * k3)
for stage, slope, offset, stage_state in zip(range(1, 5), (k1, k2, k3, k4), stage_offsets, stage_states):
    stage_azimuth = psi_end + (tau + offset - Delta_t) * Omega
    equations[f"RK4 stage {stage}"] = sp.Eq(
        slope, state_matrix * stage_state + force_matrix * held_force.subs(psi, stage_azimuth),
    )
equations["RK4 state update"] = sp.Eq(
    sp.MatrixSymbol("s_next", 2 * n_retained, 1), state + sub_dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6,
)


#%% MR 86 endpoint: residual displacements, rates and output to aerodynamics
residual = G_res * held_force
residual_rate = Omega * sp.diff(residual, psi)
residual_acceleration = Omega**2 * sp.diff(residual, psi, 2)
equations["Implemented reconstructed displacement"] = sp.Eq(q, Phi_ret * eta + residual)
equations["Implemented reconstructed velocity"] = sp.Eq(q_dot, Phi_ret * eta_dot + residual_rate)
equations["Implemented reconstructed acceleration"] = sp.Eq(q_ddot, Phi_ret * eta_ddot + residual_acceleration)
# Residual rates differentiate gravity only; aerodynamics is constant inside a
# coupling step. Load jumps at coupling boundaries are not differentiated.
# Rotate section motion back to normal/tangential, negate nose-up twist for wiFI.
CosBeta, SinBeta = (sp.MatrixSymbol(name, n_points, n_points) for name in ("CosBeta", "SinBeta"))
# CosBeta=diag(cos(beta_p)), SinBeta=diag(sin(beta_p)); angles vary with station.
point_outputs = sp.BlockMatrix([
    [CosBeta * B, SinBeta * B, point_zero, point_zero],
    [-SinBeta * B, CosBeta * B, point_zero, point_zero],
    [point_zero, point_zero, A, point_zero],
    [point_zero, point_zero, point_zero, -T],
])
equations["Output [normal displacement, tangential displacement, axial, feather twist]"] = sp.Eq(
    sp.MatrixSymbol("blade_motion", 4 * n_points, 1), point_outputs * (Phi_ret * eta + residual),
)
equations["Output rates (section angle held throughout the step)"] = sp.Eq(
    sp.MatrixSymbol("blade_velocity", 4 * n_points, 1), point_outputs * (Phi_ret * eta_dot + residual_rate),
)
equations["Output accelerations"] = sp.Eq(
    sp.MatrixSymbol("blade_acceleration", 4 * n_points, 1), point_outputs * (Phi_ret * eta_ddot + residual_acceleration),
)
# Actuator coordinates remain undeformed. Elastic velocities and feather twist
# enter the next aerodynamic calculation; NC loads are absent from fluid forcing.


#%% Print the derivation and verify its exact symbolic identities
print(f"Paper: {paper}\nImplementation: {merge_request}\nRevision: {revision}")
print("MR 86: 12 functions/field, 48 Ritz coordinates, 8 retained modes, 16 states.")
for label, equation in equations.items():
    print(f"\n{label}")
    sp.pprint(equation, use_unicode=False, num_columns=110)
for label, identity in identities.items():
    assert identity == sp.zeros(*identity.shape) if isinstance(identity, sp.MatrixBase) else identity == 0, label
print(f"\nVerified {len(identities)} symbolic identities.")
