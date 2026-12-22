"""Run `python modal_solver_improved.py` to inspect the retained beam equations.

Run `python test_modal_solver_improved.py` for the frozen-inflow comparison;
its inputs are in modal_solver_improved.yaml. NumPy, SciPy and SymPy are required.
"""

import sympy as sp


#%% Paper (5), before discarding cross products or taking a second variation
half = sp.Rational(1, 2)
ux, vx, wx, vxx, wxx, tx = sp.symbols("u_x v_x w_x v_xx w_xx theta_x", real=True)
EA, Ey, Ez, Eyy, Ezz, Eyz, GJ = sp.symbols("EA ES_y ES_z EI_edge EI_flap EI_yz GJ", real=True)
y, z = sp.symbols("y z", real=True)
strain = ux - y * vxx - z * wxx + half * (vx**2 + wx**2)
moments = {(0, 0): EA, (1, 0): Ey, (0, 1): Ez,
           (2, 0): Eyy, (0, 2): Ezz, (1, 1): Eyz}
section_energy = sp.expand(sum(coefficient * moments[powers]
    for powers, coefficient in sp.Poly(half * strain**2, y, z).terms()) + half * GJ * tx**2)
extension = ux + half * (vx**2 + wx**2)
identities = {"Untruncated section energy": sp.expand(section_energy - (
    half * EA * extension**2 - extension * (Ey * vxx + Ez * wxx)
    + half * Eyy * vxx**2 + half * Ezz * wxx**2 + Eyz * vxx * wxx + half * GJ * tx**2))}
equations = {"Paper (5): retain the cubic, quartic and cross-bending terms":
             sp.Eq(sp.Symbol("U_section"), section_energy)}
# Nonzero first moments about a shear/pitch axis must also be retained. Merely
# adding the quartic term while fixing u=0 creates artificial membrane stiffening.


#%% Finite rotations extend that strain beyond the von Karman approximation
# r=r0+u, R=E(a) R0; R0 contains material twist and initial axis curvature.
# All six windIO strains and all 21 independent stiffness entries are retained.
ax, ay, az = angles = sp.Matrix(sp.symbols("a_x a_y a_z", real=True))
rates = sp.Matrix(sp.symbols("a_x_s a_y_s a_z_s", real=True))
Rx = sp.rot_axis1(-ax)
Ry = sp.rot_axis2(-ay)
Rz = sp.rot_axis3(-az)
elastic_rotation = Rz * Ry * Rx
spin_columns = []
for angle in angles:
    skew = sp.simplify(sp.diff(elastic_rotation, angle) * elastic_rotation.T)
    spin_columns.append(sp.Matrix([skew[2, 1], skew[0, 2], skew[1, 0]]))
spatial_spin = sp.Matrix.hstack(*spin_columns)
body_spin = sp.simplify(elastic_rotation.T * spatial_spin)
curvature_jacobian = (body_spin * rates).jacobian(angles)
identities["Exact rotation orthogonality"] = sp.simplify(elastic_rotation.T * elastic_rotation - sp.eye(3))
identities["Virtual rotation and angular velocity use the same map"] = sp.simplify(
    spatial_spin - elastic_rotation * body_spin)

R0 = sp.MatrixSymbol("R_0", 3, 3)
r_s = sp.MatrixSymbol("r_s", 3, 1)
a_s = sp.MatrixSymbol("a_s", 3, 1)
e3 = sp.Matrix([0, 0, 1])
gamma = R0.T * elastic_rotation.T * r_s - e3
kappa = R0.T * body_spin * a_s
strain6 = sp.BlockMatrix([[gamma], [kappa]])
Ks = sp.MatrixSymbol("K_section_full", 6, 6)
equations["Exact shear/extension and elastic curvature, s = reference arc length"] = sp.Eq(
    sp.MatrixSymbol("epsilon", 6, 1), strain6)
equations["Full sectional elastic energy"] = sp.Eq(
    sp.MatrixSymbol("U_density", 1, 1), half * strain6.T * Ks * strain6)
equations["Spatial virtual rotation"] = sp.Eq(sp.MatrixSymbol("delta_phi", 3, 1),
    spatial_spin * sp.MatrixSymbol("delta_a", 3, 1))


#%% Rotating kinetic energy: displaced mass, CG eccentricity and rotary inertia
r_cg = sp.MatrixSymbol("r_CG", 3, 1)
v_cg = sp.MatrixSymbol("v_CG_relative", 3, 1)
omega = sp.MatrixSymbol("Omega_root", 3, 1)
omega_rel = sp.MatrixSymbol("omega_relative", 3, 1)
I_cg = sp.MatrixSymbol("I_CG_spatial", 3, 3)
m = sp.Symbol("m", positive=True)
v_absolute = sp.Matrix(v_cg) + sp.Matrix(omega).cross(sp.Matrix(r_cg))
w_absolute = omega_rel + omega
equations["Kinetic energy including rotation and eccentricity"] = sp.Eq(
    sp.MatrixSymbol("T_density", 1, 1),
    half * m * v_absolute.T * v_absolute + half * w_absolute.T * I_cg * w_absolute)
# The steady rotating-frame potential is U-T(Omega), not U plus a separately
# prescribed geometric stiffness. Its Hessian supplies centrifugal stiffening
# without double counting it. Keeping T also retains Coriolis/gyroscopic terms.


#%% A Ritz reduction still applies; the coefficients now satisfy nonlinear EOM
s, L = sp.symbols("s L", positive=True)
xi = 2 * s / L - 1
basis = [s / L] + [(sp.legendre(j + 1, xi) - sp.legendre(j - 1, xi)) / (2 * (2 * j + 1))
                   for j in range(1, 12)]
identities["Ritz essential root conditions"] = sp.Matrix(basis).subs(s, 0)
# Displacements and elastic rotations vanish at the root; natural tip force
# and moment conditions follow from virtual work. Shear is no longer suppressed.
q = sp.MatrixSymbol("q", 72, 1)
qdot = sp.MatrixSymbol("q_dot", 72, 1)
qddot = sp.MatrixSymbol("q_ddot", 72, 1)
M = sp.MatrixSymbol("M(q)", 72, 72)
h = sp.MatrixSymbol("h(q,q_dot,Omega)", 72, 1)
fint = sp.MatrixSymbol("dU_dq", 72, 1)
faero = sp.MatrixSymbol("Q_aero(q,V_frozen)", 72, 1)
equations["Unlinearized modal equations"] = sp.Eq(M * qddot + h + fint, faero)
equations["Steady equilibrium; no dry modal truncation"] = sp.Eq(
    fint - sp.MatrixSymbol("dT_Omega_dq", 72, 1), faero)
equations["Optional modes about the converged equilibrium"] = sp.Eq(
    sp.MatrixSymbol("K_tangent", 72, 72) * sp.MatrixSymbol("Phi", 72, 72),
    M * sp.MatrixSymbol("Phi", 72, 72) * sp.MatrixSymbol("Lambda", 72, 72))
# A load-dependent tangent may be nonsymmetric. The old constant dry modes and
# residual matrix cannot simply be reused after restoring nonlinear terms.


#%% Compile exactly these rotation/strain derivatives for the numerical test
rotation_kernel = sp.lambdify(tuple(angles), list(elastic_rotation), "numpy", cse=True)
spin_kernel = sp.lambdify(tuple(angles), list(body_spin), "numpy", cse=True)
curvature_kernel = sp.lambdify(tuple(angles) + tuple(rates), list(curvature_jacobian), "numpy", cse=True)
for label, identity in identities.items():
    assert identity == sp.zeros(*identity.shape) if isinstance(identity, sp.MatrixBase) else identity == 0, label
print(f"Improved derivation: verified {len(identities)} exact identities; full sectional stiffness and finite rotations.")
