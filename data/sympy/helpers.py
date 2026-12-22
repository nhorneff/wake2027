"""Numerical Ritz equilibrium and shared frozen-inflow blade-element loads."""

import json
from math import factorial, prod
import re

import h5py
import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import BSpline, CubicSpline, interp1d
from scipy.linalg import block_diag, lu_factor, lu_solve
from scipy.optimize import root
from scipy.spatial.transform import Rotation
import yaml

from modal_solver_improved import curvature_kernel, rotation_kernel, spin_kernel


# wiFI vortex_based_smearing_correction.py, Pirrung et al. near-wake fits.
NW_N = np.array([[1.01933206359188, -.135668151345576, .395524705910666, .0801822997046969, 44.8347503471217],
    [12.9874512870379, 49.9999999999916, .00235345218088083, 11.3116074964299, 3935.34323353354],
    [-.690159136848837, 101.238775997879, -.00154467589177718, 3.99520376143011, .394541495293350],
    [-.269253409815015, 49.9999999999843, -.00247975579295973, .403642518874381, 1.16610462658971]])
NW_P = np.array([[-1.64636754184988, 8.14821474772595, -12.1784861715161, 5.02652654794305, 21.7713111885100],
    [-.499006672527007, 6.08465268675599, -15.1712005446736, 14.8254135311781, -2.42318681495122],
    [3.90835606394205, -18.7662330478906, 39.1243282362892, -29.4870086106427, -60.2947309276912],
    [-1.60622843516794, 7.42952711674470, -15.8594777074799, 11.6870163960092, -195.060865844227]])


def capture_snapshot(paths, configuration, time):
    run = paths['vf_h2']
    inputs = yaml.load((run/'inputs.yaml').read_text(), Loader=yaml.CSafeLoader)
    info = json.loads((run/'raw_info.json').read_text())
    assert info['status'] == 'completed'
    data = np.load(run/'coupling_diagnostics.npz')
    sample = np.flatnonzero(data['time_in_s'] == time)[-1]
    geometry_time = time-inputs['coupling']['dt_coupling_in_s']
    omega = configuration['rotor_speed']*np.pi/30
    pitch = np.deg2rad(configuration['pitch'])
    orientation = Rotation.from_matrix(inputs['turbine']['h2_orientation'])
    frames, velocities = [], []
    for blade in range(3):
        frame = (orientation*Rotation.from_euler('x',90,degrees=True)
            * Rotation.from_euler('z',-omega*geometry_time)*Rotation.from_euler('x',-90,degrees=True)
            * Rotation.from_euler('y',180-120*blade,degrees=True)
            * Rotation.from_euler('x',inputs['turbine']['cone_in_deg'],degrees=True)
            * Rotation.from_euler('z',-pitch+np.pi/2))
        frames.append(frame.as_matrix())
        velocities.append(frame.inv().apply(data['section_velocity_in_m_s'][sample,:,0,blade].T))
    radial = np.loadtxt(run/'turbine/coupled_radial_wt0.dat', skiprows=4)
    with h5py.File(run/'turbine/coupled_wt0.hdf5') as store:
        descriptions = store['attribute_descriptions'].asstr()[:]
        native = store['block0000/data'][-1]
        columns = [next(i for i,d in enumerate(descriptions) if re.search(
            rf'elastic (?:Deflection|Rotation) blade1 {component} .*s/S=\s*1\.0+',d)) for component in ('Dy','Dx','Rz')]
        target = np.r_[native[columns]*[1,-1,1],
            native[next(i for i,d in enumerate(descriptions) if d.strip()=='Aero rotor power')]*1000,
            native[next(i for i,d in enumerate(descriptions) if d.strip()=='Aero rotor thrust')]*1000]
    np.savez_compressed(paths['snapshot'], time_in_s=time, geometry_time_in_s=geometry_time,
        source_run_id=info['run_id'], source_path=str(run/'coupling_diagnostics.npz'),
        inputs_json=json.dumps(inputs), configuration_json=json.dumps(configuration),
        span_in_m=radial[:,0], velocity_global_in_m_s=data['section_velocity_in_m_s'][sample,:,0],
        velocity_root_in_m_s=np.array(velocities), root_to_global=np.array(frames),
        point_position_in_m=data['point_position_in_m'][sample,:,0],
        native_vf_h2_prediction=target, native_alpha_deg=radial[:,3],
        native_normal_N_m=radial[:,22]*1000, native_tangential_N_m=-radial[:,21]*1000)


def matrix_kernel(kernel, *values):
    return np.stack(np.broadcast_arrays(*kernel(*values)), axis=-1).reshape(-1, 3, 3)


def legendre_basis(span, length, count):
    interior = (1-np.cos(np.linspace(0, np.pi, count-1)))/2
    knots = np.r_[np.zeros(4), interior[1:-1], np.ones(4)]
    spline = BSpline(knots, np.eye(count+1), 3)
    return spline(np.asarray(span)/length)[:,1:], spline.derivative()(np.asarray(span)/length)[:,1:]/length


def bardell_basis(span, length, count):
    polynomials = [Polynomial([.5, -.75, 0, .25]), Polynomial([.125, -.125, -.125, .125]),
                   Polynomial([.5, .75, 0, -.25]), Polynomial([-.125, -.125, .125, .125])]
    for j in range(5, count + 3):
        coefficients = np.zeros(j)
        for k in range((j - 1) // 2 + 1):
            coefficients[j - 2*k - 1] = (-1)**k * prod(range(2*j - 2*k - 7, 0, -2)) / (
                2**k * factorial(k) * factorial(j - 2*k - 1))
        polynomials.append(Polynomial(coefficients))
    xi = 2 * np.asarray(span) / length - 1
    bending = [np.column_stack([p.deriv(d)(xi) * (2/length)**d for p in polynomials[2:count+2]]) for d in range(3)]
    torsion = [np.column_stack([p.deriv(d)(xi) * (2/length)**d for p in polynomials[1:count+1]]) for d in range(2)]
    frequency = (2 * np.arange(count) + 1) * np.pi / (2 * length)
    axial = [np.sin(np.outer(span, frequency)), np.cos(np.outer(span, frequency)) * frequency]
    return bending, torsion, axial


class FrozenRotor:
    def __init__(self, document, configuration, velocities, settings, inputs):
        blade = document['components']['blade']
        self.length = blade['reference_axis']['z']['values'][-1]
        self.root_radius = document['components']['hub']['diameter'] / 2
        self.speed = configuration['rotor_speed'] * np.pi / 30
        self.pitch = np.deg2rad(configuration['pitch'])
        self.cone = np.deg2rad(inputs['turbine']['cone_in_deg'])
        self.axis = Rotation.from_euler('z', self.pitch).apply([np.cos(self.cone), 0, -np.sin(self.cone)])
        self.hub = np.array([0, 0, self.root_radius])
        self.density = inputs['turbine']['density_in_kg_m3']
        self.pitch_rotation = Rotation.from_euler('z', self.pitch).as_matrix()
        angles = (np.arange(settings['aerodynamic_sections']) + .5) * np.pi / settings['aerodynamic_sections']
        self.sections = self.length * (1 - np.cos(angles)) / 2
        self.widths = np.diff(np.r_[0, (self.sections[:-1]+self.sections[1:])/2, self.length])
        self.velocities = velocities
        self.maximum_iterations = settings['maximum_iterations']
        self.load_steps = settings['load_steps']
        self.maximum_increment = settings['maximum_coordinate_increment']
        self.jacobian_step = settings['jacobian_step']
        self.tolerance = settings['equilibrium_tolerance']
        self.n_functions = settings['analysis_functions']
        self.integration_order = settings['integration_order']
        self.sampling_fraction = settings['velocity_sampling_chord_fraction']
        self.properties = blade['structure']['elastic_properties']
        stiffness = self.properties['stiffness_matrix']
        self.stiffness_grid = np.asarray(stiffness['grid']) * self.length
        matrices = np.array([[stiffness[f'K{min(i,j)+1}{max(i,j)+1}'] for j in range(6)] for i in range(6)]).transpose(2, 0, 1)
        self.stiffness = interp1d(self.stiffness_grid, matrices, axis=0)
        inertia = self.properties['inertia_matrix']
        self.inertia = interp1d(np.asarray(inertia['grid']) * self.length,
            np.array([inertia[k] for k in ('mass', 'cm_x', 'cm_y', 'i_edge', 'i_flap', 'i_plr', 'i_cp')]), axis=1)
        shape = blade['outer_shape']
        axis = blade['reference_axis']
        self.prebend = CubicSpline(np.asarray(axis['x']['grid']) * self.length, axis['x']['values'])
        self.sweep = CubicSpline(np.asarray(axis['y']['grid']) * self.length, axis['y']['values'])
        self.twist = interp1d(np.asarray(shape['twist']['grid']) * self.length, np.deg2rad(shape['twist']['values']))
        self.chord = np.interp(self.sections / self.length, shape['chord']['grid'], shape['chord']['values'])
        foils = {f['name']: f for f in document['airfoils']}
        foil_positions = [f['spanwise_position'] * self.length for f in shape['airfoils']]
        self.alpha_grid = np.deg2rad(max((f['polars'][0]['re_sets'][0]['cl']['grid'] for f in foils.values()), key=len))
        self.polars = []
        for coefficient in ('cl', 'cd', 'cm'):
            tables = []
            for f in shape['airfoils']:
                polar = foils[f['name']]['polars'][0]['re_sets'][0][coefficient]
                tables.append(np.interp(np.rad2deg(self.alpha_grid), polar['grid'], polar['values']))
            self.polars.append(interp1d(foil_positions, tables, axis=0)(self.sections))
        ac = np.interp(self.sections, foil_positions, [foils[f['name']]['aerodynamic_center'] for f in shape['airfoils']])
        offset = np.interp(self.sections / self.length, shape['section_offset_y']['grid'], shape['section_offset_y']['values'])
        self.arm = self.chord * ac - offset
        self.sampling_arm = self.chord * self.sampling_fraction - offset
        flow = inputs['flow']
        self.smearing_width = flow['reference_diameter_in_m'] / flow['nodes_per_diameter'] * flow['smearing_width_per_dx_fine']
        radii = self.sections + self.root_radius
        self.vortex_radii = np.r_[self.root_radius, (radii[:-1] + radii[1:])/2, self.root_radius + self.length]
        self.h = self.vortex_radii[None, :] - radii[:, None]
        self.hr = self.h / self.vortex_radii
        phi_circ = np.where(self.hr > 0, np.pi/4 * abs((1 + self.hr/2) * np.log1p(-self.hr)),
                            np.log1p(-self.hr) / (1.5 + np.log1p(-self.hr/2)))
        amplitude = 1 / (4 * np.pi * abs(self.h) * self.hr)
        self.dx, self.dy = 1.359 * amplitude, -.359/4 * amplitude
        self.phi = phi_circ * (self.dx * (-np.expm1(-np.pi/2/phi_circ))
                              + self.dy * (-np.expm1(-2*np.pi/phi_circ))) / (self.dx + self.dy)
        negative_hr = np.minimum(self.hr, 0)
        negative = NW_N[:, 0, None, None] + NW_N[:, 1, None, None] * np.expm1(NW_N[:, 2, None, None]*negative_hr)
        negative += NW_N[:, 3, None, None] * np.expm1(NW_N[:, 4, None, None]*negative_hr)
        positive = NW_P[:, 0, None, None] + self.hr * (NW_P[:, 1, None, None]
            + self.hr * (NW_P[:, 2, None, None] + self.hr * NW_P[:, 3, None, None]))
        self.nw_a = np.where(self.hr < 0, negative, positive)
        self.circulation_difference = np.diff(np.vstack((np.zeros((1, len(radii))), np.eye(len(radii)),
                                                        np.zeros((1, len(radii))))), axis=0)

    def reference(self, span):
        slope = self.prebend(span, 1)
        position = np.column_stack((self.prebend(span), self.sweep(span), span))
        frame = (Rotation.from_rotvec(np.column_stack((0*span, np.arctan(slope), 0*span)))
                 * Rotation.from_rotvec(np.column_stack((0*span, 0*span, -self.twist(span))))).as_matrix()
        metric = np.sqrt(1 + slope**2)
        tangent = np.column_stack((slope, self.sweep(span, 1), np.ones_like(span)))
        return position, frame, metric, tangent

    def coefficients(self, alpha):
        index = np.clip(np.searchsorted(self.alpha_grid, alpha) - 1, 0, len(self.alpha_grid) - 2)
        weight = (alpha - self.alpha_grid[index]) / (self.alpha_grid[index+1] - self.alpha_grid[index])
        station = np.arange(len(alpha))
        values = np.array([p[station,index] * (1-weight) + p[station,index+1] * weight for p in self.polars])
        slopes = (self.polars[0][station,index+1] - self.polars[0][station,index]) / (self.alpha_grid[index+1] - self.alpha_grid[index])
        return values, slopes

    def aerodynamic_loads(self, position, frame, *, mr86=False):
        arm = np.einsum('pij,pj->pi', frame, np.column_stack((0*self.arm, self.arm, 0*self.arm)))
        aero_position = position + arm
        sample_position = position + np.einsum('pij,pj->pi', frame,
            np.column_stack((0*self.sampling_arm, self.sampling_arm, 0*self.sampling_arm)))
        moving_position = position if mr86 else sample_position
        relative = self.velocities - np.cross(self.speed*self.axis, moving_position + self.hub)
        base = relative @ self.pitch_rotation
        vortex_phi = np.interp(self.vortex_radii, self.sections+self.root_radius,
                               np.arctan2(base[:,0], base[:,1]))
        phi = vortex_phi[None, :]
        a = self.nw_a
        k = np.where(self.hr < 0, a[0] + a[1]*np.expm1(a[2]*(np.pi/2-phi)) + a[3]*np.expm1(8*phi-4*np.pi),
                     a[0] + phi*(a[1] + phi*(a[2] + phi*a[3])))
        phi_star = np.clip(k, 0, 1)*.788*abs(self.hr) + (1-np.clip(k, 0, 1))*self.phi
        axial = position @ self.axis
        axial_vortex = interp1d(self.sections+self.root_radius, axial, fill_value='extrapolate')(self.vortex_radii)
        delta = axial_vortex[None, :] - axial[:, None]
        smear = np.exp(-(self.h**2 + (delta*np.cos(phi))**2)/self.smearing_width**2)
        influence = (self.dx + self.dy) * phi_star * smear * (abs(self.h) < 1.82*self.smearing_width)
        normal_map = (influence*np.cos(phi)) @ self.circulation_difference
        tangent_map = (influence*np.sin(phi)) @ self.circulation_difference
        correction_map = np.stack((normal_map, -tangent_map, np.zeros_like(normal_map)), axis=1)
        correction_map = np.einsum('ij,pjk->pik', self.pitch_rotation, correction_map)
        local_map = np.einsum('pji,pjk->pik', frame, correction_map)
        local_base = np.einsum('pji,pj->pi', frame, relative)
        circulation = np.zeros(len(self.sections))
        for _ in range(self.maximum_iterations):
            local = local_base + np.einsum('pij,j->pi', local_map, circulation)
            velocity = np.hypot(local[:,0], local[:,1])
            alpha = np.arctan2(local[:,0], local[:,1])
            (cl, cd, cm), cl_slope = self.coefficients(alpha)
            target = .5*self.chord*velocity*cl
            residual = circulation-target
            if np.max(abs(residual)) < self.tolerance:
                break
            speed_jac = (local[:,0,None]*local_map[:,0] + local[:,1,None]*local_map[:,1]) / velocity[:,None]
            alpha_jac = (local[:,1,None]*local_map[:,0] - local[:,0,None]*local_map[:,1]) / velocity[:,None]**2
            jacobian = np.eye(len(circulation)) - .5*self.chord[:,None]*(cl[:,None]*speed_jac + (velocity*cl_slope)[:,None]*alpha_jac)
            circulation -= np.linalg.solve(jacobian, residual)
        assert np.max(abs(residual)) < self.tolerance, 'Steady near-wake correction did not converge'
        force_local = .5*self.density*self.chord[:,None]*velocity[:,None]*np.column_stack((
            cl*local[:,1]+cd*local[:,0], -cl*local[:,0]+cd*local[:,1], 0*cl))
        force = np.einsum('pij,pj->pi', frame, force_local)
        moment_ac = frame[:,:,2] * (.5*self.density*velocity**2*self.chord**2*cm)[:,None]
        moment = moment_ac + np.cross(arm, force)
        thrust = np.sum((force @ self.axis)*self.widths)
        torque = np.sum(((np.cross(aero_position+self.hub, force)+moment_ac) @ self.axis)*self.widths)
        if mr86:
            torque = np.sum((np.cross(position+self.hub, force) @ self.axis)*self.widths)
        return force, moment, np.array([self.speed*torque, thrust]), np.rad2deg(alpha)


class ImprovedRitz:
    def __init__(self, rotor):
        self.rotor = rotor
        self.count = rotor.n_functions
        self.load_scale = 1.
        knots = np.unique(np.r_[rotor.stiffness_grid,
            rotor.length*(1-np.cos(np.linspace(0,np.pi,self.count-1)))/2])
        nodes, weights = np.polynomial.legendre.leggauss(rotor.integration_order)
        self.span = ((knots[:-1,None]+knots[1:,None])/2 + np.diff(knots)[:,None]*nodes/2).ravel()
        self.weights = (np.diff(knots)[:,None]*weights/2).ravel()
        self.N, self.D = legendre_basis(self.span, rotor.length, self.count)
        self.Na, self.Da = legendre_basis(rotor.sections, rotor.length, self.count)
        self.rotation_N = np.tile(self.N[:,None,:], (1,3,1))
        self.rotation_D = np.tile(self.D[:,None,:], (1,3,1))
        self.aero_rotation_N = np.tile(self.Na[:,None,:], (1,3,1))
        self.tip_rotation_N = np.tile(legendre_basis(np.array([rotor.length]), rotor.length, self.count)[0][:,None,:], (1,3,1))
        self.reference, self.frames, self.metric, self.tangent = rotor.reference(self.span)
        self.stiffness = rotor.stiffness(self.span)
        self.aero_reference, self.aero_frames, _, _ = rotor.reference(rotor.sections)
        inertia = rotor.inertia(self.span)
        self.mass = inertia[0]
        self.offset = np.column_stack((inertia[1], inertia[2], 0*inertia[0]))
        self.inertia_cg = np.zeros((len(self.span),3,3))
        self.inertia_cg[:,0,0] = inertia[3] - self.mass*inertia[2]**2
        self.inertia_cg[:,1,1] = inertia[4] - self.mass*inertia[1]**2
        self.inertia_cg[:,2,2] = inertia[5] - self.mass*(inertia[1]**2+inertia[2]**2)
        self.inertia_cg[:,0,1] = self.inertia_cg[:,1,0] = -inertia[6]+self.mass*inertia[1]*inertia[2]
        self.q = np.zeros(6*self.count)
        # A fixed linear tangent preconditions the equations, without removing
        # any terms from the nonlinear residual solved below.
        base = self.residual(self.q, aerodynamic=False)
        step = 1e-6
        tangent = np.column_stack([(self.residual(self.q+step*e, aerodynamic=False)
            - self.residual(self.q-step*e, aerodynamic=False))/(2*step) for e in np.eye(len(self.q))])
        self.preconditioner = lu_factor(tangent)
        self.q = -lu_solve(self.preconditioner, base)
        self.solved = False

    def residual(self, coordinates, *, aerodynamic=True):
        r = self.rotor
        q = coordinates.reshape(6, self.count).T
        displacement = r.length*self.N @ q[:,:3]
        tangent = self.tangent + r.length*self.D @ q[:,:3]
        angles = np.einsum('pin,ni->pi', self.rotation_N, q[:,3:])
        angle_s = np.einsum('pin,ni->pi', self.rotation_D, q[:,3:]) / self.metric[:,None]
        elastic = matrix_kernel(rotation_kernel, *angles.T)
        spin = matrix_kernel(spin_kernel, *angles.T)
        curvature_jac = matrix_kernel(curvature_kernel, *angles.T, *angle_s.T)
        frame = elastic @ self.frames
        strain = np.column_stack((np.einsum('pji,pj->pi', frame, tangent)/self.metric[:,None] - [0,0,1],
            np.einsum('pji,pjk,pk->pi', self.frames, spin, angle_s)))
        sectional = np.einsum('pij,pj->pi', self.stiffness, strain)
        force = np.einsum('pij,pj->pi', frame, sectional[:,:3])
        m0 = np.einsum('pij,pj->pi', self.frames, sectional[:,3:])
        spin_global = elastic @ spin
        offset = np.einsum('pij,pj->pi', frame, self.offset)
        radius = self.reference + displacement + r.hub + offset
        centrifugal = self.load_scale*self.mass[:,None]*r.speed**2*(radius - (radius @ r.axis)[:,None]*r.axis)
        local_axis = np.einsum('pji,j->pi', frame, r.axis)
        inertia_axis = np.einsum('pij,pjk,pk->pi', frame, self.inertia_cg, local_axis)
        centrifugal_moment = np.cross(offset, centrifugal) + self.load_scale*r.speed**2*np.cross(inertia_axis, r.axis)
        wr = self.weights*self.metric
        translation = r.length*(self.D.T @ (self.weights[:,None]*force) - self.N.T @ (wr[:,None]*centrifugal))
        rotation = -np.einsum('pin,pi,p->ni', self.rotation_N, np.einsum('pji,pj->pi', spin_global, np.cross(tangent, force)), self.weights)
        rotation += np.einsum('pin,pi,p->ni', self.rotation_N, np.einsum('pji,pj->pi', curvature_jac, m0), wr)
        rotation += np.einsum('pin,pi,p->ni', self.rotation_D, np.einsum('pji,pj->pi', spin, m0), self.weights)
        rotation -= np.einsum('pin,pi,p->ni', self.rotation_N, np.einsum('pji,pj->pi', spin_global, centrifugal_moment), wr)
        if aerodynamic:
            aero_angles = np.einsum('pin,ni->pi', self.aero_rotation_N, q[:,3:])
            aero_elastic = matrix_kernel(rotation_kernel, *aero_angles.T)
            aero_frame = aero_elastic @ self.aero_frames
            aero_spin = aero_elastic @ matrix_kernel(spin_kernel, *aero_angles.T)
            position = self.aero_reference + r.length*self.Na @ q[:,:3]
            f, m, self.integrated, self.alpha = r.aerodynamic_loads(position, aero_frame)
            self.force, self.moment = f, m
            translation -= self.load_scale*r.length*self.Na.T @ (r.widths[:,None]*f)
            rotation -= self.load_scale*np.einsum('pin,pi,p->ni', self.aero_rotation_N,
                np.einsum('pji,pj->pi', aero_spin, m), r.widths)
        return np.column_stack((translation, rotation)).T.ravel()

    def solve(self):
        if not self.solved:
            self.q *= 0
        increments = self.rotor.jacobian_step*np.eye(len(self.q))
        for self.load_scale in ([1.] if self.solved else self.rotor.load_steps):
            for _ in range(self.rotor.maximum_iterations):
                residual = lu_solve(self.preconditioner, self.residual(self.q))
                if np.max(abs(residual)) < self.rotor.tolerance:
                    break
                jacobian = np.column_stack([lu_solve(self.preconditioner,
                    self.residual(self.q+delta)-self.residual(self.q-delta)) / (2*self.rotor.jacobian_step)
                    for delta in increments])
                step = np.linalg.solve(jacobian, -residual)
                self.q += step*min(1., self.rotor.maximum_increment/np.max(abs(step)))
            assert np.max(abs(residual)) < self.rotor.tolerance, 'Nonlinear Ritz equilibrium did not converge'
        residual = lu_solve(self.preconditioner, self.residual(self.q))
        assert np.max(abs(residual)) < self.rotor.tolerance, 'Nonlinear Ritz equilibrium did not converge'
        N, _ = legendre_basis(np.array([self.rotor.length]), self.rotor.length, self.count)
        q = self.q.reshape(6, self.count).T
        displacement = self.rotor.length*(N @ q[:,:3])[0]
        elastic = matrix_kernel(rotation_kernel, *np.einsum('pin,ni->pi', self.tip_rotation_N, q[:,3:]).T)[0]
        torsion = Rotation.from_matrix(elastic).as_rotvec()[2]
        self.solved = True
        return np.r_[displacement[:2], np.rad2deg(torsion), self.integrated], float(np.max(abs(residual)))


class MR86Ritz:
    def __init__(self, rotor):
        self.rotor = rotor
        self.count = 12
        r = rotor
        x = np.linspace(0, r.length, 400)
        B, T, U = bardell_basis(x, r.length, self.count)
        self.B, self.T, self.U = bardell_basis(r.sections, r.length, self.count)
        weights = np.r_[np.diff(x)[0]/2, (x[2:]-x[:-2])/2, np.diff(x)[-1]/2]
        K = r.stiffness(x)
        scf, sce = K[:,1,5]/K[:,1,1], -K[:,0,5]/K[:,0,0]
        GJ = K[:,5,5] - K[:,0,0]*sce**2 - K[:,1,1]*scf**2
        tension_grid = np.linspace(0, r.length, 101)
        local_grid = np.array([np.linspace(v, r.length, 300) for v in tension_grid])
        tension = np.trapezoid(r.inertia(local_grid)[0]*r.speed**2*(r.root_radius+local_grid), local_grid, axis=1)
        tension = np.interp(x, tension_grid, tension)
        Kg = B[1].T @ ((weights*tension)[:,None]*B[1])
        self.K = block_diag(B[2].T @ ((weights*K[:,4,4])[:,None]*B[2]) + Kg,
            B[2].T @ ((weights*K[:,3,3])[:,None]*B[2]) + Kg,
            U[1].T @ ((weights*K[:,2,2])[:,None]*U[1]), T[1].T @ ((weights*GJ)[:,None]*T[1]))
        self.factor = lu_factor(self.K)
        self.axial_force = U[0].T @ (weights*r.inertia(x)[0]*r.speed**2*(r.root_radius+x))
        Ks = r.stiffness(r.sections)
        self.shear_center = np.column_stack((Ks[:,1,5]/Ks[:,1,1], -Ks[:,0,5]/Ks[:,0,0], np.zeros(len(r.sections))))
        self.q = np.zeros(4*self.count)

    def residual(self, coordinates):
        r = self.rotor
        q = coordinates.reshape(4, self.count)
        theta = self.T[0] @ q[3]
        position = np.column_stack((0*r.sections, 0*r.sections, r.sections))
        frame = Rotation.from_rotvec(np.column_stack((0*theta, 0*theta, theta-r.twist(r.sections)))).as_matrix()
        force, moment, self.integrated, self.alpha = r.aerodynamic_loads(position, frame, mr86=True)
        # MR86 projects in the fixed *material* frame, using geometric twist
        # and pitch only; dynamic twist enters its aerodynamic incidence.
        material = Rotation.from_rotvec(np.column_stack((0*theta, 0*theta, -r.twist(r.sections)))).as_matrix()
        section_force = np.einsum('pji,pj->pi', material, force)
        arm_root = np.einsum('pij,pj->pi', frame, np.column_stack((0*theta, r.arm, 0*theta)))
        moment_ac = moment[:,2] - np.cross(arm_root, force)[:,2]
        section_moment = moment_ac - (r.arm-self.shear_center[:,1])*section_force[:,0]
        load = np.r_[self.B[0].T @ (r.widths*section_force[:,0]),
                     self.B[0].T @ (r.widths*section_force[:,1]), self.axial_force,
                     self.T[0].T @ (r.widths*section_moment)]
        self.force, self.moment = force, moment
        return coordinates-lu_solve(self.factor, load)

    def solve(self):
        solution = root(self.residual, self.q, tol=self.rotor.tolerance)
        self.q = solution.x
        residual = self.residual(self.q)
        assert np.max(abs(residual)) < self.rotor.tolerance, solution.message
        B, T, U = bardell_basis(np.array([self.rotor.length]), self.rotor.length, self.count)
        q = self.q.reshape(4, self.count)
        displacement = Rotation.from_euler('z', -float(self.rotor.twist(self.rotor.length))).apply(
            [(B[0]@q[0])[0], (B[0]@q[1])[0], (U[0]@q[2])[0]])
        return np.r_[displacement[:2], np.rad2deg((T[0]@q[3])[0]), self.integrated], float(np.max(abs(residual)))
