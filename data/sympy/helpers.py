"""Numerical Ritz equilibrium and shared frozen-inflow blade-element loads."""

import json
from hashlib import sha256
from math import factorial, prod
import re

import h5py
import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import BSpline, CubicSpline, interp1d
from scipy.linalg import block_diag, lu_factor, lu_solve
from scipy.optimize import root
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial.transform import Rotation
from scipy.integrate import cumulative_trapezoid
from wetb.hawc2.ae_file import AEFile
from wetb.hawc2.pc_file import PCFile
import yaml

from wake2027.data.sympy.sympy_ritz6 import rotation_kernel, spin_kernel, strain_kernel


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
    body = re.search(r'begin main_body;\s*name\s+blade1;(.*?)end main_body;',
                     (run/'geometry.htc').read_text(), re.S).group(1)
    c2def = np.array([[float(x) for x in line.split()] for line in re.findall(r'\bsec\s+\d+\s+([^;]+);', body)])
    polar = PCFile(paths['hawc2_polars'])
    thickness, profiles = polar.pc_sets[1]
    alpha_grid = np.arange(-180.,180.)
    polar_table = np.array([[np.interp(alpha_grid,profile[:,0],profile[:,j])
                            for j in (1,2,3)] for profile in profiles]).transpose(0,2,1)
    with h5py.File(run/'turbine/coupled_wt0.hdf5') as store:
        descriptions = store['attribute_descriptions'].asstr()[:]
        native = store['block0000/data'][-1]
        native_time = float(store['block0000'].attrs['time_start'][0]
            +(len(store['block0000/data'])-1)*store['block0000'].attrs['time_step'][0])
        assert np.isclose(native_time,time)
        columns = [next(i for i,d in enumerate(descriptions) if re.search(
            rf'elastic (?:Deflection|Rotation) blade1 {component} .*s/S=\s*1\.0+',d)) for component in ('Dy','Dx','Rz')]
        target = np.r_[native[columns]*[1,-1,1],
            native[next(i for i,d in enumerate(descriptions) if d.strip()=='Aero rotor power')]*1000,
            native[next(i for i,d in enumerate(descriptions) if d.strip()=='Aero rotor thrust')]*1000]
        stations = {}
        for column,description in enumerate(descriptions):
            match = re.match(r'elastic (?:Deflection|Rotation) blade1 (Dy|Dx|Rz|Dz) .*s=\s*([-+0-9.eE]+)\[m\]',description)
            if match:
                component,station = match.groups()
                stations.setdefault(float(station),{})[component] = column
        structural_span,channels = zip(*sorted(stations.items()))
        deflections = native[[[row[k] for k in ('Dy','Dx','Rz','Dz')] for row in channels]]*[1,-1,1,1]
    np.savez_compressed(paths['snapshot'], time_in_s=time, geometry_time_in_s=geometry_time,
        source_run_id=info['run_id'], source_path=str(run/'coupling_diagnostics.npz'),
        source_diagnostics_sha256=sha256((run/'coupling_diagnostics.npz').read_bytes()).hexdigest(),
        source_turbine_sha256=sha256(paths['turbine'].read_bytes()).hexdigest(),
        native_target_time_in_s=native_time,
        native_structural_span_in_m=np.asarray(structural_span),native_deflections=deflections,
        inputs_json=json.dumps(inputs), configuration_json=json.dumps(configuration),
        span_in_m=radial[:,0], velocity_global_in_m_s=data['section_velocity_in_m_s'][sample,:,0],
        velocity_root_in_m_s=np.array(velocities), root_to_global=np.array(frames),
        point_position_in_m=data['point_position_in_m'][sample,:,0],
        native_vf_h2_prediction=target, native_alpha_deg=radial[:,3],
        native_induction_RP_m_s=radial[:,13:15],
        native_c2def=c2def, native_stiffness=np.loadtxt(paths['hawc2_stiffness'],skiprows=3),
        native_chord_in_m=radial[:,10],
        native_ae=AEFile(paths['hawc2_aero']).ae_sets[1], native_polar_alpha_deg=alpha_grid,
        native_polar_thickness=thickness, native_polar_table=polar_table,
        native_cl_cd_cm=radial[:,5:8],
        native_normal_N_m=radial[:,22]*1000, native_tangential_N_m=-radial[:,21]*1000)


def hawc2_blade(document, snapshot):
    # FPM matrices are about the elastic centre in principal axes. Undo the
    # structural-pitch rotation, transfer them to C1/2, then change H2 axes
    # (edge, flap, span) to (flap, -edge, span). Both solvers use this same beam.
    c2 = snapshot['native_c2def']
    span = np.r_[0,np.cumsum(np.linalg.norm(np.diff(c2[:,:3],axis=0),axis=1))]
    length = span[-1]
    st = snapshot['native_stiffness']
    printed = np.zeros((len(st),6,6))
    printed[:,np.triu_indices(6)[0],np.triu_indices(6)[1]] = st[:,9:]
    printed += np.triu(printed,1).transpose(0,2,1)
    rotation = Rotation.from_rotvec(np.column_stack((0*st[:,0],0*st[:,0],np.deg2rad(st[:,6])))).as_matrix()
    rotation6 = np.zeros_like(printed)
    rotation6[:,:3,:3] = rotation6[:,3:,3:] = rotation
    K = rotation6 @ printed @ rotation6.transpose(0,2,1)
    transfer = np.broadcast_to(np.eye(6),K.shape).copy()
    transfer[:,0,5], transfer[:,1,5] = -st[:,8], st[:,7]
    transfer[:,2,3], transfer[:,2,4] = st[:,8], -st[:,7]
    K = transfer.transpose(0,2,1) @ K @ transfer
    axis = Rotation.from_euler('z',90,degrees=True).as_matrix()
    axis6 = block_diag(axis,axis)
    K = axis6.T @ K @ axis6
    inertia = np.zeros((len(st),3,3))
    inertia[:,0,0], inertia[:,1,1] = st[:,1]*st[:,4]**2, st[:,1]*st[:,5]**2
    inertia[:,2,2] = inertia[:,0,0]+inertia[:,1,1]
    inertia = axis.T @ (rotation @ inertia @ rotation.transpose(0,2,1)) @ axis
    cm_x, cm_y = st[:,3], -st[:,2]
    grid = (st[:,0]/st[-1,0]).tolist()
    properties = dict(stiffness_matrix={'grid':grid, **{f'K{i+1}{j+1}':K[:,i,j].tolist()
        for i in range(6) for j in range(i,6)}}, inertia_matrix=dict(grid=grid,
        mass=st[:,1].tolist(),cm_x=cm_x.tolist(),cm_y=cm_y.tolist(),
        i_edge=(inertia[:,0,0]+st[:,1]*cm_y**2).tolist(),
        i_flap=(inertia[:,1,1]+st[:,1]*cm_x**2).tolist(),
        i_plr=(inertia[:,2,2]+st[:,1]*(cm_x**2+cm_y**2)).tolist(),
        i_cp=(-inertia[:,0,1]+st[:,1]*cm_x*cm_y).tolist()))
    blade = dict(document['components']['blade'])
    shape = dict(blade['outer_shape'])
    shape['twist'] = dict(grid=(span/length).tolist(),values=(-c2[:,3]).tolist())
    shape['chord'] = dict(grid=(snapshot['span_in_m']/length).tolist(),values=snapshot['native_chord_in_m'].tolist())
    shape['section_offset_y'] = dict(grid=shape['chord']['grid'],values=(snapshot['native_chord_in_m']/2).tolist())
    blade.update(reference_length=length, outer_shape=shape,
        frame_reference_axis=document['components']['blade']['reference_axis'],
        reference_axis={name:dict(grid=(span/length).tolist(),values=value.tolist())
                        for name,value in zip(('x','y','z'),(c2[:,1],-c2[:,0],c2[:,2]))},
        structure=dict(elastic_properties=properties))
    return {**document,'components':{**document['components'],'blade':blade}}


def matrix_kernel(kernel, *values):
    return np.stack(np.broadcast_arrays(*kernel(*values)), axis=-1).reshape(-1, 3, 3)


def reference_frame(tangent,twist):
    transverse = np.hypot(tangent[:,0],tangent[:,1])
    angle = np.arctan2(transverse,tangent[:,2])
    bend = np.column_stack((-tangent[:,1],tangent[:,0],0*twist))
    bend *= np.divide(angle,transverse,out=np.ones_like(angle),where=transverse>0)[:,None]
    return (Rotation.from_rotvec(bend)*Rotation.from_rotvec(np.column_stack((0*twist,0*twist,-twist)))).as_matrix()


def spline_basis(span, length, knots, degree):
    spline = BSpline(knots, np.eye(len(knots)-degree-1), degree)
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
    def __init__(self, document, configuration, velocities, settings, inputs, snapshot):
        blade = document['components']['blade']
        self.length = blade['reference_length']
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
        self.spline_degree = settings['spline_degree']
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
        self.axial_reference = CubicSpline(np.asarray(axis['z']['grid']) * self.length, axis['z']['values'])
        self.frame_axis = [CubicSpline(np.asarray(blade['frame_reference_axis'][k]['grid'])*self.length,
                                      blade['frame_reference_axis'][k]['values']) for k in ('x','y','z')]
        self.twist = interp1d(np.asarray(shape['twist']['grid']) * self.length, np.deg2rad(shape['twist']['values']))
        self.chord = np.interp(self.sections / self.length, shape['chord']['grid'], shape['chord']['values'])
        grid = np.linspace(0,self.length,2001)
        arc = cumulative_trapezoid(self.reference(grid)[2],grid,initial=0)
        self.section_arc = np.interp(self.sections,grid,arc)
        ae = snapshot['native_ae']
        thickness = np.interp(self.section_arc,ae[:,0],ae[:,2])
        table = interp1d(snapshot['native_polar_thickness'],snapshot['native_polar_table'],axis=0,
                        fill_value='extrapolate')(thickness)
        self.alpha_grid = np.deg2rad(snapshot['native_polar_alpha_deg'])
        self.polars = [table[:,:,i] for i in range(3)]
        ac = settings['aerodynamic_center_fraction']
        offset = np.interp(self.sections / self.length, shape['section_offset_y']['grid'], shape['section_offset_y']['values'])
        self.arm = self.chord * ac - offset
        self.sampling_arm = self.chord * self.sampling_fraction - offset

    def reference(self, span):
        position = np.column_stack((self.prebend(span),self.sweep(span),self.axial_reference(span)))
        tangent = np.column_stack((self.prebend(span,1),self.sweep(span,1),self.axial_reference(span,1)))
        frame_tangent = np.column_stack([axis(span,1) for axis in self.frame_axis])
        frame = reference_frame(frame_tangent,self.twist(span))
        metric = np.linalg.norm(tangent,axis=1)
        return position, frame, metric, tangent

    def aerodynamic_frame(self,span):
        tangent = np.column_stack((self.prebend(span,1),self.sweep(span,1),self.axial_reference(span,1)))
        return reference_frame(tangent,self.twist(span))

    def coefficients(self, alpha):
        index = np.clip(np.searchsorted(self.alpha_grid, alpha) - 1, 0, len(self.alpha_grid) - 2)
        weight = (alpha - self.alpha_grid[index]) / (self.alpha_grid[index+1] - self.alpha_grid[index])
        station = np.arange(len(alpha))
        values = np.array([p[station,index] * (1-weight) + p[station,index+1] * weight for p in self.polars])
        return values

    def aerodynamic_loads(self, position, frame, *, mr86=False):
        arm = np.einsum('pij,pj->pi', frame, np.column_stack((0*self.arm, self.arm, 0*self.arm)))
        aero_position = position + arm
        sample_position = position + np.einsum('pij,pj->pi', frame,
            np.column_stack((0*self.sampling_arm, self.sampling_arm, 0*self.sampling_arm)))
        moving_position = position if mr86 else sample_position
        relative = self.velocities - np.cross(self.speed*self.axis, moving_position + self.hub)
        local = np.einsum('pji,pj->pi', frame, relative)
        velocity = np.hypot(local[:,0], local[:,1])
        alpha = np.arctan2(local[:,0], local[:,1])
        cl, cd, cm = self.coefficients(alpha)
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
        degree = rotor.spline_degree
        interior = (1-np.cos(np.linspace(0,np.pi,rotor.n_functions-degree+2)))/2
        self.basis_knots = np.r_[np.zeros(degree+1),interior[1:-1],np.ones(degree+1)]
        self.count = len(self.basis_knots)-degree-2
        self.load_scale = 1.
        knots = np.unique(np.r_[rotor.stiffness_grid,rotor.length*self.basis_knots])
        nodes, weights = np.polynomial.legendre.leggauss(rotor.integration_order)
        self.span = ((knots[:-1,None]+knots[1:,None])/2 + np.diff(knots)[:,None]*nodes/2).ravel()
        self.weights = (np.diff(knots)[:,None]*weights/2).ravel()
        self.N, self.D = spline_basis(self.span, rotor.length, self.basis_knots, degree)
        self.Na, self.Da = spline_basis(rotor.sections, rotor.length, self.basis_knots, degree)
        self.rotation_N = np.tile(self.N[:,None,:], (1,3,1))
        self.rotation_D = np.tile(self.D[:,None,:], (1,3,1))
        self.aero_rotation_N = np.tile(self.Na[:,None,:], (1,3,1))
        self.tip_rotation_N = np.tile(spline_basis(np.array([rotor.length]), rotor.length, self.basis_knots, degree)[0][:,None,:], (1,3,1))
        self.reference, self.frames, self.metric, self.tangent = rotor.reference(self.span)
        self.stiffness = rotor.stiffness(self.span)
        self.aero_reference, self.aero_frames, _, _ = rotor.reference(rotor.sections)
        self.aero_frames = rotor.aerodynamic_frame(rotor.sections)
        inertia = rotor.inertia(self.span)
        self.mass = inertia[0]
        self.offset = np.column_stack((inertia[1], inertia[2], 0*inertia[0]))
        self.inertia_cg = np.zeros((len(self.span),3,3))
        self.inertia_cg[:,0,0] = inertia[3] - self.mass*inertia[2]**2
        self.inertia_cg[:,1,1] = inertia[4] - self.mass*inertia[1]**2
        self.inertia_cg[:,2,2] = inertia[5] - self.mass*(inertia[1]**2+inertia[2]**2)
        self.inertia_cg[:,0,1] = self.inertia_cg[:,1,0] = -inertia[6]+self.mass*inertia[1]*inertia[2]
        self.q = np.zeros(6*self.count)
        support = ((self.N!=0)|(self.D!=0)).astype(int)
        aero_support = ((self.Na!=0)|(self.Da!=0)).astype(int)
        pattern = (support.T @ support + aero_support.T @ aero_support)>0
        self.jacobian_rows, self.jacobian_columns = np.nonzero(np.tile(pattern,(6,6)))
        self.colors = np.repeat(np.arange(6),self.count)*(2*degree+1) + np.tile(np.arange(self.count)%(2*degree+1),6)
        # A fixed linear tangent preconditions the equations, without removing
        # any terms from the nonlinear residual solved below.
        self.preconditioner = splu(self.jacobian(self.q,aerodynamic=False))
        self.solved = False

    def jacobian(self, coordinates, *, aerodynamic=True):
        values = np.empty(len(self.jacobian_rows))
        for color in np.unique(self.colors):
            delta = self.rotor.jacobian_step*(self.colors==color)
            difference = (self.residual(coordinates+delta,aerodynamic=aerodynamic)
                -self.residual(coordinates-delta,aerodynamic=aerodynamic))/(2*self.rotor.jacobian_step)
            selected = self.colors[self.jacobian_columns]==color
            values[selected] = difference[self.jacobian_rows[selected]]
        return csc_matrix((values,(self.jacobian_rows,self.jacobian_columns)),shape=(len(coordinates),len(coordinates)))

    def residual(self, coordinates, *, aerodynamic=True):
        r = self.rotor
        q = coordinates.reshape(6, self.count).T
        displacement = r.length*self.N @ q[:,:3]
        tangent = self.tangent + r.length*self.D @ q[:,:3]
        angles = np.einsum('pin,ni->pi', self.rotation_N, q[:,3:])
        angle_s = np.einsum('pin,ni->pi', self.rotation_D, q[:,3:]) / self.metric[:,None]
        elastic = matrix_kernel(rotation_kernel, *angles.T)
        spin = matrix_kernel(spin_kernel, *angles.T)
        frame = elastic @ self.frames
        compiled = strain_kernel(*(tangent/self.metric[:,None]).T,*angles.T,*angle_s.T,
            *(self.tangent/self.metric[:,None]).T,*self.frames.reshape(-1,9).T)
        compiled = np.stack(np.broadcast_arrays(*compiled),axis=-1)
        strain = compiled[:,:6]
        sectional = np.einsum('pij,pj->pi', self.stiffness, strain)
        local_gradient = np.einsum('pij,pi->pj',compiled[:,6:].reshape(-1,6,9),sectional)
        spin_global = elastic @ spin
        offset = np.einsum('pij,pj->pi', frame, self.offset)
        radius = self.reference + displacement + r.hub + offset
        centrifugal = self.load_scale*self.mass[:,None]*r.speed**2*(radius - (radius @ r.axis)[:,None]*r.axis)
        local_axis = np.einsum('pji,j->pi', frame, r.axis)
        inertia_axis = np.einsum('pij,pjk,pk->pi', frame, self.inertia_cg, local_axis)
        centrifugal_moment = np.cross(offset, centrifugal) + self.load_scale*r.speed**2*np.cross(inertia_axis, r.axis)
        wr = self.weights*self.metric
        translation = r.length*(self.D.T @ (self.weights[:,None]*local_gradient[:,:3]) - self.N.T @ (wr[:,None]*centrifugal))
        rotation = np.einsum('pin,pi,p->ni',self.rotation_N,local_gradient[:,3:6],wr)
        rotation += np.einsum('pin,pi,p->ni',self.rotation_D,local_gradient[:,6:9],self.weights)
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
        for self.load_scale in ([1.] if self.solved else self.rotor.load_steps):
            for _ in range(self.rotor.maximum_iterations):
                force = self.residual(self.q)
                residual = self.preconditioner.solve(force)
                if np.max(abs(residual)) < self.rotor.tolerance:
                    break
                step = spsolve(self.jacobian(self.q),-force)
                self.q += step*min(1., self.rotor.maximum_increment/np.max(abs(step)))
            assert np.max(abs(residual)) < self.rotor.tolerance, 'Nonlinear Ritz equilibrium did not converge'
        residual = self.preconditioner.solve(self.residual(self.q))
        assert np.max(abs(residual)) < self.rotor.tolerance, 'Nonlinear Ritz equilibrium did not converge'
        N, _ = spline_basis(np.array([self.rotor.length]), self.rotor.length, self.basis_knots, self.rotor.spline_degree)
        q = self.q.reshape(6, self.count).T
        displacement = self.rotor.length*(N @ q[:,:3])[0]
        elastic = matrix_kernel(rotation_kernel, *np.einsum('pin,ni->pi', self.tip_rotation_N, q[:,3:]).T)[0]
        orientation_increment = Rotation.from_matrix(elastic).as_rotvec()
        self.displacement = self.rotor.length*self.Na @ q[:,:3]
        elastic_at_sections = matrix_kernel(rotation_kernel,*np.einsum('pin,ni->pi',self.aero_rotation_N,q[:,3:]).T)
        self.torsion = np.rad2deg(Rotation.from_matrix(elastic_at_sections).as_rotvec()[:,2])
        self.solved = True
        return np.r_[displacement[:2], np.rad2deg(orientation_increment[2]), self.integrated], float(np.max(abs(residual)))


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
        tabulated = r.stiffness(r.stiffness_grid)
        scf, sce = tabulated[:,1,5]/tabulated[:,1,1], -tabulated[:,0,5]/tabulated[:,0,0]
        GJ = np.interp(x,r.stiffness_grid,tabulated[:,5,5]-tabulated[:,0,0]*sce**2-tabulated[:,1,1]*scf**2)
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
        self.shear_center = np.column_stack((np.interp(r.sections,r.stiffness_grid,scf),
            np.interp(r.sections,r.stiffness_grid,sce),np.zeros(len(r.sections))))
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
        section = np.column_stack((self.B[0]@q[0],self.B[0]@q[1],self.U[0]@q[2]))
        rotation = Rotation.from_rotvec(np.column_stack((0*self.rotor.sections,0*self.rotor.sections,
                                                        -self.rotor.twist(self.rotor.sections))))
        self.displacement = rotation.apply(section)
        self.torsion = np.rad2deg(self.T[0]@q[3])
        return np.r_[displacement[:2], np.rad2deg((T[0]@q[3])[0]), self.integrated], float(np.max(abs(residual)))
