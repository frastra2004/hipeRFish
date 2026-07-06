import numpy as np
import pandas as pd
from ellipse_solver import ellipse_solver
from plotter import plot_functions
from elliptical_cavity.gen_ellipse import ellipse
import meshio

from tools import E_on_axis, H_on_surface
beta = 1
def transit_time_factor(Ez, beta, L, freq):
    c = 3e8
    omega = 2*np.pi*freq
    k = omega/c
    z = np.linspace(0,L,len(Ez))
    T = np.trapezoid(Ez*np.cos(k*z/beta - np.pi/2), z)/np.trapezoid(Ez, z)
    return T

def accelerating_voltage(Ez, beta, L, freq):
    c = 3e8
    omega = 2*np.pi*freq
    k = omega/c
    z = np.linspace(0,L,len(Ez))
    V_acc = np.trapezoid(Ez*np.cos(k*z/beta - np.pi/2), z)
    return V_acc

def V0(Ez, L):
    z = np.linspace(0,L,len(Ez))
    V0 = np.trapezoid(Ez, z)
    return V0

def dissipated_power(H_surface, R_s, b_points, L):
    dx = 0.02*L #   THIS NEEDS TO BE CHANGED, CURRENLTY JUST USING MESH SIZE  
    P_arr =  2*np.pi*0.5* R_s * H_surface**2 * dx * b_points[:,1] #NEED TO CHECK AREA DIFFERENTIAL ELEMENT AND USE TRAPEZOID APPROX
    P = np.sum(P_arr)
    return P

def shunt_impedance(H_surface, R_s, b_points, L, Ez, mesh_file, E_full):
    E_z = E_on_axis(mesh_file=mesh_file,)
    P_diss = dissipated_power(H_surface=H_surface, R_s=R_s, b_points=b_points, L=L)
    V_acc = accelerating_voltage(Ez=E)
    return P_diss

