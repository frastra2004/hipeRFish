import numpy as np
import gmsh 
import meshio

from ellipse_solver import ellipse_solver
from elliptical_cavity.gen_ellipse import ellipse
from DTL_cavity.gen_dtl import DTL
from pillbox_cavity.gen_pillbox import pillbox

class bisection():
    def __init__(self, frequency_target):
        self.frequency_target = frequency_target

    def elliptical_optimizer(self, L, R_eq, R_bore, Dome_b, Dome_a_over_b, Iris_b, Iris_a_over_b, parameter_to_optimize):
        '''
        Parameters:
        ----------
        L : float
            Length of the elliptical cavity
        R_eq : float
            Equator radius of the elliptical cavity
        R_bore : float
            Bore radius of the elliptical cavity
        Dome_b : float
            Dome b parameter of the elliptical cavity
        Dome_a_over_b : float
            Dome a/b parameter of the elliptical cavity
        Iris_b: float
            Iris b parameter of the elliptical cavity
        Iris_a_over_b : float
            Iris a/b parameter of the elliptical cavity
        parameter_to_optimize : str
            Parameter to optimize, can be 'Equator Radius', 'Dome b', 'Dome a/b', 'Iris b' or 'Iris a/b'
        
        '''

        ell = ellipse(L,R_eq,R_bore,Dome_b,Dome_a_over_b,Iris_b,Iris_a_over_b)
        ell.generate()

        freq, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
        freq = freq[0]
        
#==============================================================================================================================
        if parameter_to_optimize=='Equator Radius':
            diff = freq - self.frequency_target
            if diff<0:
                r_eq_new = R_eq*0.9

            elif diff>0:
                r_eq_new = R_eq*1.1

            
            ell = ellipse(L,r_eq_new,R_bore,Dome_b,Dome_a_over_b,Iris_b,Iris_a_over_b)
            ell.generate()
            f_new, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
            f_new = f_new[0]  
            diff_new = f_new - self.frequency_target

            if np.sign(diff_new) != np.sign(diff):
                a = R_eq
                b = r_eq_new
                f_a = diff
                f_b = diff_new
                while True:
                    
                    middle_var = (a + b)/2
                    ell = ellipse(L,middle_var,R_bore,Dome_b,Dome_a_over_b,Iris_b,Iris_a_over_b)
                    ell.generate()
                    f_middle, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
                    diff_middle = f_middle - self.frequency_target

                    if np.abs(diff_middle/self.frequency_target)<1e-4:
                        return f_middle[0], middle_var
                    else:
                        pass

                    if np.sign(diff_middle) == np.sign(f_a):
                        a = middle_var
                    if np.sign(diff_middle) == np.sign(f_b):
                        b = middle_var
            else:
                print('error: the input parameters are out of bound, try with something more realistic')
#==============================================================================================================================            
        elif parameter_to_optimize=='Dome b':
            diff = freq - self.frequency_target
            if diff<0:
                dome_b_new = Dome_b*0.9

            elif diff>0:
                dome_b_new = Dome_b*1.1

            
            ell = ellipse(L,R_eq,R_bore,dome_b_new,Dome_a_over_b,Iris_b,Iris_a_over_b)
            ell.generate()
            f_new, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
            f_new = f_new[0]  
            diff_new = f_new - self.frequency_target

            if np.sign(diff_new) != np.sign(diff):
                a = Dome_b
                b = dome_b_new
                f_a = diff
                f_b = diff_new
                while True:
                    
                    middle_var = (a + b)/2
                    ell = ellipse(L,R_eq,R_bore,middle_var,Dome_a_over_b,Iris_b,Iris_a_over_b)
                    ell.generate()
                    f_middle, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
                    diff_middle = f_middle - self.frequency_target

                    if np.abs(diff_middle/self.frequency_target)<1e-4:
                        return f_middle[0], middle_var
                    else:
                        pass

                    if np.sign(diff_middle) == np.sign(f_a):
                        a = middle_var
                    if np.sign(diff_middle) == np.sign(f_b):
                        b = middle_var
            else:
                print('error: the input parameters are out of bound, try with something more realistic')
                    
#==============================================================================================================================            
        elif parameter_to_optimize=='Dome a/b':
            diff = freq - self.frequency_target
            if diff<0:
                dome_ab_new = Dome_b*0.9

            elif diff>0:
                dome_ab_new = Dome_b*1.1

            
            ell = ellipse(L,R_eq,R_bore,Dome_b,dome_ab_new,Iris_b,Iris_a_over_b)
            ell.generate()
            f_new, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
            f_new = f_new[0]  
            diff_new = f_new - self.frequency_target

            if np.sign(diff_new) != np.sign(diff):
                a = Dome_a_over_b
                b = dome_ab_new
                f_a = diff
                f_b = diff_new
                while True:
                    
                    middle_var = (a + b)/2
                    ell = ellipse(L,R_eq,R_bore,Dome_b,middle_var,Iris_b,Iris_a_over_b)
                    ell.generate()
                    f_middle, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
                    diff_middle = f_middle - self.frequency_target

                    if np.abs(diff_middle/self.frequency_target)<1e-4:
                        return f_middle[0], middle_var
                    else:
                        pass

                    if np.sign(diff_middle) == np.sign(f_a):
                        a = middle_var
                    if np.sign(diff_middle) == np.sign(f_b):
                        b = middle_var
            else:
                print('error: the input parameters are out of bound, try with something more realistic')
#==============================================================================================================================            
        elif parameter_to_optimize=='Iris b':
            diff = freq - self.frequency_target
            if diff<0:
                Iris_b_new = Iris_b*0.9

            elif diff>0:
                Iris_b_new = Iris_b*1.1

            
            ell = ellipse(L,R_eq,R_bore,Dome_b,Dome_a_over_b,Iris_b_new,Iris_a_over_b)
            ell.generate()
            f_new, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
            f_new = f_new[0]  
            diff_new = f_new - self.frequency_target

            if np.sign(diff_new) != np.sign(diff):
                a = Iris_b
                b = Iris_b_new
                f_a = diff
                f_b = diff_new
                while True:
                    
                    middle_var = (a + b)/2
                    ell = ellipse(L,R_eq,R_bore,Dome_b, Dome_a_over_b, Iris_b_new, Iris_a_over_b)
                    ell.generate()
                    f_middle, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
                    diff_middle = f_middle - self.frequency_target

                    if np.abs(diff_middle/self.frequency_target)<1e-4:
                        return f_middle[0], middle_var
                    else:
                        pass

                    if np.sign(diff_middle) == np.sign(f_a):
                        a = middle_var
                    if np.sign(diff_middle) == np.sign(f_b):
                        b = middle_var
            else:
                print('error: the input parameters are out of bound, try with something more realistic')

#==============================================================================================================================            
        elif parameter_to_optimize=='Iris a/b':
            diff = freq - self.frequency_target
            if diff<0:
                Iris_a_over_b_new = Iris_a_over_b*0.9

            elif diff>0:
                Iris_a_over_b_new = Iris_a_over_b*1.1

            
            ell = ellipse(L,R_eq,R_bore,Dome_b,Dome_a_over_b,Iris_b,Iris_a_over_b_new)
            ell.generate()
            f_new, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
            f_new = f_new[0]  
            diff_new = f_new - self.frequency_target

            if np.sign(diff_new) != np.sign(diff):
                a = Iris_a_over_b
                b = Iris_a_over_b_new
                f_a = diff
                f_b = diff_new
                while True:
                    
                    middle_var = (a + b)/2
                    ell = ellipse(L,R_eq,R_bore,Dome_b, Dome_a_over_b, Iris_b, Iris_a_over_b_new)
                    ell.generate()
                    f_middle, E = ellipse_solver('elliptical_cavity/ell_shape_new.msh',1,1)
                    diff_middle = f_middle - self.frequency_target

                    if np.abs(diff_middle/self.frequency_target)<1e-4:
                        return f_middle[0], middle_var
                    else:
                        pass

                    if np.sign(diff_middle) == np.sign(f_a):
                        a = middle_var
                    if np.sign(diff_middle) == np.sign(f_b):
                        b = middle_var
            else:
                print('error: the input parameters are out of bound, try with something more realistic')       
        else:
            raise ValueError('please select optimisation parameter from list')
    