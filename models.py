"""Motion model and measurement model for Part II.

State x = [p_x, p_y, psi]: position of the robot centre (m) and heading
(rad, counterclockwise from the x-axis), in the global frame of the arena.
"""
import numpy as np

from calibration import APRILTAG_HEIGHT, FOCAL_LENGTH


def f(x, u, dt):
    """Motion model: the state dt seconds later (Task 6)."""
    px,py,psi=x
    v,omega=u

    px_next=px+v*np.cos(psi)*dt
    py_next=py+v*np.sin(psi)*dt
    psi_next=psi+omega*dt

    return np.array([px_next, py_next, psi_next])


def F(x, u, dt):
    """Jacobian of f with respect to x."""
    px, py,psi=x
    v, omega=u

    matrix=np.array([[1, 0, -v*np.sin(psi)*dt],
                   [0, 1, v*np.cos(psi)*dt],
                   [0, 0, 1]])
    
    return matrix


def g(x, tags):
    """Measurement model: what the camera should measure from pose x (Task 5)."""
    px, py, psi=x
    measurements=[]

    for tag in tags:
        sx, sy=tag['x'], tag['y']
        distance_squared=(sx-px)**2+(sy-py)**2
        height_i=(APRILTAG_HEIGHT*FOCAL_LENGTH)/np.sqrt(distance_squared)

        angle_to_tag=np.arctan2(sy - py, sx - px)
            
        centre_x = - FOCAL_LENGTH * np.tan(angle_to_tag - psi)
        
        measurements.extend([height_i, centre_x])

    return np.array(measurements)


def G(x, tags):
    """Jacobian of g with respect to x."""
    px, py, psi=x
    G_list=[]

    for tag in tags:
        sx, sy=tag['x'], tag['y']
        dx=sx-px
        dy=sy-py
        distance_squared=dx**2+dy**2
        distance=np.sqrt(distance_squared)

        dheight_i_dpx=(APRILTAG_HEIGHT*FOCAL_LENGTH*dx)/(distance_squared*distance)
        dheight_i_dpy=(APRILTAG_HEIGHT*FOCAL_LENGTH*dy)/(distance_squared*distance)
        dheight_i_dpsi=0

        alpha=np.arctan2(dy, dx)-psi
        sec_squared=1/np.cos(alpha)**2

        d_atan_dpx=-dy/(distance_squared)
        d_atan_dpy=dx/(distance_squared)

        dcentre_x_dpx= - FOCAL_LENGTH * sec_squared * d_atan_dpx
        dcentre_x_dpy= - FOCAL_LENGTH * sec_squared * d_atan_dpy
        dcentre_x_dpsi=  FOCAL_LENGTH * sec_squared

        G_list.append([dheight_i_dpx, dheight_i_dpy, dheight_i_dpsi])
        G_list.append([dcentre_x_dpx, dcentre_x_dpy, dcentre_x_dpsi])

    return np.array(G_list)
