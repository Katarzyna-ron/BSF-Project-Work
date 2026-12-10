"""Estimation methods for Part II.

The models are passed in as arguments, so you can test each method with the
models from models.py.
"""
import numpy as np

from calibration import APRILTAG_HEIGHT, FOCAL_LENGTH

def gauss_newton(y, g, G, x0, R, tags):
    """Nonlinear weighted least squares for a static pose (Task 5)."""
    x=np.array(x0)
    for _ in range(10):
        y_pred=g(x, tags)
        residual=y-y_pred

        G_new=G(x, tags)

        inv_R=np.linalg.inv(R)
        left_matrix=G_new.T@inv_R@G_new
        right_matrix=G_new.T@inv_R@residual

        try:
            dx=np.linalg.solve(left_matrix, right_matrix)

        except np.linalg.LinAlgError:
            dx=np.zeros_like(x)

        x+=dx

        if np.linalg.norm(dx)<1e-6:
            break
        
    return x


def dead_reckoning(x0, u, t, f):
    """Pose over time from the inputs only, without the camera (Task 6)."""
    trajectory=[x0]
    x=np.array(x0)

    for i in range(1, len(t)):
        dt=t[i]-t[i-1]
        x=f(x, u[i-1], dt)
        trajectory.append(x.copy())
    return np.array(trajectory)



def ekf_predict(x, P, u, dt, f, F, Q):
    """Prediction step of an extended Kalman filter (Task 7)."""
    x_pred = f(x, u, dt)
    
    F_new = F(x, u, dt)
    P_pred = F_new @ P @ F_new.T + Q
    
    return x_pred, P_pred


def ekf_update(x, P, y, g, G, R, tags):
    """Update step with camera measurements (Task 7)."""
    y_prediction=g(x, tags)
    residual=y-y_prediction

    G_new=G(x, tags)

    S=G_new@P@G_new.T+R
    inv_S=np.linalg.inv(S)
    K=P@G_new.T@inv_S

    x_updated=x+K@residual
    I =np.eye(len(x))
    P_updated=(np.eye(len(x))-K@G_new)@P

    return x_updated, P_updated
