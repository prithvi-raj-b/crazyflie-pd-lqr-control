import numpy as np

def diamond(t, tfinal=8):
    """
    Generate the desired state of a drone following a diamond-shaped trajectory.

    The function computes the drone’s position, velocity, and acceleration at
    any given time 't' while following a diamond-shaped trajectory.

    Parameters:
        t (float): Current time (in seconds).
        tfinal (float): Total trajectory duration.

    Returns:
        desired_state (dict):
            - 'pos'   (np.ndarray, shape (3,)): Desired position [x, y, z].
            - 'vel'   (np.ndarray, shape (3,)): Desired velocity [vx, vy, vz].
            - 'acc'   (np.ndarray, shape (3,)): Desired acceleration [ax, ay, az].
            - 'jerk'  (np.ndarray, shape (3,)): Desired jerk (set to zero).
            - 'yaw'   (float): Desired yaw angle (set to zero).
            - 'yawdot' (float): Desired yaw rate (set to zero).
    """
    """
    Write your code here.
    """

    u = 1/np.sqrt(2)

    end_points = np.array([
        [0,0,0.1],
        [0.25, u, u],
        [0.5, 0, 2*u],
        [0.75, -u, u],
        [1.0, 0, 0]
    ])
    n_pts = len(end_points)

    t_vec = np.linspace(0, tfinal, n_pts)

    M_func = lambda t: np.array([
        [1, t, t**2, t**3, t**4, t**5],
        [0, 1, 2*t, 3*t**2, 4*t**3, 5*t**4],
        [0, 0, 2, 6*t, 12*t**2, 20*t**3]
    ])
    
    interval = tfinal / (n_pts - 1)
    i = int(t // interval)

    if (i>=4):
        i = 3

    start = end_points[i]
    end = end_points[i+1]
    t0 = 0
    tf = t_vec[1] - t_vec[0]
    tau = t - i*interval

    A_mat = np.row_stack((M_func(t0), M_func(tf)))
    b_mat = np.row_stack((start, [0,0,0], [0,0,0], end, [0,0,0], [0,0,0]))
    a_mat = np.linalg.inv(A_mat) @ b_mat

    M_req = M_func(tau)

    pos = M_req[0] @ a_mat
    vel = M_req[1] @ a_mat
    acc = M_req[2] @ a_mat

    desired_state = {
        'pos': pos,
        'vel': vel,
        'acc': acc,
        'jerk': np.array([0, 0, 0]),
        'yaw': 0,
        'yawdot': 0
    }

    return desired_state
