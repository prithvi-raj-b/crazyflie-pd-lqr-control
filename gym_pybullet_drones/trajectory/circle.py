import numpy as np

prev_desired_state = {}

def circle(t, tfinal=15):
    """
    Generate the desired state of a drone following a circular trajectory.

    The function computes the drone’s position, velocity, and acceleration
    at a given time 't' while following a circular trajectory.

    Parameters:
        t (float): Current time (in seconds).
        tf (float): Total trajectory duration.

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
    global prev_desired_state
    phase_time = tfinal / 3

    if t < phase_time:
        phase = 1
    elif t < 2*phase_time:
        phase = 2
    elif t <= tfinal:
        phase = 3
    else:
        phase = 4
    
    # w = 2*np.pi / phase_time
    # r_circle_func = lambda tau: np.array([np.cos(w*tau), np.sin(w*tau), 1])
    # rdot_circle_func = lambda tau: np.array([-w*np.sin(w*tau), w*np.cos(w*tau), 0])
    # rddot_circle_func = lambda tau: np.array([-w*w*np.cos(w*tau), -w*w*np.sin(w*tau), 0])

    M_func = lambda t: np.array([
        [1, t, t**2, t**3, t**4, t**5],
        [0, 1, 2*t, 3*t**2, 4*t**3, 5*t**4],
        [0, 0, 2, 6*t, 12*t**2, 20*t**3]
    ])
    # traj 1
    if phase == 1 or phase == 3:

        if phase == 1:
            t0 = 0
            tf = phase_time

            r0 = np.array([0,0,0.1])
            r0dot = np.array([0,0,0])
            r0ddot = np.array([0,0,0])

            rf = np.array([1,0,1])
            rfdot = np.array([0,0,0])
            rfddot = np.array([0,0,0])
        
        else:
            t0 = 2 * phase_time
            tf = 3 * phase_time

            r0 = np.array([1,0,1])
            r0dot = np.array([0,0,0])
            r0ddot = np.array([0,0,0])

            rf = np.array([0,0,0.5])
            rfdot = np.array([0,0,0])
            rfddot = np.array([0,0,0])


        A_mat = np.row_stack((M_func(t0), M_func(tf)))
        b_mat = np.row_stack((r0, r0dot, r0ddot, rf, rfdot, rfddot))
        a_mat = np.linalg.inv(A_mat) @ b_mat

        M_req = M_func(t)

        pos = M_req[0] @ a_mat
        vel = M_req[1] @ a_mat
        acc = M_req[2] @ a_mat
    
    elif phase == 2:
        tau = t - phase_time
        t0 = phase_time
        tf = phase_time * 2
        
        r_circle_func = lambda theta: np.array([np.cos(theta), np.sin(theta), 1])
        rdot_circle_func = lambda theta, w: np.array([-w*np.sin(theta), w*np.cos(theta), 0])
        # rddot_circle_func = lambda theta, w, alpha: np.array([-w*w*np.cos(theta), -w*w*np.sin(theta), 0])
        rddot_circle_func = lambda theta, w, alpha: np.cross(np.array([0,0,alpha]), r_circle_func(theta)) + np.cross(np.array([0,0,w]), rdot_circle_func(theta, w))

        r0 = 0
        r0dot = 0
        r0ddot = 0

        rf = 2 * np.pi
        rfdot = 0
        rfddot = 0

        A_mat = np.row_stack((M_func(t0), M_func(tf)))
        b_mat = np.array([r0, r0dot, r0ddot, rf, rfdot, rfddot])
        a_mat = np.linalg.inv(A_mat) @ b_mat

        M_req = M_func(t)

        th = M_req[0] @ a_mat
        thdot = M_req[1] @ a_mat
        thddot = M_req[2] @ a_mat

        pos = r_circle_func(th)
        vel = rdot_circle_func(th, thdot)
        acc = rddot_circle_func(th, thdot, thddot)
    else:
        pos = prev_desired_state['pos']
        vel = np.array([0,0,0])
        acc = np.array([0,0,0])


    desired_state = {
        'pos': pos,
        'vel': vel,
        'acc': acc,
        'jerk': np.array([0, 0, 0]),
        'yaw': 0,
        'yawdot': 0
    }
    prev_desired_state = desired_state

    return desired_state
