import math
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

import control as ct

class LQRControl(BaseControl):

    def __init__(self, drone_model: DroneModel, g: float=9.8):
        super().__init__(drone_model=drone_model, g=g)
        if self.DRONE_MODEL != DroneModel.CF2X and self.DRONE_MODEL != DroneModel.CF2P:
            print("[ERROR] in LQR.__init__(), LQR requires DroneModel.CF2X or DroneModel.CF2P")
            exit()

        ######################################################
        # Do not change these parameters below
        self.PWM2RPM_SCALE = 0.2685
        self.PWM2RPM_CONST = 4070.3
        self.MIN_PWM = 20000
        self.MAX_PWM = 65535
        if self.DRONE_MODEL == DroneModel.CF2X:
            self.MIXER_MATRIX = np.array([ 
                                    [-.5, -.5, -1],
                                    [-.5,  .5,  1],
                                    [.5, .5, -1],
                                    [.5, -.5,  1]
                                    ])
        elif self.DRONE_MODEL == DroneModel.CF2P:
            self.MIXER_MATRIX = np.array([
                                    [0, -1,  -1],
                                    [+1, 0, 1],
                                    [0,  1,  -1],
                                    [-1, 0, 1]
                                    ])
        self.reset()

        ######################################################

        self.g = g

        # LQR Parameters

        m = self._getURDFParameter('m')
        Ix = self._getURDFParameter('ixx')
        Iy = self._getURDFParameter('iyy')
        Iz = self._getURDFParameter('izz')

        self.A = np.zeros((12, 12))
        self.A[0:3, 3:6] = np.eye(3)
        self.A[3, 7] = g
        self.A[4, 6] = -g
        self.A[6:9, 9:12] = np.eye(3)

        self.B = np.zeros((12, 4))
        self.B[5, 0] = 1/m
        self.B[9:12, 1:4] = np.diag([1/Ix,1/Iy,1/Iz])

        # Q Matrix
        self.Q = np.eye(12)

        self.Q[0:2, 0:2] *= 50000  # x,y position penalty
        self.Q[2,2] *= 5000 # z position penalty

        self.Q[3:5, 3:5] *= 4000   # Velocity penalty
        self.Q[5,5] *= 200   # Velocity penalty

        self.Q[6:8, 6:8] *= 4000 # rp Attitude penalty
        self.Q[8, 8] *= 5000 # y Attitude penalty

        self.Q[9:11, 9:11] *= 100 # rp Angular rate penalty
        self.Q[11, 11] *= 100 # y Angular rate penalty

        # R Matrix
        self.R = np.eye(4)
        self.R[0,0] *= 100   # Thrust penalty
        self.R[1:4,1:4] *= 1000   # Torque penalty 

        # compute K matrix
        self.K, _, _ = ct.lqr(self.A, self.B, self.Q, self.R)


    def reset(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.

        """
        super().reset()
        #### Store the last roll, pitch, and yaw ###################
        self.last_rpy = np.zeros(3)
        #### Initialized PID control variables #####################
        self.last_pos_e = np.zeros(3)
        self.integral_pos_e = np.zeros(3)
        self.last_rpy_e = np.zeros(3)
        self.integral_rpy_e = np.zeros(3)


    def computeControl(self,
                       control_timestep,
                       cur_pos,
                       cur_quat,
                       cur_vel,
                       cur_ang_vel,
                       target_pos,
                       target_rpy=np.zeros(3),
                       target_vel=np.zeros(3),
                       target_rpy_rates=np.zeros(3),
                       target_acc = np.zeros(3)
                       ):

        self.control_counter += 1
        current_state = np.zeros(12)
        cur_rpy = Rotation.from_quat(cur_quat).as_euler('xyz')
        
        # convert angular velocities to rpy rates
        roll, pitch, yaw = cur_rpy
        conv_matrix = np.array([
            [np.cos(pitch), 0, -np.cos(roll)*np.sin(pitch)],
            [0, 1, np.sin(roll)],
            [np.sin(pitch), 0, np.cos(roll)*np.cos(pitch)]
        ])

        cur_rpy_rates = np.linalg.inv(conv_matrix) @ cur_ang_vel

        current_state[0:3] = cur_pos
        current_state[3:6] = cur_vel
        current_state[6:9] = cur_rpy
        current_state[9:12] = cur_rpy_rates

        # target state
        target_state = np.zeros(12)

        target_state[0:3] = target_pos
        target_state[3:6] = target_vel
        target_state[6:9] = target_rpy
        target_state[9:12] = target_rpy_rates

        err_state = target_state - current_state

        # wrap yaw error to [-pi, pi]
        err_state[8] = (err_state[8] + np.pi) % (2 * np.pi) - np.pi

        # compute control input
        u = self.K @ err_state

        # Thrust
        m = self._getURDFParameter('m')
        g = 9.8
        target_thrust_force = u[0] + m * g
        scalar_thrust = max(0., target_thrust_force)
        thrust = (math.sqrt(scalar_thrust / (4*self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE

        # Torques
        l = self._getURDFParameter('arm')
        kf = self.KF
        km = self.KM
        a = self.PWM2RPM_SCALE
        omega_0 = math.sqrt(m * g / (4 * kf))
        
        # Conversion from N-m to PWM
        factor_rp = 1 / (2 * math.sqrt(2) * l * kf * omega_0 * a)
        factor_y = 1 / (8 * km * omega_0 * a)
        print(factor_rp, factor_y)
        
        target_torques = np.array([
            u[1] * factor_rp,
            u[2] * factor_rp,
            u[3] * factor_y
        ])

        target_torques = np.clip(target_torques, -3200, 3200)
        pwm = thrust + np.dot(self.MIXER_MATRIX, target_torques)
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)

        rpm = self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST
        pos_e = target_pos - cur_pos
        computed_target_rpy = np.array([0, 0, 0])

        return rpm, pos_e, computed_target_rpy



if __name__ == "__main__":
    lqr = LQRControl(drone_model=DroneModel.CF2X)
    print("LQRControl class initialized successfully.")
    print("A Matrix:")
    np.set_printoptions(precision=4, suppress=True)
    print(lqr.A)
    print("B Matrix:")
    print(lqr.B)
    print("Q Matrix:")
    print(lqr.Q)
    print("R Matrix:")
    print(lqr.R)
    print("LQR Gain Matrix K:")
    print(lqr.K)



