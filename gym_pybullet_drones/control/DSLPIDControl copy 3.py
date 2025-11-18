import math
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel

# first_run = True
# first_run1 = True

class DSLPIDControl(BaseControl):
    """PID control class for Crazyflies.

    Contributors: SiQi Zhou, James Xu, Tracy Du, Mario Vukosavljev, Calvin Ngan, and Jingyuan Hou.

    """

    ################################################################################

    def __init__(self,
                 drone_model: DroneModel,
                 g: float=9.8
                 ):
        """Common control classes __init__ method.

        Parameters
        ----------
        drone_model : DroneModel
            The type of drone to control (detailed in an .urdf file in folder `assets`).
        g : float, optional
            The gravitational acceleration in m/s^2.

        """
        super().__init__(drone_model=drone_model, g=g)
        if self.DRONE_MODEL != DroneModel.CF2X and self.DRONE_MODEL != DroneModel.CF2P:
            print("[ERROR] in DSLPIDControl.__init__(), DSLPIDControl requires DroneModel.CF2X or DroneModel.CF2P")
            exit()

        # You can initialize more parameters here

        # Your code ends here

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

    ################################################################################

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
        """Computes the PID control action (as RPMs) for a single drone.

        This methods sequentially calls `_dslPIDPositionControl()` and `_dslPIDAttitudeControl()`.
        Parameter `cur_ang_vel` is unused.

        Parameters
        ----------
        control_timestep : float
            The time step at which control is computed.
        cur_pos : ndarray
            (3,1)-shaped array of floats containing the current position.
        cur_quat : ndarray
            (4,1)-shaped array of floats containing the current orientation as a quaternion.
        cur_vel : ndarray
            (3,1)-shaped array of floats containing the current velocity.
        cur_ang_vel : ndarray
            (3,1)-shaped array of floats containing the current angular velocity.
        target_pos : ndarray
            (3,1)-shaped array of floats containing the desired position.
        target_rpy : ndarray, optional
            (3,1)-shaped array of floats containing the desired orientation as roll, pitch, yaw.
        target_vel : ndarray, optional
            (3,1)-shaped array of floats containing the desired velocity.
        target_rpy_rates : ndarray, optional
            (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the RPMs to apply to each of the 4 motors.
        ndarray
            (3,1)-shaped array of floats containing the current XYZ position error.
        float
            The current yaw error.

        """
        self.control_counter += 1
        mass = self._getURDFParameter('m')
        target_thrust, computed_target_rpy, pos_e, cur_rotation = self._dslPIDPositionControl(control_timestep,
                                                                         cur_pos,
                                                                         cur_quat,
                                                                         cur_vel,
                                                                         target_pos,
                                                                         target_rpy,
                                                                         target_vel,
                                                                         target_acc,
                                                                         mass=mass
                                                                         )
        scalar_thrust = max(0., np.dot(target_thrust, cur_rotation[:,2]))
        thrust = (math.sqrt(scalar_thrust / (4*self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE
        rpm = self._dslPIDAttitudeControl(control_timestep,
                                          thrust,
                                          cur_quat,
                                          cur_ang_vel,
                                          computed_target_rpy,
                                          target_rpy_rates
                                          )

        return rpm, pos_e, computed_target_rpy
    
    def _dslPIDPositionControl(self,
                               control_timestep,
                               cur_pos,
                               cur_quat,
                               cur_vel,
                               target_pos,
                               target_rpy,
                               target_vel,
                               target_acc,
                               mass = 0.29
                               ):
        """DSL's CF2.x PID position control.

        Parameters
        ----------
        control_timestep : float
            The time step at which control is computed.
        cur_pos : ndarray
            (3,1)-shaped array of floats containing the current position.
        cur_quat : ndarray
            (4,1)-shaped array of floats containing the current orientation as a quaternion.
        cur_vel : ndarray
            (3,1)-shaped array of floats containing the current velocity.
        target_pos : ndarray
            (3,1)-shaped array of floats containing the desired position.
        target_rpy : ndarray
            (3,1)-shaped array of floats containing the desired orientation as roll, pitch, yaw.
        target_vel : ndarray
            (3,1)-shaped array of floats containing the desired velocity.
        target_acc : ndarray
            (3,1)-shaped array of floats containing the desired acceleration.

        Returns
        -------
        float
            The target thrust along the drone z-axis.
        ndarray
            (3,1)-shaped array of floats containing the target roll, pitch, and yaw.
        float
            The current position error.
        ndarray
            (3,3)-shaped array of floats representing the current rotation matrix (from quaternion).
        """

        #Write your code here

        # target_thrust = np.zeros(3)
        # target_rpy = np.zeros(3)
        # pos_e = np.zeros(3)
        cur_rotation = Rotation.as_matrix(Rotation.from_quat(cur_quat))

        pos_e = target_pos - cur_pos
        print(pos_e)
        vel_e = target_vel - cur_vel
        Fg = np.array([0.0, 0.0, mass * 9.807])

        kp_rp = 0.8
        kp_y = 0.2
        Kp = np.array([
            [kp_rp, 0, 0],
            [0, kp_rp, 0],
            [0, 0, kp_y]
        ])

        kd_rp = 0.6
        kd_y = 0.2
        Kd = np.array([
            [kd_rp, 0, 0],
            [0, kd_rp, 0],
            [0, 0, kd_y]
        ])
        target_thrust = Kp @ pos_e + Kd @ vel_e + mass * target_acc + Fg

        planar_mag = target_thrust[0]**2 + target_thrust[1]**2
        if planar_mag > 0.1**2:
            target_thrust[0] = target_thrust[0] * 0.1 / np.sqrt(planar_mag)
            target_thrust[1] = target_thrust[1] * 0.1 / np.sqrt(planar_mag)

        # target_thrust_angle = math.degrees(math.acos(target_thrust[2]/np.linalg.norm(target_thrust)))
        # print(f"Target Thrust Angle: {target_thrust_angle}")

        # if abs(target_thrust_angle) > 5:
        #     target_thrust_mag = target_thrust[2] / np.cos(np.radians(20*np.sign(target_thrust_angle)))
        #     ksq = (target_thrust_mag**2 - target_thrust[2]**2) / (target_thrust[0]**2 + target_thrust[1]**2)
        #     target_thrust[0] = target_thrust[0] * np.sqrt(ksq)
        #     target_thrust[1] = target_thrust[1] * np.sqrt(ksq)
            # print("Clipped Thrust")
        
        cur_r = Rotation.from_quat(cur_quat)
        # Ra3 = cur_r.apply(np.array([0.0, 0.0, 1.0]))
        # target_thrust_mag = np.dot(target_thrust, Ra3)

        z_B_des = target_thrust / np.linalg.norm(target_thrust)

        yaw_d = target_rpy[2]
        x_C_des = np.array([np.cos(yaw_d), np.sin(yaw_d), 0])
        
        zx_cross = np.cross(z_B_des, x_C_des)
        y_B_des =  zx_cross / np.linalg.norm(zx_cross)
        x_B_des = np.cross(y_B_des, z_B_des)

        R_des = np.column_stack([x_B_des, y_B_des, z_B_des])

        Rot_obj = Rotation.from_matrix(R_des)
        target_rpy = Rot_obj.as_euler('xyz', degrees=False)
        cur_rpy = cur_r.as_euler('xyz', degrees=False)

        # print(target_rpy)

        # global first_run
        # if first_run:
        #     import os
        #     os.remove("target_rpy.csv") if os.path.exists("target_rpy.csv") else None
        #     os.remove("pos_e.csv") if os.path.exists("pos_e.csv") else None
        #     os.remove("vel_e.csv") if os.path.exists("vel_e.csv") else None
        #     os.remove("target_thrust.csv") if os.path.exists("target_thrust.csv") else None
        #     first_run = False
        # with open("target_thrust.csv", "a") as f:
        #     f.write(f"{target_thrust[0]},{target_thrust[1]},{target_thrust[2]}\n")
        # with open("target_rpy.csv", "a") as f:
        #     f.write(f"{target_rpy[0]},{target_rpy[1]},{target_rpy[2]},{cur_rpy[1]},{cur_rpy[2]}\n")
        # with open("pos_e.csv", "a") as f:
        #     f.write(f"{pos_e[0]},{pos_e[1]},{pos_e[2]},{np.linalg.norm(pos_e)}\n")
        # with open("vel_e.csv", "a") as f:
        #     f.write(f"{vel_e[0]},{vel_e[1]},{vel_e[2]}\n")
        
        #Your code ends here

        return target_thrust, target_rpy, pos_e, cur_rotation

    def _dslPIDAttitudeControl(self,
                               control_timestep,
                               thrust,
                               cur_quat,
                               cur_ang_vel,
                               target_euler,
                               target_rpy_rates
                               ):
        """DSL's CF2.x PID attitude control.

        Parameters
        ----------
        control_timestep : float
            The time step at which control is computed.
        thrust : float
            The target thrust along the drone z-axis.
        cur_quat : ndarray
            (4,1)-shaped array of floats containing the current orientation as a quaternion.
        target_euler : ndarray
            (3,1)-shaped array of floats containing the computed target Euler angles.
        target_rpy_rates : ndarray
            (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the RPMs to apply to each of the 4 motors.

        """

        #Write your code here

        target_torques = np.zeros(3)

        cur_rot_matrix = Rotation.as_matrix(Rotation.from_quat(cur_quat))
        cur_euler = Rotation.from_quat(cur_quat).as_euler('xyz')
        des_rot_matrix = Rotation.as_matrix(Rotation.from_euler('xyz', target_euler))

        R_e = des_rot_matrix.transpose() @ cur_rot_matrix

        e_r = 0.5 * np.array([
            R_e[2,1] - R_e[1,2], 
            R_e[0,2] - R_e[2,0],
            R_e[1,0] - R_e[0,1]
        ])

        # check this ###################
        roll, pitch, yaw = cur_euler
        conv_matrix = np.array([
            [np.cos(pitch), 0, -np.cos(roll)*np.sin(pitch)],
            [0, 1, np.sin(roll)],
            [np.sin(pitch), 0, np.cos(roll)*np.cos(pitch)]
        ])
        target_w = conv_matrix @ target_rpy_rates

        e_w = (cur_rot_matrix.T @ des_rot_matrix) @ target_w - cur_ang_vel

        kp_att_rp = 120000
        kp_att_y = 50000
        Kp_att = np.array([
            [kp_att_rp, 0, 0],
            [0, kp_att_rp, 0],
            [0, 0, kp_att_y]
        ])

        kd_att_rp = 14000
        kd_att_y = 9800
        Kd_att = np.array([
            [kd_att_rp, 0, 0],
            [0, kd_att_rp, 0],
            [0, 0, kd_att_y]
        ])
        target_torques = -Kp_att @ e_r + Kd_att @ e_w

        # target_torques = np.clip(target_torques, -0.1, 0.1)

        # global first_run1
        # if first_run1:
        #     import os
        #     os.remove("torques.csv") if os.path.exists("torques.csv") else None
        #     os.remove("e_r.csv") if os.path.exists("e_r.csv") else None
        #     os.remove("e_w.csv") if os.path.exists("e_w.csv") else None
        #     first_run1 = False
        # with open("torques.csv", "a") as f:
        #     f.write(f"{target_torques[0]},{target_torques[1]},{target_torques[2]}\n")
        # with open("e_r.csv", "a") as f:
        #     f.write(f"{np.linalg.norm(e_r)}\n")
        # with open("e_w.csv", "a") as f:
        #     f.write(f"{e_w[0]},{e_w[1]},{e_w[2]}\n")

        #Your code ends here

    ################################################################################

        target_torques = np.clip(target_torques, -3200, 3200)
        pwm = thrust + np.dot(self.MIXER_MATRIX, target_torques)
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)

        return self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST
    
    ################################################################################

    def _one23DInterface(self,
                         thrust
                         ):
        """Utility function interfacing 1, 2, or 3D thrust input use cases.

        Parameters
        ----------
        thrust : ndarray
            Array of floats of length 1, 2, or 4 containing a desired thrust input.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the PWM (not RPMs) to apply to each of the 4 motors.

        """
        DIM = len(np.array(thrust))
        pwm = np.clip((np.sqrt(np.array(thrust)/(self.KF*(4/DIM)))-self.PWM2RPM_CONST)/self.PWM2RPM_SCALE, self.MIN_PWM, self.MAX_PWM)
        if DIM in [1, 4]:
            return np.repeat(pwm, 4/DIM)
        elif DIM==2:
            return np.hstack([pwm, np.flip(pwm)])
        else:
            print("[ERROR] in DSLPIDControl._one23DInterface()")
            exit()
