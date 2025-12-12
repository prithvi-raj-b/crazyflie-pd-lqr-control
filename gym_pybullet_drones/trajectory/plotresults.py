import circle
import diamond
import matplotlib.pyplot as plt
import numpy as np


def plot_fn(fn, tmax):
    tvals = np.linspace(0,tmax,500)
    pos = np.zeros((tvals.size, 3))
    vel = np.zeros_like(pos)
    acc = np.zeros_like(pos)

    vec_func = np.vectorize(fn)
    res = vec_func(tvals,tfinal=tmax)

    pos_x = [x['pos'][0] for x in res]
    pos_y = [x['pos'][1] for x in res]
    pos_z = [x['pos'][2] for x in res]

    vel_x = [x['vel'][0] for x in res]
    vel_y = [x['vel'][1] for x in res]
    vel_z = [x['vel'][2] for x in res]

    acc_x = [x['acc'][0] for x in res]
    acc_y = [x['acc'][1] for x in res]
    acc_z = [x['acc'][2] for x in res]

    # fig1 = plt.Figure()
    # plt.plot(pos_y, pos_z)
    fig2 = plt.figure()
    ax = fig2.add_subplot(111, projection='3d')
    ax.plot(pos_x, pos_y, pos_z, label='3D Trajectory')
    ax.set_title('3D Trajectory')
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_zlabel('Z Position (m)')
    ax.legend()
    # plt.show()

    fig, axs = plt.subplots(3, 1, figsize=(10, 8))

    # Plot position
    axs[0].plot(tvals, pos_x, label='x')
    axs[0].plot(tvals, pos_y, label='y')
    axs[0].plot(tvals, pos_z, label='z')
    axs[0].set_title('Position')
    axs[0].set_ylabel('Position (m)')
    axs[0].legend()

    # Plot velocity
    axs[1].plot(tvals, vel_x, label='x')
    axs[1].plot(tvals, vel_y, label='y')
    axs[1].plot(tvals, vel_z, label='z')
    axs[1].set_title('Velocity')
    axs[1].set_ylabel('Velocity (m/s)')
    axs[1].legend()

    # Plot acceleration
    axs[2].plot(tvals, acc_x, label='x')
    axs[2].plot(tvals, acc_y, label='y')
    axs[2].plot(tvals, acc_z, label='z')
    axs[2].set_title('Acceleration')
    axs[2].set_ylabel('Acceleration (m/s²)')
    axs[2].set_xlabel('Time (s)')
    axs[2].legend()

    plt.tight_layout()


plot_fn(circle.circle, 15)
plot_fn(diamond.diamond, 8)
plt.show()