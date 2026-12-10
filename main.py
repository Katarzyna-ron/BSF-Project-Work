import pandas as pd
import numpy as np
from models import f, F, g, G
from estimators import gauss_newton, dead_reckoning, ekf_predict, ekf_update
from calibration import TICK_GAIN, GYRO_BIAS
import matplotlib.pyplot as plt

IMAGE_WIDTH = 1280      # px
IMAGE_HEIGHT = 720      # px


# Task 5 -------------------

print("\nTask 5 ----------------------------")

df_det = pd.read_csv('data/task5/detections.csv')
df_pose = pd.read_csv('data/task5/pose.csv')
df_tags = pd.read_csv('data/tags/tag_landmarks.csv')

# ------- task 5 a

#print("Number of AprilTags detected per timestamp:")
#print(df_det.groupby('stamp')['tag_id'].count())

tag_counts = df_det.groupby('stamp')['tag_id'].count().unique()
print("Unique number of tags detected per frame:", tag_counts)

# ------- task 5 b

y_meas = []
tags_used = []
for _, row in df_det.iterrows():
    tag_id = row['tag_id']

    centre_x_centered = row['centre_x'] - (IMAGE_WIDTH / 2.0)

    #y_meas.extend([row['height'], row['centre_x']])
    y_meas.extend([row['height'], centre_x_centered])

    tag_row = df_tags[df_tags['tag_id'] == tag_id].iloc[0]
    tags_used.append({'x': tag_row['x_m'], 'y': tag_row['y_m']})

y_meas = np.array(y_meas)

sigma_h = 1.0
sigma_c = 1.0
R = np.eye(len(y_meas))
for i in range(0, len(y_meas), 2):
    R[i, i] = sigma_h**2
    R[i+1, i+1] = sigma_c**2

x0 = [df_pose['x_m'].values[0] + 0.1, df_pose['y_m'].values[0] + 0.1, df_pose['heading_rad'].values[0] + 0.05]

estimated_pose = gauss_newton(y_meas, g, G, x0, R, tags_used)
print("Estimated pose:", estimated_pose)
print("True pose:", df_pose.values[0])
print("Error:", df_pose.values[0] - estimated_pose)

# Task 6 ------------------
print("\nTask 6 ----------------------------")

df_start = pd.read_csv('data/task6/start_pose.csv')
df_wheels = pd.read_csv('data/task6/wheel_ticks.csv')
df_imu = pd.read_csv('data/task6/oakd_imu_data.csv')

x0 = [df_start['x_m'].values[0], df_start['y_m'].values[0], df_start['heading_rad'].values[0]]
t = df_wheels['stamp'].values

print(f"Initial Pose (x0): x={x0[0]:.3f} m, y={x0[1]:.3f} m, heading={x0[2]:.3f} rad")

t_wheels = df_wheels['stamp'].values
ticks_left = df_wheels['ticks_left'].values
ticks_right = df_wheels['ticks_right'].values

dt_wheels = np.diff(t_wheels)
d_ticks_left = np.diff(ticks_left)
d_ticks_right = np.diff(ticks_right)

distance_increments = TICK_GAIN * (d_ticks_left + d_ticks_right) / 2.0
v_wheel = distance_increments / dt_wheels

t_imu = df_imu['stamp'].values

omega_imu = df_imu['gyro_y'].values # gyro_y corresponds to robot +z (up)

gyro_yaw_bias = GYRO_BIAS[1]
omega_imu = omega_imu- gyro_yaw_bias 

omega_interpolated = np.interp(t_wheels[:-1], t_imu, omega_imu)

u = np.column_stack((v_wheel, omega_interpolated))

trajectory = dead_reckoning(x0, u, t_wheels, f)

print(f"Total time steps processed: {len(t_wheels)}")
print(f"Total duration: {t_wheels[-1] - t_wheels[0]:.2f} seconds")
print(f"Final estimated pose via dead reckoning:")
print(f"  x = {trajectory[-1, 0]:.3f} m")
print(f"  y = {trajectory[-1, 1]:.3f} m")
print(f"  heading = {trajectory[-1, 2]:.3f} rad")
print("================================")

x_coords = trajectory[:, 0]
y_coords = trajectory[:, 1]

plt.figure(figsize=(8, 8))
plt.plot(x_coords, y_coords, label='Dead reckoning path', color='blue', linewidth=0.5)

plt.scatter(x_coords[0], y_coords[0], color='green', marker='o', s=100, label='start')
plt.scatter(x_coords[-1], y_coords[-1], color='red', marker='x', s=100, label='end')

plt.title('Task 6: dead-reckoning trajectory')
plt.xlabel('Global X position (m)')
plt.ylabel('Global Y position (m)')
plt.axhline(0, color='gray', linestyle='--', linewidth=0.5)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.5)
plt.grid(True)
plt.xlim(0, 1.2)
plt.ylim(0, 1.2)
plt.legend()
plt.show()


# Task 7 -----------------

df_det_task7 = pd.read_csv('data/task6/detections.csv')

x = np.array([df_start['x_m'].values[0], df_start['y_m'].values[0], df_start['heading_rad'].values[0]])
P = np.diag([0.01, 0.01, 0.01])
Q = np.diag([1e-4, 1e-4, 1e-4])

res5 = y_meas - g(df_pose[['x_m', 'y_m', 'heading_rad']].values[0], tags_used)
sigma_h = max(1.5 * np.sqrt(np.mean(res5[0::2]**2)), 2.0)
sigma_c = max(1.5 * np.sqrt(np.mean(res5[1::2]**2)), 2.0)
print(f"Measurement noise: sigma_h = {sigma_h:.1f} px, sigma_c = {sigma_c:.1f} px")

camera_stamps = df_det_task7['stamp'].unique()
ekf_trajectory = [x.copy()]
camera_idx = 0

for i in range(len(dt_wheels)):
    t_now = t_wheels[i]
    t_current = t_wheels[i]
    t_next = t_wheels[i+1]
    
    u_i = np.array([v_wheel[i], np.interp(t_current, t_imu, omega_imu)])
    
    while camera_idx < len(camera_stamps) and camera_stamps[camera_idx] <= t_next:
        cam_t = camera_stamps[camera_idx]
        dt = cam_t - t_now
        
        if dt > 0:
            x, P = ekf_predict(x, P, u_i, dt, f, F, Q * dt)

        frame_dets = df_det_task7[df_det_task7['stamp'] == cam_t]
        y_img, tags_img = [], []

        for _, row in frame_dets.iterrows():
            y_img.extend([row['height'], row['centre_x'] - (IMAGE_WIDTH / 2.0)])
            tag_row = df_tags[df_tags['tag_id'] == row['tag_id']]
            if not tag_row.empty:
                tags_img.append({'x': tag_row['x_m'].values[0], 'y': tag_row['y_m'].values[0]})

        if tags_img:
            y_img = np.array(y_img)

            R_img = np.zeros((len(y_img), len(y_img)))
            for r_i in range(0, len(y_img), 2):
                R_img[r_i, r_i] = sigma_h**2
                R_img[r_i+1, r_i+1] = sigma_c**2
            
            try:
                x, P = ekf_update(x, P, y_img, g, G, R_img, tags_img)
            except np.linalg.LinAlgError:
                pass

        t_now = cam_t
        camera_idx += 1

    dt = t_next - t_now
    if dt > 0:
        x, P = ekf_predict(x, P, u_i, dt, f, F, Q * dt)
        
    ekf_trajectory.append(x.copy())

ekf_trajectory = np.array(ekf_trajectory)

print(f"Camera frames processed: {camera_idx}")
print(f"Final EKF pose -> x: {ekf_trajectory[-1, 0]:.3f} m, y: {ekf_trajectory[-1, 1]:.3f} m, heading: {ekf_trajectory[-1, 2]:.3f} rad")

plt.figure(figsize=(8, 8))
plt.plot(trajectory[:, 0], trajectory[:, 1], color='blue', linewidth=0.8, alpha=0.6, label='Dead reckoning')
plt.plot(ekf_trajectory[:, 0], ekf_trajectory[:, 1], label='EKF (Fused)', color='black', linewidth=1)
plt.scatter(ekf_trajectory[0, 0], ekf_trajectory[0, 1], color='green', s=100, label='start')
plt.scatter(ekf_trajectory[-1, 0], ekf_trajectory[-1, 1], color='red', s=100, label='end')
plt.title('Task 7: EKF tracking vs dead reckoning')
plt.xlabel('Global X position (m)')
plt.ylabel('Global Y position (m)')
plt.xlim(0, 1.2)
plt.ylim(0, 1.2)
plt.gca().set_aspect('equal')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
