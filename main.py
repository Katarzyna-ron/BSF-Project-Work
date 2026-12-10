import pandas as pd
import numpy as np
from models import f, F, g, G
from estimators import gauss_newton, dead_reckoning, ekf_predict, ekf_update

IMAGE_WIDTH = 1280      # px
IMAGE_HEIGHT = 720      # px


# Task 5 -------------------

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

df_start = pd.read_csv('data/task6/start_pose.csv')
df_wheels = pd.read_csv('data/task6/wheel_ticks.csv')
df_imu = pd.read_csv('data/task6/oakd_imu_data.csv')


x0 = [df_start['x_m'].values[0], df_start['y_m'].values[0], df_start['heading_rad'].values[0]]
t = df_wheels['stamp'].values


# Task 7 -----------------

x = np.array([df_start['x_m'].values[0], df_start['y_m'].values[0], df_start['heading_rad'].values[0]])

P = np.diag([0.01, 0.01, 0.01])
Q = np.diag([1e-4, 1e-4, 1e-4])