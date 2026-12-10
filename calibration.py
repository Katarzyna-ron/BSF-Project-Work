"""Numbers you need in more than one place: your Part I results and known values.

Fill in your own results once you have them, so that every script of Part II
uses the same values. Keep the units in the comments.

Feel free to reuse code from your Part I.
"""
import numpy as np

# Known values (project guide and dataset readmes)
TAG_SIZE = 0.110        # m, side of the black square of an AprilTag
IMAGE_WIDTH = 1280      # px
IMAGE_HEIGHT = 720      # px
APRILTAG_HEIGHT = 0.11


# Task 1: static IMU experiment (OAK-D Lite IMU)
GYRO_BIAS = np.array([0.005872, -0.004988, -0.002054])  # rad/s
GYRO_VARIANCE = np.array([2.84e-5, 7.83e-5, 2.64e-5])   # (rad/s)^2

# Task 3: camera module calibration
FOCAL_LENGTH = 1022.42     # px Andrei: 1017.2 K: 1022.42 

# Task 4: wheel encoder calibration
TICK_GAIN = 4.426166e-04       # m/tick  Andrei: 4.4403e-4 
