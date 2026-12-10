"""Numbers you need in more than one place: your Part I results and known values.

Fill in your own results once you have them, so that every script of Part II
uses the same values. Keep the units in the comments.

Feel free to reuse code from your Part I.
"""

# Known values (project guide and dataset readmes)
TAG_SIZE = 0.110        # m, side of the black square of an AprilTag
IMAGE_WIDTH = 1280      # px
IMAGE_HEIGHT = 720      # px
APRILTAG_HEIGHT = 0.11

#TODO set up values from 10 to actual

# Task 1: static IMU experiment (OAK-D Lite IMU)
GYRO_BIAS = 10        # rad/s
GYRO_VARIANCE = 10    # (rad/s)^2

# Task 3: camera module calibration
FOCAL_LENGTH = 10     # px

# Task 4: wheel encoder calibration
TICK_GAIN = 10       # m/tick
