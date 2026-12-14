## Overall Data Situation

Kinexon Sports has records from the last 10 years of training and game sessions from a variety of teams. Among them are clubs that use IMU or LPS.

## Research Data

For us, only the clubs using the LPS product are of interest, as these automatically record IMU data as well. Therefore, for each of their session, we have IMU sensor data as features and LPS data as target data. This allows us to compare the estimates from the IMU sensors with the more accurate LPS data.

One idea is to feed the model with IMU input data and compare its estimates with the metrics based on the LPS data.

## Data Volume

Sensors operate at xx Hertz, meaning each training session generates approximately 70 million data points.