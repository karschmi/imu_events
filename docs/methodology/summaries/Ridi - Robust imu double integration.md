## Research objective
- Learn to estimate trajectories of natural human motions just from an inertial measurement unit (IMU) in every smartphone
- 

## Research Approach
**Data:** 
Ground truth data: Visual Inertial Odometry system (i.e., a Google Tango phone, Lenovo Phab2 Pro)

**Model:**
1. SVM to classify position of mobile phone
2. Uses SVR (SV Regression) to regress velocity vector from angular velocities and linear accelerations (i.e., accelerometer readings minus gravity)
3. Estimates low-frequency corrections in the linear accelerations so that their integrated velocities match the regressed values.

Does not use DL but a combination of SVM and SVR!
But is from 2017, there is a follow up paper that uses NN approach