## Motivation for summarizing paper
According to authors this is first survey that discusses DL based inertial positioning
## Research Question
"We connect efforts from different fields and discuss how deep learning can be applied to address issues such as sensor calibration, positioning error drift reduction, and multi-sensor fusion"

# Relevant Chapters:
## Part 1: LEARNING TO CALIBRATE INERTIAL SENSOR
- NN with raw IMU data as Inputs and calibrated IMU data as output described as natural approach that have already shown promise in improving sensor accuracy
- Mentions papers using CNN, 
- Mentions importance of high quality reference data
This does only partially align with our goals, as we aim to directly predict certain metrics
## Part 2: LEARNING TO CORRECT IMU INTEGRATION
- Integration in this context refers to e.g. speed estimation where accelerometer is integrated
- Infer absolute velocity from sequence of IMU data using a deep neural network
  Use this then to reduce drifts in IMU double integration
- Multiple models and approaches are discussed
This seems to align best with our training objective
Papers to look at:
- H. Yan, Q. Shan, and Y. Furukawa, “Ridi: Robust imu double integration,” in Proceedings of the European Conference on Computer Vision (ECCV), pp. 621–636, 2018.
- S. Herath, H. Yan, and Y. Furukawa, “Ronin: Robust neural inertial navigation in the wild: Benchmark, evaluations, & new methods,” in 2020 IEEE International Conference on Robotics and Automation (ICRA), pp. 3146–3152, IEEE, 2020
## Part 3: LEARNING TO CORRECT PEDESTRIAN INERTIAL POSITIONING
- Is about navigation techniques used to estimate a pedestrian's position without relying on external signals like GPS, but rather IMUs.