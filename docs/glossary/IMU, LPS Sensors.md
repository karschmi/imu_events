## IMU
![[Pasted image 20241218154931.png]]
It consists of multiple sensors. These sensors work together to provide motion and orientation data in three dimensions.

1. **Accelerometer**: Measures linear accelerations along the X, Y, and Z axes. It helps determine the direction of gravity and movements.
2. **Gyroscope**: Measures angular velocities (rotational movements) around the three axes.
3. **Magnetometer**: Measures magnetic fields and is often used for orientation relative to the Earth's magnetic field (like a compass).

## LPS (Local Positioning System)
![[Pasted image 20241218154837.png]]
Similar to GPS, but for **indoor or localized areas** where GPS signals are not available. The goal is to determine precise positions within a defined area.

**How does an LPS work?**

- **Anchors/Beacons**: Devices installed at fixed points within the area.
- **Tags/Receivers**: Carried by people or objects that need to be tracked.
- **Signal Measurement**: LPS uses methods such as:
    - **Time of Flight (ToF)**: Measures the time it takes for a signal to travel.
    - **Angle of Arrival (AoA)**: Calculates the direction of the signal.
    - **Signal Strength (RSSI)**: Estimates the distance based on the signal strength.
- **Common Technologies**:
    - **Wi-Fi**: Good coverage, but less precise (~1-5 meters).
    - **Bluetooth**: Cost-effective and widely used (~1-3 meters).
    - **Ultra-Wideband (UWB)**: Very precise (down to centimeters).
    - **RFID**: Often used for inventory or asset tracking.

According to Kinexon, the data is accurate to 8 cm.

---

### IMU Measurement Errors

- **What is Drift?**
    
    - IMUs measure **acceleration** and **angular velocity**.
    - To calculate position and orientation, these values are integrated.
    - Any small inaccuracies in measurement (e.g., due to sensor noise or temperature changes) are amplified through integration.
    - Over time, the error grows, leading to an **exponential deviation** in the calculated position or orientation.
- **Main Causes of Drift**:
    
    - **Bias (Offset)**: A constant error in the sensor data that can be reduced through calibration.
    - **Noise**: Random fluctuations in measurements that lead to cumulative errors.
    - **Temperature Changes**: Affect the sensitivity of the sensors.
    - **Numerical Errors**: Inaccuracies due to limited computational precision during integration.

## LPS also uses IMU

As shown in the diagrams, LPS still records IMU data. This is because the IMU sensors are still used on the body. This is why we can use LPS data as ground truth.