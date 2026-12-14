# Training data preprocessing steps before fitting a model

## Descriptive analysis 
- Look at statistical properties of IMU sensor data
- Generate plots to look at the data distribution
- This way, after applying the filtering and cleaning, you can see the changes in the data distribution more clearly 

## Analyzing data inconsistencies
- Calculate the sampling frequency (fs) from the timestamps (as discussed previously, focusing on valid IMU data rows) -> Is resampling (upsampling or downsampling) of the data necessary?
- 


## Data Cleaning (for both training and prediction):
- Fix erroneous timestamps (interpolating from neighbors).
- Re-sample data to have uniform intervals (if the sampling is very different)
- Apply a low-pass filter to smooth the data.

## Models
- Models are stored using pickle (why is this advantagous?)
- 