# GridGrabber

An Android computer-vision experiment: find and extract a puzzle grid from a photo using OpenCV.

Written by hand in Java in 2019, before AI coding tools, as the "camera" half of [WordDecoder](https://github.com/maxinpar/WordDecoder), a Code Cracker puzzle solver. The goal was to photograph a puzzle in a magazine and get the grid straight into the solver.

## How it works

Pick a photo from the gallery, then step through the image-processing pipeline one stage at a time to see the effect of each:

1. **Gaussian blur** to remove noise.
2. **Adaptive threshold** to turn the photo into black and white, coping with uneven lighting.
3. **Invert** so the grid lines are white.
4. **Dilate** to close gaps in the lines.
5. **Blob detection with flood fill** to keep the largest connected shape, which is the grid's outline, and blank out everything else.
6. **Erode** to restore line thickness.
7. **Probabilistic Hough transform** to find the straight grid lines.

The processed image can be saved back to the device.

## Tech

Java, Android SDK, OpenCV for Android.

## Status

A prototype for learning computer vision: it finds the grid but doesn't yet read the numbers in the squares. Only `MainActivity.java` is in this repo.
