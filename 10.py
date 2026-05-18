'''10 Camera calibration using checkerboard patterns to compute intrinsic and extrinsic parameters and reprojection error.'''
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read checkerboard image
img = cv2.imread("/content/checkerboard.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Checkerboard size
size = (7,7)

# Find corners
ret, corners = cv2.findChessboardCorners(gray,
                                         size,
                                         None)

# Draw corners
if ret:

    cv2.drawChessboardCorners(img,
                              size,
                              corners,
                              ret)

    img = cv2.cvtColor(img,
                       cv2.COLOR_BGR2RGB)

    plt.imshow(img)

    plt.title("Checkerboard Corners")

    plt.axis("off")

    plt.show()

else:
    print("Corners not found")
