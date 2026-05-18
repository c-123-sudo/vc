'''2 Implementation of color space transformations( RGB to HSV, LAB, YCbCr ) and analysis of their applications.'''

import cv2
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# HSV
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

# LAB
lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

# YCbCr
ycbcr = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)

plt.imshow(hsv)
plt.title("HSV")
plt.show()

plt.imshow(lab)
plt.title("LAB")
plt.show()

plt.imshow(ycbcr)
plt.title("YCbCr")
plt.show()
