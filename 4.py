'''4 Edge, line, and corner detection using Sobel, Canny, Hough Transform, and Harris Corner Detector.'''
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("/content/Closed-figures.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# Sobel
sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)

# Canny
canny = cv2.Canny(gray, 100, 200)

# Hough Lines
lines = cv2.HoughLinesP(canny, 1, np.pi/180, 100)

line_img = img.copy()

if lines is not None:
    for line in lines:
        x1,y1,x2,y2 = line[0]
        cv2.line(line_img, (x1,y1), (x2,y2), (255,0,0), 2)

# Harris Corner
corner_img = img.copy()

corners = cv2.cornerHarris(gray, 2, 3, 0.04)
corner_img[corners > 0.01 * corners.max()] = [0,255,0]

plt.imshow(sobel, cmap='gray')
plt.title("Sobel")
plt.show()

plt.imshow(canny, cmap='gray')
plt.title("Canny")
plt.show()

plt.imshow(line_img)
plt.title("Hough Lines")
plt.show()

plt.imshow(corner_img)
plt.title("Harris Corner")
plt.show()
