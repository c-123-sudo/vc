'''9 .Homography estimation and image warping for perspective correction and planar object alignment.'''
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

rows, cols = img.shape[:2]

pts1 = np.float32([[50,50],[200,50],[50,200],[200,200]])
pts2 = np.float32([[10,100],[200,50],[100,250],[220,220]])

H = cv2.getPerspectiveTransform(pts1, pts2)

warp = cv2.warpPerspective(img, H, (cols, rows))

plt.imshow(warp)
plt.title("Warped Image")
plt.show()
