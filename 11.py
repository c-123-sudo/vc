'''  11Stereo vision and epipolar geometry, computation of fundamental matrix and visualization of epipolar lines.'''

import cv2
import numpy as np
import matplotlib.pyplot as plt

img1 = cv2.imread("/content/stereo_left.png", 0)
img2 = cv2.imread("/content/stereo_right.png", 0)

orb = cv2.ORB_create()

kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING)

matches = bf.match(des1, des2)

# Draw matches
result = cv2.drawMatches(img1, kp1,
                         img2, kp2,
                         matches[:20], None)

plt.imshow(result)
plt.title("Feature Matches")
plt.axis("off")
plt.show()

# Fundamental Matrix
pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

F, mask = cv2.findFundamentalMat(pts1,
                                 pts2,
                                 cv2.FM_LMEDS)

print("Fundamental Matrix:\n")
print(F)
