'''7 Feature detection and description using SIFT, ORB, and visualization of keypoints.'''
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# SIFT
sift = cv2.SIFT_create()

kp1, des1 = sift.detectAndCompute(gray, None)

sift_img = cv2.drawKeypoints(img,
                             kp1,
                             None)

# ORB
orb = cv2.ORB_create()

kp2, des2 = orb.detectAndCompute(gray, None)

orb_img = cv2.drawKeypoints(img,
                            kp2,
                            None)

# Convert to RGB
sift_img = cv2.cvtColor(sift_img,
                        cv2.COLOR_BGR2RGB)

orb_img = cv2.cvtColor(orb_img,
                       cv2.COLOR_BGR2RGB)

# Display
plt.subplot(1,2,1)
plt.imshow(sift_img)
plt.title("SIFT")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(orb_img)
plt.title("ORB")
plt.axis("off")

plt.show()
