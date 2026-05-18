'''5 Image segmentation using classical techniques: Thresholding, Morphological operations, Watershed segmentation.'''
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Threshold
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Morphology
kernel = np.ones((5,5), np.uint8)

erode = cv2.erode(thresh, kernel)
dilate = cv2.dilate(thresh, kernel)

# Watershed
sure_bg = cv2.dilate(thresh, kernel, iterations=3)

dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)

_, sure_fg = cv2.threshold(dist,
                           0.5 * dist.max(),
                           255,
                           0)

sure_fg = np.uint8(sure_fg)

unknown = cv2.subtract(sure_bg, sure_fg)

_, markers = cv2.connectedComponents(sure_fg)

markers = markers + 1

markers[unknown == 255] = 0

markers = cv2.watershed(img, markers)

img[markers == -1] = [255,0,0]

# Display
titles = ["Threshold", "Erosion", "Dilation", "Watershed"]
images = [thresh, erode, dilate,
          cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]

for i in range(4):

    plt.subplot(1,4,i+1)

    if i == 3:
        plt.imshow(images[i])
    else:
        plt.imshow(images[i], cmap='gray')

    plt.title(titles[i])
    plt.axis("off")

plt.show()

