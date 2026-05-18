''' 3 Implementation of image enhancement techniques using spatial features(Gaussian, median, bilateral) and contrast enhancement.'''
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Gaussian Blur
gaussian = cv2.GaussianBlur(img, (5,5), 0)

# Median Blur
median = cv2.medianBlur(img, 9) # Changed ksize from 10 to 9

# Bilateral Filter
bilateral = cv2.bilateralFilter(img, 9, 75, 75)

# Contrast Enhancement
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
contrast = cv2.equalizeHist(gray)

plt.imshow(gaussian)
plt.title("Gaussian")
plt.show()

plt.imshow(median)
plt.title("Median")
plt.show()

plt.imshow(bilateral)
plt.title("Bilateral")
plt.show()

plt.imshow(contrast, cmap='gray')
plt.title("Contrast")
plt.show()
