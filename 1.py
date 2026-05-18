'''1 implementation of basic image processing(Image reading, display, grayscale conversion, resizing, cropping.)'''
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")

# BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Original Image
plt.imshow(img)
plt.show()

# Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

plt.imshow(gray, cmap='gray')
plt.show()

# Resize
resize = cv2.resize(img, (300, 300))

plt.imshow(resize)
plt.show()

# Crop
crop = img[50:200, 50:200]

plt.imshow(crop)
plt.show()
