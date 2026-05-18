'''6 Implementation of geometric transformations: translation, rotation, scaling, affine and perspective transformations.'''
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("/content/image.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

rows, cols = img.shape[:2]

# Translation
M = np.float32([[1,0,50],[0,1,30]])
translate = cv2.warpAffine(img, M, (cols, rows))

# Rotation
M = cv2.getRotationMatrix2D((cols/2, rows/2), 45, 1)
rotate = cv2.warpAffine(img, M, (cols, rows))

# Scaling
scale = cv2.resize(img, None, fx=1.5, fy=1.5)

# Affine
pts1 = np.float32([[50,50],[200,50],[50,200]])
pts2 = np.float32([[10,100],[200,50],[100,250]])

M = cv2.getAffineTransform(pts1, pts2)

affine = cv2.warpAffine(img, M, (cols, rows))

# Perspective
pts1 = np.float32([[0,0],[cols,0],[0,rows],[cols,rows]])
pts2 = np.float32([[20,20],[cols-20,0],[0,rows],[cols,rows-20]])

M = cv2.getPerspectiveTransform(pts1, pts2)

perspective = cv2.warpPerspective(img, M, (cols, rows))

# Display
titles = ["Original","Translate","Rotate",
          "Affine","Perspective"]

images = [img, translate, rotate,
          affine, perspective]

for i in range(5):

    plt.subplot(1,5,i+1)

    plt.imshow(images[i])

    plt.title(titles[i])

    plt.axis("off")

plt.show()
