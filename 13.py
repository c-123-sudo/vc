''' 13 Image stitching and panorama creation using feature matching and homography.'''
import cv2
import matplotlib.pyplot as plt

img1 = cv2.imread("left.jpg")
img2 = cv2.imread("right.jpg")

img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

stitcher = cv2.Stitcher_create()

status, pano = stitcher.stitch([img1, img2])

if status == cv2.STITCHER_OK:

    plt.imshow(pano)
    plt.title("Panorama")
    plt.axis("off")
    plt.show()
