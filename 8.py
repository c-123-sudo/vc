''' 8 Feature matching in object recognition using brute force or FLANN matchers.'''
import cv2
import matplotlib.pyplot as plt

# Using an available image file for demonstration purposes
img1 = cv2.imread("/content/image.jpg", 0)
img2 = cv2.imread("/content/image.jpg", 0)

orb = cv2.ORB_create()

kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

matches = bf.match(des1, des2)

# Ensure matches is not empty before slicing
# Also, it's good practice to handle cases where no descriptors are found
if des1 is not None and des2 is not None and len(matches) > 0:
    # Only take up to 20 matches, or fewer if not enough exist
    result = cv2.drawMatches(img1, kp1, img2, kp2, matches[:min(len(matches), 20)], None)
    plt.imshow(result)
    plt.title("Feature Matching")
    plt.show()
else:
    print("Could not find enough keypoints or matches to draw.")
    plt.imshow(img1)
    plt.title("Original Image 1 (No Matches)")
    plt.show()
