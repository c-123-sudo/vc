''' 12 Motion analysis and object tracking using optical flow and background subtraction techniques.'''
import cv2
import matplotlib.pyplot as plt

cap = cv2.VideoCapture("/content/Neymar.mp4")

fgbg = cv2.createBackgroundSubtractorMOG2()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    mask = fgbg.apply(frame)

# Show last frame
plt.imshow(mask, cmap='gray')

plt.title("Motion Detection")

plt.axis("off")

plt.show()

cap.release()
