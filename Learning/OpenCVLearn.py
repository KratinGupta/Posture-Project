import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def rescaleFrame(frame, scale=0.75):
    # this resize works for images, videos and live video

    width = int(frame.shape[1] * scale)  # frame.shape[1] is the width of the image
    height = int(frame.shape[0] * scale) # frame.shape[0] is the height of the image
    dimensions = (width, height)

    return cv.resize(frame, dimensions, interpolation=cv.INTER_AREA)

def changeRes(width, height):
    # this function changes the resolution of live video only
    capture.set(3, width)  # 3 is the code for width
    capture.set(4, height) # 4 is the code for height

def translate(img, x, y):
    # x is the number of pixels to move in x direction
    # y is the number of pixels to move in y direction
    transMat = np.float32([[1, 0, x], [0, 1, y]]) #Translation matrix
    # x' = [1, 0, tx]([x y 1])^T
    # y' = [0, 1, ty]([x y 1])^T

    dimensions = (img.shape[1], img.shape[0]) #width and height
    return cv.warpAffine(img, transMat, dimensions)

def rotate(img, angle, rotPoint=None):
    (height, width) = img.shape[:2] # means assigning to forst 2 values of shape

    if rotPoint is None:
        rotPoint = (width//2, height//2) #center of the image

    rotMat = cv.getRotationMatrix2D(rotPoint, angle, 1.0) #1.0 is the scale factor
    dimensions = (width, height)

    return cv.warpAffine(img, rotMat, dimensions)


img = cv.imread('Photos\cat.jpg')
img2 = cv.imread('Photos\cats.jpg')
# cv.imshow('Cat', img)
capture = cv.VideoCapture('Videos\dog.mp4')

#This is to run the video
# while True:
#     ret, frame = capture.read() #This returns the frame and ret sees that the frame is right
#     cv.imshow('Video', frame)
#     if cv.waitKey(20) & 0xFF==ord('d'): #This waits for 20 milliseconds and if 'd' is pressed it breaks the loop
#         break


#Lets see some functions in openCV

#converting to grayscale
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)


#Blurring the image
blur = cv.GaussianBlur(img, (15, 15), cv.BORDER_DEFAULT) #More the kernel (15,15) here more blur

#Edge Cascade
canny = cv.Canny(img, 120, 170) #125 and 175 are the threshold values
#Canny edge cascade algo uses 2 threshold values to detect edges
#Above maxVal (Sure Edge): If a pixel's gradient is higher than this value, it is considered a strong edge. It is immediately accepted and drawn in white.

#Below minVal (Non-Edge): If a pixel's gradient is lower than this value, it is considered noise. It is immediately discarded and made black.

#Between minVal and maxVal (Weak Edge): These are "maybe" edges. They are not strong enough to be definite edges but not weak enough to be pure noise.
#These pixels are only accepted as edges if they are connected to strong edges. Otherwise, they are discarded.
# If we blur the image its easier to detect edges

#Dilating the image
dilated = cv.dilate(canny, (7,7), iterations=3) #This makes the edges more visible, (7,7) is the kernel size
# iterations is how many times we want to dilate
# Dilating makes the white region in the image larger.

#Eroding the image
eroded = cv.erode(dilated, (7,7), iterations=3)
#This makes the edges thinner again, (7,7) is the kernel size

#Resizing the image
resize = cv.resize(img, (500,500), interpolation=cv.INTER_CUBIC) 
#This resizes the image to 500x500
# interpolation=cv.INTER_CUBIC is used for better quality

#Cropping
#images are like array where we can crop them like arrays
cropped = img[50:200, 200:400] #This crops the image from y=50 to y=200 and x=200 to x=400

#Translation
translated = translate(img, 100, 100) #This translates the image 100 pixels right and 100 pixels down

#Flipping
flipped = cv.flip(img, 1) #1 means horizontal flip, 0 means vertical flip, -1 means both

# cv.imshow('Color', img)
# cv.imshow('Gray', gray)
# cv.imshow('Blur', blur)
# cv.imshow('Canny', canny)
# cv.imshow('Dilated', dilated)
# cv.imshow('Eroded', eroded)
# cv.imshow('Resize', resize)
# cv.imshow('Cropped', cropped)
# cv.imshow('Translated', translated)




#Contours
# contours are the curves joining all the continuous points along a boundary which have same color or intensity
gray2 = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)
blur2 = cv.GaussianBlur(gray2, (5,5), cv.BORDER_DEFAULT)

canny2 = cv.Canny(blur2, 125, 175)

ret, thresh = cv.threshold(gray2, 125, 255, cv.THRESH_BINARY)
# cv.imshow('Thresh', thresh)
#thresh is the binary image
#if intensity value is greater than 125 it is set to 255 else it is set to 0
#This reduces no of contours detected



contours, hierarchies = cv.findContours(canny2, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
#heiharchies is the hierarchy of contours like what is inside of what contour
#Contour is a list of all the points in the boundary
#Chainapprox_none stores all the points of the contour
#Chainapprox_simple stores only the corner points of the contour
#Like if we have a rectangle it stores only 4 points
# print(f'{len(contours)} contours found!')

blank2 = np.zeros(img2.shape, dtype='uint8') #To draw on
cv.drawContours(blank2, contours, -1, (255,0,0), 2)
# cv.imshow('Contours', blank2)
#In place of -1 we could add the number of the contour we want to display, here we wanted all of them
# 2 is thickness of the contour line




#Swaitching color spaces

#gray scale conversion was done above
hsv = cv.cvtColor(img2, cv.COLOR_BGR2HSV)
# cv.imshow('HSV', hsv)

lab = cv.cvtColor(img2, cv.COLOR_BGR2LAB)
# cv.imshow('LAB', lab)

#RGB conversion
imgRGB = cv.cvtColor(img2, cv.COLOR_BGR2RGB)
cv.imshow('RGB', imgRGB)

#RGB image using matplotlib
# plt.imshow(img2) 
# plt.imshow(imgRGB) #This will show the correct colors
# plt.show() #This displays the image as an RGB image instead of BGR.



# in case of video, next 2 commands
# capture.release()
# cv.destroyAllWindows()


#For img this at end
cv.waitKey(0)


 