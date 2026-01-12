import cv2 as cv
import numpy as np

blank = np.zeros((500,500,3), dtype='uint8') #500*500 is the dimesnion,3 is the number of color channels and uint8 is the datatype for images.
img = cv.imread('Photos/cat.jpg')

#to Piant the image on the blank image
blank[:] = 0,255,0

#We can also paint a certain area
blank[200:300, 300:400] = 255,0,0

#Draw a rectangle
cv.rectangle(blank, (0,0), (500,250), (0,0,255), thickness= cv.FILLED) #top left corner is (0,0) and bottom right corner is (500,500)
#cv.Filled fills the rectangle

#Draw a circle
cv.circle(blank, (250,250), 40, (255,255,0), thickness=3) #center is (250,250) and radius is 40
# cv.imshow('Cat', img)

#Draw a line
cv.line(blank, (0,0), (500,500), (255,255,255), thickness=3)
cv.imshow('Blank', blank)

#Write text
cv.putText(blank, 'Hello World', (250,250), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), thickness=2) #orgin is (250,250), font is FONT_HERSHEY_SIMPLEX, font scale is 1.0, color is (0,0,0)
cv.imshow('Blank', blank)

cv.waitKey(0) 