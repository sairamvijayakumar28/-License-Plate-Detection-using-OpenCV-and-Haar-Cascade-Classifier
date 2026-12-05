# License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier
## Name:Sairam V
## Reg NO:212225230237
## Aim

To detect the license plate of a car in an image using a Haar Cascade classifier and blur it using Python and OpenCV.

## Software Required

1. Anaconda - Python 3.7
2. OpenCV (cv2)
3. NumPy
4. Matplotlib
5. Pre-trained Haar Cascade file for Russian license plates (`haarcascade_licence_plate_rus_16stages.xml`)

## Algorithm:

### Step1:

Import the required libraries and read the input image.

### Step2:

Create a function to display the image at a larger scale with the correct colours for matplotlib.

### Step3:

Load the pre-trained Haar Cascade classifier for license plates.

### Step4:

Detect the license plate using `detectMultiScale()` and draw a rectangle around it.

### Step5:

Convert the detected (x, y, w, h) values into an ROI, blur the ROI using `cv2.medianBlur()` and paste it back onto the original image.

### Step6:

Display the image with the blurred license plate.

## Program:

### Task 1: Import the usual libraries you think you'll need.

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

### Task 2: Read in the car_plate.jpg file from the repo.

```python
img = cv2.imread('linceseplate.jpeg')
```

### Task 3: Create a function that displays the image in a larger scale and correct coloring for matplotlib.

```python
def display(img):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.show()
```

```python
display(img)
```

**Output:**

<img width="986" height="573" alt="image" src="https://github.com/user-attachments/assets/761ee9df-7e06-4c7f-94f7-41cd8c9ae726" />

### Task 4: Load the haarcascade_russian_plate_number.xml file.

```python
plate_cascade = cv2.CascadeClassifier('haarcascade_licence_plate_rus_16stages.xml')
```

### Task 5: Create a function that takes in an image and draws a rectangle around what it detects to be a license plate.

```python
def detect_plate(img):
    img_copy = img.copy()
    
    plate_rects = plate_cascade.detectMultiScale(img_copy, scaleFactor=1.1, minNeighbors=5)
    
    for (x, y, w, h) in plate_rects:
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 0, 255), 3)
    
    return img_copy
```

```python
result = detect_plate(img)
```

```python
display(result)
```

**Output:**

<img width="986" height="573" alt="image" src="https://github.com/user-attachments/assets/cacf0d79-e3ee-4ead-a8ec-5d90bd3da736" />

### Final Task: Edit the function so that is effectively blurs the detected plate, instead of just drawing a rectangle around it.


```python
def detect_and_blur_plate(img):
    img_copy = img.copy()
    
    plate_rects = plate_cascade.detectMultiScale(img_copy, scaleFactor=1.1, minNeighbors=5)
    
    for (x, y, w, h) in plate_rects:
        roi = img_copy[y:y+h, x:x+w]
        roi = cv2.medianBlur(roi, 15)
        img_copy[y:y+h, x:x+w] = roi
    
    return img_copy
```

```python
result = detect_and_blur_plate(img)
```

```python
display(result)
```

**Output:**

<img width="986" height="573" alt="image" src="https://github.com/user-attachments/assets/3a11da09-6cf1-424d-9a61-8e7805bc9941" />

## Result:

Thus, the license plate in the image was successfully detected using a Haar Cascade classifier and blurred using median blur in Python and OpenCV.
