import cv2
import numpy as np
import mediapipe as mp
import math

# Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.75)

# Drawing variables
canvas = None
draw_color = (0, 0, 255)
prev_x, prev_y = 0, 0

# Colors (BGR format)
colors = {
    "Red": (0, 0, 255),
    "Green": (0, 255, 0),
    "Blue": (255, 0, 0),
    "Yellow": (0, 255, 255),
    "Eraser": (0, 0, 0)
}
button_coords = {}

# Webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    if canvas is None:
        canvas = np.zeros_like(img)

    # UI background bar
    cv2.rectangle(img, (0, 0), (w, 70), (50, 50, 50), -1)
    
    # Draw Color Buttons
    x_start = 10
    for i, (name, color) in enumerate(colors.items()):
        x1 = x_start + i * 120
        x2 = x1 + 100
        y1, y2 = 10, 60
        button_coords[name] = (x1, x2, y1, y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        border_color = (255, 255, 255) if draw_color == color else (0, 0, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 2)
        cv2.putText(img, name, (x1 + 10, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Process hand
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lm_list = []
        for id, lm in enumerate(hand_landmarks.landmark):
            px, py = int(lm.x * w), int(lm.y * h)
            lm_list.append((px, py))

        mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        index_finger = lm_list[8]
        thumb_tip = lm_list[4]
        pinky_tip = lm_list[20]

        # Gesture: Clear canvas if pinky above middle finger
        if lm_list[20][1] < lm_list[12][1]:
            canvas = np.zeros_like(img)
            cv2.putText(img, 'Canvas Cleared!', (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Gesture: Hover over buttons to change color
        ix, iy = index_finger
        for name, (x1, x2, y1, y2) in button_coords.items():
            if x1 < ix < x2 and y1 < iy < y2:
                draw_color = colors[name]
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(img, f'{name} Selected', (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Drawing mode: if pinch (index near thumb)
        dist = math.hypot(index_finger[0] - thumb_tip[0], index_finger[1] - thumb_tip[1])
        if dist < 40:
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = index_finger
            cv2.line(canvas, (prev_x, prev_y), index_finger, draw_color, 7)
            prev_x, prev_y = index_finger
        else:
            prev_x, prev_y = 0, 0

        # Show index finger point
        cv2.circle(img, index_finger, 10, draw_color, -1)

    # Combine canvas and webcam image
    img_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(img_gray, 10, 255, cv2.THRESH_BINARY)
    img_inv = cv2.bitwise_not(mask)
    img_bg = cv2.bitwise_and(img, img, mask=img_inv)
    img_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    img = cv2.add(img_bg, img_fg)

    # Footer Info
    cv2.putText(img, 'Press Q to Quit', (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    cv2.imshow("Hand Drawing App", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
