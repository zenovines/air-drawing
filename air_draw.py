import cv2
import math
import mediapipe as mp
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
ret, frame = cap.read()
canvas = frame.copy()
canvas[:] = 0

x_prev = None
y_prev = None
brush_color = (255, 0, 0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    # Drawing color boxes
    cv2.rectangle(frame, (10,10), (100,100),(255, 0, 0), -1)
    cv2.rectangle(frame, (120,10), (210,100),(0, 255, 0), -1)
    cv2.rectangle(frame, (230,10), (320,100),(0, 0, 255), -1)
    cv2.rectangle(frame, (340,10), (430,100),(255,255,255), -1)
    cv2.putText(
        frame,
        "Erase",
        (348,65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,0,0),
        2
    )

    if brush_color == (255, 0, 0):
        cv2.rectangle(frame, (10,10), (100,100), (255,255,255), 4)
    elif brush_color == (0,255,0):
        cv2.rectangle(frame, (120,10), (210,100), (255,255,255), 4)
    elif brush_color == (0,0,255):
        cv2.rectangle(frame, (340,10), (4300,100), (255,255,255), 4)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            thumb_tip = 4
            index_tip = 8

            thumb_landmark = hand_landmarks.landmark[thumb_tip]
            index_landmark = hand_landmarks.landmark[index_tip]

            h, w, _ = frame.shape

            thumb_x = int(thumb_landmark.x * w)
            thumb_y = int(thumb_landmark.y * h)

            index_x = int(index_landmark.x * w)
            index_y = int(index_landmark.y * h)

            cv2.circle(frame,(index_x, index_y), 10, (0,0,255), -1)
            cv2.circle(frame,(thumb_x, thumb_y), 10, (0,255,0), -1)

            distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

            if distance < 40:
                # Color Selection
                if 10 <= index_x <= 100 and 10 <= index_y <= 100:
                    brush_color = (255,0,0)
                    print('Blue Selected')

                elif 120<= index_x <=210 and 10<= index_y <= 100:
                    brush_color = (0, 255, 0)
                    print('Green Selected')

                elif 230 <= index_x <= 320 and 10 <= index_y <= 100:
                    brush_color = (0, 0, 255)
                    print('Red Selected')
                elif 340<= index_x <= 430 and 10 <= index_y <= 100:
                     brush_color = "eraser"
            
                else:
                    if brush_color == "eraser":
                        cv2.line(
                             canvas,
                             (x_prev, y_prev),
                             (index_x, index_y),
                             (0,0,0),
                             40
                        )
                    elif x_prev is not None and y_prev is not None:
                        cv2.line(canvas,
                                (x_prev, y_prev),
                                (index_x, index_y),
                                brush_color,
                                20)
                x_prev, y_prev = index_x, index_y
            else:
                x_prev, y_prev = None, None
        
    combined = cv2.addWeighted(frame, 1, canvas, 1, 0)
    
    cv2.imshow("Drawing Board",combined)

    key = cv2.waitKey(1)
    if key == ord('s'):
        filename = f"drawing_{int(time.time())}.png"
        cv2.imwrite(filename, combined)
        print(f"Saved as {filename}")
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


