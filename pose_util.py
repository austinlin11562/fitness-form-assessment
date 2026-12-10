import cv2
import mediapipe as mp
import numpy as np
import time
import math
import statistics
import scipy.stats as stats
from typing import List, Mapping, Optional, Tuple, Union

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
counter = 0
state = 'up'
hip_distance = 0
knee_distance = 0
relative_distance = 0
hka_angle = 0
hka_speed = 0
prev_hka_angle = 0
curr_time = 0
prev_time = 0
delta_time = 0
frames = 0
consistency = 0
detection_frequency = 3
hka_speed_list = []

HAS_CUSTOM_DRAW = True
start_px = (0, 0)
end_px = (0, 0)
right_shoulder_px = (0, 0)
right_hip_px = (0, 0)

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


def calculate_distance(landmark1, landmark2):
    distance = math.sqrt((landmark1[0] - landmark2[0]) ^ 2 + (landmark1[1] - landmark2[1]) ^ 2)

    return distance



def normalized_to_pixel_coordinates(
        normalized_xy: float, image_width: int,
        image_height: int) -> Union[None, Tuple[int, int]]:
    """Converts normalized value pair to pixel coordinates."""

    normalized_x = normalized_xy[0]
    normalized_y = normalized_xy[1]

    def is_valid_normalized_value(value: float) -> bool:
        return (value > 0 or math.isclose(0, value)) and (value < 1 or math.isclose(1, value))

    if not (is_valid_normalized_value(normalized_x) and is_valid_normalized_value(normalized_y)):
        return None

    x_px = min(math.floor(normalized_x * image_width), image_width - 1)
    y_px = min(math.floor(normalized_y * image_height), image_height - 1)
    return x_px, y_px


def get_special_segments(segments, image_cols, image_rows) -> List:
    ''' segments has a list of start_xy and end_xy fo line segments
        ends_xy list for starting xy pixels of segments
        Return matched list of XY coordinates in pxel units
    '''
    special_connections = []
    for segment in segments:
        start = segment[0]
        end = segment[1]
        start_px = normalized_to_pixel_coordinates(start, image_cols, image_rows)
        end_px = normalized_to_pixel_coordinates(end, image_cols, image_rows)
        if end_px is None:
           end_px = start_px

        special_connections.append( (start_px, end_px) )

    return special_connections

def change_res(cap, width, height):
    cap.set(3, width)
    cap.set(4, height)




def main():
    cap = cv2.VideoCapture(0)
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()

            frames += 1

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            image_rows, image_cols, _ = image.shape

            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            try:
                landmarks = results.pose_landmarks.landmark
                print("*** landmarks obtained ")

                left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                                landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                                landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                            landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                            landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]


                hka_angle = round(calculate_angle(left_hip, left_knee, left_ankle))
                curr_time = time.time()

                if curr_time - prev_time > 0:
                    hka_speed = round(abs(hka_angle - prev_hka_angle) / (abs((curr_time - prev_time)) * 10))
                    if state != 'up' and state != 'down':
                        hka_speed_list.append(hka_speed)
                prev_time = curr_time
                prev_hka_angle = round(calculate_angle(left_hip, left_knee, left_ankle))
                print("*** prev_hka_angle is: ", prev_hka_angle)

                cv2.putText(image, 'REPS', (280, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.putText(image, str(counter),
                            (300, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)



                if hka_angle < 100 and state == 'going down':
                    state = 'down'

                if hka_angle > 170:
                    if state == 'going up':
                        mean = sum(hka_speed_list) / len(hka_speed_list)
                        consistency = 1 / (1 + statistics.stdev(hka_speed_list) / mean) * 100
                        print(hka_speed_list)
                        print(consistency)
                        if consistency > 40:
                            counter += 1
                        if consistency < 40:
                            print('Rep too inconsistent!')
                            cv2.putText(image, 'Rep too inconsistent!', (250, 100),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 1, cv2.LINE_AA)
                        hka_speed_list.clear()

                    state = 'up'

                if 100 < hka_angle < 170:
                    if state == 'down':
                        state = 'going up'
                    elif state == 'up':
                        state = 'going down'

                print("*** state is: ", state)



                HAS_CUSTOM_DRAW = True

            except:
                start_px = (0, 0)
                end_px = (0, 0)
                right_shoulder_px = (0, 0)
                right_hip_px = (0, 0)
                HAS_CUSTOM_DRAW = False

            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3, circle_radius=0),
                                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
                                    )
            cv2.putText(image, 'Speed', (150, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            if HAS_CUSTOM_DRAW:
                cv2.putText(image, 'Alarm', (250, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                custom_connections = get_special_segments([(left_shoulder, left_hip),(right_shoulder, right_hip)], image_cols, image_rows)

                for connect in custom_connections:
                    cv2.line(image, connect[0], connect[1], (0, 0, 255), 4)


            cv2.imshow('Mediapipe Feed', image)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()