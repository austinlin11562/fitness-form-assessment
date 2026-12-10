import cv2
import mediapipe as mp
import numpy as np
import time
import math
import statistics
import scipy.stats as stats
import pose_util as p_util

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
cap = cv2.VideoCapture(0)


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
delta_time =0 
frames = 0
consistency = 0
detection_frequency = 2
PROCESS_WIDTH = 640
MODEL_COMPLEXITY = 0

DOWN_ANGLE = 100
UP_ANGLE = 160
back_accuracy = 100
depths_accuracy = 100
knee_hip_accuracy = 100
ankle_hip_accuracy = 100
foot_placement_accuracy = 100

hka_speed_list = []

accuracy = round((3*back_accuracy+depths_accuracy+2*knee_hip_accuracy+ankle_hip_accuracy+foot_placement_accuracy)/8)

HAS_POSE_DATA = True
ENABLE_POSE = True
SHOW_DEBUG = True

pose_connection_colors= [
    (14, 227, 31),
    (23, 211, 232),
    (46, 57, 201),
    (0, 0, 255),
    (201, 57, 46),
    (31, 227, 14),
    (232, 211, 23),
    (31, 227, 14),
    (204, 120, 47),
    (31, 227, 14),
    (204, 120, 47),
    (31, 227, 14)  ]
pose_connection_color = pose_connection_colors[0]

P_STATE_GOOD = 'Good'
P_STATE_CAUTION = 'Caution'
P_STATE_ALARM = 'Alarm'
P_STATE = P_STATE_GOOD
BACK_ALARM = False
KNEE_ALARM_CLOSE = False
KNEE_ALARM_FAR = False
TOO_LOW_ALARM = False
FOOT_PLACEMENT_ALARM = False
FOOT_ANGLE_ALARM_LOW = False
FOOT_ANGLE_ALARM_HIGH = False
ANKLE_HIP_ALARM_LOW = False
ANKLE_HIP_ALARM_HIGH = False
pose_state_colors = {
    P_STATE_GOOD:pose_connection_colors[0],
    P_STATE_CAUTION:pose_connection_colors[1],
    P_STATE_ALARM:pose_connection_colors[2],
    }


    
    
        

def calculate_angle(p1, p2, p3):
    v1 = [p1[0] - p2[0], p1[1] - p2[1]]
    v2 = [p3[0] - p2[0], p3[1] - p2[1]]
    dot_product = sum(v1[i] * v2[i] for i in range(2))

    magnitude_v1 = math.sqrt(sum(v1[i] ** 2 for i in range(2)))
    magnitude_v2 = math.sqrt(sum(v2[i] ** 2 for i in range(2)))

    cos_theta = dot_product / (magnitude_v1 * magnitude_v2)
    cos_theta = min(1.0, max(cos_theta, -1.0))
    angle = math.degrees(math.acos(cos_theta))

    return angle

def calculate_distance(a, b):
    distance = math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
    return distance


image_rows = 0
image_cols = 0
p_util.change_res(cap,1280,720)
if cap.isOpened():
    ret, frame = cap.read()
    image_rows, image_cols, _ = frame.shape
    print("reslution sets to:", image_rows, image_cols)

PROCESS_HEIGHT = round(PROCESS_WIDTH * image_rows / image_cols)

results = None
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=MODEL_COMPLEXITY) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        
        frames += 1

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        proc = cv2.resize(image, (PROCESS_WIDTH, PROCESS_HEIGHT), interpolation=cv2.INTER_AREA)
        proc.flags.writeable = False

        
        fresh_detection = results is None or frames % detection_frequency == 0
        if fresh_detection:
            results = pose.process(proc)

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks is None:
            HAS_POSE_DATA = False
        else:
          try:
            landmarks = results.pose_landmarks.landmark

            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z]
            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].z]
            left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].z]
            right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].z]
            right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].z]
            left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].z]
            left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].z]
            right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].z]
            right_foot_index = [landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].x,landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].y, landmarks[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value].z]
            left_foot_index = [landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].x,landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].y, landmarks[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value].z]
            hka_angle = round(calculate_angle(left_hip,left_knee,left_ankle))
            sha_angle = round(calculate_angle(left_shoulder,left_hip,left_ankle))



            right_foot_angle = round(calculate_angle(right_foot_index,right_ankle,left_ankle))
            left_foot_angle = round(calculate_angle(left_foot_index,left_ankle,right_ankle))

            curr_time = time.time()
            if fresh_detection:
                if prev_time > 0 and curr_time > prev_time:
                    hka_speed = abs(hka_angle - prev_hka_angle) / (curr_time - prev_time)
                    if state == 'going down' or state == 'going up':
                        hka_speed_list.append(hka_speed)
                prev_time = curr_time
                prev_hka_angle = hka_angle

            
               
            
            hip_distance = calculate_distance(left_hip,right_hip)
            knee_distance = calculate_distance(left_knee,right_knee)
            ankle_z_difference = round((left_ankle[2] - right_ankle[2])*10)
            ankle_x_difference = calculate_distance(left_ankle,right_ankle)

            relative_ankle_hip_distance = hip_distance/ankle_x_difference
            relative_knee_hip_distance = hip_distance/knee_distance

            if ENABLE_POSE:    
                cv2.putText(image, 'Reps', (520,150), 
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(image, str(counter),
                        (520,120),
                        cv2.FONT_HERSHEY_DUPLEX, 2, (255,255,255), 2, cv2.LINE_AA)

            if not -3<= ankle_z_difference <= 3:
                foot_placement_accuracy = 70
                FOOT_PLACEMENT_ALARM = True
            else:
                FOOT_PLACEMENT_ALARM = False
            
            if not FOOT_PLACEMENT_ALARM:

                if left_foot_angle <= 110 or right_foot_angle <= 110:
                    FOOT_ANGLE_ALARM_LOW = True
                elif left_foot_angle >= 130 or right_foot_angle >= 130:
                    FOOT_ANGLE_ALARM_HIGH = True
            else:
                FOOT_ANGLE_ALARM_HIGH = False
                FOOT_ANGLE_ALARM_LOW = False
            
            if relative_ankle_hip_distance < 1.1:
                ankle_hip_accuracy = (relative_ankle_hip_distance/1.1)*100
                ANKLE_HIP_ALARM_LOW = True
            else:
                ANKLE_HIP_ALARM_LOW = False
            
            if relative_knee_hip_distance > 1.25:
                ankle_hip_accuracy = (1.35/relative_ankle_hip_distance)*100
                ANKLE_HIP_ALARM_HIGH = True
            else:
                ANKLE_HIP_ALARM_HIGH = False

            if sha_angle <= 145:
                back_accuracy = (sha_angle/145)*100
                BACK_ALARM = True
            else:
                BACK_ALARM = False
                
            if hka_angle <=80:
                depths_accuracy = (hka_angle/80)*100
                TOO_LOW_ALARM = True
            else:
                TOO_LOW_ALARM = False
               
            if relative_knee_hip_distance < 1.15:
                knee_hip_accuracy = (relative_knee_hip_distance/1.15)*100
                if state == 'down':
                    KNEE_ALARM_CLOSE = True
                else:
                    KNEE_ALARM_CLOSE = False
            else:
                KNEE_ALARM_CLOSE = False
            
            
            if relative_knee_hip_distance > 1.35:
                knee_hip_accuracy = (1.35/relative_knee_hip_distance)*100
                if state == 'down':
                    KNEE_ALARM_FAR = True
                else:
                    KNEE_ALARM_FAR = False
            else:
                KNEE_ALARM_FAR = False
        
            
            accuracy = round((3*back_accuracy+depths_accuracy+2*knee_hip_accuracy+ankle_hip_accuracy+foot_placement_accuracy)/8)

            if 85<=accuracy<=100:
                P_STATE = P_STATE_GOOD 
            elif 70<=accuracy<85:
                P_STATE = P_STATE_CAUTION 
            else:
                P_STATE = P_STATE_ALARM 
            
            
            if ENABLE_POSE:

                cv2.putText(image, 'Accuracy', (790,150),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(image, str(accuracy)+"%",
                        (760,120),
                        cv2.FONT_HERSHEY_DUPLEX, 2, (255,255,255), 2, cv2.LINE_AA)

            if hka_angle < DOWN_ANGLE:
                state = 'down'
            elif hka_angle > UP_ANGLE:
                if state == 'down' or state == 'going up':
                    counter += 1
                    if len(hka_speed_list) >= 2:
                        mean = sum(hka_speed_list)/len(hka_speed_list)
                        if mean > 0:
                            consistency = 1/(1+statistics.stdev(hka_speed_list)/mean)*100
                hka_speed_list.clear()
                state = 'up'
            else:
                if state == 'down':
                    state = 'going up'
                elif state == 'up':
                    state = 'going down'

            if SHOW_DEBUG:
                cv2.putText(image, 'knee: '+str(hka_angle)+' ('+str(DOWN_ANGLE)+'/'+str(UP_ANGLE)+')', (30,650),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,255,255), 1, cv2.LINE_AA)
                cv2.putText(image, 'state: '+state, (30,680),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,255,255), 1, cv2.LINE_AA)

            print("Reps:", counter, "| state:", state, "| knee angle:", hka_angle, "| accuracy:", accuracy)

            HAS_POSE_DATA = True

            

          except Exception as e:
            print(f"Pose analysis error: {e}")
            HAS_POSE_DATA = False

        

        

        if ENABLE_POSE:    
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(255,255,255), thickness=3, circle_radius=0), 
                                    mp_drawing.DrawingSpec(color=(pose_state_colors[P_STATE]), thickness=2, circle_radius=2) 
                                    )
            
            if P_STATE == P_STATE_ALARM and HAS_POSE_DATA:

                custom_connections = p_util.get_special_segments([(left_shoulder, left_hip),(right_shoulder, right_hip)], image_cols, image_rows)

                for connect in custom_connections:
                    cv2.line(image, connect[0], connect[1], pose_connection_colors[3], 6)
            
            if BACK_ALARM and HAS_POSE_DATA:
                cv2.putText(image, 'Keep back straighter!', (500,600), 
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if KNEE_ALARM_CLOSE and HAS_POSE_DATA:
                cv2.putText(image, 'Keep knees further!', (510,630), 
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if KNEE_ALARM_FAR and HAS_POSE_DATA:
                cv2.putText(image, 'Keep knees further!', (510,650), 
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if TOO_LOW_ALARM and HAS_POSE_DATA:
                cv2.putText(image, 'Dont go so low!', (520,670),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if FOOT_PLACEMENT_ALARM and HAS_POSE_DATA:
                cv2.putText(image, 'Fix foot placement!', (500,690),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if FOOT_ANGLE_ALARM_LOW and HAS_POSE_DATA:
                cv2.putText(image, 'Turn feet out more!', (500,710),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if FOOT_ANGLE_ALARM_HIGH and HAS_POSE_DATA:
                cv2.putText(image, 'Turn feet in more!', (500,730),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)
            if (ANKLE_HIP_ALARM_LOW or ANKLE_HIP_ALARM_HIGH) and HAS_POSE_DATA:
                cv2.putText(image, 'Adjust stance width!', (500,750),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,255), 1, cv2.LINE_AA)


        cv2.imshow('Mediapipe Feed', image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()