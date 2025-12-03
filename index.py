"""
hand_pose_detector.py

Simple hand posture detector using HSV skin segmentation + convexity defects.
Press ESC to quit.
"""

import cv2
import numpy as np
import math

WINDOW_MASK = "SkinMask (tune HSV)"
WINDOW_FRAME = "Camera"

def nothing(x):
    pass

def create_hsv_trackbars(win):
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Hmin", win, 0, 179, nothing)
    cv2.createTrackbar("Hmax", win, 40, 179, nothing)
    cv2.createTrackbar("Smin", win, 30, 255, nothing)
    cv2.createTrackbar("Smax", win, 200, 255, nothing)
    cv2.createTrackbar("Vmin", win, 50, 255, nothing)
    cv2.createTrackbar("Vmax", win, 255, 255, nothing)

def get_hsv_from_trackbars(win):
    hmin = cv2.getTrackbarPos("Hmin", win)
    hmax = cv2.getTrackbarPos("Hmax", win)
    smin = cv2.getTrackbarPos("Smin", win)
    smax = cv2.getTrackbarPos("Smax", win)
    vmin = cv2.getTrackbarPos("Vmin", win)
    vmax = cv2.getTrackbarPos("Vmax", win)
    return (hmin, smin, vmin), (hmax, smax, vmax)

def angle_between(a, b, c):
    # angle at point b formed by points a-b-c
    ab = (a[0]-b[0], a[1]-b[1])
    cb = (c[0]-b[0], c[1]-b[1])
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    mag1 = math.hypot(ab[0], ab[1])
    mag2 = math.hypot(cb[0], cb[1])
    if mag1*mag2 == 0:
        return 180.0
    cosv = dot / (mag1*mag2)
    cosv = max(-1.0, min(1.0, cosv))
    return math.degrees(math.acos(cosv))

def main(cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Error: cannot open camera/index:", cam_index)
        return

    create_hsv_trackbars(WINDOW_MASK)
    cv2.namedWindow(WINDOW_FRAME, cv2.WINDOW_NORMAL)

    print("Press ESC to quit. Adjust the HSV trackbars to get a clean skin mask.")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Error: cannot read frame.")
            break

        # Optional resize to improve speed on high-res cameras
        if frame.shape[1] > 900:
            frame = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)

        # Smooth and convert to HSV
        blur = cv2.GaussianBlur(frame, (7,7), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        lower, upper = get_hsv_from_trackbars(WINDOW_MASK)
        lower_np = np.array(lower, dtype=np.uint8)
        upper_np = np.array(upper, dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_np, upper_np)

        # Clean mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.GaussianBlur(mask, (7,7), 0)

        # Find contours
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            cv2.putText(frame, "No hand found", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            cv2.imshow(WINDOW_FRAME, frame)
            cv2.imshow(WINDOW_MASK, mask)
            if cv2.waitKey(10) & 0xFF == 27:
                break
            continue

        # Largest contour assumed hand
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 2000:
            cv2.putText(frame, "Move hand closer", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,165,255), 2)
            cv2.imshow(WINDOW_FRAME, frame)
            cv2.imshow(WINDOW_MASK, mask)
            if cv2.waitKey(10) & 0xFF == 27:
                break
            continue

        # Approximate contour
        epsilon = 0.01 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)

        # Convex hull and defects
        hull = cv2.convexHull(approx, returnPoints=False)
        hull_points = cv2.convexHull(approx, returnPoints=True)

        # Draw contour and hull
        cv2.drawContours(frame, [approx], -1, (0,255,0), 2)
        if hull_points is not None:
            cv2.polylines(frame, [hull_points], True, (255,0,0), 2)

        finger_defects = 0
        if hull is not None and len(hull) > 3:
            defects = cv2.convexityDefects(approx, hull)
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, depth = defects[i,0]
                    start = tuple(approx[s][0])
                    end   = tuple(approx[e][0])
                    far   = tuple(approx[f][0])
                    depth_val = depth / 256.0  # OpenCV stores depth * 256

                    # Filter by depth and angle
                    if depth_val > 10:                      # depth threshold (tune)
                        ang = angle_between(start, far, end)
                        if ang < 90:                        # angle threshold (tune)
                            finger_defects += 1
                            cv2.circle(frame, far, 5, (0,0,255), -1)
                            cv2.line(frame, start, far, (0,255,255), 1)
                            cv2.line(frame, end, far, (0,255,255), 1)

        estimated_fingers = 0
        if finger_defects > 0:
            estimated_fingers = finger_defects + 1
        estimated_fingers = min(5, estimated_fingers)

        if estimated_fingers >= 4:
            pose = "Open hand"
        elif estimated_fingers >= 2:
            pose = "Partially open"
        elif estimated_fingers == 1:
            pose = "One finger"
        else:
            pose = "Fist / No fingers"

        cv2.putText(frame, f"Fingers: {estimated_fingers}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, pose, (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Bounding box
        x,y,w,h = cv2.boundingRect(approx)
        cv2.rectangle(frame, (x,y), (x+w, y+h), (200,200,0), 2)

        # Show windows
        cv2.imshow(WINDOW_FRAME, frame)
        cv2.imshow(WINDOW_MASK, mask)

        if cv2.waitKey(10) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main(0)
