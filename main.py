import cv2
import numpy as np
import mediapipe as mp
import time
from collections import deque

VIDEO_PATH = "killer_whale_emote.mp4"   # <<--- set your video file path here
WEBCAM_INDEX = 0
MOUTH_OPEN_THRESHOLD = 0.12
SMOOTHING_FRAMES = 5

# Playback speed multiplier - higher values = faster playback
PLAYBACK_SPEED = 2.0  # 2x speed

# Robustness / responsiveness tuning
# EMA_ALPHA: higher -> more responsive but less smooth (0.6-0.8 is a good trade)
EMA_ALPHA = 0.7
# If the face is lost for up to this many frames, keep using the last EMA value
LOST_HOLD_FRAMES = 5
# Short streaks to require N consecutive frames to change state (1 = immediate)
ACTIVATE_FRAMES = 1
DEACTIVATE_FRAMES = 1

# Window positions for instant pop-up
POPUP_X = 100
POPUP_Y = 100
OFFSCREEN_X = -10000
OFFSCREEN_Y = -10000

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1,
                             refine_landmarks=True, min_detection_confidence=0.5,
                             min_tracking_confidence=0.5)

TOP_LIP_IDX = 13
BOTTOM_LIP_IDX = 14

def normalized_distance(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

def compute_mouth_open_ratio(landmarks):
    xs = [lm[0] for lm in landmarks]
    ys = [lm[1] for lm in landmarks]
    bbox_h = max(ys) - min(ys)
    if bbox_h <= 1e-6:
        return 0.0
    top = landmarks[TOP_LIP_IDX]
    bottom = landmarks[BOTTOM_LIP_IDX]
    dist = normalized_distance(top, bottom)
    return dist / bbox_h

def main():
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    video = cv2.VideoCapture(VIDEO_PATH)
    if not video.isOpened():
        print("Cannot open video file.")
        return
    
    # Get video properties
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_skip = max(1, int(PLAYBACK_SPEED))  # How many frames to skip for speed

    gesture_history = deque(maxlen=SMOOTHING_FRAMES)
    playing = False
    video_window_shown = False
    last_frame_time = time.time()

    # Pre-create the Video window off-screen and initialize it with one frame.
    # Moving an already-created window on-screen is much faster than creating
    # a new window, so the video will 'pop' instantly when we move it.
    try:
        cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
        # grab an initial frame to populate the window
        vret_init, vframe_init = video.read()
        if not vret_init:
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            vret_init, vframe_init = video.read()
        if not vret_init:
            # fallback black frame if video couldn't provide one
            vframe_init = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.imshow("Video", vframe_init)
        # move off-screen to hide
        cv2.moveWindow("Video", OFFSCREEN_X, OFFSCREEN_Y)
        # rewind video back to start so playback begins from start when shown
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    except Exception:
        # if any backend doesn't support these operations, we'll fall back to
        # creating/destroying the window during runtime (older behavior)
        pass

    # EMA and loss-hold state
    mouth_ratio_ema = 0.0
    last_mouth_ratio = 0.0
    frames_since_face = 0
    open_streak = 0
    close_streak = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(img_rgb)

        mouth_ratio = 0.0
        annotated = frame.copy()

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            landmarks = [(p.x, p.y) for p in lm]
            mouth_ratio = compute_mouth_open_ratio(landmarks)

            # update EMA for robustness against jitter and fast motion
            mouth_ratio_ema = EMA_ALPHA * mouth_ratio + (1.0 - EMA_ALPHA) * mouth_ratio_ema
            last_mouth_ratio = mouth_ratio
            frames_since_face = 0

            ih, iw = frame.shape[:2]
            top = landmarks[TOP_LIP_IDX]; bottom = landmarks[BOTTOM_LIP_IDX]
            tpt = (int(top[0]*iw), int(top[1]*ih))
            bpt = (int(bottom[0]*iw), int(bottom[1]*ih))

        # If face temporarily missing, hold the EMA value for a few frames so
        # quick motion doesn't produce false negatives. If face is gone longer,
        # slowly decay the EMA.
        if not results.multi_face_landmarks:
            frames_since_face += 1
            if frames_since_face <= LOST_HOLD_FRAMES:
                # keep last EMA (no-op)
                pass
            else:
                # gently decay EMA towards 0 to avoid stale open state forever
                mouth_ratio_ema *= 0.9

        # determine open/closed using the EMA (more stable) rather than raw
        is_open = mouth_ratio_ema > MOUTH_OPEN_THRESHOLD

        # fast streak-based activation to remain responsive while avoiding
        # flicker; these are short by default to keep instant feel
        if is_open:
            open_streak += 1
            close_streak = 0
        else:
            close_streak += 1
            open_streak = 0

        if open_streak >= ACTIVATE_FRAMES and not playing:
            playing = True
        elif close_streak >= DEACTIVATE_FRAMES and playing:
            playing = False

        # if playing, read and show next frame and move the pre-created window on-screen
        if playing:
            if not video_window_shown:
                try:
                    # move the window on-screen for an instant pop-up
                    cv2.moveWindow("Video", POPUP_X, POPUP_Y)
                    video_window_shown = True
                except Exception:
                    # fallback to creating window if moveWindow isn't available
                    cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
                    video_window_shown = True

            # Skip frames based on playback speed
            for _ in range(frame_skip - 1):
                video.read()  # skip intermediate frames
            
            vret, vframe = video.read()  # read the frame we'll display
            if not vret:
                # loop the video — or set playing False depending on desired behavior
                video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                # Skip frames after loop too
                for _ in range(frame_skip - 1):
                    video.read()
                vret, vframe = video.read()
            if vret and video_window_shown:
                cv2.imshow("Video", vframe)
        else:
            # hide the window by moving it off-screen for fast disappearance
            if video_window_shown:
                try:
                    cv2.moveWindow("Video", OFFSCREEN_X, OFFSCREEN_Y)
                    video_window_shown = False
                except Exception:
                    # fallback to destroying the window if moveWindow isn't supported
                    cv2.destroyWindow("Video")
                    video_window_shown = False

        cv2.imshow("Camera (press q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    video.release()
    # ensure any windows we created are destroyed
    if video_window_shown:
        try:
            cv2.destroyWindow("Video")
        except Exception:
            pass
    cv2.destroyAllWindows()
    face_mesh.close()

if __name__ == "__main__":
    main()
