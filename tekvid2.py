import cv2
import numpy as np
import mediapipe as mp
import time
import winsound 

# ---------- WARNA DALAM HSV ----------
color_ranges = {
    "Merah":        [(0,120,70),     (10,255,255)],
    "Merah_Tua":    [(160,120,70),   (180,255,255)],
    "Hijau":        [(35,40,40),     (85,255,255)],
    "Hijau_Tua":    [(25,40,40),     (70,255,200)],
    "Biru":         [(90,80,40),     (130,255,255)],
    "Biru_Laut":    [(85,80,40),     (100,255,255)],
    "Cyan":         [(80,50,50),     (100,255,255)],
    "Kuning":       [(20,100,100),   (35,255,255)],
    "Emas":         [(18,110,110),   (30,255,255)],
    "Cream":        [(15,10,180),    (30,60,255)],    
    "Oranye":       [(10,100,20),    (25,255,255)],
    "Coklat":       [(5,100,20),     (20,180,160)],
    "Pink":         [(140,40,40),    (170,255,255)],
    "Ungu":         [(125,40,40),    (160,255,255)],
    "Magenta":      [(135,60,60),    (165,255,255)],
    "Abu_Abu":      [(0,0,50),       (180,50,200)],
    "Putih":        [(0,0,200),      (180,20,255)],
    "Hitam":        [(0,0,0),        (180,255,50)]
}

# ---------- HAND DETECTION ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

last_ss_time = 0
ss_index = 1

# ---------- BUKA KAMERA ----------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow("Deteksi Warna - VSCode", cv2.WINDOW_NORMAL)

while True:
    ret, frame_original = cap.read()
    if not ret:
        break

    frame_original = cv2.flip(frame_original, 1)
    frame = frame_original.copy()
    h, w, _ = frame.shape

    # =============== HAND DETECTION ===============  
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    peace_detected = False

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            lm = hand.landmark

            finger_up = []
            finger_up.append(lm[8].y < lm[6].y)    # telunjuk
            finger_up.append(lm[12].y < lm[10].y)  # tengah
            finger_up.append(lm[16].y < lm[14].y)  # manis
            finger_up.append(lm[20].y < lm[18].y)  # kelingking

            if finger_up == [True, True, False, False]:
                peace_detected = True

    # ---------- ROI ----------
    roi_size = 400
    x1 = w//2 - roi_size//2
    y1 = h//2 - roi_size//2    
    x2 = x1 + roi_size
    y2 = y1 + roi_size

    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # ---------- BACKGROUND PIXELATED ----------
    small = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    # ---------- DETEKSI WARNA ----------
    mask_full = np.zeros((h, w), dtype=np.uint8)

    for name, (low, high) in color_ranges.items():
        mask = cv2.inRange(hsv, np.array(low), np.array(high))
        mask = cv2.medianBlur(mask, 7)

        mask_full[y1:y2, x1:x2] |= mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1500:
                x, y, w_box, h_box = cv2.boundingRect(cnt)

                cv2.rectangle(frame, (x + x1, y + y1),
                              (x + x1 + w_box, y + y1 + h_box),
                              (255,255,255), 2)

                cv2.putText(frame, name,
                            (x + x1, y + y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (255,255,255), 2)

    # ---------- MERGE PIXELATED + ROI ----------
    pixelated[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
    frame = pixelated

    # --- Gambar kotak ROI ---
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255,255,0), 2)

    # ========== AUTO SCREENSHOT (FRAME FINAL) ==========
    if peace_detected:
        now = time.time()
        if now - last_ss_time >= 2:
            filename = f"ss_{ss_index}.png"
            cv2.imwrite(filename, frame)   # FINAL PIXELATED FRAME

            winsound.Beep(1200, 150)       # <-- SOUND NOTIF

            ss_index += 1
            last_ss_time = now

    cv2.imshow("Deteksi Warna - VSCode", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
