import cv2
import os

# ===== PATHS =====
REAL_PATH = r"D:\datasets\FF-C23\archive\FaceForensics++_C23\original"
FAKE_PATH = r"D:\datasets\FF-C23\archive\FaceForensics++_C23\Deepfakes"

OUTPUT_REAL = "data/train/real"
OUTPUT_FAKE = "data/train/fake"

# ===== SETTINGS =====
FRAME_SKIP = 15   

os.makedirs(OUTPUT_REAL, exist_ok=True)
os.makedirs(OUTPUT_FAKE, exist_ok=True)


def extract_frames(video_folder, output_folder, label):
    for video in os.listdir(video_folder):
        if not video.endswith(".mp4"):
            continue

        video_path = os.path.join(video_folder, video)
        cap = cv2.VideoCapture(video_path)

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % FRAME_SKIP == 0:
                filename = f"{label}_{video}_{frame_count}.jpg"
                save_path = os.path.join(output_folder, filename)

                cv2.imwrite(save_path, frame)
                saved_count += 1

            frame_count += 1

        cap.release()
        print(f"[{label}] {video} → {saved_count} frames saved")


print("Extracting REAL videos...")
extract_frames(REAL_PATH, OUTPUT_REAL, "real")

print("Extracting FAKE videos...")
extract_frames(FAKE_PATH, OUTPUT_FAKE, "fake")

print("DONE! Dataset ready.")