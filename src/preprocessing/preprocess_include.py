import os
import cv2
import mediapipe as mp
import numpy as np
import glob
import json
from tqdm import tqdm

# Initialize MediaPipe Holistic Tasks API
BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = 'holistic_landmarker.task'

def extract_landmarks(results):
    if results.face_landmarks and len(results.face_landmarks) > 0:
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks]).flatten()
    else:
        face = np.zeros(1434)
    if results.pose_landmarks and len(results.pose_landmarks) > 0:
        pose = np.array([[res.x, res.y, res.z, getattr(res, 'visibility', 0.0)] for res in results.pose_landmarks]).flatten()
    else:
        pose = np.zeros(132)
    if results.left_hand_landmarks and len(results.left_hand_landmarks) > 0:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks]).flatten()
    else:
        lh = np.zeros(63)
    if results.right_hand_landmarks and len(results.right_hand_landmarks) > 0:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks]).flatten()
    else:
        rh = np.zeros(63)
    return np.concatenate([pose, face, lh, rh])

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    sequence = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30

    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO
    )

    with HolisticLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            timestamp_ms = int((frame_idx / fps) * 1000)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)
            landmarks = extract_landmarks(results)
            sequence.append(landmarks)
            frame_idx += 1

    cap.release()
    return np.array(sequence)

def process_single_video(vp):
    OUTPUT_PROCESSED_DIR = "data/processed_include"
    label = os.path.basename(os.path.dirname(vp))
    vid_name = os.path.splitext(os.path.basename(vp))[0]

    seq_name = f"{label}_{vid_name}"
    out_path = os.path.join(OUTPUT_PROCESSED_DIR, f"{seq_name}.npy")

    if not os.path.exists(out_path):
        seq = process_video(vp)
        if len(seq) > 0:
            np.save(out_path, seq)

    return {
        'video_path': vp,
        'label': label,
        'npy_path': out_path
    }

def main():
    import concurrent.futures
    import multiprocessing

    # Adjust this to where you extract the INCLUDE dataset
    DATASET_DIR = "data/raw/INCLUDE"
    OUTPUT_PROCESSED_DIR = "data/processed_include"
    os.makedirs(OUTPUT_PROCESSED_DIR, exist_ok=True)

    video_files = []
    for ext in ["*.mp4", "*.MP4", "*.avi", "*.AVI", "*.mov", "*.MOV"]:
        video_files.extend(glob.glob(os.path.join(DATASET_DIR, "**", ext), recursive=True))

    video_files = list(set(video_files))
    print(f"Found {len(video_files)} videos in INCLUDE dataset.")

    dataset_metadata = []

    # Process each video in parallel
    num_cores = multiprocessing.cpu_count()
    print(f"Starting parallel extraction using {num_cores} cores...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = {executor.submit(process_single_video, vp): vp for vp in video_files}

        for future in tqdm(concurrent.futures.as_completed(futures), total=len(video_files), desc="Extracting INCLUDE poses"):
            try:
                metadata = future.result()
                dataset_metadata.append(metadata)
            except Exception as exc:
                print(f"{futures[future]} generated an exception: {exc}")

    # Create an index mapping for labels
    labels = sorted(list(set([item['label'] for item in dataset_metadata])))
    label2idx = {lbl: i for i, lbl in enumerate(labels)}

    os.makedirs('data/splits', exist_ok=True)
    with open('data/splits/include_metadata.json', 'w') as f:
        json.dump({
            'videos': dataset_metadata,
            'label2idx': label2idx,
            'num_classes': len(labels)
        }, f, indent=4)

    print(f"Extraction complete! Found {len(labels)} unique classes.")

if __name__ == "__main__":
    main()
