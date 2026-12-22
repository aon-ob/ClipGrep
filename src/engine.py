# import torch
# from transformers import AutoModel, AutoProcessor
import cv2

VIDEO_PATH = "D:/Medal clips/Clips/Rocket League/MedalTVRocketLeague20261215195646493.mp4"

# SigLIP 2 Base loading
# ckpt = "google/siglip2-base-patch16-224"
# model = AutoModel.from_pretrained(ckpt, device_map="cuda", dtype=torch.bfloat16, local_files_only=True).eval()
# processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)

video = cv2.VideoCapture(VIDEO_PATH, )
raw_fps = video.get(cv2.CAP_PROP_FPS)
rounded_fps = max(round(raw_fps), 1)

# Loop through the video extracting frames

saved_frames = []

frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
frame_idx = 0
while True:

    grabbed = video.grab()

    if not grabbed:
        break  # end of video

    if frame_idx % rounded_fps == 0:
        ret, frame = video.retrieve()
        if ret:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            print("Time stamp:", video.get(cv2.CAP_PROP_POS_MSEC))

            saved_frames.append({"timestamp": video.get(cv2.CAP_PROP_POS_MSEC), "frame": bgr_frame})

    frame_idx += 1


print(len(saved_frames))
