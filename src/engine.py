import torch
from transformers import AutoModel, AutoProcessor
import cv2
import keyboard

VIDEO_PATH = "D:/Medal clips/Clips/Grand Theft Auto V/MedalTVGrandTheftAutoV20261118181507051.mp4"

# SigLIP 2
ckpt = "google/siglip2-so400m-patch14-384"
model = AutoModel.from_pretrained(ckpt, device_map="cuda", dtype=torch.bfloat16, local_files_only=True).eval()
processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)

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
video.release()
cv2.destroyAllWindows()

# Batch loop

all_embeddings = []
batch_size = 32

for i in range(0, len(saved_frames), batch_size):
    batch = saved_frames[i:i+batch_size]
    batch = [frame["frame"] for frame in batch] # Convert to list of numpy frame arrays without timestamps
 
    image_inputs = processor(images=batch, return_tensors="pt").to(model.device)

    # run infernece
    with torch.no_grad():
        outputs = model.get_image_features(**image_inputs) 
        image_embeddings = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        image_embeddings = torch.nn.functional.normalize(image_embeddings, p=2, dim=-1)
        all_embeddings.append(image_embeddings.cpu())
         
video_embeddings = torch.cat(all_embeddings, dim=0)

print(video_embeddings.shape)


# Text query

while True:
    if keyboard.is_pressed("q"):
        print("Exiting loop.")
        break

    query = input("Enter text query: ").lower()

    text_inputs = processor(text=[query], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.get_text_features(**text_inputs)
        text_embeddings = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        text_embeddings = text_embeddings.cpu()

    scores = torch.matmul(video_embeddings, text_embeddings.T).squeeze()
    top_scores, top_indices = torch.topk(scores, k=5)

    for score, idx in zip(top_scores, top_indices):

        timestamp = saved_frames[idx.item()]["timestamp"] / 1000 # In seconds

        print(f"Timestamp: {timestamp}s | Score: {score.item()}")

