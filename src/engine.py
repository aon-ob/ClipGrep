import torch
from transformers import AutoModel, AutoProcessor
import cv2
import argparse

class ClipEngine: 
    def __init__(self, ckpt="google/siglip2-so400m-patch14-384"):
        self.model = AutoModel.from_pretrained(ckpt, device_map="cuda", dtype=torch.bfloat16, local_files_only=True).eval()
        self.processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
    
    def extract_frames(self, video_path, target_fps=1):

        video = cv2.VideoCapture(video_path, )
        raw_fps = video.get(cv2.CAP_PROP_FPS)
        frame_stride = max(round(raw_fps/target_fps), 1)

        saved_frames = []

        frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_idx = 0
        while True:
            grabbed = video.grab()

            if not grabbed:
                break  # end of video

            if frame_idx % frame_stride == 0:
                ret, frame = video.retrieve()
                if ret:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    print("Time stamp:", video.get(cv2.CAP_PROP_POS_MSEC))

                    saved_frames.append({"timestamp": video.get(cv2.CAP_PROP_POS_MSEC), "frame": rgb_frame})

            frame_idx += 1

        video.release()
        cv2.destroyAllWindows()

        return saved_frames

    def embed_frames(self, frames, batch_size=16):

        all_embeddings = []

        for i in range(0, len(frames), batch_size):
            batch = frames[i:i+batch_size]
            batch = [frame["frame"] for frame in batch] # Convert to list of numpy frame arrays without timestamps
        
            image_inputs = self.processor(images=batch, return_tensors="pt").to(self.model.device)

            # run infernece
            with torch.no_grad():
                outputs = self.model.get_image_features(**image_inputs) 
                image_embeddings = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
                image_embeddings = torch.nn.functional.normalize(image_embeddings, p=2, dim=-1)
                all_embeddings.append(image_embeddings.cpu())
                
        video_embeddings = torch.cat(all_embeddings, dim=0)
        return video_embeddings

    def embed_text(self, query):
        
        query_lower = query.lower()

        text_inputs = self.processor(text=[query_lower], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.get_text_features(**text_inputs)
            text_embeddings = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
            text_embeddings = torch.nn.functional.normalize(text_embeddings, p=2, dim=-1)
            text_embeddings = text_embeddings.cpu()
            
        return text_embeddings

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--video_path", default="", help="Path to the input video")
    parser.add_argument("-f", "--fps", default=1, type=float, help="Frames per second to extract")
    parser.add_argument("-b", "--batch_size", default=16, type=int, help="Batch size (large values may cause OOM errors)")
    parser.add_argument("-q", "--query", default="", help="Query to search with")
    args = parser.parse_args()

    engine = ClipEngine()
    frames = engine.extract_frames(video_path = args.video_path, target_fps = args.fps)
    video_embeddings = engine.embed_frames(frames = frames, batch_size = args.batch_size)
    text_embeddings = engine.embed_text(query=args.query)

    scores = torch.matmul(video_embeddings, text_embeddings.T).squeeze()
    top_scores, top_indices = torch.topk(scores, k=5)

    for score, idx in zip(top_scores, top_indices):

        timestamp = frames[idx.item()]["timestamp"] / 1000 # In seconds

        print(f"Timestamp: {timestamp}s | Score: {score.item()}")