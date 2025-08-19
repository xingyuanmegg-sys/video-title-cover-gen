import cv2
import numpy as np
from PIL import Image
from skimage import filters, color
from transformers import pipeline
import torch
from collections import Counter


class AdvancedCoverGenerator:
    def __init__(self, clip_model_name="openai/clip-vit-base-patch32"):

        # Initialize CLIP model (for image-text relevance scoring)
        self.clip_pipe = pipeline(
            "zero-shot-image-classification",
            model=clip_model_name,
            device=0 if torch.cuda.is_available() else -1
        )

    def extract_keyframes(self, video_path, num_frames=10):
        cap = cv2.VideoCapture(video_path)
        frames = []
        prev_frame = None
        diff_scores = []

        #calculate the difference between frames
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_frame is not None:
                diff = cv2.absdiff(gray, prev_frame)
                diff_scores.append(np.mean(diff))
            prev_frame = gray

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Find moments with most significant changes
        diff_threshold = np.percentile(diff_scores, 90)
        selected_indices = []

        for i in range(len(diff_scores)):
            if diff_scores[i] > diff_threshold:
                selected_indices.append(i)
                if len(selected_indices) >= num_frames:
                    break

        for idx in selected_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(pil_img)

        cap.release()
        return frames

    def calculate_sharpness(self, image):
        gray = np.array(image.convert('L'))
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def calculate_visual_attractiveness(self, image):
        np_img = np.array(image)
        # 1. Color richness
        hsv = cv2.cvtColor(np_img, cv2.COLOR_RGB2HSV)
        color_richness = np.std(hsv[:, :, 0]) + np.std(hsv[:, :, 1])
        # 2. Contrast
        gray = color.rgb2gray(np_img)
        contrast = np.std(gray) * 100
        # 3. Brightness balance
        brightness = np.mean(hsv[:, :, 2])
        brightness_score = 1 - abs(brightness - 127.5) / 127.5
        # 4. Edge density (indicates detail richness)
        edges = filters.sobel(gray)
        edge_density = np.mean(edges)
        # Composite score
        return 0.3 * color_richness + 0.3 * contrast + 0.2 * brightness_score + 0.2 * edge_density

    def calculate_title_relevance(self, image, title):
        result = self.clip_pipe(image, candidate_labels=[title])
        return result[0]['score']

    def select_best_cover(self, frames, title, top_k=3):
        scored_frames = []
        for i, frame in enumerate(frames):
            sharpness = self.calculate_sharpness(frame)
            attractiveness = self.calculate_visual_attractiveness(frame)
            combined_score = 0.6 * sharpness + 0.4 * attractiveness
            scored_frames.append({
                'frame': frame,
                'sharpness': sharpness,
                'attractiveness': attractiveness,
                'phase1_score': combined_score
            })
        scored_frames.sort(key=lambda x: x['phase1_score'], reverse=True)
        top_candidates = scored_frames[:top_k]

        for candidate in top_candidates:
            relevance = self.calculate_title_relevance(candidate['frame'], title)
            candidate['title_relevance'] = relevance
            candidate['final_score'] = 0.5 * candidate['phase1_score'] + 0.5 * relevance

        best_cover = max(top_candidates, key=lambda x: x['final_score'])
        return best_cover['frame'], best_cover


if __name__ == "__main__":
    video_path = "../youtube_videos/szs2GAYwMHo.mp4"
    ck=AdvancedCoverGenerator()
    frames=ck.extract_keyframes(video_path, num_frames=30)
    best_frame,best_info=ck.select_best_cover(frames,"Aesthetic Cover Generation")

    best_frame.save("../result/output_cover.jpg")
    print(f"Best frame saved with score: {best_info['final_score']:.4f}")