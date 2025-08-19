import torch
from PIL import Image
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
#提取关键帧
import cv2


# from video to title
#video -> keyframes
#keyframes -> top3 frames
#top 3 frames -> description
#description -> title



# def extract_content_based(video_path, threshold=30):
#     cap = cv2.VideoCapture(video_path)
#     prev_frame = None
#     keyframes = []
#
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         if prev_frame is not None:
#             diff = cv2.absdiff(gray, prev_frame)
#             change = np.mean(diff)
#             if change > threshold:
#                 keyframes.append(frame)
#         prev_frame = gray
#
#     cap.release()
#     return keyframes

# #3.基于聚类
# import cv2
# import numpy as np
# from sklearn.cluster import KMeans
#
#
# def extract_kmeans(video_path, n_clusters=5):
#     cap = cv2.VideoCapture(video_path)
#     frames = []
#
#     # 提取所有帧
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frames.append(frame)
#     cap.release()
#
#     # 提取特征（简化版：用缩放的像素值）
#     features = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 64)).flatten() for f in frames]
#     features = np.array(features)
#
#     # K-Means聚类
#     kmeans = KMeans(n_clusters=n_clusters)
#     kmeans.fit(features)
#
#     # 选择每个簇的中心帧
#     keyframe_indices = []
#     for i in range(n_clusters):
#         cluster_center = kmeans.cluster_centers_[i]
#         distances = np.linalg.norm(features - cluster_center, axis=1)
#         keyframe_indices.append(np.argmin(distances))
#
#     return [frames[i] for i in sorted(keyframe_indices)]


class FeatureExtractor:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = models.resnet50(pretrained=True)
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device).eval()

        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        """提取帧的深度特征"""
        input_tensor = self.preprocess(frame).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model(input_tensor)
        return features.squeeze().cpu().numpy()


class FrameEvaluator:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.saliency_detector = cv2.saliency.StaticSaliencyFineGrained_create()
        self.feature_extractor = FeatureExtractor()
        self.weights = {
            'saliency': 0.3,
            'color': 0.2,
            'sharpness': 0.15,
            'face': 0.2,
            'texture': 0.15
        }
    def calculate_saliency(self, frame: np.ndarray) -> float:
        success, saliency_map = self.saliency_detector.computeSaliency(frame)
        return saliency_map.mean() if success else 0.0

    def calculate_color_entropy(self, frame: np.ndarray) -> float:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        return entropy / 8.0

    def calculate_sharpness(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return min(cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0, 1.0)

    def calculate_face_score(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) == 0:
            return 0.0

        img_area = frame.shape[0] * frame.shape[1]
        max_face_area = max([w * h for (x, y, w, h) in faces])
        return min(max_face_area / img_area, 1.0)

    def calculate_texture_score(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
        return min(magnitude.mean() / 100.0, 1.0)

    def evaluate_frame(self, frame: np.ndarray) -> Tuple[float, Dict]:
        scores = {
            'saliency': self.calculate_saliency(frame),
            'color': self.calculate_color_entropy(frame),
            'sharpness': self.calculate_sharpness(frame),
            'face': self.calculate_face_score(frame),
            'texture': self.calculate_texture_score(frame)
        }

        total_score = sum(scores[k] * self.weights[k] for k in scores)
        return total_score, scores


class KeyFrameSelector:
    def __init__(self, strategy='comprehensive'):
        self.evaluator = FrameEvaluator()
        self.strategy = strategy

    def select_k_frame(self, frames: List[np.ndarray]) -> Tuple[np.ndarray, float, Dict]:
        if not frames:
            raise ValueError("Empty frame list provided")

        if self.strategy == 'comprehensive':
            return self._select_by_comprehensive_score(frames)
        elif self.strategy == 'diversity':
            return self._select_with_diversity(frames)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _select_by_comprehensive_score(self, frames: List[np.ndarray]) -> List[Tuple[np.ndarray, float, Dict]]:
        scored_frames = []
        for frame in frames:
            score, detail_scores = self.evaluator.evaluate_frame(frame)
            scored_frames.append((frame, score, detail_scores))

        scored_frames.sort(key=lambda x: x[1], reverse=True)
        return scored_frames[:3]

    def _select_with_diversity(self, frames: List[np.ndarray], top_k: int = 5) -> List[Tuple[np.ndarray, float, Dict]]:
        scored_frames = []
        for frame in frames:
            score, detail_scores = self.evaluator.evaluate_frame(frame)
            scored_frames.append((frame, score, detail_scores))

        scored_frames.sort(key=lambda x: x[1], reverse=True)

        top_frames = [x[0] for x in scored_frames[:top_k]]
        features = np.array([self.evaluator.feature_extractor.extract_features(f) for f in top_frames])
        center = features.mean(axis=0)
        distances = [np.linalg.norm(feat - center) for feat in features]

        sorted_indices = np.argsort(distances)
        top3_indices = sorted_indices[:3]

        return [scored_frames[i] for i in top3_indices]  # 返回前3

    def visualize_scores(self, frame: np.ndarray, scores: Dict):
        """可视化评分结果"""
        plt.figure(figsize=(12, 6))

        # 显示原图
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        plt.title("Selected Frame")
        plt.axis('off')

        # 显示评分雷达图
        plt.subplot(1, 2, 2, polar=True)

        categories = list(scores.keys())
        values = list(scores.values())
        values += values[:1]

        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]

        plt.polar(angles, values, marker='o')
        plt.fill(angles, values, alpha=0.25)
        plt.thetagrids(np.degrees(angles[:-1]), categories)

        plt.title("Frame Evaluation Scores", pad=20)
        plt.tight_layout()
        plt.show()

class ExtractFrames:
    def __init__(self, sample_rate: int = 10):
        self.sample_rate = sample_rate

    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % self.sample_rate == 0:
                frames.append(frame.copy())

            frame_count += 1

        cap.release()
        return frames


from transformers import pipeline



def getBestFrameandDescription(video_path: str):


    captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
    description=""
    print(description)
    extractor = ExtractFrames(sample_rate=60)
    frames = extractor.extract_frames(video_path)
    print(f"Extracted {len(frames)} frames from video")

    selector = KeyFrameSelector(strategy='comprehensive')

    top_k_frames = selector.select_k_frame(frames)
    for i, (frame, score, detail_scores) in enumerate(top_k_frames):
        print(f"Frame {i + 1}: Score = {score:.4f}")
        print("Detail Scores:", detail_scores)


    for i, (frame, score, detail_scores) in enumerate(top_k_frames):
        #cv2.imshow(f"frame {i}:", frame)
        selector.visualize_scores(frame, detail_scores)
        success = cv2.imwrite(f"best_frame{i}.jpg", frame)
        description+=captioner(f"best_frame{i}.jpg")[0]['generated_text']
        description+= ". "
        if not success:
            print("Failed to save the image.")
        else:
            print("Best frame saved as best_frame.jpg")

    print(description)
    return description


if __name__ == "__main__":
    getBestFrameandDescription("../youtube_videos/2XK4omx9uMU.mp4")



# captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
# description = captioner("best_frame.jpg")[0]['generated_text']
# print(description)
#
# if __name__=="__main__":
#     getBestFrameandDescription(video_path ="../youtube_videos/0gwkMY-mzUQ.mp4")










