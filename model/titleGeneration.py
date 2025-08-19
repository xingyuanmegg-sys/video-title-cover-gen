import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from torchvision import models, transforms
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import cv2
from transformers import T5ForConditionalGeneration, T5Tokenizer, pipeline


class VideoTitleGenerator:
    def __init__(self):
        # 初始化T5模型用于标题生成
        self.t5_model_name = "t5-small"
        self.t5_tokenizer = T5Tokenizer.from_pretrained(self.t5_model_name)
        self.t5_model = T5ForConditionalGeneration.from_pretrained(self.t5_model_name)

        # 初始化图像描述模型
        self.captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")

        # 初始化关键帧选择器
        self.selector = KeyFrameSelector(strategy='diversity')

    def extract_keyframes(self, video_path: str, interval: int = 5) -> List[np.ndarray]:
        """从视频中提取关键帧"""
        cap = cv2.VideoCapture(video_path)
        keyframes = []
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % interval == 0:
                keyframes.append(frame)
            frame_count += 1

        cap.release()
        return keyframes

    def generate_frame_descriptions(self, frames: List[np.ndarray]) -> str:
        """为关键帧生成描述"""
        combined_description = ""

        for i, frame in enumerate(frames):
            # 临时保存帧为图像文件
            temp_path = f"temp_frame_{i}.jpg"
            cv2.imwrite(temp_path, frame)

            # 生成描述
            try:
                result = self.captioner(temp_path)
                frame_description = result[0]['generated_text']
                combined_description += f"Frame {i + 1}: {frame_description}. "
            except Exception as e:
                print(f"Error generating description for frame {i}: {str(e)}")

        return combined_description.strip()

    def generate_title(self, description: str) -> str:
        """根据描述生成标题"""
        input_text = "summarize: " + description
        input_ids = self.t5_tokenizer.encode(
            input_text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        outputs = self.t5_model.generate(
            input_ids,
            max_length=50,
            num_beams=5,
            early_stopping=True,
        )

        return self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

    def process_video(self, video_path: str) -> Tuple[str, str]:
        """处理视频并返回描述和标题"""
        # 1. 提取关键帧
        frames = self.extract_keyframes(video_path)
        print(f"Extracted {len(frames)} frames from video")

        # 2. 选择最佳关键帧
        selected_frames = self.selector.select_top_k_frames(frames, k=3)
        frame_images = [frame for frame, _, _ in selected_frames]

        # 3. 生成描述
        description = self.generate_frame_descriptions(frame_images)
        print("\nGenerated Description:", description)

        # 4. 生成标题
        title = self.generate_title(description)
        print("\nGenerated Title:", title)

        return description, title


# 保留原有的 FeatureExtractor, FrameEvaluator 和 KeyFrameSelector 类不变
# ...
#从一组视频帧中找到最佳关键帧
class FeatureExtractor:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = models.resnet50(pretrained=True)
        self.model = nn.Sequential(*list(self.model.children())[:-1])  # 移除最后一层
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

#对单帧进行评估
class FrameEvaluator:
    def __init__(self):
        # 初始化各种检测器
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # 显著性检测器
        self.saliency_detector = cv2.saliency.StaticSaliencyFineGrained_create()

        # 特征提取器
        self.feature_extractor = FeatureExtractor()

        # 权重配置
        self.weights = {
            'saliency': 0.3,
            'color': 0.2,
            'sharpness': 0.15,
            'face': 0.2,
            'texture': 0.15
        }

    def calculate_saliency(self, frame: np.ndarray) -> float:
        """计算视觉显著性分数"""
        success, saliency_map = self.saliency_detector.computeSaliency(frame)
        return saliency_map.mean() if success else 0.0

    def calculate_color_entropy(self, frame: np.ndarray) -> float:
        """计算颜色丰富度"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        return entropy / 8.0  # 归一化到0-1范围

    def calculate_sharpness(self, frame: np.ndarray) -> float:
        """计算图像清晰度"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return min(cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0, 1.0)

    def calculate_face_score(self, frame: np.ndarray) -> float:
        """计算人脸重要性"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) == 0:
            return 0.0

        img_area = frame.shape[0] * frame.shape[1]
        max_face_area = max([w * h for (x, y, w, h) in faces])
        return min(max_face_area / img_area, 1.0)

    def calculate_texture_score(self, frame: np.ndarray) -> float:
        """计算纹理复杂度"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
        return min(magnitude.mean() / 100.0, 1.0)

    def evaluate_frame(self, frame: np.ndarray) -> Tuple[float, Dict]:
        """综合评估帧的质量"""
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

    def select_top_k_frames(self, frames: List[np.ndarray], k: int = 3) -> List[Tuple[np.ndarray, float, Dict]]:
        """选择前k个最佳关键帧（默认k=3）"""
        if not frames:
            raise ValueError("Empty frame list provided")

        if self.strategy == 'comprehensive':
            return self._select_top_k_by_score(frames, k)
        elif self.strategy == 'diversity':
            return self._select_top_k_with_diversity(frames, k)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _select_top_k_by_score(self, frames: List[np.ndarray], k: int) -> List[Tuple[np.ndarray, float, Dict]]:
        """基于综合评分选择前k帧"""
        scored_frames = []
        for frame in frames:
            score, detail_scores = self.evaluator.evaluate_frame(frame)
            scored_frames.append((frame, score, detail_scores))

        # 按分数降序排序并取前k个
        scored_frames.sort(key=lambda x: x[1], reverse=True)
        return scored_frames[:k]

    def _select_top_k_with_diversity(self, frames: List[np.ndarray], k: int) -> List[Tuple[np.ndarray, float, Dict]]:
        """考虑多样性的前k帧选择方法"""
        # 第一步：评分排序
        scored_frames = []
        for frame in frames:
            score, detail_scores = self.evaluator.evaluate_frame(frame)
            scored_frames.append((frame, score, detail_scores))

        # 按分数降序排序
        scored_frames.sort(key=lambda x: x[1], reverse=True)

        # 取top-2k帧提取特征（扩大候选池以保证多样性）
        candidate_frames = [x[0] for x in scored_frames[:2*k]]
        features = []
        for frame in candidate_frames:
            feat = self.evaluator.feature_extractor.extract_features(frame)
            features.append(feat)

        features = np.array(features)

        # 使用聚类选择多样化的帧（例如K-Means）
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=k, random_state=0,n_init=10).fit(features)
        cluster_labels = kmeans.labels_

        # 从每个簇中选择分数最高的帧
        selected_frames = []
        for cluster_id in range(k):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            best_in_cluster = max(cluster_indices, key=lambda idx: scored_frames[idx][1])
            selected_frames.append(scored_frames[best_in_cluster])

        return selected_frames

    def visualize_top_k(self, top_k_frames: List[Tuple[np.ndarray, float, Dict]]):
        """可视化前k帧及其评分"""
        plt.figure(figsize=(15, 5 * len(top_k_frames)))

        for i, (frame, score, scores) in enumerate(top_k_frames, 1):
            # 显示原图
            plt.subplot(len(top_k_frames), 2, 2*i-1)
            plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            plt.title(f"Rank {i} | Score: {score:.2f}")
            plt.axis('off')

            # 显示评分雷达图
            plt.subplot(len(top_k_frames), 2, 2*i, polar=True)
            categories = list(scores.keys())
            values = list(scores.values())
            values += values[:1]
            angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]
            plt.polar(angles, values, marker='o')
            plt.fill(angles, values, alpha=0.25)
            plt.thetagrids(np.degrees(angles[:-1]), categories)
            plt.title("Evaluation Scores", pad=10)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    generator = VideoTitleGenerator()
    video_path = "../youtube_videos/0gwkMY-mzUQ.mp4"

    try:
        description, title = generator.process_video(video_path)
        print("\nFinal Results:")
        print(f"Description: {description}")
        print(f"Title: {title}")
    except Exception as e:
        print(f"Error processing video: {str(e)}")