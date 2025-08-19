import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch import nn


class SimpleVideoCoverGenerator:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self._load_model()
        self._init_transforms()

    def _load_model(self):
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Identity()
        self.model = self.model.to(self.device)
        self.model.eval()

    def _init_transforms(self):
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def _extract_frames(self, video_path, num_frames=20):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total_frames // num_frames)
        frames = []

        for i in range(0, total_frames, interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cap.release()
        return frames

    def _calculate_sharpness(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def _get_aesthetic_score(self, image):
        pil_img = Image.fromarray(image)
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model(img_tensor)

        return torch.norm(features).item()

    def _score_frame(self, frame):
        sharpness = self._calculate_sharpness(frame)
        aesthetic = self._get_aesthetic_score(frame)

        return {
            'frame': frame,
            'score': 0.7 * aesthetic + 0.3 * sharpness,
            'sharpness': sharpness,
            'aesthetic': aesthetic
        }

    def generate_cover(self, video_path, output_path=None, top_n=3):
        frames = self._extract_frames(video_path)
        if not frames:
            raise ValueError("can read video frames")

        scored_frames = [self._score_frame(f) for f in frames]

        best_frames = sorted(scored_frames, key=lambda x: -x['score'])[:top_n]

        best_frame = best_frames[0]['frame']
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(best_frame, cv2.COLOR_RGB2BGR))

        return best_frame, best_frames


if __name__ == "__main__":
    generator = SimpleVideoCoverGenerator()

    try:
        cover, frames_info = generator.generate_cover(
            "../youtube_videos/szs2GAYwMHo.mp4",
            "../result/output_cover.jpg"
        )

        print(f"Generation successful! Best cover score: {frames_info[0]['score']:.2f}")
        print(f"Clarity: {frames_info[0]['sharpness']:.2f}")
        print(f"Aesthetic score: {frames_info[0]['aesthetic']:.2f}")

    except Exception as e:
        print(f"Error: {e}")