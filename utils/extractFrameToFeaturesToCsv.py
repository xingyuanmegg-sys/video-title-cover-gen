import os
import cv2
import yt_dlp
import pandas as pd
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.to(device)


def extract_frames_from_youtube(url, num_frames=10):
    """从YouTube视频中提取帧并返回帧列表"""
    try:
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]',
            'outtmpl': 'temp_video.%(ext)s',
            'quiet': True,
            'no_warnings': True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info_dict)

        cap = cv2.VideoCapture(filename)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames > 0:
            frame_indices = set([int(i * total_frames / num_frames) for i in range(num_frames)])
            for idx in range(total_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                if idx in frame_indices:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                    if len(frames) >= num_frames:
                        break
        else:
            for _ in range(num_frames):
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)

        cap.release()
        os.remove(filename)
        return frames
    except Exception as e:
        print(f"error: {str(e)}")
        if 'filename' in locals():
            if os.path.exists(filename):
                os.remove(filename)
        return []


def extract_frame_features(frames):
    if not frames:
        return None

    pil_images = [Image.fromarray(frame) for frame in frames]

    inputs = processor(images=pil_images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        image_features = model.get_image_features(**inputs)

    avg_features = image_features.mean(dim=0).cpu().numpy()

    return avg_features


def process_urls_to_csv(url_list, video_id, output_csv="video_features.csv", num_frames=10):
    data = []

    for url, video_id in zip(url_list, video_id):
        print(f"Processing: {url}")

        frames = extract_frames_from_youtube(url, num_frames)

        if not frames:
            print(f"无法从 {url} 提取帧")
            continue

        frame_features = extract_frame_features(frames)

        if frame_features is None:
            print(f"无法从 {url} 提取特征")
            continue

        features_str = ",".join(map(str, frame_features))

        data.append({
            "url": url,
            "video_id": video_id,
            "frame_features": features_str,
            "num_frames_extracted": len(frames)
        })

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"数据已保存到 {output_csv}")

    return df




def process_urls_to_csv_append_mode(url_list, video_id, output_csv="video_features_append_mode_200.csv", num_frames=10):
    if not os.path.exists(output_csv):
        df_header = pd.DataFrame(columns=["url", "video_id", "frame_features", "num_frames_extracted"])
        df_header.to_csv(output_csv, index=False)

    for url, video in zip(url_list, video_id):
        print(f"Processing: {url}")

        try:
            frames = extract_frames_from_youtube(url, num_frames)

            if not frames:
                print(f" {url} frames get fail")
                continue

            frame_features = extract_frame_features(frames)

            if frame_features is None:
                print(f" {url} feature extract fail")
                continue

            features_str = ",".join(map(str, frame_features))

            df_row = pd.DataFrame([{
                "url": url,
                "video_id": video,
                "frame_features": features_str,
                "num_frames_extracted": len(frames)
            }])
            df_row.to_csv(output_csv, mode='a', header=False, index=False)
            print(f"save {url} to {output_csv}")

        except Exception as e:
            print(f" {url} error: {str(e)}")
            continue

    print(f"data saved to {output_csv}")
    return pd.read_csv(output_csv)

if __name__ == "__main__":
    df = pd.read_csv('../data_used/sampled_10_videos.csv')
    video_id_list= df['video_id'].to_list()
    url_list = ["https://www.youtube.com/watch?v=" + vid for vid in video_id_list]

    process_urls_to_csv(url_list, video_id_list)
