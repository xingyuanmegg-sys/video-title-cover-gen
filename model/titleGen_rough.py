from transformers import pipeline


class VideoTitleGenerator:
    def __init__(self):
        self.video_analyzer = pipeline(
            "video-classification",
            model="MCG-NJU/videomae-base-finetuned-kinetics"
        )

        self.title_generator = pipeline(
            "text-generation",
            model="gpt2",
            device="cpu"
)

    def analyze_video(self, video_path):
        analysis_result = self.video_analyzer(video_path)
        keywords = [item["label"] for item in analysis_result]
        print(keywords)
        return keywords

    def generate_title(self, keywords):

        input_text = "Keywords: " + ", ".join(keywords) + "\nTitle:"

        title = self.title_generator(
            input_text,
            max_length=30,
            num_return_sequences=1,
            temperature=0.7
        )[0]["generated_text"]
        print(title)

        return title



if __name__ == "__main__":

    generator = VideoTitleGenerator()

    video_keywords = generator.analyze_video("youtube_videos/6Detw08jRhs.mp4")

    title = generator.generate_title(video_keywords)
    generated_title = title.split("Title:")[1].strip()
    print("Generated Title:", generated_title)