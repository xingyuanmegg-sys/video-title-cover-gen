import torch
from diffusers import StableDiffusionPipeline

from title_cover_gen.model.VToDes import getBestFrameandDescription as generate_video_description
class GenerativeCoverGenerator:
    def __init__(self, model_name="stabilityai/stable-diffusion-2-1"):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        if torch.cuda.is_available():
            self.pipe = self.pipe.to("cuda")

    def generate_cover(self, prompt, negative_prompt=None, height=512, width=512):

        return self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width
        ).images[0]





prompt=generate_video_description("../youtube_videos/0gwkMY-mzUQ.mp4")
print(prompt)
gen=GenerativeCoverGenerator()
gen.generate_cover(prompt)