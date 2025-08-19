from model import VToDes
from model import DesToTitle_Pega
from model import DesToTitle_TuneGPT2
from model import DesToTitle_Bart
from model import coverKeyFrameGen
from model import titleGeneration
from model import coverGeneratorKeyFrameMethod
import warnings

def main(video_path):
    # 先成title然后再生成封面
    desc=VToDes.getBestFrameandDescription(video_path)
    title1=DesToTitle_Pega.genTitle(desc)
    print(title1)
    title2=DesToTitle_Bart.genTitleByBart(desc)
    print(title2)
    gpt2_model=DesToTitle_TuneGPT2.TitleGenerator()
    title3=gpt2_model.generate(description=desc)
    print(title3)
    print("-----------------")
    num=input("choose 1 of the title that you want:(type 1 or 2 or 3)")

    #生成封面
    generator = coverGeneratorKeyFrameMethod.SimpleVideoCoverGenerator()

    try:
        cover, frames_info = generator.generate_cover(
            video_path,
            "result/output_cover_sim.jpg"
        )

        print(f"Generation successful! Best cover score: {frames_info[0]['score']:.2f}")
        print(f"Clarity: {frames_info[0]['sharpness']:.2f}")
        print(f"Aesthetic score: {frames_info[0]['aesthetic']:.2f}")

    except Exception as e:
        print(f"Error: {e}")

    titles=[title1,title2,title3]

    ck=coverKeyFrameGen.AdvancedCoverGenerator()
    frames=ck.extract_keyframes(video_path, num_frames=30)
    best_frame,best_info=ck.select_best_cover(frames,titles[int(num)-1])
    best_frame.save("result/output_cover_adv.jpg")
    print(f"Best frame saved with score: {best_info['final_score']:.4f}")






if __name__ == "__main__":


    warnings.filterwarnings("ignore")
    video_path = "youtube_videos/5UL5wZJPLEg.mp4"
    main(video_path)


