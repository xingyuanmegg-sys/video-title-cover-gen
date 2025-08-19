import os
import yt_dlp
import pandas as pd
from tqdm import tqdm


def download_youtube_videos(df, output_dir="downloaded_videos",
                            success_titles_file="success_titles.csv",
                            max_duration=600):
    """
    批量下载CSV中指定的YouTube视频，跳过过长的视频

    参数:
        csv_path: 包含video_id和title列的CSV文件路径
        output_dir: 视频保存目录
        success_titles_file: 成功下载的标题保存文件名
        max_duration: 最大允许的视频时长(秒)，默认600秒(10分钟)
    """
    os.makedirs(output_dir, exist_ok=True)
    success_titles = []
    success_count = 0
    skipped_count = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="下载进度"):
        video_id = row['video_id']
        title = row['title']
        url = f"https://www.youtube.com/watch?v={video_id}"

        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': os.path.join(output_dir, f'{video_id}.%(ext)s'),
            'quiet': True,
            'ffmpeg_location': 'D:/Tools/FFmpeg/ffmpeg-master-latest-win64-gpl-shared/bin',
        }

        try:
            # 先获取视频信息而不下载
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(url, download=False)

                # 检查视频时长
                duration = info_dict.get('duration', 0)
                if duration > max_duration:
                    print(f"\n跳过视频 {video_id} - 时长过长: {duration // 60}分{duration % 60}秒")
                    skipped_count += 1
                    continue

                # 如果时长合适，则下载
                ydl.download([url])
                filename = os.path.join(output_dir, f"{video_id}.mp4")

                if os.path.exists(filename):
                    success_count += 1
                    success_titles.append({'title': title, 'duration': duration})

        except Exception as e:
            print(f"\n视频 {video_id} 处理失败: {str(e)}")
            continue

    # 保存成功下载的标题
    if success_titles:
        success_df = pd.DataFrame(success_titles)
        success_df.to_csv(os.path.join(output_dir, success_titles_file), index=False)

    print(f"\n下载完成！")
    print(f"成功下载: {success_count}")
    print(f"跳过(时长过长): {skipped_count}")
    print(f"失败: {len(df) - success_count - skipped_count}")
    return success_df


if __name__ == "__main__":
    start_row = 1001
    end_row = 1100

    df = pd.read_csv('../datasets/USvideos.csv', skiprows=range(1, start_row), nrows=end_row - start_row + 1)

    result = download_youtube_videos(
        df=df,
        output_dir="../youtube_videos",
        success_titles_file="success_titles.csv",
        max_duration=480
    )