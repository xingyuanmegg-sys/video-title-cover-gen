import os
import pandas as pd


def extract_filenames_to_csv(folder_path, output_csv="video_ids.csv"):

    filenames = []
    for filename in os.listdir(folder_path):
        if os.path.isfile(os.path.join(folder_path, filename)):
            # 去掉文件扩展名
            name_without_ext = os.path.splitext(filename)[0]
            filenames.append({'video_id': name_without_ext})

    # 保存到CSV文件
    if filenames:
        df = pd.DataFrame(filenames)
        df.to_csv(output_csv, index=False)
        print(f"成功提取 {len(filenames)} 个文件名并保存到 {output_csv}")
    else:
        print("文件夹中没有找到任何文件")

    return df


# 使用示例
if __name__ == "__main__":
    extract_filenames_to_csv(
        folder_path="../youtube_videos",
        output_csv="video_ids.csv"
    )