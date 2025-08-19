import pandas as pd


def merge_video_titles(video_ids_csv, titles_csv, output_csv="merged_video_data.csv"):

    ids_df = pd.read_csv(video_ids_csv)
    titles_df = pd.read_csv(titles_csv)

    # 合并数据（左连接，只保留video_ids_csv中的id）
    merged_df = pd.merge(
        ids_df,
        titles_df[['video_id', 'title']],  # 只选择需要的列
        on='video_id',
        how='left'
    )

    # 保存结果
    merged_df.to_csv(output_csv, index=False)
    print(f"成功合并 {len(merged_df)} 条记录到 {output_csv}")

    # 检查是否有未匹配到的video_id
    missing_titles = merged_df['title'].isna().sum()
    if missing_titles > 0:
        print(f"警告: 有 {missing_titles} 个video_id未找到匹配的title")

    return merged_df


# 使用示例
if __name__ == "__main__":
    # 假设:
    # - video_ids.csv是从文件夹提取的视频ID列表
    # - original_data.csv是包含完整video_id和title的原始数据集
    result = merge_video_titles(
        video_ids_csv="video_ids.csv",
        titles_csv="datasets/USvideos.csv",
        output_csv="useful_id_title.csv"
    )

    # 打印前几行查看结果
    print("\n合并后的数据样例:")
    print(result.head())