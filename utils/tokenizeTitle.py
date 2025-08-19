import pandas as pd
from transformers import AutoTokenizer
import re
from tqdm import tqdm


def rigorous_title_tokenization(input_csv, output_csv, model_name="bert-base-uncased"):
    """
    严谨的标题分词处理流程

    参数:
    input_csv: 输入CSV文件路径(需包含video_id和title列)
    output_csv: 输出CSV文件路径
    model_name: 使用的预训练模型名称

    返回:
    处理后的DataFrame
    """
    # 1. 数据加载与初步清洗
    try:
        df = pd.read_csv(input_csv, usecols=['video_id', 'title'])
    except Exception as e:
        raise ValueError(f"CSV文件读取失败: {str(e)}")

    # 2. 数据质量检查
    initial_count = len(df)
    print(f"初始数据量: {initial_count} 条记录")

    # 移除空值
    df = df.dropna(subset=['title', 'video_id'])
    df = df[df['title'].notna() & df['video_id'].notna()]

    # 确保类型正确
    df['title'] = df['title'].astype(str)
    df['video_id'] = df['video_id'].astype(str)

    # 3. 文本预处理
    def preprocess_text(text):
        """严谨的文本预处理"""
        # 移除不可见字符
        text = ''.join(char for char in text if char.isprintable())
        # 标准化空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        # 处理特殊HTML/XML字符
        text = re.sub(r'&[a-z]+;', '', text)
        return text

    df['cleaned_title'] = df['title'].apply(preprocess_text)

    # 4. 初始化分词器(带错误处理)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # 添加自定义特殊token(可选)
        special_tokens = {'additional_special_tokens': ['[VIDEO]', '[TITLE]']}
        tokenizer.add_special_tokens(special_tokens)
    except Exception as e:
        raise RuntimeError(f"分词器初始化失败: {str(e)}")

    # 5. 带异常处理的分词函数
    def safe_tokenize(text, tokenizer):
        """严谨的分词处理函数"""
        try:
            if not text or len(text.strip()) == 0:
                return None

            # 分词处理
            tokens = tokenizer.tokenize(text)

            # 验证分词结果
            if not tokens or len(tokens) == 0:
                return None

            # 检查token数量是否超出模型限制
            if len(tokens) > tokenizer.model_max_length - 2:  # 保留空间给特殊token
                tokens = tokens[:tokenizer.model_max_length - 2]

            return ' '.join(tokens)
        except Exception as e:
            print(f"分词失败 (文本: '{text[:30]}...'): {str(e)}")
            return None

    # 6. 应用分词(带进度条)
    tqdm.pandas(desc="分词进度")
    df['tokenized_title'] = df['cleaned_title'].progress_apply(
        lambda x: safe_tokenize(x, tokenizer)
    )

    # 7. 后处理与验证
    # 移除分词失败的行
    before_count = len(df)
    df = df.dropna(subset=['tokenized_title'])
    df = df[df['tokenized_title'].str.len() > 0]
    after_count = len(df)

    print(f"\n数据清洗结果: 保留 {after_count}/{before_count} 条记录 ({after_count / before_count:.1%})")

    # 8. 保存结果
    result_df = df[['video_id', 'title', 'tokenized_title']]
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')

    # 9. 生成质量报告
    generate_quality_report(result_df, output_csv)

    return result_df


def generate_quality_report(df, output_path):
    """生成分词质量报告"""
    report = {
        'total_records': len(df),
        'avg_token_length': df['tokenized_title'].apply(lambda x: len(x.split())).mean(),
        'max_token_length': df['tokenized_title'].apply(lambda x: len(x.split())).max(),
        'min_token_length': df['tokenized_title'].apply(lambda x: len(x.split())).min(),
    }

    report_path = output_path.replace('.csv', '_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== 分词质量报告 ===\n")
        for k, v in report.items():
            f.write(f"{k}: {v}\n")

    print(f"质量报告已保存到: {report_path}")


if __name__ == "__main__":
    try:
        # 配置参数
        input_file = "../data_used/output.csv"
        output_file = "../data_used/tokenized_video_titles.csv"
        model_name = "bert-base-uncased"  # 可选: "gpt2", "roberta-base"等

        # 执行分词处理
        result_df = rigorous_title_tokenization(
            input_file,
            output_file,
            model_name
        )

        # 显示示例结果
        print("\n处理完成! 示例结果:")
        print(result_df.head())

    except Exception as e:
        print(f"程序执行出错: {str(e)}")