import csv
import json
import os

# ====== 在这里改你的信息 ======
csv_path = "/data/Uni-Sign/Uni-Sign/dataset/CE-CSL/label/dev.csv"
output_path = "/data/Uni-Sign/Uni-Sign/dataset/CE-CSL/label/dev.json"

def convert(csv_path, output_path):
    raw_data = {}  # 使用字典存储，以视频编号为 key

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # ---- 根据你的 csv 实际列名修改 ----
            number = row['Number']          # 视频编号，如 "dev-00001"
            text = row['Chinese Sentences'] # 中文句子
            gloss_str = row.get('Gloss', '') # gloss 列（可选）

            # 构造文件路径
            video_path = f"{number}.mp4"    # 视频文件名
            pose_path = f"{number}.pkl"     # 骨骼文件名

            # 处理 gloss（如果存在）
            gloss = gloss_str.split('/') if gloss_str.strip() else []

            # 【关键修改】字段名改为 'video_path'，与代码中的 key 一致
            sample = {
                'name': number,          # 代码需要这个字段
                'video_path': video_path, # 【修改】改为 'video_path'
                'pose': pose_path,       # 骨骼路径
                'text': text,            # 中文句子
                'gloss': gloss,          # gloss 序列（可选）
            }

            # 以视频编号为 key 存入字典
            raw_data[number] = sample

    # 输出为 JSON 文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(raw_data, f, ensure_ascii=False, indent=2)

    print(f"转换完成！共 {len(raw_data)} 条样本 -> {output_path}")

if __name__ == '__main__':
    convert(csv_path, output_path)

