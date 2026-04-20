# data_loader.py
import pandas as pd
import numpy as np

def load_data(sample_path, spec_path):
    """
    加载光谱与样本数据，并处理重复测量的均值计算
    """
    try:
        sample_df = pd.read_csv(sample_path)
        spec_df = pd.read_excel(spec_path)
        
        # 1. 将逗号分隔的光谱字符串拆分为多列，转换为浮点数矩阵
        print("正在展开光谱数据矩阵...")
        spectra_matrix = spec_df['data'].str.split(',', expand=True).astype(float)
        
        # 2. 将样本编号列加回展开后的矩阵中，以便进行分组
        spectra_matrix['sample_id'] = spec_df['sample']
        
        # 3. 【核心修正】按样本编号(sample_id)分组，对同一样本的7次扫描求平均
        # 数据行数将自动从 840 行聚合成 120 行
        print("正在对重复测量的光谱进行取平均降噪处理...")
        spectra_mean_df = spectra_matrix.groupby('sample_id').mean().reset_index()
        
        # 4. 将平均后的光谱与真实的水分理化值合并
        df_final = pd.merge(spectra_mean_df, sample_df, left_on='sample_id', right_on='id')
        
        # 5. 提取因变量 y (水分含量)
        y = df_final['humidity'].values
        
        # 6. 提取自变量 X (剔除掉不需要的非光谱列，剩下的全是纯光谱特征)
        columns_to_drop = ['sample_id', 'id', 'device', 'humidity', 'temperature', 'ctime']
        X_df = df_final.drop(columns=[col for col in columns_to_drop if col in df_final.columns])
        X = X_df.values
        
        print(f"数据清洗完毕！有效独立样本数: {len(y)}, 特征波段数: {X.shape[1]}")
        return X, y
        
    except Exception as e:
        raise Exception(f"数据加载失败: {str(e)}")