# preprocess.py
import numpy as np
from scipy.signal import savgol_filter

def apply_snv(data):
    """标准正态变量变换 (SNV)"""
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    return (data - mean) / (std + 1e-8)

def get_preprocessed_datasets(X_raw):
    """
    对原始光谱矩阵生成 4 组不同的预处理数据
    """
    window_len = 15
    poly_order = 2
    
    # 基础SNV处理
    X_snv = apply_snv(X_raw)
    
    datasets = {
        'SNV+一阶导': savgol_filter(X_snv, window_len, poly_order, deriv=1, axis=1),
        'SNV+二阶导': savgol_filter(X_snv, window_len, poly_order, deriv=2, axis=1),
        'SG+一阶导': savgol_filter(X_raw, window_len, poly_order, deriv=1, axis=1),
        'SG+二阶导': savgol_filter(X_raw, window_len, poly_order, deriv=2, axis=1)
    }
    
    return datasets