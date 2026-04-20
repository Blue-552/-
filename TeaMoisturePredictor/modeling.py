# modeling.py
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

def train_and_evaluate_optimized(X_train, X_test, y_train, y_test, model_type):
    """
    带交叉验证和超参数寻优的高级模型训练管线
    """
    pipeline = None
    param_grid = {}

    if model_type == 'PLS':
        # PLS 自身具有抗共线性能力，只需标准化并寻找最佳主成分数
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression())
        ])
        # 主成分数从 2 搜索到 15
        param_grid = {'pls__n_components': range(2, 16)}

    elif model_type == 'SVR':
        # SVR 极其依赖数据标准化，同时需要寻找最佳 C 和 gamma
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(kernel='rbf'))
        ])
        param_grid = {
            'svr__C': [0.1, 1, 10, 100],
            'svr__gamma': ['scale', 0.01, 0.1, 1],
            'svr__epsilon': [0.01, 0.1, 0.2]
        }

    elif model_type == 'MLR':
        # 针对光谱高维数据，纯 MLR 会崩溃。
        # 优化策略：使用 SelectKBest 提取与水分相关度最高的 K 个特征波段，再进行 MLR
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('selector', SelectKBest(score_func=f_regression)),
            ('mlr', LinearRegression())
        ])
        # 动态寻找最佳保留的特征波长数量 (例如保留最核心的 5, 10, 20 或 40 个波段)
        param_grid = {'selector__k': [5, 10, 20, 30, 40, 50]}

    else:
        raise ValueError("未知的模型类型")

    # 使用 5 折交叉验证 (CV=5) 进行网格搜索，以测试集 RMSE 为优化目标
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1  # 利用所有CPU核心并行计算
    )

    # 训练并自动寻找最佳参数
    grid_search.fit(X_train, y_train)
    
    # 提取最佳模型
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # 在独立测试集上进行验证
    y_pred = best_model.predict(X_test)
    if y_pred.ndim > 1:
        y_pred = y_pred.flatten()
        
    # 计算评估指标
    rmsep = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    return r2, rmsep, y_test, y_pred, best_params