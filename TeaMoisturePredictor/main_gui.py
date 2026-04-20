# main_gui.py
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.model_selection import train_test_split
import threading  # 引入多线程

# 导入自定义模块
from data_loader import load_data
from preprocess import get_preprocessed_datasets
from modeling import train_and_evaluate_optimized  # 使用优化后的函数

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class SpectralApp:
    def __init__(self, root):
        self.root = root
        self.root.title("茶叶水分含量预测模型 - 高级寻优版")
        self.root.geometry("900x650")
        
        self.X_raw = None
        self.y = None
        self.preprocessed_data = {}
        
        self.setup_ui()
        self.load_initial_data()

    def setup_ui(self):
        # 左侧控制面板
        control_frame = tk.Frame(self.root, width=280, bg="#f8f9fa", padx=15, pady=15)
        control_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(control_frame, text="⚙️ 模型寻优配置", font=("Arial", 14, "bold"), bg="#f8f9fa").pack(pady=10)
        
        tk.Label(control_frame, text="选择预处理方法:", bg="#f8f9fa").pack(anchor=tk.W, pady=(10, 2))
        self.prep_var = tk.StringVar(value="SNV+一阶导")
        prep_combo = ttk.Combobox(control_frame, textvariable=self.prep_var, state="readonly", font=("Arial", 11))
        prep_combo['values'] = ("SNV+一阶导", "SNV+二阶导", "SG+一阶导", "SG+二阶导")
        prep_combo.pack(fill=tk.X)
        
        tk.Label(control_frame, text="选择预测模型:", bg="#f8f9fa").pack(anchor=tk.W, pady=(15, 2))
        self.model_var = tk.StringVar(value="PLS")
        model_combo = ttk.Combobox(control_frame, textvariable=self.model_var, state="readonly", font=("Arial", 11))
        model_combo['values'] = ("PLS", "SVR", "MLR")
        model_combo.pack(fill=tk.X)
        
        # 运行按钮
        self.run_btn = tk.Button(control_frame, text="🚀 开始交叉验证与训练", bg="#0d6efd", fg="white", font=("Arial", 12, "bold"), command=self.start_analysis_thread)
        self.run_btn.pack(fill=tk.X, pady=25)
        
        # 结果显示区 (加入最佳参数显示)
        tk.Label(control_frame, text="📊 测试集评估结果", font=("Arial", 12, "bold"), bg="#f8f9fa").pack(anchor=tk.W, pady=(10, 5))
        
        self.res_label_r2 = tk.Label(control_frame, text="R²: --", font=("Arial", 13, "bold"), fg="#198754", bg="#f8f9fa")
        self.res_label_r2.pack(anchor=tk.W, pady=2)
        
        self.res_label_rmsep = tk.Label(control_frame, text="RMSEP: --", font=("Arial", 13, "bold"), fg="#dc3545", bg="#f8f9fa")
        self.res_label_rmsep.pack(anchor=tk.W, pady=2)

        tk.Label(control_frame, text="✨ 寻优得到的最佳参数:", font=("Arial", 10), bg="#f8f9fa", fg="#6c757d").pack(anchor=tk.W, pady=(15, 0))
        self.res_label_params = tk.Text(control_frame, height=5, width=30, bg="#e9ecef", font=("Consolas", 9), state=tk.DISABLED)
        self.res_label_params.pack(fill=tk.X, pady=5)

        # 右侧绘图区
        self.plot_frame = tk.Frame(self.root, bg="white")
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.figure, self.ax = plt.subplots(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def load_initial_data(self):
        try:
            self.X_raw, self.y = load_data('sample_info.csv', 'spectrum_info.xlsx')
            self.preprocessed_data = get_preprocessed_datasets(self.X_raw)
            # 不再弹窗打扰用户，在控制台打印即可
            print(f"数据加载成功！样本总数: {len(self.y)}")
        except Exception as e:
            messagebox.showerror("错误", f"数据加载失败。\n{str(e)}")

    def start_analysis_thread(self):
        """启动多线程，防止网格搜索时UI卡死"""
        if self.X_raw is None:
            messagebox.showwarning("警告", "数据未加载。")
            return
            
        # UI状态更新
        self.run_btn.config(state=tk.DISABLED, text="⏳ 正在网格搜索寻优...", bg="#6c757d")
        
        # 启动后台线程
        thread = threading.Thread(target=self.run_analysis)
        thread.daemon = True
        thread.start()

    def run_analysis(self):
        prep_method = self.prep_var.get()
        model_method = self.model_var.get()
        
        X_current = self.preprocessed_data[prep_method]
        X_train, X_test, y_train, y_test = train_test_split(X_current, self.y, test_size=0.2, random_state=42)
        
        try:
            # 调用优化后的训练函数
            r2, rmsep, y_true, y_pred, best_params = train_and_evaluate_optimized(
                X_train, X_test, y_train, y_test, model_method)
            
            # 使用 root.after 将结果安全地传回主线程更新UI
            self.root.after(0, self.update_ui_results, r2, rmsep, y_true, y_pred, prep_method, model_method, best_params)
            
        except Exception as e:
            self.root.after(0, self.show_error, str(e))

    def update_ui_results(self, r2, rmsep, y_true, y_pred, prep_method, model_method, best_params):
        # 恢复按钮状态
        self.run_btn.config(state=tk.NORMAL, text="🚀 开始交叉验证与训练", bg="#0d6efd")
        
        # 更新文本指标
        self.res_label_r2.config(text=f"R²: {r2:.4f}")
        self.res_label_rmsep.config(text=f"RMSEP: {rmsep:.4f}")
        
        # 更新最佳参数展示框
        self.res_label_params.config(state=tk.NORMAL)
        self.res_label_params.delete(1.0, tk.END)
        formatted_params = "\n".join([f"{k.split('__')[-1]}: {v}" for k, v in best_params.items()])
        self.res_label_params.insert(tk.END, formatted_params)
        self.res_label_params.config(state=tk.DISABLED)
        
        # 更新图表
        self.ax.clear()
        self.ax.scatter(y_true, y_pred, alpha=0.7, color='#0dcaf0', edgecolors='#055160', s=50)
        
        min_val = min(min(y_true), min(y_pred)) - 2
        max_val = max(max(y_true), max(y_pred)) + 2
        self.ax.plot([min_val, max_val], [min_val, max_val], 'r-', lw=2, alpha=0.8, label='理想预测线 (R²=1)')
        
        self.ax.set_title(f"【{prep_method} + {model_method}】测试集预测分布", fontsize=12, fontweight='bold')
        self.ax.set_xlabel("实验室测定真实水分含量 (%)")
        self.ax.set_ylabel("模型预测水分含量 (%)")
        self.ax.legend(loc="upper left")
        self.ax.grid(True, linestyle='--', alpha=0.5)
        
        self.figure.tight_layout()
        self.canvas.draw()

    def show_error(self, error_msg):
        self.run_btn.config(state=tk.NORMAL, text="🚀 开始交叉验证与训练", bg="#0d6efd")
        messagebox.showerror("计算错误", f"模型运行失败: {error_msg}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SpectralApp(root)
    root.mainloop()