import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading


class SquatCounterGUI:
    """深蹲计数器GUI版本"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("深蹲识别与计数系统 v1.0")
        self.root.geometry("1400x800")
        self.root.resizable(False, False)
        
        # 初始化MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 变量初始化
        self.counter = 0
        self.stage = "up"
        self.angle_history = deque(maxlen=5)
        self.squat_threshold_down = 90
        self.squat_threshold_up = 160
        self.start_time = None
        self.best_depth_angle = 180
        
        # 摄像头相关
        self.cap = None
        self.is_running = False
        self.current_frame = None
        
        # 统计数据
        self.squat_times = []  # 记录每次深蹲的时间
        self.angle_records = []  # 记录角度变化
        
        # 创建界面
        self.setup_ui()
        
    def setup_ui(self):
        """创建用户界面"""
        # 主容器
        main_frame = tk.Frame(self.root, bg="#2b2b2b")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 左侧：视频显示区域
        left_frame = tk.Frame(main_frame, bg="#2b2b2b")
        left_frame.pack(side=tk.LEFT, padx=10, pady=10)
        
        # 视频标签
        self.video_label = tk.Label(left_frame, bg="black")
        self.video_label.pack()
        
        # 控制按钮
        control_frame = tk.Frame(left_frame, bg="#2b2b2b")
        control_frame.pack(pady=10)
        
        self.start_btn = tk.Button(control_frame, text="▶ 开始", command=self.start_camera,
                                   bg="#4CAF50", fg="white", font=("Arial", 12, "bold"),
                                   width=10, height=2)
        self.start_btn.grid(row=0, column=0, padx=5)
        
        self.stop_btn = tk.Button(control_frame, text="⏹ 停止", command=self.stop_camera,
                                 bg="#f44336", fg="white", font=("Arial", 12, "bold"),
                                 width=10, height=2, state=tk.DISABLED)
        self.stop_btn.grid(row=0, column=1, padx=5)
        
        self.reset_btn = tk.Button(control_frame, text="🔄 重置", command=self.reset_counter,
                                   bg="#2196F3", fg="white", font=("Arial", 12, "bold"),
                                   width=10, height=2)
        self.reset_btn.grid(row=0, column=2, padx=5)
        
        self.save_btn = tk.Button(control_frame, text="📷 截图", command=self.save_screenshot,
                                 bg="#FF9800", fg="white", font=("Arial", 12, "bold"),
                                 width=10, height=2)
        self.save_btn.grid(row=0, column=3, padx=5)
        
        # 右侧：信息显示区域
        right_frame = tk.Frame(main_frame, bg="#363636", relief=tk.RAISED, borderwidth=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 标题
        title_label = tk.Label(right_frame, text="📊 实时数据统计", 
                              font=("Arial", 18, "bold"), bg="#363636", fg="white")
        title_label.pack(pady=15)
        
        # 计数显示
        count_frame = tk.Frame(right_frame, bg="#4CAF50", relief=tk.RAISED, borderwidth=3)
        count_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(count_frame, text="深蹲次数", font=("Arial", 14), 
                bg="#4CAF50", fg="white").pack(pady=5)
        self.count_label = tk.Label(count_frame, text="0", font=("Arial", 48, "bold"),
                                    bg="#4CAF50", fg="white")
        self.count_label.pack(pady=10)
        
        # 状态信息
        info_frame = tk.Frame(right_frame, bg="#363636")
        info_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        # 创建信息标签
        self.status_label = self.create_info_item(info_frame, "当前状态:", "未开始", 0)
        self.knee_label = self.create_info_item(info_frame, "膝盖角度:", "-- °", 1)
        self.hip_label = self.create_info_item(info_frame, "髋部角度:", "-- °", 2)
        self.best_label = self.create_info_item(info_frame, "最佳深度:", "180 °", 3)
        self.time_label = self.create_info_item(info_frame, "运动时间:", "0 秒", 4)
        self.speed_label = self.create_info_item(info_frame, "平均速度:", "0 次/分", 5)
        
        # 阈值调节区域
        threshold_frame = tk.LabelFrame(right_frame, text="⚙️ 阈值设置", 
                                       font=("Arial", 12, "bold"),
                                       bg="#363636", fg="white")
        threshold_frame.pack(pady=10, padx=20, fill=tk.X)
        
        # 下蹲阈值
        tk.Label(threshold_frame, text="下蹲阈值:", bg="#363636", 
                fg="white", font=("Arial", 10)).grid(row=0, column=0, padx=10, pady=5)
        self.down_threshold_var = tk.IntVar(value=90)
        down_scale = tk.Scale(threshold_frame, from_=60, to=120, orient=tk.HORIZONTAL,
                             variable=self.down_threshold_var, bg="#363636", fg="white",
                             command=self.update_thresholds)
        down_scale.grid(row=0, column=1, padx=10, pady=5)
        
        # 站起阈值
        tk.Label(threshold_frame, text="站起阈值:", bg="#363636", 
                fg="white", font=("Arial", 10)).grid(row=1, column=0, padx=10, pady=5)
        self.up_threshold_var = tk.IntVar(value=160)
        up_scale = tk.Scale(threshold_frame, from_=140, to=180, orient=tk.HORIZONTAL,
                           variable=self.up_threshold_var, bg="#363636", fg="white",
                           command=self.update_thresholds)
        up_scale.grid(row=1, column=1, padx=10, pady=5)
        
        # 提示信息
        tip_frame = tk.Frame(right_frame, bg="#424242", relief=tk.RAISED, borderwidth=2)
        tip_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(tip_frame, text="💡 使用提示", font=("Arial", 11, "bold"),
                bg="#424242", fg="#FFC107").pack(anchor=tk.W, padx=10, pady=5)
        
        tips = [
            "• 站在摄像头前1-2米处",
            "• 确保全身都在画面内",
            "• 深蹲时膝盖不要超过脚尖",
            "• 保持背部挺直"
        ]
        
        for tip in tips:
            tk.Label(tip_frame, text=tip, font=("Arial", 9),
                    bg="#424242", fg="white").pack(anchor=tk.W, padx=20, pady=2)
        
    def create_info_item(self, parent, label_text, value_text, row):
        """创建信息项"""
        frame = tk.Frame(parent, bg="#424242", relief=tk.RAISED, borderwidth=1)
        frame.pack(pady=5, fill=tk.X)
        
        tk.Label(frame, text=label_text, font=("Arial", 11, "bold"),
                bg="#424242", fg="#B0B0B0").pack(side=tk.LEFT, padx=10, pady=8)
        
        value_label = tk.Label(frame, text=value_text, font=("Arial", 11),
                              bg="#424242", fg="white")
        value_label.pack(side=tk.RIGHT, padx=10, pady=8)
        
        return value_label
    
    def update_thresholds(self, *args):
        """更新阈值"""
        self.squat_threshold_down = self.down_threshold_var.get()
        self.squat_threshold_up = self.up_threshold_var.get()
    
    def calculate_angle(self, a, b, c):
        """计算角度"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        ba = a - b
        bc = c - b
        
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def process_frame(self, frame):
        """处理视频帧"""
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = self.pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        knee_angle = None
        hip_angle = None
        
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )
            
            h, w, _ = image.shape
            landmarks = results.pose_landmarks.landmark
            
            try:
                left_hip = [landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x * w,
                           landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y * h]
                left_knee = [landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].x * w,
                            landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].y * h]
                left_ankle = [landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].x * w,
                             landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].y * h]
                left_shoulder = [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                                landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h]
                
                knee_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
                hip_angle = self.calculate_angle(left_shoulder, left_hip, left_knee)
                
                self.angle_history.append(knee_angle)
                knee_angle = np.mean(self.angle_history)
                
                # 更新计数逻辑
                if knee_angle < self.squat_threshold_down and self.stage == "up":
                    self.stage = "down"
                    if knee_angle < self.best_depth_angle:
                        self.best_depth_angle = knee_angle
                        
                elif knee_angle > self.squat_threshold_up and self.stage == "down":
                    self.stage = "up"
                    self.counter += 1
                    self.squat_times.append(time.time())
                
                # 更新UI
                self.update_ui_labels(knee_angle, hip_angle)
                
            except Exception as e:
                print(f"处理错误: {e}")
        
        return image
    
    def update_ui_labels(self, knee_angle, hip_angle):
        """更新UI标签"""
        self.count_label.config(text=str(self.counter))
        
        status_text = "⬇ 下蹲中" if self.stage == "down" else "⬆ 站立"
        status_color = "#FF9800" if self.stage == "down" else "#4CAF50"
        self.status_label.config(text=status_text, fg=status_color)
        
        if knee_angle:
            self.knee_label.config(text=f"{int(knee_angle)} °")
        if hip_angle:
            self.hip_label.config(text=f"{int(hip_angle)} °")
        
        self.best_label.config(text=f"{int(self.best_depth_angle)} °")
        
        if self.start_time:
            elapsed = int(time.time() - self.start_time)
            self.time_label.config(text=f"{elapsed} 秒")
            
            # 计算速度
            if elapsed > 0:
                speed = (self.counter / elapsed) * 60
                self.speed_label.config(text=f"{speed:.1f} 次/分")
    
    def update_video(self):
        """更新视频显示"""
        if self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            
            if ret:
                frame = cv2.resize(frame, (960, 540))
                processed_frame = self.process_frame(frame)
                self.current_frame = processed_frame.copy()
                
                # 转换为Tkinter可显示的格式
                cv2image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
            
            self.video_label.after(10, self.update_video)
    
    def start_camera(self):
        """启动摄像头"""
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            if not self.cap.isOpened():
                messagebox.showerror("错误", "无法打开摄像头！")
                return
            
            self.is_running = True
            self.start_time = time.time()
            
            self.start_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL)
            
            self.update_video()
    
    def stop_camera(self):
        """停止摄像头"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
    
    def reset_counter(self):
        """重置计数"""
        self.counter = 0
        self.best_depth_angle = 180
        self.start_time = time.time() if self.is_running else None
        self.squat_times = []
        self.angle_records = []
        
        self.count_label.config(text="0")
        self.best_label.config(text="180 °")
        self.time_label.config(text="0 秒")
        self.speed_label.config(text="0 次/分")
    
    def save_screenshot(self):
        """保存截图"""
        if self.current_frame is not None:
            filename = f'squat_gui_{int(time.time())}.jpg'
            cv2.imwrite(filename, self.current_frame)
            messagebox.showinfo("成功", f"截图已保存: {filename}")
        else:
            messagebox.showwarning("警告", "没有可保存的画面！")
    
    def on_closing(self):
        """关闭窗口"""
        if messagebox.askokcancel("退出", "确定要退出吗？"):
            self.is_running = False
            if self.cap:
                self.cap.release()
            self.pose.close()
            self.root.destroy()


def main():
    root = tk.Tk()
    app = SquatCounterGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
