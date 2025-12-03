import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time


class SquatCounter:
    """深蹲计数器类"""
    
    def __init__(self):
        # 初始化MediaPipe姿态检测
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 计数相关变量
        self.counter = 0
        self.stage = "up"  # up: 站立, down: 深蹲
        
        # 角度历史记录（用于平滑）
        self.angle_history = deque(maxlen=5)
        
        # 深蹲判定阈值
        self.squat_threshold_down = 90  # 膝盖角度小于90度算深蹲
        self.squat_threshold_up = 160   # 膝盖角度大于160度算站起
        
        # 统计信息
        self.start_time = time.time()
        self.best_depth_angle = 180  # 记录最佳深蹲深度
        
    def calculate_angle(self, a, b, c):
        """
        计算三个点形成的角度
        a, b, c: 三个关键点坐标 (x, y)
        返回: 角度值（度）
        """
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        # 计算向量
        ba = a - b
        bc = c - b
        
        # 计算角度
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def get_smoothed_angle(self, angle):
        """角度平滑处理"""
        self.angle_history.append(angle)
        return np.mean(self.angle_history)
    
    def detect_squat(self, landmarks, img_width, img_height):
        """
        检测深蹲动作
        返回: (膝盖角度, 髋部角度)
        """
        # 获取关键点
        try:
            # 左侧关键点
            left_hip = [landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x * img_width,
                       landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y * img_height]
            left_knee = [landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].x * img_width,
                        landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].y * img_height]
            left_ankle = [landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].x * img_width,
                         landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].y * img_height]
            left_shoulder = [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * img_width,
                            landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * img_height]
            
            # 计算膝盖角度（髋-膝-踝）
            knee_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
            
            # 计算髋部角度（肩-髋-膝）
            hip_angle = self.calculate_angle(left_shoulder, left_hip, left_knee)
            
            # 平滑处理
            knee_angle = self.get_smoothed_angle(knee_angle)
            
            return knee_angle, hip_angle
            
        except Exception as e:
            print(f"检测错误: {e}")
            return None, None
    
    def update_counter(self, knee_angle):
        """更新计数器"""
        if knee_angle is None:
            return
        
        # 状态机逻辑
        if knee_angle < self.squat_threshold_down and self.stage == "up":
            self.stage = "down"
            # 记录最佳深度
            if knee_angle < self.best_depth_angle:
                self.best_depth_angle = knee_angle
                
        elif knee_angle > self.squat_threshold_up and self.stage == "down":
            self.stage = "up"
            self.counter += 1
    
    def draw_info(self, image, knee_angle, hip_angle):
        """在图像上绘制信息"""
        h, w, _ = image.shape
        
        # 绘制半透明背景
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (350, 280), (0, 0, 0), -1)
        image = cv2.addWeighted(overlay, 0.6, image, 0.4, 0)
        
        # 显示计数
        cv2.putText(image, f'COUNT: {self.counter}', (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        # 显示状态
        status_color = (0, 255, 255) if self.stage == "down" else (255, 255, 255)
        cv2.putText(image, f'STATUS: {self.stage.upper()}', (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        # 显示角度
        if knee_angle is not None:
            cv2.putText(image, f'KNEE: {int(knee_angle)}°', (20, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if hip_angle is not None:
            cv2.putText(image, f'HIP: {int(hip_angle)}°', (20, 185),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 显示最佳深度
        cv2.putText(image, f'BEST: {int(self.best_depth_angle)}°', (20, 220),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # 显示运动时间
        elapsed = int(time.time() - self.start_time)
        cv2.putText(image, f'TIME: {elapsed}s', (20, 255),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制角度指示器
        self.draw_angle_meter(image, knee_angle, w)
        
        return image
    
    def draw_angle_meter(self, image, angle, img_width):
        """绘制角度指示器"""
        if angle is None:
            return
        
        # 指示器位置和大小
        x_start = img_width - 200
        y_start = 30
        bar_width = 180
        bar_height = 30
        
        # 绘制背景条
        cv2.rectangle(image, (x_start, y_start), 
                     (x_start + bar_width, y_start + bar_height),
                     (50, 50, 50), -1)
        
        # 计算填充长度（角度范围：0-180度）
        fill_ratio = (180 - angle) / 180.0
        fill_length = int(bar_width * fill_ratio)
        
        # 根据角度选择颜色
        if angle < self.squat_threshold_down:
            color = (0, 255, 0)  # 绿色 - 深蹲位置
        elif angle < self.squat_threshold_up:
            color = (0, 255, 255)  # 黄色 - 过渡位置
        else:
            color = (255, 255, 255)  # 白色 - 站立位置
        
        # 绘制填充条
        cv2.rectangle(image, (x_start, y_start),
                     (x_start + fill_length, y_start + bar_height),
                     color, -1)
        
        # 绘制边框
        cv2.rectangle(image, (x_start, y_start),
                     (x_start + bar_width, y_start + bar_height),
                     (255, 255, 255), 2)
        
        # 标注文字
        cv2.putText(image, 'DEPTH', (x_start, y_start - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def process_frame(self, frame):
        """处理单帧图像"""
        # 转换颜色空间
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        # 姿态检测
        results = self.pose.process(image)
        
        # 转回BGR
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        knee_angle = None
        hip_angle = None
        
        # 提取姿态关键点
        if results.pose_landmarks:
            # 绘制骨架
            self.mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )
            
            # 检测深蹲
            h, w, _ = image.shape
            knee_angle, hip_angle = self.detect_squat(
                results.pose_landmarks.landmark, w, h
            )
            
            # 更新计数
            self.update_counter(knee_angle)
        
        # 绘制信息
        image = self.draw_info(image, knee_angle, hip_angle)
        
        return image
    
    def run(self):
        """运行主程序"""
        # 打开摄像头
        cap = cv2.VideoCapture(0)
        
        # 设置摄像头分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("=" * 50)
        print("深蹲识别与计数系统启动成功！")
        print("=" * 50)
        print("操作提示：")
        print("  - 按 'Q' 键退出程序")
        print("  - 按 'R' 键重置计数")
        print("  - 按 'S' 键截图保存")
        print("=" * 50)
        
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                print("无法读取摄像头")
                break
            
            # 处理帧
            processed_frame = self.process_frame(frame)
            
            # 显示
            cv2.imshow('Squat Counter - Press Q to Quit', processed_frame)
            
            # 按键处理
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('r') or key == ord('R'):
                self.counter = 0
                self.best_depth_angle = 180
                self.start_time = time.time()
                print("计数已重置！")
            elif key == ord('s') or key == ord('S'):
                filename = f'squat_screenshot_{int(time.time())}.jpg'
                cv2.imwrite(filename, processed_frame)
                print(f"截图已保存: {filename}")
        
        # 释放资源
        cap.release()
        cv2.destroyAllWindows()
        self.pose.close()
        
        print("\n" + "=" * 50)
        print("训练结束！")
        print(f"总计数: {self.counter}")
        print(f"运动时间: {int(time.time() - self.start_time)}秒")
        print(f"最佳深度: {int(self.best_depth_angle)}°")
        print("=" * 50)


def main():
    """主函数"""
    counter = SquatCounter()
    counter.run()


if __name__ == "__main__":
    main()
