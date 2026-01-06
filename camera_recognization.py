# realtime_emotion.py
"""
实时摄像头表情识别
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
from models import *

# 加载人脸检测器
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def load_emotion_model():
    """加载表情识别模型"""
    model_path = 'FER2013_VGG19/PrivateTest_model.t7'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    net = VGG('VGG19')
    if torch.cuda.is_available():
        checkpoint = torch.load(model_path, map_location='cuda')
    else:
        checkpoint = torch.load(model_path, map_location='cpu')
    
    net.load_state_dict(checkpoint['net'])
    net = net.to(device)
    net.eval()
    
    return net, device

def preprocess_face(face_img):
    """预处理人脸区域"""
    # 转换为灰度图
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    
    # 调整大小为48x48
    gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    
    # 归一化
    gray = gray.astype(np.float32) / 255.0
    
    # 转换为3通道
    img = np.stack([gray, gray, gray], axis=2)
    
    # 转换为tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    img = Image.fromarray((img * 255).astype(np.uint8))
    img = transform(img)
    
    return img.unsqueeze(0)  # 添加batch维度

def predict_emotion_realtime(net, device, face_tensor):
    """实时预测表情"""
    with torch.no_grad():
        face_tensor = face_tensor.to(device)
        outputs = net(face_tensor)
        score = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
    
    return score.cpu().numpy()[0], predicted.cpu().numpy()[0]

def main():
    # 加载模型
    print("加载表情识别模型...")
    net, device = load_emotion_model()
    class_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    colors = [(0, 0, 255), (0, 100, 0), (255, 0, 0), (0, 255, 0), 
              (255, 255, 0), (255, 0, 255), (255, 255, 255)]
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    print("按 'q' 退出，按 's' 保存当前帧")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 转换为灰度图进行人脸检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # 提取人脸区域
            face_roi = frame[y:y+h, x:x+w]
            
            # 预处理
            face_tensor = preprocess_face(face_roi)
            
            # 预测表情
            scores, predicted_idx = predict_emotion_realtime(net, device, face_tensor)
            
            # 绘制人脸框
            cv2.rectangle(frame, (x, y), (x+w, y+h), colors[predicted_idx], 2)
            
            # 显示表情标签
            emotion_text = f"{class_names[predicted_idx]}: {scores[predicted_idx]:.2f}"
            cv2.putText(frame, emotion_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[predicted_idx], 2)
            
            # 显示概率最高的3个表情
            top_k = 3
            top_indices = np.argsort(scores)[-top_k:][::-1]
            for i, idx in enumerate(top_indices):
                text = f"{class_names[idx]}: {scores[idx]:.2f}"
                cv2.putText(frame, text, (x, y + h + 20 + i*20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[idx], 1)
        
        # 显示画面
        cv2.imshow('Real-time Emotion Detection', frame)
        
        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # 保存当前帧
            import time
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"截图已保存: {filename}")
    
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()