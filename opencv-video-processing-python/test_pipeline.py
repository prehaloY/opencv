#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import sys
from video_processing_pipeline import VideoProcessingPipeline, ImageProcessor, FaceDetector


def test_image_processing():
    print("=== 测试图像处理功能 ===")
    
    test_image = np.zeros((200, 200, 3), dtype=np.uint8)
    for i in range(200):
        for j in range(200):
            test_image[i, j] = [i, j, (i+j)//2]
    
    print("1. 测试灰度化...")
    gray = ImageProcessor.to_grayscale(test_image)
    print("   原始图像形状: {}, 灰度图像形状: {}".format(test_image.shape, gray.shape))
    assert len(gray.shape) == 2, "灰度化失败"
    print("   OK")
    
    print("2. 测试归一化...")
    normalized = ImageProcessor.normalize(gray)
    print("   归一化前: min={}, max={}".format(np.min(gray), np.max(gray)))
    print("   归一化后: min={}, max={}".format(np.min(normalized), np.max(normalized)))
    assert np.min(normalized) == 0 and np.max(normalized) == 255, "归一化失败"
    print("   OK")
    
    print("3. 测试裁剪...")
    cropped = ImageProcessor.crop(test_image, (50, 50, 100, 100))
    print("   裁剪后图像形状: {}".format(cropped.shape))
    assert cropped.shape == (100, 100, 3), "裁剪失败"
    print("   OK")
    
    print("4. 测试绘制矩形...")
    img_with_rect = test_image.copy()
    ImageProcessor.draw_rect(img_with_rect, (50, 50, 100, 100))
    print("   OK")
    
    print("5. 测试直方图均衡化...")
    equalized = ImageProcessor.equalize_histogram(gray)
    print("   OK")
    
    print("6. 测试高斯模糊...")
    blurred = ImageProcessor.gaussian_blur(test_image)
    print("   OK")
    
    print("")
    print("=== 图像处理功能测试完成 ===")


def test_face_detector():
    print("")
    print("=== 测试人脸检测器 ===")
    
    detector = FaceDetector()
    
    test_image = np.ones((400, 400, 3), dtype=np.uint8) * 200
    cv2.rectangle(test_image, (150, 150), (250, 250), (255, 255, 255), -1)
    
    print("测试人脸检测...")
    faces = detector.detect_faces(test_image)
    print("   检测到 {} 个人脸区域".format(len(faces)))
    
    print("测试人脸裁剪...")
    cropped_faces = detector.detect_and_crop_faces(test_image)
    print("   裁剪出 {} 个人脸图像".format(len(cropped_faces)))
    
    print("测试绘制人脸框...")
    img_with_faces = detector.draw_face_rectangles(test_image.copy())
    print("   OK")
    
    print("")
    print("=== 人脸检测器测试完成 ===")


def test_pipeline():
    print("")
    print("=== 测试视频处理管道 ===")
    
    pipeline = VideoProcessingPipeline()
    
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_frame, (200, 150), (300, 250), (255, 255, 255), -1)
    cv2.rectangle(test_frame, (400, 200), (500, 300), (240, 240, 240), -1)
    
    print("测试帧处理...")
    result = pipeline.process_frame(test_frame)
    
    assert result['gray_frame'] is not None, "灰度化帧为空"
    assert result['normalized_frame'] is not None, "归一化帧为空"
    assert result['visualized_frame'] is not None, "可视化帧为空"
    
    print("   灰度帧形状: {}".format(result['gray_frame'].shape))
    print("   归一化帧形状: {}".format(result['normalized_frame'].shape))
    print("   检测到人脸数量: {}".format(len(result['faces'])))
    print("   OK")
    
    print("")
    print("=== 视频处理管道测试完成 ===")


def main():
    print("========================================")
    print("   OpenCV视频处理管道测试")
    print("========================================")
    
    try:
        test_image_processing()
        test_face_detector()
        test_pipeline()
        
        print("")
        print("========================================")
        print("   所有测试通过!")
        print("========================================")
        print("")
        print("项目结构:")
        print("├── video_processing_pipeline.py   # 主处理管道")
        print("├── test_pipeline.py               # 测试脚本")
        print("├── requirements.txt               # 依赖列表")
        print("└── output/faces/                  # 人脸保存目录")
        print("")
        print("使用方式:")
        print("  python video_processing_pipeline.py --camera    # 使用摄像头")
        print("  python video_processing_pipeline.py --input video.mp4   # 处理视频")
        print("  python video_processing_pipeline.py --image test.jpg    # 处理图像")
        
    except Exception as e:
        print("测试失败: {}".format(str(e)))
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
