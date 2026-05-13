#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OpenCV视频处理管道
视频流读取→灰度化→归一化→人脸区域裁剪

使用说明:
    python video_processing_pipeline.py -h 查看帮助
    python video_processing_pipeline.py --camera  # 使用摄像头
    python video_processing_pipeline.py --input video.mp4  # 处理视频文件
    python video_processing_pipeline.py --image test.jpg  # 处理单张图像
"""

import cv2
import numpy as np
import os
import argparse
import sys


class ImageProcessor:
    """图像处理工具类 - 灰度化、归一化等操作"""

    @staticmethod
    def to_grayscale(image):
        """将彩色图像转换为灰度图像"""
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def normalize(image, alpha=0, beta=255):
        """对图像进行Min-Max归一化处理"""
        if len(image.shape) == 3:
            # 彩色图像
            normalized = np.zeros_like(image, dtype=np.float32)
            for channel in range(image.shape[2]):
                channel_data = image[:, :, channel].astype(np.float32)
                min_val = np.min(channel_data)
                max_val = np.max(channel_data)
                range_val = max_val - min_val if max_val != min_val else 1
                normalized[:, :, channel] = (channel_data - min_val) * (beta - alpha) / range_val + alpha
            return normalized.astype(np.uint8)
        else:
            # 灰度图像
            image_float = image.astype(np.float32)
            min_val = np.min(image_float)
            max_val = np.max(image_float)
            range_val = max_val - min_val if max_val != min_val else 1
            normalized = (image_float - min_val) * (beta - alpha) / range_val + alpha
            return normalized.astype(np.uint8)

    @staticmethod
    def normalize_zscore(image):
        """对图像进行Z-score归一化"""
        image_float = image.astype(np.float32)
        mean_val = np.mean(image_float)
        std_val = np.std(image_float)
        if std_val == 0:
            std_val = 1
        normalized = (image_float - mean_val) / std_val
        # 缩放回0-255
        normalized = (normalized - np.min(normalized)) / (np.max(normalized) - np.min(normalized)) * 255
        return normalized.astype(np.uint8)

    @staticmethod
    def crop(image, rect):
        """裁剪图像区域"""
        x, y, w, h = rect
        x = max(0, x)
        y = max(0, y)
        w = min(image.shape[1] - x, w)
        h = min(image.shape[0] - y, h)
        if w <= 0 or h <= 0:
            return None
        return image[y:y+h, x:x+w]

    @staticmethod
    def resize(image, width, height):
        """调整图像大小"""
        return cv2.resize(image, (width, height))

    @staticmethod
    def draw_rect(image, rect, color=(0, 255, 0), thickness=2):
        """在图像上绘制矩形"""
        x, y, w, h = rect
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)

    @staticmethod
    def equalize_histogram(image):
        """直方图均衡化"""
        if len(image.shape) == 3:
            # 彩色图像，转换为YCrCb后均衡化Y通道
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            return cv2.equalizeHist(image)

    @staticmethod
    def gaussian_blur(image, kernel_size=(5, 5)):
        """高斯模糊"""
        return cv2.GaussianBlur(image, kernel_size, 0)


class FaceDetector:
    """人脸检测器 - 使用Haar级联分类器"""

    def __init__(self, cascade_path=None):
        """
        构造函数
        :param cascade_path: 级联分类器文件路径，默认为None（使用默认分类器）
        """
        self.face_cascade = None
        self.cascade_path = cascade_path
        self._init_cascade()

    def _init_cascade(self):
        """初始化级联分类器"""
        if self.cascade_path is not None and os.path.exists(self.cascade_path):
            self.face_cascade = cv2.CascadeClassifier(self.cascade_path)
            print(f"人脸检测器初始化成功: {self.cascade_path}")
        else:
            # 使用OpenCV自带的人脸检测器
            try:
                self.face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
                print("使用OpenCV默认人脸检测器")
            except Exception as e:
                print(f"人脸检测器初始化失败: {e}")

    def detect_faces(self, image):
        """
        检测图像中的人脸
        :param image: 输入图像（灰度或彩色）
        :return: 检测到的人脸区域列表 [(x, y, w, h), ...]
        """
        if self.face_cascade is None or image is None or image.size == 0:
            return []

        # 如果是彩色图像，转换为灰度
        gray = image.copy()
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 直方图均衡化，提高检测准确率
        gray = cv2.equalizeHist(gray)

        # 检测人脸
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        return faces.tolist() if len(faces) > 0 else []

    def detect_and_crop_faces(self, image, padding=0.2):
        """
        检测并裁剪人脸区域
        :param image: 输入图像
        :param padding: 额外的裁剪padding（百分比）
        :return: 裁剪后的人脸图像列表
        """
        faces = self.detect_faces(image)
        cropped_faces = []

        for (x, y, w, h) in faces:
            # 添加padding
            padding_x = int(w * padding)
            padding_y = int(h * padding)
            expanded_rect = (x - padding_x, y - padding_y, w + padding_x * 2, h + padding_y * 2)
            cropped_face = ImageProcessor.crop(image, expanded_rect)
            if cropped_face is not None:
                cropped_faces.append(cropped_face)

        return cropped_faces

    def draw_face_rectangles(self, image, color=(0, 255, 0), thickness=2):
        """在图像上绘制人脸检测框"""
        faces = self.detect_faces(image)
        for face in faces:
            ImageProcessor.draw_rect(image, face, color, thickness)
        return image


class VideoProcessingPipeline:
    """视频处理管道 - 视频流读取→灰度化→归一化→人脸区域裁剪"""

    def __init__(self):
        self.video_capture = None
        self.face_detector = FaceDetector()
        self.output_dir = "output/faces"
        os.makedirs(self.output_dir, exist_ok=True)

    def open_video(self, video_path):
        """打开视频文件"""
        self.video_capture = cv2.VideoCapture(video_path)
        if not self.video_capture.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return False
        print(f"视频文件打开成功: {video_path}")
        return True

    def open_camera(self, camera_index=0):
        """打开摄像头"""
        self.video_capture = cv2.VideoCapture(camera_index)
        if not self.video_capture.isOpened():
            print(f"无法打开摄像头: {camera_index}")
            return False
        print(f"摄像头打开成功: {camera_index}")
        return True

    def process_frame(self, frame):
        """
        处理视频帧
        :param frame: 输入帧
        :return: 处理结果字典
        """
        if frame is None or frame.size == 0:
            return {
                'gray_frame': None,
                'normalized_frame': None,
                'faces': [],
                'visualized_frame': None
            }

        # 1. 灰度化
        gray_frame = ImageProcessor.to_grayscale(frame)

        # 2. 归一化
        normalized_frame = ImageProcessor.normalize(gray_frame)

        # 3. 人脸检测和裁剪
        faces = self.face_detector.detect_and_crop_faces(normalized_frame, padding=0.2)

        # 4. 绘制人脸检测框（用于可视化）
        visualized_frame = frame.copy()
        self.face_detector.draw_face_rectangles(visualized_frame)

        return {
            'gray_frame': gray_frame,
            'normalized_frame': normalized_frame,
            'faces': faces,
            'visualized_frame': visualized_frame
        }

    def run(self, save_faces=True, show_preview=True):
        """
        运行视频处理管道
        :param save_faces: 是否保存检测到的人脸
        :param show_preview: 是否显示预览窗口
        """
        if self.video_capture is None or not self.video_capture.isOpened():
            print("视频源未打开")
            return

        print("开始处理视频流...")
        print("按 'q' 或 ESC 退出")

        frame_count = 0
        face_count = 0

        while True:
            ret, frame = self.video_capture.read()
            if not ret or frame is None:
                break

            # 处理帧
            result = self.process_frame(frame)

            # 保存人脸
            if save_faces and result['faces']:
                for face in result['faces']:
                    face_path = os.path.join(
                        self.output_dir,
                        f"face_{int(cv2.getTickCount())}_{face_count}.jpg"
                    )
                    cv2.imwrite(face_path, face)
                    face_count += 1

            # 显示预览
            if show_preview:
                cv2.imshow('Video Processing - Face Detection', result['visualized_frame'])

                # 等待按键
                key = cv2.waitKey(30)
                if key == ord('q') or key == 27:  # 'q' 或 ESC
                    break

            frame_count += 1
            if frame_count % 30 == 0:
                print(f"\r已处理 {frame_count} 帧, 检测到 {face_count} 个人脸", end='')

        print(f"\n处理完成! 共处理 {frame_count} 帧, 检测到 {face_count} 个人脸")
        self.release()

    def process_image(self, image_path, save_faces=True):
        """
        处理单张图像
        :param image_path: 图像路径
        :param save_faces: 是否保存人脸
        :return: 处理结果字典
        """
        frame = cv2.imread(image_path)
        if frame is None or frame.size == 0:
            print(f"无法读取图像: {image_path}")
            return {}

        result = self.process_frame(frame)

        # 保存人脸
        if save_faces and result['faces']:
            count = 0
            for face in result['faces']:
                face_path = os.path.join(
                    self.output_dir,
                    f"face_{int(cv2.getTickCount())}_{count}.jpg"
                )
                cv2.imwrite(face_path, face)
                count += 1
            print(f"检测到 {count} 个人脸，已保存到 {self.output_dir}")

        # 显示结果
        cv2.imshow('Face Detection Result', result['visualized_frame'])
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return result

    def release(self):
        """释放资源"""
        if self.video_capture is not None and self.video_capture.isOpened():
            self.video_capture.release()
        cv2.destroyAllWindows()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='OpenCV视频处理管道 - 视频流读取→灰度化→归一化→人脸区域裁剪'
    )
    parser.add_argument(
        '--camera', action='store_true',
        help='使用摄像头作为输入'
    )
    parser.add_argument(
        '--input', type=str,
        help='指定视频文件路径'
    )
    parser.add_argument(
        '--image', type=str,
        help='指定单张图像路径'
    )
    parser.add_argument(
        '--nosave', action='store_true',
        help='不保存检测到的人脸图像'
    )
    parser.add_argument(
        '--nopreview', action='store_true',
        help='不显示预览窗口'
    )

    args = parser.parse_args()

    print("========================================")
    print("   OpenCV视频处理管道")
    print("   视频流读取→灰度化→归一化→人脸区域裁剪")
    print("========================================")

    pipeline = VideoProcessingPipeline()

    # 如果指定了图像路径，处理单张图像
    if args.image:
        pipeline.process_image(args.image, save_faces=not args.nosave)
        return

    # 如果没有指定输入，使用摄像头
    if not args.camera and not args.input:
        print("未指定输入源，使用默认摄像头...")
        args.camera = True

    # 打开视频源
    if args.camera:
        pipeline.open_camera(0)
    else:
        pipeline.open_video(args.input)

    # 运行处理管道
    pipeline.run(save_faces=not args.nosave, show_preview=not args.nopreview)


if __name__ == '__main__':
    main()
