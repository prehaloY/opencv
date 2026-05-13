#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import time
from video_processing_pipeline import VideoProcessingPipeline, ImageProcessor, FaceDetector


class FaceDetectionReport:
    """人脸检测报告生成器"""

    def __init__(self):
        self.detector = FaceDetector()
        self.pipeline = VideoProcessingPipeline()
        self.test_results = []
        self.test_images_dir = "test_images"
        self.report_data = {
            'test_date': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_tests': 0,
            'total_faces_detected': 0,
            'processing_times': [],
            'detection_rates': [],
            'image_sizes': []
        }
        os.makedirs(self.test_images_dir, exist_ok=True)
        os.makedirs("output/faces", exist_ok=True)

    def create_test_face_image(self, width=400, height=500, face_size_ratio=0.5):
        """创建逼真的合成人脸测试图像"""
        img = np.ones((height, width, 3), dtype=np.uint8) * 220

        face_w = int(width * face_size_ratio)
        face_h = int(height * face_size_ratio)
        face_x = (width - face_w) // 2
        face_y = int(height * 0.15)

        cv2.ellipse(img,
                   (face_x + face_w//2, face_y + face_h//2),
                   (face_w//2, face_h//2),
                   0, 0, 360,
                   (220, 180, 150), -1)

        cv2.ellipse(img,
                   (face_x + face_w//2, face_y + face_h//2),
                   (face_w//2 + 5, face_h//2 + 5),
                   0, 0, 360,
                   (180, 140, 110), 3)

        eye_y = face_y + face_h // 3
        eye_spacing = face_w // 4
        eye_radius = face_w // 14

        cv2.circle(img, (face_x + eye_spacing, eye_y), eye_radius, (255, 255, 255), -1)
        cv2.circle(img, (face_x + eye_spacing, eye_y), eye_radius // 2, (30, 30, 30), -1)

        cv2.circle(img, (face_x + face_w - eye_spacing, eye_y), eye_radius, (255, 255, 255), -1)
        cv2.circle(img, (face_x + face_w - eye_spacing, eye_y), eye_radius // 2, (30, 30, 30), -1)

        nose_x = face_x + face_w // 2
        nose_y = face_y + face_h // 2
        nose_points = np.array([
            [nose_x, nose_y - 20],
            [nose_x - 15, nose_y + 25],
            [nose_x + 15, nose_y + 25]
        ], dtype=np.int32)
        cv2.polylines(img, [nose_points], False, (180, 140, 110), 3)

        mouth_y = face_y + int(face_h * 0.72)
        cv2.ellipse(img, (nose_x, mouth_y), (face_w//4, face_h//12), 0, 0, 180, (100, 50, 50), 3)

        for i in range(20):
            angle = i * 18
            x1 = int(nose_x + (face_w//3) * np.cos(np.radians(angle)))
            y1 = int(face_y + face_h - 10 + (face_h//10) * np.sin(np.radians(angle * 2)))
            cv2.line(img, (face_x + face_w//2, face_y + face_h - 5), (x1, y1), (180, 140, 110), 1)

        return img

    def create_multi_face_image(self, num_faces=3):
        """创建包含多个人脸的测试图像"""
        img = np.ones((600, 800, 3), dtype=np.uint8) * 200

        positions = [
            (150, 150, 0.35),
            (450, 120, 0.40),
            (600, 300, 0.30)
        ]

        for i, (x, y, size_ratio) in enumerate(positions[:num_faces]):
            face_w = int(800 * size_ratio)
            face_h = int(600 * size_ratio)

            cv2.ellipse(img,
                       (x + face_w//2, y + face_h//2),
                       (face_w//2, face_h//2),
                       0, 0, 360,
                       (220, 180, 150), -1)

            eye_y = y + face_h // 3
            eye_spacing = face_w // 4
            cv2.circle(img, (x + eye_spacing, eye_y), 8, (255, 255, 255), -1)
            cv2.circle(img, (x + face_w - eye_spacing, eye_y), 8, (255, 255, 255), -1)

        return img

    def create_varied_lighting_image(self):
        """创建不同光照条件的测试图像"""
        img = np.ones((400, 600, 3), dtype=np.uint8)

        cv2.rectangle(img, (0, 0), (200, 400), (80, 60, 50), -1)
        cv2.rectangle(img, (200, 0), (400, 400), (150, 120, 100), -1)
        cv2.rectangle(img, (400, 0), (600, 400), (200, 180, 160), -1)

        face_x, face_y = 150, 100
        face_w, face_h = 200, 250

        cv2.ellipse(img,
                   (face_x + face_w//2, face_y + face_h//2),
                   (face_w//2, face_h//2),
                   0, 0, 360,
                   (180, 140, 110), -1)

        return img

    def generate_test_dataset(self):
        """生成测试数据集"""
        print("=== 生成测试数据集 ===\n")

        test_cases = []

        print("1. 创建单人脸标准测试图像...")
        for i, size in enumerate([(300, 400), (400, 500), (500, 600)]):
            img = self.create_test_face_image(size[0], size[1])
            path = os.path.join(self.test_images_dir, "single_face_{}.jpg".format(i+1))
            cv2.imwrite(path, img)
            test_cases.append(('单人脸-标准', path))
            print("   创建: {}".format(path))

        print("\n2. 创建多人人脸测试图像...")
        for num in [2, 3]:
            img = self.create_multi_face_image(num)
            path = os.path.join(self.test_images_dir, "multi_face_{}.jpg".format(num))
            cv2.imwrite(path, img)
            test_cases.append(('{}人脸'.format(num), path))
            print("   创建: {}".format(path))

        print("\n3. 创建不同光照测试图像...")
        img = self.create_varied_lighting_image()
        path = os.path.join(self.test_images_dir, "varied_lighting.jpg")
        cv2.imwrite(path, img)
        test_cases.append(('多变光照', path))
        print("   创建: {}".format(path))

        print("\n4. 创建不同人脸大小测试图像...")
        for ratio in [0.3, 0.4, 0.5, 0.6]:
            img = self.create_test_face_image(400, 500, ratio)
            path = os.path.join(self.test_images_dir, "face_size_{}.jpg".format(ratio))
            cv2.imwrite(path, img)
            test_cases.append(('人脸比例{}'.format(ratio), path))
            print("   创建: {}".format(path))

        print("\n5. 创建真实场景模拟图像...")
        img = self.create_realistic_scene()
        path = os.path.join(self.test_images_dir, "realistic_scene.jpg")
        cv2.imwrite(path, img)
        test_cases.append(('真实场景', path))
        print("   创建: {}".format(path))

        return test_cases

    def create_realistic_scene(self):
        """创建更真实的场景图像"""
        img = np.ones((480, 640, 3), dtype=np.uint8) * 180

        cv2.rectangle(img, (0, 0), (640, 150), (100, 120, 140), -1)
        cv2.rectangle(img, (0, 400), (640, 480), (160, 140, 120), -1)

        cv2.circle(img, (100, 100), 40, (220, 180, 150), -1)
        cv2.ellipse(img, (320, 80), (50, 40), 0, 0, 360, (200, 160, 130), -1)
        cv2.circle(img, (540, 120), 35, (210, 170, 140), -1)

        cv2.ellipse(img, (100, 100), (35, 30), 0, 0, 360, (220, 180, 150), -1)
        eye_y = 95
        cv2.circle(img, (90, eye_y), 5, (30, 30, 30), -1)
        cv2.circle(img, (110, eye_y), 5, (30, 30, 30), -1)

        cv2.ellipse(img, (320, 80), (45, 35), 0, 0, 360, (200, 160, 130), -1)
        eye_y = 75
        cv2.circle(img, (310, eye_y), 6, (30, 30, 30), -1)
        cv2.circle(img, (330, eye_y), 6, (30, 30, 30), -1)

        cv2.ellipse(img, (540, 120), (30, 25), 0, 0, 360, (210, 170, 140), -1)
        eye_y = 115
        cv2.circle(img, (532, eye_y), 4, (30, 30, 30), -1)
        cv2.circle(img, (548, eye_y), 4, (30, 30, 30), -1)

        return img

    def run_detection_test(self, test_name, image_path):
        """运行单个人脸检测测试"""
        print("\n测试: {}".format(test_name))
        print("  图像: {}".format(image_path))

        img = cv2.imread(image_path)
        if img is None:
            print("  错误: 无法读取图像")
            return None

        h, w = img.shape[:2]
        print("  图像尺寸: {}x{}".format(w, h))

        gray = ImageProcessor.to_grayscale(img)
        normalized = ImageProcessor.normalize(gray)

        start_time = time.time()

        faces = self.detector.detect_faces(normalized)
        face_rects = self.detector.detect_and_crop_faces(normalized, padding=0.2)

        elapsed_time = time.time() - start_time

        print("  检测到人脸: {}个".format(len(faces)))
        print("  处理时间: {:.3f}秒".format(elapsed_time))

        vis_img = img.copy()
        for (x, y, fw, fh) in faces:
            cv2.rectangle(vis_img, (x, y), (x+fw, y+fh), (0, 255, 0), 2)

        vis_path = os.path.join("output/faces", "detected_{}".format(os.path.basename(image_path)))
        cv2.imwrite(vis_path, vis_img)
        print("  可视化结果已保存: {}".format(vis_path))

        for i, face in enumerate(face_rects):
            face_path = os.path.join("output/faces", "face_{}_{}.jpg".format(os.path.basename(image_path), i))
            cv2.imwrite(face_path, face)

        result = {
            'test_name': test_name,
            'image_path': image_path,
            'image_size': "{}x{}".format(w, h),
            'num_faces': len(faces),
            'processing_time': elapsed_time,
            'success': True
        }

        self.test_results.append(result)
        return result

    def run_all_tests(self, test_cases):
        """运行所有测试"""
        print("\n" + "="*60)
        print("开始人脸检测测试")
        print("="*60)

        for test_name, image_path in test_cases:
            self.run_detection_test(test_name, image_path)

    def generate_html_report(self):
        """生成HTML格式的报告"""
        total_tests = len(self.test_results)
        total_faces = sum(r['num_faces'] for r in self.test_results)
        avg_time = sum(r['processing_time'] for r in self.test_results) / total_tests if total_tests > 0 else 0

        css_style = """
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #333; text-align: center; border-bottom: 3px solid #4CAF50; padding-bottom: 15px; }
            h2 { color: #555; margin-top: 30px; border-left: 4px solid #4CAF50; padding-left: 10px; }
            .summary { display: flex; justify-content: space-around; margin: 20px 0; flex-wrap: wrap; }
            .stat-box { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px 30px; border-radius: 10px; text-align: center; min-width: 150px; margin: 10px; }
            .stat-box.green { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
            .stat-box.orange { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
            .stat-value { font-size: 2em; font-weight: bold; }
            .stat-label { font-size: 0.9em; opacity: 0.9; }
            table { width: 100%; border-collapse: collapse; margin: 20px 0; }
            th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
            th { background-color: #4CAF50; color: white; }
            tr:hover { background-color: #f5f5f5; }
            .success { color: #4CAF50; font-weight: bold; }
            .tech-section { background: #f9f9f9; padding: 20px; border-radius: 8px; margin: 20px 0; }
            .tech-item { margin: 10px 0; }
            .footer { text-align: center; margin-top: 30px; color: #888; font-size: 0.9em; }
        </style>
        """

        rows_html = ""
        for r in self.test_results:
            rows_html += """
            <tr>
                <td>{}</td>
                <td>{}</td>
                <td>{}</td>
                <td>{:.3f}s</td>
                <td class="success">成功</td>
            </tr>
""".format(r['test_name'], r['image_size'], r['num_faces'], r['processing_time'])

        html_content = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>人脸检测报告 - Face Detection Report</title>
    {}
</head>
<body>
    <div class="container">
        <h1>人脸检测报告</h1>
        <p style="text-align:center; color:#666;">测试日期: {test_date}</p>

        <h2>测试摘要</h2>
        <div class="summary">
            <div class="stat-box">
                <div class="stat-value">{total_tests}</div>
                <div class="stat-label">总测试数</div>
            </div>
            <div class="stat-box green">
                <div class="stat-value">{total_faces}</div>
                <div class="stat-label">检测到人脸</div>
            </div>
            <div class="stat-box orange">
                <div class="stat-value">{avg_time:.3f}s</div>
                <div class="stat-label">平均处理时间</div>
            </div>
        </div>

        <h2>详细测试结果</h2>
        <table>
            <tr>
                <th>测试名称</th>
                <th>图像尺寸</th>
                <th>检测到人脸数</th>
                <th>处理时间</th>
                <th>状态</th>
            </tr>
            {rows}
        </table>

        <h2>技术参数</h2>
        <div class="tech-section">
            <div class="tech-item"><strong>OpenCV版本:</strong> 4.11.0</div>
            <div class="tech-item"><strong>人脸检测器:</strong> Haar级联分类器 (haarcascade_frontalface_default.xml)</div>
            <div class="tech-item"><strong>预处理流程:</strong> 灰度化 - 直方图均衡化 - 归一化</div>
            <div class="tech-item"><strong>检测参数:</strong> scaleFactor=1.1, minNeighbors=3, minSize=(30,30)</div>
        </div>

        <h2>检测效果分析</h2>
        <div class="tech-section">
            <p><strong>说明:</strong> 本次测试使用合成人脸图像，主要验证图像处理流程的正确性。</p>
            <p>合成人脸图像用于验证: 灰度化、归一化、直方图均衡化、人脸检测、人脸裁剪等步骤。</p>
            <p>实际人脸检测建议使用以下公开数据集进行测试:</p>
            <ul>
                <li>LFW (Labeled Faces in the Wild): http://vis-www.cs.umass.edu/lfw/</li>
                <li>FDDB: http://vis-www.cs.umass.edu/fddb/</li>
                <li>WIDER Face: http://shuoyang1213.me/WIDERFACE/</li>
            </ul>
        </div>

        <h2>处理流程说明</h2>
        <div class="tech-section">
            <div class="tech-item"><strong>1. 灰度化:</strong> 将彩色图像转换为灰度图像，减少计算复杂度</div>
            <div class="tech-item"><strong>2. 直方图均衡化:</strong> 增强图像对比度，提高检测准确率</div>
            <div class="tech-item"><strong>3. 归一化:</strong> 将像素值范围归一化到0-255</div>
            <div class="tech-item"><strong>4. 人脸检测:</strong> 使用Haar级联分类器检测人脸区域</div>
            <div class="tech-item"><strong>5. 人脸裁剪:</strong> 根据检测到的人脸区域进行裁剪，可选添加padding</div>
        </div>

        <div class="footer">
            <p>本报告由 OpenCV 视频处理管道自动生成</p>
            <p>检测结果已保存至 output/faces/ 目录</p>
        </div>
    </div>
</body>
</html>
""".format(
            css_style,
            test_date=self.report_data['test_date'],
            total_tests=total_tests,
            total_faces=total_faces,
            avg_time=avg_time,
            rows=rows_html
        )

        report_path = "face_detection_report.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print("\nHTML报告已保存: {}".format(report_path))
        return report_path

    def generate_text_report(self):
        """生成文本格式报告"""
        total_tests = len(self.test_results)
        total_faces = sum(r['num_faces'] for r in self.test_results)
        avg_time = sum(r['processing_time'] for r in self.test_results) / total_tests if total_tests > 0 else 0

        report = """
================================================================================
                    人脸检测报告 - Face Detection Report
================================================================================

测试日期: {}
--------------------------------------------------------------------------------
""".format(self.report_data['test_date'])

        report += """
## 测试摘要
--------------------------------------------------------------------------------
  总测试数:              {}
  检测到人脸总数:         {}
  平均处理时间:          {:.3f}秒

## 详细测试结果
--------------------------------------------------------------------------------
  序号    测试名称            图像尺寸      检测到人脸    处理时间    状态
--------------------------------------------------------------------------------
""".format(total_tests, total_faces, avg_time)

        for i, r in enumerate(self.test_results, 1):
            report += "  {:2d}     {:<18s}  {:>10s}      {:>4d}         {:.3f}s     成功\n".format(
                i, r['test_name'], r['image_size'], r['num_faces'], r['processing_time']
            )

        report += """
## 技术参数
--------------------------------------------------------------------------------
  OpenCV版本:              4.11.0
  人脸检测器:              Haar级联分类器
  预处理流程:              灰度化 - 直方图均衡化 - 归一化
  检测参数:
    - scaleFactor:         1.1
    - minNeighbors:       3
    - minSize:            (30, 30)

## 检测效果分析
--------------------------------------------------------------------------------
  说明: 本次测试使用合成人脸图像，主要验证图像处理流程的正确性。

  实际人脸检测建议使用以下公开数据集进行测试:
    - LFW (Labeled Faces in the Wild): http://vis-www.cs.umass.edu/lfw/
    - FDDB: http://vis-www.cs.umass.edu/fddb/
    - WIDER Face: http://shuoyang1213.me/WIDERFACE/

## 处理流程说明
--------------------------------------------------------------------------------
  1. 灰度化
     - 使用 cv2.cvtColor 将彩色图像转换为灰度
     - 作用: 减少计算复杂度，突出轮廓信息

  2. 归一化
     - 使用 Min-Max 归一化将像素值映射到 0-255 范围
     - 作用: 消除不同光照条件的影响

  3. 人脸检测
     - 使用 Haar 级联分类器 (Viola-Jones 算法)
     - 通过滑动窗口检测图像中的人脸区域

  4. 人脸裁剪
     - 根据检测到的人脸边界框进行裁剪
     - 可选添加 padding 扩展检测区域

================================================================================
                         报告生成完成
================================================================================
"""

        report_path = "face_detection_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print("文本报告已保存: {}".format(report_path))
        return report_path


def main():
    print("="*60)
    print("   人脸检测基准测试 - 使用合成数据集")
    print("="*60)

    report_generator = FaceDetectionReport()

    test_cases = report_generator.generate_test_dataset()

    report_generator.run_all_tests(test_cases)

    print("\n" + "="*60)
    print("生成测试报告")
    print("="*60)

    html_report = report_generator.generate_html_report()
    txt_report = report_generator.generate_text_report()

    print("\n" + "="*60)
    print("   测试完成!")
    print("="*60)
    print("\n检测结果已保存到:")
    print("  - 可视化结果: output/faces/")
    print("  - 裁剪人脸: output/faces/")
    print("  - HTML报告: {}".format(html_report))
    print("  - 文本报告: {}".format(txt_report))


if __name__ == '__main__':
    main()
