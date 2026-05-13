package com.example.opencv;

import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Rect;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_core.Point;

/**
 * 图像处理工具类 - 灰度化、归一化等操作
 */
public class ImageProcessor {

    /**
     * 将彩色图像转换为灰度图像
     * @param src 输入的彩色图像
     * @return 灰度图像
     */
    public static Mat toGrayscale(Mat src) {
        Mat gray = new Mat();
        opencv_imgproc.cvtColor(src, gray, opencv_imgproc.COLOR_BGR2GRAY);
        return gray;
    }

    /**
     * 对图像进行归一化处理 (0-255)
     * @param src 输入图像
     * @return 归一化后的图像
     */
    public static Mat normalize(Mat src) {
        Mat normalized = new Mat();
        double[] minVal = new double[1];
        double[] maxVal = new double[1];
        opencv_core.minMaxLoc(src, minVal, maxVal, null, null, null);
        
        double range = maxVal[0] - minVal[0];
        if (range == 0) range = 1;
        
        src.convertTo(normalized, opencv_core.CV_8U, 255.0 / range, -255.0 * minVal[0] / range);
        return normalized;
    }

    /**
     * 对图像进行归一化处理 (指定范围)
     * @param src 输入图像
     * @param alpha 最小值
     * @param beta 最大值
     * @return 归一化后的图像
     */
    public static Mat normalize(Mat src, double alpha, double beta) {
        Mat normalized = new Mat();
        double[] minVal = new double[1];
        double[] maxVal = new double[1];
        opencv_core.minMaxLoc(src, minVal, maxVal, null, null, null);
        
        double range = maxVal[0] - minVal[0];
        if (range == 0) range = 1;
        
        double scale = (beta - alpha) / range;
        double shift = alpha - minVal[0] * scale;
        
        src.convertTo(normalized, opencv_core.CV_8U, scale, shift);
        return normalized;
    }

    /**
     * 裁剪图像区域
     * @param src 输入图像
     * @param rect 裁剪区域
     * @return 裁剪后的图像
     */
    public static Mat crop(Mat src, Rect rect) {
        int x = Math.max(0, rect.x());
        int y = Math.max(0, rect.y());
        int width = Math.min(src.cols() - x, rect.width());
        int height = Math.min(src.rows() - y, rect.height());
        
        if (width <= 0 || height <= 0) {
            return new Mat();
        }
        
        return new Mat(src, new Rect(x, y, width, height));
    }

    /**
     * 调整图像大小
     * @param src 输入图像
     * @param width 目标宽度
     * @param height 目标高度
     * @return 调整后的图像
     */
    public static Mat resize(Mat src, int width, int height) {
        Mat resized = new Mat();
        opencv_imgproc.resize(src, resized, new Size(width, height));
        return resized;
    }

    /**
     * 在图像上绘制矩形
     * @param src 输入图像
     * @param rect 矩形区域
     * @param color 颜色
     * @param thickness 线条粗细
     */
    public static void drawRect(Mat src, Rect rect, Scalar color, int thickness) {
        opencv_imgproc.rectangle(src, new Point(rect.x(), rect.y()), 
            new Point(rect.x() + rect.width(), rect.y() + rect.height()), 
            color, thickness, opencv_imgproc.LINE_8, 0);
    }

    /**
     * 直方图均衡化
     * @param src 输入灰度图像
     * @return 均衡化后的图像
     */
    public static Mat equalizeHistogram(Mat src) {
        Mat equalized = new Mat();
        opencv_imgproc.equalizeHist(src, equalized);
        return equalized;
    }

    /**
     * 高斯模糊
     * @param src 输入图像
     * @param kernelSize 核大小
     * @return 模糊后的图像
     */
    public static Mat gaussianBlur(Mat src, int kernelSize) {
        Mat blurred = new Mat();
        opencv_imgproc.GaussianBlur(src, blurred, new Size(kernelSize, kernelSize), 0);
        return blurred;
    }
}
