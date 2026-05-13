package com.example.opencv;

import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.global.opencv_objdetect;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Rect;
import org.bytedeco.opencv.opencv_core.RectVector;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;

import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * 人脸检测器 - 使用Haar级联分类器
 */
public class FaceDetector {

    private CascadeClassifier faceCascade;
    private String cascadePath;

    /**
     * 构造函数 - 使用默认的人脸检测器
     */
    public FaceDetector() {
        this.cascadePath = findCascadeFile("haarcascade_frontalface_default.xml");
        initCascade();
    }

    /**
     * 构造函数 - 使用指定的级联文件
     * @param cascadePath 级联分类器文件路径
     */
    public FaceDetector(String cascadePath) {
        this.cascadePath = cascadePath;
        initCascade();
    }

    private void initCascade() {
        if (cascadePath != null && new File(cascadePath).exists()) {
            faceCascade = new CascadeClassifier(cascadePath);
            System.out.println("人脸检测器初始化成功: " + cascadePath);
        } else {
            System.err.println("警告: 未找到级联分类器文件");
            try {
                faceCascade = new CascadeClassifier();
            } catch (Exception e) {
                System.err.println("人脸检测器初始化失败: " + e.getMessage());
            }
        }
    }

    /**
     * 检测图像中的人脸
     * @param frame 输入图像（灰度或彩色）
     * @return 检测到的人脸区域列表
     */
    public List<Rect> detectFaces(Mat frame) {
        List<Rect> faces = new ArrayList<>();
        
        if (faceCascade == null || frame.empty()) {
            return faces;
        }

        Mat grayFrame = new Mat();
        if (frame.channels() == 3) {
            opencv_imgproc.cvtColor(frame, grayFrame, opencv_imgproc.COLOR_BGR2GRAY);
        } else {
            grayFrame = frame.clone();
        }

        opencv_imgproc.equalizeHist(grayFrame, grayFrame);

        RectVector faceDetections = new RectVector();
        faceCascade.detectMultiScale(
                grayFrame,
                faceDetections,
                1.1,
                3,
                0,
                new Size(30, 30),
                new Size()
        );

        for (long i = 0; i < faceDetections.size(); i++) {
            faces.add(new Rect(faceDetections.get(i)));
        }

        grayFrame.close();
        faceDetections.close();

        return faces;
    }

    /**
     * 检测并裁剪人脸区域
     * @param frame 输入图像
     * @param padding 额外的裁剪padding（百分比）
     * @return 裁剪后的人脸图像列表
     */
    public List<Mat> detectAndCropFaces(Mat frame, double padding) {
        List<Mat> faceImages = new ArrayList<>();
        List<Rect> faces = detectFaces(frame);

        for (Rect faceRect : faces) {
            int paddingX = (int) (faceRect.width() * padding);
            int paddingY = (int) (faceRect.height() * padding);
            
            Rect expandedRect = new Rect(
                    faceRect.x() - paddingX,
                    faceRect.y() - paddingY,
                    faceRect.width() + paddingX * 2,
                    faceRect.height() + paddingY * 2
            );
            
            Mat croppedFace = ImageProcessor.crop(frame, expandedRect);
            if (!croppedFace.empty()) {
                faceImages.add(croppedFace);
            }
        }

        return faceImages;
    }

    /**
     * 在图像上绘制人脸检测框
     * @param frame 输入图像
     * @param color 框的颜色
     * @param thickness 线条粗细
     */
    public void drawFaceRectangles(Mat frame, Scalar color, int thickness) {
        List<Rect> faces = detectFaces(frame);
        for (Rect face : faces) {
            ImageProcessor.drawRect(frame, face, color, thickness);
        }
    }

    /**
     * 查找级联分类器文件
     */
    private String findCascadeFile(String filename) {
        String[] searchPaths = {
            filename,
            "src/main/resources/" + filename,
            "resources/" + filename,
            System.getProperty("user.dir") + "/src/main/resources/" + filename
        };

        for (String path : searchPaths) {
            if (new File(path).exists()) {
                return path;
            }
        }
        return null;
    }

    /**
     * 释放资源
     */
    public void release() {
        if (faceCascade != null) {
            faceCascade.close();
            faceCascade = null;
        }
    }
}
