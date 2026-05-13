package com.example.opencv;

import org.bytedeco.opencv.global.opencv_highgui;
import org.bytedeco.opencv.global.opencv_imgcodecs;
import org.bytedeco.opencv.global.opencv_videoio;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_videoio.VideoCapture;

import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * 视频处理管道 - 视频流读取→灰度化→归一化→人脸区域裁剪
 */
public class VideoProcessingPipeline {

    private VideoCapture videoCapture;
    private FaceDetector faceDetector;
    private boolean isRunning;
    private String outputDir;

    /**
     * 构造函数
     */
    public VideoProcessingPipeline() {
        faceDetector = new FaceDetector();
        outputDir = "output/faces";
        new File(outputDir).mkdirs();
    }

    /**
     * 打开视频文件
     * @param videoPath 视频文件路径
     * @return 是否成功打开
     */
    public boolean openVideo(String videoPath) {
        videoCapture = new VideoCapture(videoPath);
        if (!videoCapture.isOpened()) {
            System.err.println("无法打开视频文件: " + videoPath);
            return false;
        }
        System.out.println("视频文件打开成功: " + videoPath);
        return true;
    }

    /**
     * 打开摄像头
     * @param cameraIndex 摄像头索引（通常0为默认摄像头）
     * @return 是否成功打开
     */
    public boolean openCamera(int cameraIndex) {
        videoCapture = new VideoCapture(cameraIndex);
        if (!videoCapture.isOpened()) {
            System.err.println("无法打开摄像头: " + cameraIndex);
            return false;
        }
        System.out.println("摄像头打开成功: " + cameraIndex);
        return true;
    }

    /**
     * 处理视频帧
     * @param frame 输入帧
     * @return 处理后的帧（人脸检测结果可视化）
     */
    public ProcessResult processFrame(Mat frame) {
        ProcessResult result = new ProcessResult();
        
        if (frame.empty()) {
            return result;
        }

        // 1. 灰度化
        Mat grayFrame = ImageProcessor.toGrayscale(frame);
        result.grayFrame = grayFrame;

        // 2. 归一化
        Mat normalizedFrame = ImageProcessor.normalize(grayFrame);
        result.normalizedFrame = normalizedFrame;

        // 3. 人脸检测和裁剪
        List<Mat> faces = faceDetector.detectAndCropFaces(normalizedFrame, 0.2);
        result.faces = faces;

        // 4. 绘制人脸检测框（用于可视化）
        Mat resultFrame = frame.clone();
        faceDetector.drawFaceRectangles(resultFrame, new Scalar(0, 255, 0, 0), 2);
        result.visualizedFrame = resultFrame;

        return result;
    }

    /**
     * 运行视频处理管道
     * @param saveFaces 是否保存检测到的人脸
     * @param showPreview 是否显示预览窗口
     */
    public void run(boolean saveFaces, boolean showPreview) {
        if (videoCapture == null || !videoCapture.isOpened()) {
            System.err.println("视频源未打开");
            return;
        }

        isRunning = true;
        int frameCount = 0;
        int faceCount = 0;

        System.out.println("开始处理视频流...");
        System.out.println("按 'q' 退出");

        Mat frame = new Mat();
        while (isRunning && videoCapture.read(frame)) {
            if (frame.empty()) {
                break;
            }

            // 处理帧
            ProcessResult result = processFrame(frame);

            // 保存人脸
            if (saveFaces && result.faces != null && !result.faces.isEmpty()) {
                for (Mat face : result.faces) {
                    String facePath = outputDir + "/face_" + System.currentTimeMillis() + "_" + faceCount + ".jpg";
                    opencv_imgcodecs.imwrite(facePath, face);
                    face.release();
                    faceCount++;
                }
            }

            // 显示预览
            if (showPreview) {
                opencv_highgui.imshow("Video Processing - Face Detection", result.visualizedFrame);
                
                // 等待按键
                int key = opencv_highgui.waitKey(30);
                if (key == 'q' || key == 27) { // 'q' 或 ESC
                    isRunning = false;
                }
            }

            // 释放资源
            frame.release();
            if (result.grayFrame != null) result.grayFrame.release();
            if (result.normalizedFrame != null) result.normalizedFrame.release();
            if (result.visualizedFrame != null) result.visualizedFrame.release();

            frameCount++;
            if (frameCount % 30 == 0) {
                System.out.printf("已处理 %d 帧, 检测到 %d 个人脸%n", frameCount, faceCount);
            }
        }

        System.out.printf("处理完成! 共处理 %d 帧, 检测到 %d 个人脸%n", frameCount, faceCount);
        release();
    }

    /**
     * 处理单张图像
     * @param imagePath 图像路径
     * @param saveFaces 是否保存人脸
     * @return 处理结果
     */
    public ProcessResult processImage(String imagePath, boolean saveFaces) {
        Mat frame = opencv_imgcodecs.imread(imagePath);
        if (frame.empty()) {
            System.err.println("无法读取图像: " + imagePath);
            return new ProcessResult();
        }

        ProcessResult result = processFrame(frame);

        // 保存人脸
        if (saveFaces && result.faces != null && !result.faces.isEmpty()) {
            int count = 0;
            for (Mat face : result.faces) {
                String facePath = outputDir + "/face_" + System.currentTimeMillis() + "_" + count + ".jpg";
                opencv_imgcodecs.imwrite(facePath, face);
                face.release();
                count++;
            }
            System.out.printf("检测到 %d 个人脸，已保存到 %s%n", count, outputDir);
        }

        // 释放资源
        frame.release();
        return result;
    }

    /**
     * 释放资源
     */
    public void release() {
        isRunning = false;
        if (videoCapture != null && videoCapture.isOpened()) {
            videoCapture.release();
        }
        faceDetector.release();
        opencv_highgui.destroyAllWindows();
    }

    /**
     * 处理结果类
     */
    public static class ProcessResult {
        public Mat grayFrame;           // 灰度化后的帧
        public Mat normalizedFrame;     // 归一化后的帧
        public List<Mat> faces;         // 检测到的人脸图像列表
        public Mat visualizedFrame;     // 可视化结果帧
    }

    /**
     * 主方法
     */
    public static void main(String[] args) {
        System.out.println("========================================");
        System.out.println("   OpenCV视频处理管道");
        System.out.println("   视频流读取→灰度化→归一化→人脸区域裁剪");
        System.out.println("========================================");

        VideoProcessingPipeline pipeline = new VideoProcessingPipeline();

        // 解析命令行参数
        boolean useCamera = false;
        boolean saveFaces = true;
        boolean showPreview = true;
        String inputPath = null;
        String imagePath = null;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "-camera":
                    useCamera = true;
                    break;
                case "-input":
                    inputPath = args[i + 1];
                    i++;
                    break;
                case "-image":
                    imagePath = args[i + 1];
                    i++;
                    break;
                case "-nosave":
                    saveFaces = false;
                    break;
                case "-nopreview":
                    showPreview = false;
                    break;
                default:
                    System.out.println("未知参数: " + args[i]);
                    printUsage();
                    return;
            }
        }

        // 如果指定了图像路径，处理单张图像
        if (imagePath != null) {
            pipeline.processImage(imagePath, saveFaces);
            return;
        }

        // 如果没有指定输入，使用摄像头
        if (!useCamera && inputPath == null) {
            System.out.println("未指定输入源，使用默认摄像头...");
            useCamera = true;
        }

        // 打开视频源
        if (useCamera) {
            pipeline.openCamera(0);
        } else {
            pipeline.openVideo(inputPath);
        }

        // 运行处理管道
        pipeline.run(saveFaces, showPreview);
    }

    /**
     * 打印使用说明
     */
    private static void printUsage() {
        System.out.println("用法:");
        System.out.println("  java -jar opencv-video-processing.jar [选项]");
        System.out.println("");
        System.out.println("选项:");
        System.out.println("  -camera        使用摄像头作为输入");
        System.out.println("  -input <path>  指定视频文件路径");
        System.out.println("  -image <path>  指定单张图像路径");
        System.out.println("  -nosave        不保存检测到的人脸图像");
        System.out.println("  -nopreview     不显示预览窗口");
        System.out.println("");
        System.out.println("示例:");
        System.out.println("  使用摄像头: java -jar opencv-video-processing.jar -camera");
        System.out.println("  处理视频文件: java -jar opencv-video-processing.jar -input video.mp4");
        System.out.println("  处理单张图像: java -jar opencv-video-processing.jar -image test.jpg");
        System.out.println("  处理视频不显示预览: java -jar opencv-video-processing.jar -input video.mp4 -nopreview");
    }
}
