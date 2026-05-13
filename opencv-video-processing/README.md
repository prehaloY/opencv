# OpenCV视频处理管道

基于OpenCV实现的视频流处理管道，包含：
- 视频流读取
- 灰度化
- 归一化
- 人脸区域检测与裁剪

## 技术栈

- Java 8+
- OpenCV 4.5.5
- Maven

## 项目结构

```
opencv-video-processing/
├── src/main/java/com/example/opencv/
│   ├── VideoProcessingPipeline.java   # 主处理管道
│   ├── ImageProcessor.java            # 图像处理工具类
│   └── FaceDetector.java              # 人脸检测器
├── src/main/resources/
│   └── haarcascade_frontalface_default.xml  # Haar级联分类器
├── output/faces/                      # 人脸保存目录
└── pom.xml
```

## 功能说明

### 1. 视频流读取
- 支持摄像头输入
- 支持视频文件输入（MP4, AVI等）

### 2. 灰度化
将彩色图像转换为灰度图像，减少计算复杂度

### 3. 归一化
- Min-Max归一化（0-255）
- Z-score归一化（可选）

### 4. 人脸检测与裁剪
- 使用Haar级联分类器
- 支持自定义padding
- 自动保存人脸图像

## 编译运行

### 编译项目
```bash
cd opencv-video-processing
mvn clean package -DskipTests
```

### 运行方式

#### 使用摄像头
```bash
java -jar target/opencv-video-processing-1.0-SNAPSHOT.jar -camera
```

#### 处理视频文件
```bash
java -jar target/opencv-video-processing-1.0-SNAPSHOT.jar -input video.mp4
```

#### 处理视频不显示预览
```bash
java -jar target/opencv-video-processing-1.0-SNAPSHOT.jar -input video.mp4 -nopreview
```

#### 不保存人脸
```bash
java -jar target/opencv-video-processing-1.0-SNAPSHOT.jar -camera -nosave
```

## 图像参考推荐

### 测试图像来源

1. **LFW (Labeled Faces in the Wild)**
   - 网址: http://vis-www.cs.umass.edu/lfw/
   - 包含13000+张人脸图像
   - 用于人脸识别研究

2. **CelebA Dataset**
   - 网址: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
   - 包含200K+张名人图像
   - 包含40+人脸属性标注

3. **FDDB (Face Detection Data Set and Benchmark)**
   - 网址: http://vis-www.cs.umass.edu/fddb/
   - 包含2845张图像，5171个人脸
   - 标准人脸检测测试数据集

4. **WIDER Face**
   - 网址: http://shuoyang1213.me/WIDERFACE/
   - 包含32203张图像，393703个人脸
   - 大规模人脸检测数据集

5. **本地测试图像**
   - 使用手机或相机拍摄人脸照片
   - 确保人脸清晰，光线充足

### 测试视频来源

1. **YouTube视频**
   - 下载包含人脸的视频片段
   - 推荐使用演讲、访谈类视频

2. **Webcam测试**
   - 直接使用摄像头进行实时测试

3. **公开视频数据集**
   - UCF101: https://www.crcv.ucf.edu/data/UCF101.php
   - HMDB51: http://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/

## 使用示例代码

### 处理单张图像
```java
VideoProcessingPipeline pipeline = new VideoProcessingPipeline();
ProcessResult result = pipeline.processImage("test.jpg", true);

// 获取灰度图像
Mat gray = result.grayFrame;

// 获取归一化图像
Mat normalized = result.normalizedFrame;

// 获取检测到的人脸
List<Mat> faces = result.faces;

// 显示结果
HighGui.imshow("Face Detection", result.visualizedFrame);
HighGui.waitKey(0);
```

### 处理视频流
```java
VideoProcessingPipeline pipeline = new VideoProcessingPipeline();

// 打开摄像头
pipeline.openCamera(0);

// 或打开视频文件
// pipeline.openVideo("input.mp4");

// 运行处理管道
pipeline.run(true, true);  // 保存人脸，显示预览
```

## 注意事项

1. **OpenCV依赖**
   - 确保系统安装了OpenCV原生库
   - Maven会自动下载Java绑定

2. **性能优化**
   - 对于高分辨率视频，建议降低帧率
   - 可以使用多线程处理提高性能

3. **人脸检测准确率**
   - 光线充足时检测效果更好
   - 正面人脸检测准确率最高
   - 侧脸或遮挡人脸可能检测不到

4. **输出目录**
   - 人脸图像会保存在 `output/faces/` 目录
   - 文件名格式: `face_时间戳_序号.jpg`

## 许可证

MIT License
