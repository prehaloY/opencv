# OpenCV环境配置指南

## 方法一：使用Maven依赖（推荐）

### 添加OpenCV仓库

在 `pom.xml` 中添加以下配置：

```xml
<repositories>
    <repository>
        <id>opencv</id>
        <url>https://repo.maven.apache.org/maven2/</url>
    </repository>
</repositories>

<dependencies>
    <!-- OpenCV Java -->
    <dependency>
        <groupId>org.bytedeco</groupId>
        <artifactId>javacv-platform</artifactId>
        <version>1.5.9</version>
    </dependency>
</dependencies>
```

### 使用JavaCV（推荐替代方案）

JavaCV是OpenCV的Java封装，更容易配置：

```xml
<dependency>
    <groupId>org.bytedeco</groupId>
    <artifactId>javacv-platform</artifactId>
    <version>1.5.9</version>
</dependency>
```

---

## 方法二：手动安装OpenCV

### 1. 下载OpenCV

**Windows:**
- 下载地址: https://opencv.org/releases/
- 选择Windows版本（如4.8.0）
- 安装到 `C:\opencv`

**Linux:**
```bash
sudo apt-get update
sudo apt-get install libopencv-dev python3-opencv
```

**macOS:**
```bash
brew install opencv
```

### 2. 设置环境变量

**Windows:**
```
setx OPENCV_HOME "C:\opencv\build"
setx PATH "%PATH%;%OPENCV_HOME%\java\x64"
```

**Linux/macOS:**
```bash
export OPENCV_HOME=/usr/local/share/OpenCV
export LD_LIBRARY_PATH=$OPENCV_HOME/lib:$LD_LIBRARY_PATH
```

### 3. 在IDE中配置

#### IntelliJ IDEA:
1. File → Project Structure → Libraries
2. 点击 "+" → Java
3. 选择 `opencv-4xx.jar`（通常在 `build/java` 目录）
4. 添加到项目依赖

#### Eclipse:
1. Project → Properties → Java Build Path → Libraries
2. Add External Archives
3. 选择 `opencv-4xx.jar`

---

## 方法三：使用JavaCV（推荐）

JavaCV是OpenCV的Java绑定，包含在Maven中央仓库：

### Maven配置

```xml
<dependency>
    <groupId>org.bytedeco</groupId>
    <artifactId>javacv-platform</artifactId>
    <version>1.5.9</version>
</dependency>
```

### JavaCV示例代码

```java
import org.bytedeco.opencv.global.opencv_imgcodecs;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.global.opencv_objdetect;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.RectVector;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;

public class FaceDetectionExample {
    public static void main(String[] args) {
        // 加载图像
        Mat image = opencv_imgcodecs.imread("input.jpg");
        
        // 转换为灰度
        Mat gray = new Mat();
        opencv_imgproc.cvtColor(image, gray, opencv_imgproc.COLOR_BGR2GRAY);
        
        // 加载人脸检测器
        CascadeClassifier faceDetector = new CascadeClassifier(
            "haarcascade_frontalface_default.xml");
        
        // 检测人脸
        RectVector faces = new RectVector();
        faceDetector.detectMultiScale(gray, faces);
        
        // 处理检测结果
        System.out.println("检测到 " + faces.size() + " 个人脸");
        
        // 释放资源
        faceDetector.close();
        image.close();
        gray.close();
        faces.close();
    }
}
```

---

## 测试配置

### 创建测试文件

```java
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

public class TestOpenCV {
    public static void main(String[] args) {
        // 加载OpenCV库
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        
        // 读取图像
        Mat image = Imgcodecs.imread("test.jpg");
        
        if (image.empty()) {
            System.err.println("无法读取图像");
            return;
        }
        
        System.out.println("图像宽度: " + image.cols());
        System.out.println("图像高度: " + image.rows());
        System.out.println("通道数: " + image.channels());
        
        // 保存处理后的图像
        Imgcodecs.imwrite("output.jpg", image);
        System.out.println("图像处理成功!");
    }
}
```

### 运行测试

```bash
# 编译
javac -cp .;path/to/opencv-4xx.jar TestOpenCV.java

# 运行
java -cp .;path/to/opencv-4xx.jar -Djava.library.path=path/to/opencv/libs TestOpenCV
```

---

## 常见问题

### 1. UnsatisfiedLinkError

**原因:** 无法找到OpenCV原生库

**解决方案:**
- 设置 `java.library.path`
- 确保系统路径包含OpenCV库目录
- 检查架构匹配（32位/64位）

### 2. 图像读取失败

**原因:** 图像路径错误或格式不支持

**解决方案:**
- 使用绝对路径
- 确保图像格式支持（JPG, PNG, BMP等）
- 检查文件权限

### 3. 人脸检测器无法加载

**原因:** Haar级联文件路径错误

**解决方案:**
- 确保 `haarcascade_frontalface_default.xml` 文件存在
- 从OpenCV安装目录复制该文件

---

## 资源下载

### Haar级联分类器

从OpenCV安装目录复制：
- Windows: `C:\opencv\sources\data\haarcascades\`
- Linux: `/usr/share/opencv4/haarcascades/`
- macOS: `/usr/local/share/opencv4/haarcascades/`

常用分类器:
- `haarcascade_frontalface_default.xml` - 正面人脸
- `haarcascade_frontalface_alt.xml` - 正面人脸（备选）
- `haarcascade_eye.xml` - 眼睛检测
- `haarcascade_profileface.xml` - 侧脸检测

---

## 完整项目配置示例

```xml
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 
         http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <groupId>com.example</groupId>
    <artifactId>opencv-project</artifactId>
    <version>1.0-SNAPSHOT</version>

    <properties>
        <maven.compiler.source>1.8</maven.compiler.source>
        <maven.compiler.target>1.8</maven.compiler.target>
    </properties>

    <dependencies>
        <!-- 使用JavaCV替代 -->
        <dependency>
            <groupId>org.bytedeco</groupId>
            <artifactId>javacv-platform</artifactId>
            <version>1.5.9</version>
        </dependency>
    </dependencies>
</project>
```
