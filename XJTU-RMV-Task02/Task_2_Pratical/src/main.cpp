#include <opencv2/opencv.hpp>
using namespace cv;
using namespace std;

int main() {
    // 读取图像
    Mat img = imread("../resources/test_image_2.png");
    if (img.empty()) {
        cout << "图像读取失败！" << endl;
        return -1;
    }

    // 转换为 HSV 色彩空间
    Mat hsv;
    cvtColor(img, hsv, COLOR_BGR2HSV);

    // 提取蓝色区域（蓝色灯光）
    Mat blueMask;
    inRange(hsv, Scalar(100, 100, 100), Scalar(140, 255, 255), blueMask);

    // 闭运算连接区域
    Mat morph;
    Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));
    morphologyEx(blueMask, morph, MORPH_CLOSE, kernel);

    // 查找轮廓
    vector<vector<Point>> contours;
    findContours(morph, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    // 用于存储最终的矩形框
    Rect finalRect;
    bool rectFound = false;

    // 寻找可能的数字4区域
    vector<Rect> potentialDigits;
    for (const auto& contour : contours) {
        double area = contourArea(contour);
        if (area < 200 || area > 3000) continue;
        
        Rect bbox = boundingRect(contour);
        float aspectRatio = (float)bbox.width / bbox.height;
        if (aspectRatio < 0.5 || aspectRatio > 1.5) continue;
        
        if (bbox.x < 20 || bbox.y < 20 || 
            bbox.x + bbox.width > img.cols - 20 || 
            bbox.y + bbox.height > img.rows - 20)
            continue;

        potentialDigits.push_back(bbox);
    }

    // 找到数字4的区域
    for (const auto& digit : potentialDigits) {
        // 获取ROI
        Mat roi = img(digit);
        Mat roiGray;
        cvtColor(roi, roiGray, COLOR_BGR2GRAY);
        threshold(roiGray, roiGray, 120, 255, THRESH_BINARY);

        // 确定这是数字4区域
        if (countNonZero(roiGray) > roi.rows * roi.cols * 0.3 &&
            countNonZero(roiGray) < roi.rows * roi.cols * 0.7) {
            
            // 扩展区域以包含周围的蓝色灯条
            int expandX = 70;  // 水平扩展像素，增加以完全覆盖灯条
            int expandY = 40;  // 垂直扩展像素，增加以覆盖灰色板子
            
            Point topLeft(max(0, digit.x - expandX), 
                         max(0, digit.y - expandY));
            Point bottomRight(min(img.cols, digit.x + digit.width + expandX),
                            min(img.rows, digit.y + digit.height + expandY));
            
            finalRect = Rect(topLeft, bottomRight);
            rectFound = true;
            break;
        }
    }

    if (rectFound) {
        // 绘制红色矩形框
        rectangle(img, finalRect, Scalar(0, 0, 255), 2);
        
        // 保存结果
        imwrite("../resources/result.png", img);
        cout << "处理完成，结果已保存！" << endl;
    } else {
        cout << "未找到目标区域！" << endl;
    }

    // 显示结果
    imshow("Result", img);
    waitKey(0);

    return 0;
}