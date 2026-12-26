# 公开烟头 / 吸烟检测数据集候选清单（未下载）

> 状态：本项目要求“不自造数据、用公开真实数据”，已调研到以下候选；
> 因本机到 GitHub 速度太慢（24~83 KB/s），两个 zip 下载已中止并清理，目前 `data/external/` 只有这份清单。
> 网络好的时候按下面链接下载、解压到本目录即可。

## 1. ElectricSmoke（电力场景烟头）
- 来源：https://github.com/wtu1020/ElectricSmoke-Dataset
- 论文：《基于小目标遮挡感知的烟头检测算法》（计算机工程与应用）
- 规模：仓库实际 **1000 张 jpg + 1000 个 VOC xml**（论文里写 4764 张）
- 类别：`smoke`（1 类）
- 分辨率：448×252（16:9，接近监控视角）
- 标注：Pascal VOC xml
- 许可：**仓库未声明 license**（商用前需谨慎/联系作者）
- 体积：约 73 MB
- 下载：`https://github.com/wtu1020/ElectricSmoke-Dataset/archive/refs/heads/main.zip`
  或镜像 `https://gh-proxy.com/https://github.com/wtu1020/ElectricSmoke-Dataset/archive/refs/heads/main.zip`
- 转换要点：`Dsmoke/annotations/*.xml`（`<name>smoke</name>`，`<bndbox>` 像素 xmin/ymin/xmax/ymax）
  → YOLO 检测 txt：`0 cx cy w h`（除以 `<size>` 的宽高）。

## 2. CigWasteNet（校园实拍）
- 来源：https://github.com/KabirAhmad4/Intelligent-Cigarette-Butt-Detection-and-Localization-Using-YOLOv8-Detection
- 规模：**2000 张**（train 1508 / valid 392 / test 100），每图 1~9 个目标（avg≈5）→ 约 1 万框
- 类别：`0: cig_butt`，`1: non_cig_butt`
- 标注：YOLOv8-OBB（`cls x1 y1 x2 y2 x3 y3 x4 y4`，归一化四角点）
- 许可：**MIT**
- 体积：约 153 MB
- 下载：`https://github.com/KabirAhmad4/Intelligent-Cigarette-Butt-Detection-and-Localization-Using-YOLOv8-Detection/archive/refs/heads/main.zip`
- 转换要点：OBB → 检测框取四角 min/max 得 AABB：`cx=(minx+maxx)/2, cy=(miny+maxy)/2, w=maxx-minx, h=maxy-miny`。
  目录：`dataset/CigWasteNet.yolov8-obb/{train,valid,test}/{images,labels}`。
- 注意：类别 1 的 `non_cig_butt` 是“非烟头杂物”类（难负样本/干扰物）。

## 3. CigDet（Mendeley Data）
- DOI：https://doi.org/10.17632/6hyrr8typ7.1
- 状态：还没看详情/没下载。Mendeley 通常可直接下载 zip。

## 4. Cigarettesbutts.v1i.yolov8（Ultralytics Platform）
- https://platform.ultralytics.com/11-22/datasets/cigarettesbuttsv1iyolov8
- 5827 张图 · 20684 个框 · 683.1 MB，检测格式
- 平台数据集，可能需要登录 Ultralytics 账号

## 5. 抽烟检测（aidrive 论坛）
- https://bbs.aidrive-tech.com/database/2500900011010055
- 10029 张，Pascal VOC，标签：手 / 头 / 烟卷；描述适用「仓库、加油站、化工厂、办公场所」
- 百度网盘：https://pan.baidu.com/s/12mjaO0J5Y4VfiC2QDRQCtg?pwd=0000 （提取码 0000）
- 许可未知；场景最贴近“易燃易爆场所”，值得优先搞下来

## 6. Cigarettes-reality-2（Roboflow Universe）
- https://universe.roboflow.com/cigarette-detector/cigarettes-reality-2
- 需 Roboflow 账号 / API key 下载

## 7. Hasegawa1111/cigarette_butts_on_the_road_Photo（Hugging Face）
- https://huggingface.co/datasets/Hasegawa1111/cigarette_butts_on_the_road_Photo
- cc0-1.0，2.6 GB 照片；看起来没有标注（可当负样本库/自标）
