# GeometryStudio R325 源码

这是 Windows R325 发布版对应的程序源码。run.py 是入口；geometry_studio/ 是实际程序代码。GeometryStudio-OCR.spec 是不依赖某台电脑绝对路径的打包配置。源码包不含原始题图、缓存、打包中间文件、历史版本或 EXE。

- 本版包含 X/Y/Z 轴单独调长、三维箭头和默认开启的「GLB 鲜艳色」选项。
- geometry_studio/export_model.py：GLB 导出及颜色处理。
- geometry_studio/app.py：主界面和操作流程。
- geometry_studio/embedded_ocr.py、exercise_ocr.py：离线识别和题干提取。
- geometry_studio/text_conversion.py、problem_parser.py：题干转公式、公式解析。
- geometry_studio/geometry_engine.py、native_view.py：三维模型及显示。
- assets/models/geometry_ocr/：资源清单、小型配置和第三方声明。大型 .onnx 权重不在此包内；把同版 GeometryStudio-R325-OCR-assets.zip 解压到本项目根目录，合并 assets 文件夹，离线识别即可使用准确匹配的模型，不要换成同名上游权重。缺少权重时，离线识图不完整。

## 源码开发

参考环境：64 位 Windows、Python 3.13。以下仅适用于开发，不是给普通使用者的操作步骤。

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements-windows.txt
    .venv\Scripts\python.exe run.py

用程序自己的 --block-network --self-check --qa-output self-check.json 检查模型文件与建模功能。安装环境依赖可使用已配置好的包源；打包后的程序不需要在线拉取 OCR 模型。

## 分发给普通用户

优先分享 Windows 发布 ZIP，收件人全部解压后双击 GeometryStudio-OCR.exe 即可。不要只发该文件夹中的 EXE，需保留同级 _internal。工程师自己打包时，不设 GS_OCR_ONEFILE，用：

    .venv\Scripts\python.exe -m PyInstaller --noconfirm GeometryStudio-OCR.spec

## 校验

源代码校验.json 记录和 R325 已发布版本相同的 Python 文件哈希，以及离线模型资源哈希。第三方资源声明见 assets/models/geometry_ocr/notices/。
