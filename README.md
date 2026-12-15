# 工程项目作品集

这三个项目分别展示了三维数学可视化、工程原理交互演示和数值算法实现。每个子目录都包含源码和运行说明。

| 项目 | 内容 | 路径 |
| --- | --- | --- |
| GeometryStudio R325 | 将积分区域的公式或约束绘制成三维模型；支持 PNG 和 GLB 导出。题图输入使用 OCR 和公式转换。 | [源码与运行说明](GeometryStudio/README.md) · [独立仓库](https://github.com/Ming-yue-gongtt/GeometryStudio) |
| 曲率应用示例 | 两个 Python/Tkinter 动画：曲率如何影响差速车的左右轮速度，以及半径如何影响桥梁摩擦摆的周期。 | [源码与运行说明](curvature-demos/README.md) · [独立仓库](https://github.com/Ming-yue-gongtt/curvature-demos) |
| 圆周率计算器 | 提供桌面和命令行版本，比较多种计算算法；最高支持小数点后 20,000 位，可用内置参考值校验。 | [源码与运行说明](pi-calculator/README.md) · [独立仓库](https://github.com/Ming-yue-gongtt/pi-calculator) |

## 建议从哪里看

- **看建模流程**：打开 `GeometryStudio/run.py`，按项目说明安装依赖。手动输入公式不需要附加 OCR 权重；完整的离线识图需要同版本模型包，本仓库未包含该模型包。
- **快速体验**：使用带 Tkinter 的 Python 3 运行 `curvature-demos/` 里的任一个 `.pyw`，无需额外安装第三方库。
- **看算法实现**：从 `pi-calculator/pi_calculator_optimized.py` 入手；桌面入口是 `pi-calculator/pi_calculator_window.pyw`。

这里收录的是源码快照，不含题库图片、打包好的 EXE 或大型模型权重。各项目的第三方资源声明保留在相应目录中。
