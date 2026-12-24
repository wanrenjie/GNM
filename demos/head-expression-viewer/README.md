# GNM 头部表情演示

这是一个自包含的浏览器演示：加载由本仓库 **GNM Head v4** 导出的三维头部网格，支持轨道旋转、缩放，以及切换语义表情。演示不包含语音、唇形同步或说话形象。

## 打开页面

在本目录启动静态服务器（ES 模块需要通过 HTTP 访问）：

```bash
cd demos/head-expression-viewer
python3 -m http.server 8765 --bind 127.0.0.1
```

然后打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。

页面操作：

- 拖动：旋转头部
- 滚轮：缩放
- 右键拖动：平移
- 表情按钮：中性、开心、惊讶、大笑、厌恶、左眨眼、嘟嘴、眯眼
- 强度滑杆：在中性与当前表情之间插值

## 网格来源

`assets/gnm_head_demo.bin` 与 `assets/manifest.json` 由官方 GNM Head 模型生成，不是手工雕塑的替代几何：

1. 通过 `gnm.shape.gnm_numpy.GNM` 加载 `gnm_head.npz`（v4 Head，17,821 顶点）。
2. 中性表情使用模板网格（identity / expression 全零）。
3. 其余表情使用仓库内的 `ExpressionSampler`：用固定随机种子采样，并保留位移明显、但不过分夸张的一组系数，再调用 GNM 前向得到顶点。
4. 角膜三角面单独拆出，便于半透明渲染。

完整模型权重约 52 MB，托管在 Hugging Face / Kaggle，**没有**提交进本仓库。演示只附带查看所需的派生网格。

## 重新导出

需要 Python 3.12+，并安装本仓库的 NumPy 运行依赖后：

```bash
pip install -e .
python demos/head-expression-viewer/tools/export_gnm_head_demo.py \
    --model /path/to/gnm_head.npz
```

若省略 `--model`，脚本会按官方接口从 CDN 下载 GNM Head v4。

## 限制

- 浏览器端播放的是预计算表情网格，不能在页面里实时改 253 维身份或 383 维表情系数。
- 未附带皮肤纹理，外观来自按解剖分区上色的顶点色。
- Three.js r170 以 MIT 许可证随 `vendor/` 提供，便于离线打开。
