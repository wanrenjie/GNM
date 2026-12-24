# GNM 头部表情与内侧水印演示

这是一个自包含的浏览器演示：加载由本仓库 **GNM Head v4** 导出的三维头部网格，支持轨道旋转、缩放，以及切换语义表情。演示还可以把一段短文字写进头部**内侧**网格，导出后再读回。演示不包含语音、唇形同步、说话形象，也不做人脸识别或生物特征比对。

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
- 水印：输入短文字后点「嵌入水印」，再「导出 OBJ」和「提取水印」

## 内侧网格水印

水印只改 GNM Head 的 `mouth_sock` 顶点，也就是口腔内侧腔壁。这些顶点不属于 `skin_exterior`，正面和外侧渲染看不到它们。写入方式是对内侧顶点的深度坐标做量化索引调制，最大位移约 `2×10^-5`（头部尺度约 0.25），外观保持不变。

提取不需要原始网格：从当前网格或导出的 OBJ 读取同样的内侧顶点，按同一量化格子判断比特，再校验 `GNMW` 头和 CRC。OBJ 必须保持本演示的顶点顺序。

口腔内侧顶点会随表情移动。演示在表情切换完成后，会把同一段文字重新写回当前内侧网格，因此切换表情后再导出，仍然能提取成功。若直接拿未重新嵌入的表情网格去提取，水印会失败；这时应回到中性网格，或重新嵌入后再导出。

## 网格来源

`assets/gnm_head_demo.bin` 与 `assets/manifest.json` 由官方 GNM Head 模型生成，不是手工雕塑的替代几何：

1. 通过 `gnm.shape.gnm_numpy.GNM` 加载 `gnm_head.npz`（v4 Head，17,821 顶点）。
2. 中性表情使用模板网格（identity / expression 全零）。
3. 其余表情使用仓库内的 `ExpressionSampler`：用固定随机种子采样，并保留位移明显、但不过分夸张的一组系数，再调用 GNM 前向得到顶点。
4. 角膜三角面单独拆出，便于半透明渲染。

完整模型权重约 52 MB，托管在 Hugging Face / Kaggle，**没有**提交进本仓库。演示只附带查看所需的派生网格。内侧水印载体顶点列表在 `assets/watermark_carriers.json`。

## 重新导出

需要 Python 3.12+，并安装本仓库的 NumPy 运行依赖后：

```bash
pip install -e .
python demos/head-expression-viewer/tools/export_gnm_head_demo.py \
    --model /path/to/gnm_head.npz
```

若省略 `--model`，脚本会按官方接口从 CDN 下载 GNM Head v4。

重新导出内侧水印载体：

```bash
python demos/head-expression-viewer/tools/export_watermark_carriers.py \
    --model /path/to/gnm_head.npz
```

## 限制

- 浏览器端播放的是预计算表情网格，不能在页面里实时改 253 维身份或 383 维表情系数。
- 未附带皮肤纹理，外观来自按解剖分区上色的顶点色。
- 水印依赖固定顶点顺序和内侧载体，不能抵抗重拓扑、大幅平滑或任意重排顶点。
- 这不是身份识别或人脸比对。
- Three.js r170 以 MIT 许可证随 `vendor/` 提供，便于离线打开。
