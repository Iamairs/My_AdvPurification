"""Diagram of the registered inference path, with training and measurements kept separate."""
from plots import Canvas, INK, SUB, GRID, TEAL, AMBER, BLUE, PURPLE, save


def draw():
    c = Canvas("方法流程    /    MSTAR SOC     ·     单主干 integrated     ·     同一编码器使用三次",
               "语义告诉解码器要保留什么，原图提供空间细节", (1800, 1210))
    def card(x, y, w, h, title, detail, shade, bg):
        c.d.rounded_rectangle((x, y, x+w, y+h), 16, fill=bg, outline=shade, width=2)
        c.text((x+w/2, y+40), title, 26, shade, "mm", True)
        for i, t in enumerate(detail):
            c.text((x+w/2, y+89+39*i), t, 22, INK, "mm")

    def arrow(points, color=SUB):
        c.d.line(points, fill=color, width=4, joint="curve")
        (a, b), (x, y) = points[-2:]
        dx, dy = (x > a)-(x < a), (y > b)-(y < b)
        c.d.polygon([(x, y), (x-16*dx+8*dy, y-16*dy-8*dx),
                     (x-16*dx-8*dy, y-16*dy+8*dx)], fill=color)

    c.d.rounded_rectangle((44, 161, 1756, 319), 18, fill="#eaf0f6")
    c.text((76, 207), "训练", 29, BLUE, bold=True)
    c.text((200, 207), "多档扩散预训练     →     6,000 步学习配对恢复和特征预测     →     3,000 步加强局部保真和教师分布监督", 26, INK, bold=True)
    c.text((200, 267), "干净原片用于像素与对比度监督。两版冻结的 ResNet-18 只在训练期提供监督信号。保留随机时间的噪声预测任务。", 22, SUB)
    c.d.rounded_rectangle((44, 345, 1756, 884), 18, fill="white", outline=GRID, width=2)
    c.text((76, 395), "推理", 29, TEAL, bold=True)
    c.text((200, 395), "只输入单张灰度图，正反两次观测共用一个随机场。无方位标签、固定区域或模板库。", 24, SUB)
    card(77, 560, 218, 147, "输入图 x", ["单通道", "128 × 128"], INK, "#f5f8fa")
    card(373, 451, 354, 150, "共享编码器 × 2", ["各看一次正、负噪声", "实际 100 档，网络 180 档"], BLUE, "#eef6fd")
    card(811, 451, 365, 150, "语义参考", ["两次瓶颈特征分别回归", "512 维向量，再取平均"], BLUE, "#eef6fd")
    card(1310, 451, 404, 150, "可选的直接分类", ["线性层输出十类分数", "类别不反馈给解码器"], PURPLE, "#f6f1fc")
    card(373, 684, 354, 151, "同一编码器 × 1", ["原图不额外加噪", "网络 16 档，保留跳连"], TEAL, "#e8f7f2")
    card(811, 684, 365, 151, "同一 U-Net 解码 × 1", ["语义加入各层的时间嵌入", "结合低档瓶颈与空间跳连"], TEAL, "#e8f7f2")
    card(1310, 684, 404, 151, "恢复图", ["对原图逐像素加残差", "改动 ≤ 8/255，再限幅到 [0,1]"], TEAL, "#e8f7f2")
    arrow([(295, 634), (332, 634), (332, 526), (373, 526)], BLUE)
    arrow([(295, 634), (332, 634), (332, 759), (373, 759)], TEAL)
    arrow([(727, 526), (811, 526)], BLUE)
    arrow([(1176, 526), (1310, 526)], PURPLE)
    arrow([(993, 601), (993, 684)], BLUE)
    c.text((1021, 640), "只传特征", 20, BLUE)
    arrow([(727, 759), (811, 759)], TEAL)
    arrow([(1176, 759), (1310, 759)], TEAL)
    c.d.rounded_rectangle((44, 911, 1756, 1167), 18, fill="#eef2f5")
    c.text((76, 961), "验图", 29, AMBER, bold=True)
    c.text((200, 961), "先保存浮点图，再由五个冻结分类器独立读取。不给它们内部向量或类别分数。", 26, bold=True)
    for i, (head, detail) in enumerate((
            ("同一张图", "有几个原本受损的外部模型重新判对，且特征更接近该实例？"),
            ("不同来源", "当每个模型读取自己来源的图像时，效果能否保持？"),
            ("结构保真", "相对同一受扰输入，全图、强区、附近弱区和局部对比等五项是否同时改善？"))):
        c.text((200, 1024+50*i), head, 23, AMBER, bold=True)
        c.text((382, 1024+50*i), detail, 23, SUB)
    save(c, "process")


if __name__ == "__main__":
    draw()
