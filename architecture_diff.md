# DEA-Net 与 CR驱动特征级先验增强网络架构差异

本文档以结构图形式对比原始DEA-Net（推断版本）与新增CR驱动特征级先验增强网络（训练版本）的架构差异。

## 总体架构对比

下图展示了两种网络架构的并行对比，突出显示了新增的CR驱动先验增强模块及其连接方式：

```mermaid
graph TD
    %% 原始DEA-Net（左侧）
    subgraph Original_DEA_Net[原始DEA-Net (推断版本)]
        A1[输入图像<br/>3×H×W] --> Down1
        subgraph Down1[下采样模块 Level1]
            D1[down1: Conv 3→32, k3,s1] --> DEB1_1[DEBlock×4]
        end
        Down1 --> Down2
        subgraph Down2[下采样模块 Level2]
            D2[down2: Conv 32→64, k3,s2] --> FE2[fe_level_2: Conv 64→64] --> DEB2_1[DEBlock×4]
        end
        Down2 --> Down3
        subgraph Down3[下采样模块 Level3]
            D3[down3: Conv 64→128, k3,s2] --> FE3[fe_level_3: Conv 128→128] --> DEAB3[DEABlock×8]
        end
        Down3 --> Mix1
        Mix1[CGAFusion<br/>mix1: 128ch] --> Up1
        subgraph Up1[上采样模块 Level2]
            U1[up1: Deconv 128→64, k3,s2] --> DEB2_2[DEBlock×4]
        end
        Up1 --> Mix2
        Mix2[CGAFusion<br/>mix2: 64ch] --> Up2
        subgraph Up2[上采样模块 Level1]
            U2[up2: Deconv 64→32, k3,s2] --> DEB1_2[DEBlock×4]
        end
        Up2 --> OutConv[up3: Conv 32→3, k3,s1]
        OutConv --> Output1[去雾图像]
    end

    %% CR增强DEA-Net（右侧）
    subgraph CR_Enhanced_DEA_Net[CR驱动特征级先验增强网络 (训练版本)]
        B1[输入图像<br/>3×H×W] --> Down1_CR
        subgraph Down1_CR[下采样模块 Level1]
            D1_CR[down1: Conv 3→32, k3,s1] --> DEB1_1_CR[DEBlockTrain×4]
        end
        Down1_CR --> Down2_CR
        subgraph Down2_CR[下采样模块 Level2]
            D2_CR[down2: Conv 32→64, k3,s2] --> FE2_CR[fe_level_2: Conv 64→64] --> DEB2_1_CR[DEBlockTrain×4]
        end
        Down2_CR --> Down3_CR
        subgraph Down3_CR[下采样模块 Level3]
            D3_CR[down3: Conv 64→128, k3,s2] --> FE3_CR[fe_level_3: Conv 128→128] --> DEAB3_CR[DEABlockTrain×8]
        end
        Down3_CR --> Mix1_CR
        Mix1_CR[CGAFusion<br/>mix1: 128ch] --> Up1_CR
        Mix1_CR --> ProjCR[proj_cr: Conv 1×1<br/>128→3]
        ProjCR --> UpsampleCR[双线性上采样<br/>至输入尺寸]
        UpsampleCR --> FeatureImage[特征图像<br/>(用于CR损失)]
        
        subgraph Up1_CR[上采样模块 Level2]
            U1_CR[up1: Deconv 128→64, k3,s2] --> DEB2_2_CR[DEBlockTrain×4]
        end
        Up1_CR --> Mix2_CR
        Mix2_CR[CGAFusion<br/>mix2: 64ch] --> Up2_CR
        subgraph Up2_CR[上采样模块 Level1]
            U2_CR[up2: Deconv 64→32, k3,s2] --> DEB1_2_CR[DEBlockTrain×4]
        end
        Up2_CR --> OutConv_CR[up3: Conv 32→3, k3,s1]
        OutConv_CR --> Output2[去雾图像]
    end

    %% 关键差异标注
    classDef crModule fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef diff fill:#ffecb3,stroke:#ff9800,stroke-width:2px
    class ProjCR,UpsampleCR,FeatureImage crModule
    class DEB1_1_CR,DEB2_1_CR,DEAB3_CR,DEB2_2_CR,DEB1_2_CR diff

    %% 特征流向对比
    linkStyle 18 stroke:#d32f2f,stroke-width:2px,stroke-dasharray:5 5
    linkStyle 19 stroke:#388e3c,stroke-width:2px
    linkStyle 20 stroke:#388e3c,stroke-width:2px
```

## 模块功能说明

### 公共模块（两者共有）
| 模块名称 | 功能说明 | 参数规格 |
|---------|---------|---------|
| `down1` | 第一层下采样卷积，提取浅层特征 | Conv: 3→32, k3, s1, p1 |
| `down2` | 第二层下采样卷积，降低分辨率 | Conv: 32→64, k3, s2, p1 + ReLU |
| `down3` | 第三层下采样卷积，进一步降低分辨率 | Conv: 64→128, k3, s2, p1 + ReLU |
| `fe_level_2` | Level2特征增强卷积 | Conv: 64→64, k3, s1, p1 |
| `fe_level_3` | Level3特征增强卷积 | Conv: 128→128, k3, s1, p1 |
| `DEBlock` (推断) / `DEBlockTrain` (训练) | 细节增强块，包含两个卷积层和残差连接 | 两个Conv: dim→dim, k3, s1, p1 + 残差 |
| `DEABlock` (推断) / `DEABlockTrain` (训练) | 细节增强注意力块，在DEBlock基础上增加空间、通道、像素注意力 | 同DEBlock + CGA注意力机制 |
| `CGAFusion` (mix1, mix2) | 内容引导注意力融合模块，融合不同层级特征 | 包含SA、CA、PA注意力 + 加权融合 |
| `up1` | 第一层上采样转置卷积 | Deconv: 128→64, k3, s2, p1, op1 + ReLU |
| `up2` | 第二层上采样转置卷积 | Deconv: 64→32, k3, s2, p1, op1 + ReLU |
| `up3` | 输出卷积层，生成最终去雾图像 | Conv: 32→3, k3, s1, p1 |

### 训练版本特有模块
| 模块名称 | 功能说明 | 参数规格 | 连接方式 |
|---------|---------|---------|---------|
| `DEConv` (在DEBlockTrain/DEABlockTrain内部) | 细节增强卷积，由CD、HD、VD、AD和普通卷积组合而成，训练后可重参数化为普通卷积 | 五个子卷积组合，总参数量与普通卷积相同 | 替换DEBlock中的第一个卷积 |
| `proj_cr` | CR驱动特征级先验增强模块，将深层特征投影到RGB空间 | Conv 1×1: 128→3, s1, p0 | 连接在Level3融合特征`x_level3_mix`之后 |
| 双线性上采样 | 将特征图像上采样至输入尺寸 | 插值操作，无参数 | 连接在`proj_cr`之后 |

## 关键参数变化

| 项目 | 原始DEA-Net (推断) | CR增强DEA-Net (训练) | 变化说明 |
|------|-------------------|---------------------|---------|
| 卷积类型 | 普通卷积 (`default_conv`) | 细节增强卷积 (`DEConv`) | `DEConv`可重参数化为普通卷积，训练时增加先验信息 |
| 额外参数 | 无 | `proj_cr`层: 128×3×1×1 + 3 bias | 新增384权重 + 3偏置参数 |
| 输出数量 | 1个（去雾图像） | 2个（去雾图像 + 特征图像） | 特征图像用于CR损失计算 |
| 损失函数 | L1损失 | L1损失 + CR对比正则化损失 | CR损失鼓励特征图像接近清晰图像，远离雾霾图像 |

## 特征流向对比

### 原始DEA-Net特征流向
```
输入 → down1 → DEBlock×4 (Level1) → down2 → fe_level_2 → DEBlock×4 (Level2) → down3 → fe_level_3 → DEABlock×8 (Level3) → mix1 (CGAFusion) → up1 → DEBlock×4 (Level2) → mix2 (CGAFusion) → up2 → DEBlock×4 (Level1) → up3 → 去雾图像
```

### CR增强DEA-Net特征流向
```
主分支（与原始相同）：
输入 → down1 → DEBlockTrain×4 (Level1) → down2 → fe_level_2 → DEBlockTrain×4 (Level2) → down3 → fe_level_3 → DEABlockTrain×8 (Level3) → mix1 (CGAFusion) → up1 → DEBlockTrain×4 (Level2) → mix2 (CGAFusion) → up2 → DEBlockTrain×4 (Level1) → up3 → 去雾图像

CR分支（新增）：
mix1输出 (x_level3_mix) → proj_cr (1×1卷积) → 双线性上采样 → 特征图像
```

## 输入处理流程差异

| 处理阶段 | 原始DEA-Net | CR增强DEA-Net |
|---------|------------|--------------|
| 输入 | 单张雾霾图像 | 单张雾霾图像（同时需要清晰图像用于CR损失计算） |
| 前向传播 | 单一输出流 | 双输出流：主输出（去雾图像） + 侧输出（特征图像） |
| 训练监督 | 仅L1损失（去雾图像 vs 清晰图像） | L1损失 + CR损失（特征图像 vs 清晰图像 vs 雾霾图像） |
| 推断阶段 | 直接生成去雾图像 | 仅使用主分支生成去雾图像（CR分支在训练后丢弃） |

## 核心差异总结

1. **架构扩展**：CR增强网络在Level3融合特征后添加了一个轻量级投影分支，生成用于对比学习的特征图像。
2. **训练机制**：引入CR（对比正则化）损失，利用VGG特征空间的对比学习增强特征表示能力。
3. **卷积优化**：训练时使用细节增强卷积（DEConv）集成先验信息，推断时重参数化为普通卷积，不增加计算负担。
4. **多任务学习**：同时优化去雾任务（L1损失）和特征级对比任务（CR损失），提升模型泛化能力。

该增强设计在几乎不增加推断计算成本的前提下，通过特征级先验增强显著提升了去雾性能。