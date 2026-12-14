# KuDNN适配PyTorch接口说明<a name="ZH-CN_TOPIC_0000002454362105"></a>

## 算子接口<a name="ZH-CN_TOPIC_0000002454364649"></a>

### 接口说明<a name="ZH-CN_TOPIC_0000002420685886"></a>

KuDNN支持的适配后接口如[表1](#table117686416385)所示。

**表1** KuDNN支持的算子及数据类型<a name="table117686416385"></a>

|算子|功能| KuDNN支持数据类型                                                                                                                                                                                                                                          |
|--|--|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|Linear算子|线性变换。| input weight bias output（fp16 fp16 fp16 fp16）<br>input weight bias output（fp16 fp16 fp32 fp32）<br>input weight bias output（int8 int8 int32 int32）<br>input weight bias output（fp16 int8 int32 fp32）<br>input weight bias output（fp32 fp32 fp32 fp32） |
|Softmax算子|概率分布归一化。| fp32                                                                                                                                                                                                                                                 |
|Conv算子|局部特征提取。| fp16、fp32                                                                                                                                                                                                                                            |
|GroupNorm算子|通道分组归一化。| fp16、fp32                                                                                                                                                                                                                                            |
|LayerNorm算子|层分组归一化。| fp16、fp32                                                                                                                                                                                                                                            |
|RMSNorm算子|均方根归一化。| fp16                                                                                                                                                                                                                                                 |
|Embedding算子|将整数索引到固定向量。| fp16                                                                                                                                                                                                                                                 |

**表2** 数据类型

|数据类型|对应torch数据类型|
|--|--|
|fp16|torch.float16|
|fp32|torch.float32|
|int8|torch.int8|
|int32|torch.int32|

### Linear<a name="ZH-CN_TOPIC_0000002420845746"></a>

**接口功能<a name="section471212106432"></a>**

PyTorch的Linear用于创建全连接层，进行线性变换![](figures/zh-cn_formulaimage_0000002420852790.png)。

**函数原型<a name="section895742612433"></a>**

```python
torch.nn.Linear(
    in_features: int,
    out_features: int,
    bias: bool = True,
    device=None,
    dtype=None
)
```

**参数说明<a name="section18861127104319"></a>**

**表1** 参数说明

|参数|类型|必填|说明|
|--|--|--|--|
|in_features|int|是|输入特征维度。|
|out_features|int|是|输出特征维度。|
|bias|bool|否|是否包含偏置（默认值：True）。|
|device|torch.device|否|计算设备（如“cpu”、“cuda”）。|
|dtype|torch.dtype|否|权重数据类型（如torch.float16、torch.float32）。|

### Softmax<a name="ZH-CN_TOPIC_0000002454244757"></a>

**接口功能<a name="section471212106432"></a>**

沿指定维度计算归一化指数概率分布。

**函数原型<a name="section895742612433"></a>**

```python
torch.nn.Softmax(
    dim: Optional[int] = None
)
# 或函数式
torch.nn.functional.softmax(
    input: Tensor,
    dim: int,
    dtype: Optional[torch.dtype] = None
) -> Tensor
```

**参数说明<a name="section18861127104319"></a>**

**表1** 参数说明

|参数|类型|必填|说明|
|--|--|--|--|
|dim|int|是|计算维度（如dim=1表示对每行计算）。|
|input|Tensor|是|输入张量（函数式专用）。|
|dtype|torch.dtype|否|输出数据类型（函数式专用）。|


### Conv<a name="ZH-CN_TOPIC_0000002454364653"></a>

**接口功能<a name="section471212106432"></a>**

Conv2d卷积操作：提取图像/特征图的局部空间特征。

Conv3d对三维体积数据执行卷积操作，提取时空特征。

**函数原型<a name="section895742612433"></a>**

```python
torch.nn.Conv2d(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[str, int, Tuple[int, int]] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    groups: int = 1,
    bias: bool = True,
    padding_mode: str = 'zeros',
    device=None,
    dtype=None
)
torch.nn.Conv3d(
    in_channels: int,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, int, int]],
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[str, int, Tuple[int, int, int]] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    groups: int = 1,
    bias: bool = True,
    padding_mode: str = 'zeros',
    device=None,
    dtype=None
)
```

**参数说明<a name="section18861127104319"></a>**

**表1** Conv2d参数说明

|参数|类型|必填|说明|
|--|--|--|--|
|in_channels|int|是|输入通道数。|
|out_channels|int|是|输出通道数（卷积核数量）。|
|kernel_size|int/tuple|是|卷积核尺寸（如3或 (3,3)）。|
|stride|int/tuple|否|滑动步长（默认值：1）。|
|padding|int/tuple/str|否|边界填充（默认值：0，支持“same”等）。|
|dilation|int/tuple|否|空洞卷积率（默认值：1）。|
|groups|int|否|分组卷积数（默认值：1，in_channels需被整除）。|
|bias|bool|否|是否添加偏置（默认值：True）。|
|padding_mode|str|否|填充模式（"zeros", "reflect", "replicate", "circular"）。|

**表2** Conv3d

|参数|类型|必填|说明|
|--|--|--|--|
|in_channels|int|是|输入体积数据的通道数（如RGB视频为3）。|
|out_channels|int|是|输出通道数（卷积核数量）。|
|kernel_size|int/tuple|是|三维卷积核尺寸（如(3,3,3)或单值5）。|
|stride|int/tuple|否|三维滑动步长（默认值：(1,1,1)）。|
|padding|int/tuple/str|否|三维边界填充（默认值：0，支持"same"）。|
|dilation|int/tuple|否|三维空洞卷积率（默认值：1）。|
|groups|int|否|分组卷积数（默认值：1）。|
|bias|bool|否|是否添加偏置（默认值：True）。|
|padding_mode|str|否|填充模式（"zeros", "reflect", "replicate", "circular"）。|


### GroupNorm<a name="ZH-CN_TOPIC_0000002420685890"></a>

**接口功能<a name="section471212106432"></a>**

沿通道维度分组归一化（独立于batch大小）。

**函数原型<a name="section895742612433"></a>**

```python
torch.nn.GroupNorm(
    num_groups: int,
    num_channels: int,
    eps: float = 1e-5,
    affine: bool = True,
    device=None,
    dtype=None
)
```

**参数说明<a name="section18861127104319"></a>**

**表1** 参数说明

|参数|类型|必填|说明|
|--|--|--|--|
|num_groups|int|是|分组数量（需能整除num_channels）。|
|num_channels|int|是|输入通道总数。|
|eps|float|否|数值稳定性常数（默认值：1e-5）。|
|affine|bool|否|是否学习缩放因子γ和偏移β（默认值：True）。|

### LayerNorm<a name="ZH-CN_TOPIC_0000002420845754"></a>

**接口功能<a name="section471212106432"></a>**

对单个样本的所有特征进行归一化。

**函数原型<a name="section895742612433"></a>**

```python
torch.nn.LayerNorm(
    normalized_shape: Union[int, List[int], torch.Size],
    eps: float = 1e-5,
    elementwise_affine: bool = True,
    device=None,
    dtype=None
)
```

**参数说明<a name="section18861127104319"></a>**

**表1** 参数说明

|参数|类型|必填|说明|
|--|--|--|--|
|normalized_shape|int/list/tuple|是|需归一化的维度（如 [C, H, W]或hidden_size）。|
|eps|float|否|数值稳定性常数（默认值：1e-5）。|
|elementwise_affine|bool|否|是否逐元素学习γ和β（默认值：True）。|

### RMSNorm<a name="ZH-CN_TOPIC_0000002454244761"></a>

**接口功能<a name="section471212106432"></a>**

LayerNorm的轻量变体，仅使用均方根值归一化（无均值中心化）。

**函数原型<a name="section895742612433"></a>**

```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        # 计算均方根值
        rms = x.norm(2, dim=-1, keepdim=True) * (x.size(-1) ** -0.5)
        return x / (rms + self.eps) * self.weight

```

**参数说明<a name="section18861127104319"></a>**

**表1** 参数说明

|参数|类型|必填|说明|
|--|--|--|--|
|dim|int|是|输入特征维度。|
|eps|float|否|数值稳定性常数（默认值：1e-6）。|
|weight|tensor|否|可学习的缩放因子（自动创建）。|


### Embedding<a name="ZH-CN_TOPIC_0000002454364657"></a>

**接口功能<a name="section471212106432"></a>**

将离散索引映射为连续向量（查表操作）。

**函数原型<a name="section895742612433"></a>**

```python
torch.nn.Embedding(
    num_embeddings: int,
    embedding_dim: int,
    padding_idx: Optional[int] = None,
    max_norm: Optional[float] = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
    _weight: Optional[Tensor] = None,
    device=None,
    dtype=None
)
```

**参数说明<a name="section10535132319400"></a>**

**表1** 参数说明

|参数|类型|必填| 说明                                 |
|--|--|--|------------------------------------|
|num_embeddings|int|是| 嵌入字典大小（索引范围[0, num_embeddings-1]）。 |
|embedding_dim|int|是| 嵌入向量维度。                            |
|padding_idx|int|否| 填充索引（该索引对应的向量梯度固定为0）。              |
|max_norm|float|否| 最大范数约束（超过时缩放）。                     |
|norm_type|float|否| 范数计算类型（默认值：2.0，表示L2范数）。            |
|scale_grad_by_freq|bool|否| 是否按频率缩放梯度（默认值：False）。                |
|sparse|bool|否| 是否使用稀疏梯度（默认值：False）。                 |


## 使用示例<a name="ZH-CN_TOPIC_0000002420685894"></a>

使用前配置环境变量KML_BLAS_NOT_USE_HBM=1关闭片上内存。

```
export KML_BLAS_NOT_USE_HBM=1
```

>![](public_sys-resources/icon-caution.gif) **注意：**
>目前使用KuDNN库需要关闭片上内存，原因是KuDNN使用kblas库在启用片上内存时依赖开源库libnuma.so。KuDNN启用ASan扫描显示该开源库存在内存泄漏问题。（[issue地址](https://github.com/numactl/numactl/issues/247)）
>
>![](figures/mmleak.png)

### Linear<a name="ZH-CN_TOPIC_0000002420845758"></a>

**场景说明<a name="section18861127104319"></a>**

对输入tensor进行线性变换，目前KuDNN支持torch.int8、torch.float16和torch.float32数据类型，其他数据类型会走开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn
#使能KuDNN
torch._C._set_kdnn_enabled(True)

# linear示例，
# 输入数据: (batch, in_features)，默认数据类型torch.float32
input_tensor = torch.randn(128, 20)

# 构造linear层
linear = nn.Linear(20, 30, bias=True) # in_features为20， out_features为30

#前向计算
output_tensor = linear(input_tensor) # output_tensor shape 为 [128,30]

# 打印输出的形状和数值
print("linear输出形状", output_tensor.shape)
print(output_tensor)
```

### Softmax<a name="ZH-CN_TOPIC_0000002454244765"></a>

**场景说明<a name="section471212106432"></a>**

多分类任务中沿指定维度计算归一化指数概率分布，目前KuDNN支持torch.float32数据类型，其他数据类型会使用开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn

#使能KuDNN
torch._C._set_kdnn_enabled(True)

# 构造Softmax层对列进行归一化
m = nn.Softmax(dim=1)
logits = torch.randn(4, 5)  # 4个样本，5分类
probs = m(logits)

# 每行概率和为1
print(probs)
```

### Conv<a name="ZH-CN_TOPIC_0000002454364661"></a>

**场景说明<a name="section471212106432"></a>**

Conv2d：常用于边缘检测、特征提取。

Conv3d：常用于时空特征提取。

目前KuDNN支持torch.float16和torch.float32数据类型，其他数据类型会使用开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn

#使能KuDNN
torch._C._set_kdnn_enabled(True)

# Conv2d示例
conv2d = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1)
x = torch.randn(8, 3, 32, 32)  # [batch, channel, H, W] # 默认为fp32类型
y = conv2d(x)  # 输出 [8, 16, 30, 30]
print("Conv2d输出形状", y.shape)
print(y)

# Conv3d示例
conv3d = nn.Conv3d(1, 8, kernel_size=(3,3,3))
x = torch.randn(4, 1, 10, 64, 64)  # [batch, channel, depth, H, W] # 默认为fp32类型
y = conv3d(x)  # 输出 [4, 8, 8, 62, 62]

print("Conv3d输出形状", y.shape)
print(y)
```

### GroupNorm<a name="ZH-CN_TOPIC_0000002420685898"></a>

**场景说明<a name="section471212106432"></a>**

使用均方差对tensor做归一化，目前KuDNN支持torch.float16和torch.float32数据类型，其他数据类型会走开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn

#使能KuDNN
torch._C._set_kdnn_enabled(True)

# 输入数据: (batch_size, channels, height, width)
input = torch.randn(2, 6, 32, 32)  # 2张图片，6个通道，32x32分辨率 默认为fp32数据类型

# 定义 GroupNorm (分3组，每组2个通道)
group_norm = nn.GroupNorm(num_groups=3, num_channels=6)  # 6个通道分成3组 默认为fp32数据类型

# 前向计算
output = group_norm(input)

# 验证: 每组内归一化
print("GroupNorm 输出形状:", output.shape)  # 保持原形状
```

### LayerNorm<a name="ZH-CN_TOPIC_0000002420845762"></a>

**场景说明<a name="section471212106432"></a>**

使用均方差对tensor做归一化，目前KuDNN支持torch.float16和torch.float32数据类型，其他数据类型会走开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn

#使能KuDNN
torch._C._set_kdnn_enabled(True)

# 输入数据: (batch_size, seq_len, hidden_dim)
input = torch.randn(2, 5, 10)  # 2个样本，5个时间步，特征维度10 默认为fp32数据类型

# 定义 LayerNorm (对最后一维 hidden_dim=10 归一化)
layer_norm = nn.LayerNorm(10)  # 或者 normalized_shape=[5,10] 对最后两维归一化 默认为fp32数据类型

# 前向计算
output = layer_norm(input)

# 验证: 归一化后最后一维的均值接近0，方差接近1
print("LayerNorm 输出均值:", output.mean(dim=-1))  # 应接近0
print("LayerNorm 输出方差:", output.var(dim=-1, unbiased=False))  # 应接近1
```

### RMSNorm<a name="ZH-CN_TOPIC_0000002454244769"></a>

**场景说明<a name="section471212106432"></a>**

使用均方根对tensor做归一化，目前KuDNN支持torch.float16类型，其他数据类型会走开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn

# 启用KuDNN
torch._C._set_kdnn_enabled(True)

# 输入数据: (batch_size, seq_len, hidden_dim)
input = torch.randn(2, 5, 10, dtype=torch.float16)

# 构造RMSNorm层
# 对最后一维归一化指定eps为1e-5并指定数据类型为fp16
rms_norm = nn.RMSNorm(10, eps = 1e-5, dtype = torch.float16)
output = rms_norm(input)

# 验证: 输出的均方根接近缩放值
print("RMSNorm 输出形状:", output.shape)  # 同输入
print("RMSNorm 最后一维RMS:", torch.sqrt(torch.mean(output.pow(2), dim=-1)))  # 接近scale值
```

### Embedding<a name="ZH-CN_TOPIC_0000002454364665"></a>

**场景说明<a name="section471212106432"></a>**

将离散ID映射为稠密向量，目前KuDNN支持torch.float16数据类型，其他数据类型会走开源分支。

**示例代码<a name="section1613018395361"></a>**

```python
import torch
import torch.nn as nn

# 启用KuDNN
torch._C._set_kdnn_enabled(True)

# 构造Embedding层
embed = nn.Embedding(num_embeddings=1000, embedding_dim=128, dtype=torch.float16)

# 输入数据2x2的token索引
input_ids = torch.LongTensor([[1, 2], [3, 4]])
embeddings = embed(input_ids)  # 输出 [2, 2, 128]

print(embeddings)
```
