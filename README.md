# RWRT_ns

**随时间变化的水平非均匀正压基流中的 Rossby 波射线追踪**

**Rossby-wave ray tracing in a time-varying, horizontally non-uniform barotropic flow**

[中文版](#zh) | [English version](#en)

---

<a id="zh"></a>
# 中文版

RWRT_ns 是一个 Python 科研程序，用于在水平非均匀、且**随时间变化**的正压基流中追踪 Rossby 波射线。给定波源位置和初始纬向波数后，程序积分射线方程，得到每条射线的经度、纬度、局地波数、WKB 振幅因子、群速度、累计位相变化和圆频率，并写入 NetCDF4 文件。非定常水平行星波的理论与气候学特征、以及本程序所用的非定常波波射线框架，参见 Liu and Li (2025)。

![理想时变算例的射线路径与频率演化](docs/figures/ideal_time_varying_rays.png)

*周期调制的刚体纬向流中 12 天射线积分。(a) 射线路径，经度为连续坐标、未折回；(b) 在时变基流中，频率沿射线不再守恒。该算例由 [`examples/ideal_time_varying.py`](examples/ideal_time_varying.py) 完整复现。*

## 文档

| 文档 | PDF | Word |
| --- | --- | --- |
| 程序说明书（中文） | [PDF](docs/RWRT_ns_Program_Manual_ZH_20261226.pdf) | [DOCX](docs/RWRT_ns_Program_Manual_ZH.docx) |
| Program manual (English) | [PDF](docs/RWRT_ns_Program_Manual_EN_20261226.pdf) | [DOCX](docs/RWRT_ns_Program_Manual_EN.docx) |

两份说明书均包含原理推导、位相变化诊断、数据格式、参数与输出参考、Li–Yang WRF 衔接、数值实现说明、完整算例、参考文献及 LLM 使用声明。

## 环境要求

- Python 3.10 或更新版本（已用 Python 3.12.9 检查）
- `numpy`、`scipy`、`netCDF4` 和 `numba`
- `matplotlib` 仅用于随附算例的插图

本次检查使用的版本为 NumPy 2.3.1、SciPy 1.15.2、netCDF4 1.7.2 和 Numba 0.64.0。计算数组使用 `float64` 编译，`cal_dtype='float64'` 是目前唯一支持的选择。

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
# 仅复现算例插图时需要：
pip install -r requirements-example.txt
```

Numba 核函数在首次使用时编译，因此第一次运行还会花数秒到数十秒进行编译。

## 快速开始

### 可复现的理想算例

在仓库根目录运行：

```bash
python examples/ideal_time_varying.py
```

脚本会写出一个合成背景场，积分 16 条射线共 12 天，并在 `examples/output/` 下生成双面板插图。背景为刚体纬向流，其角速度按 15 天周期变化。该算例完全由脚本生成，不需要任何外部数据。

### 使用自己的背景场

编辑 [`main_RWRT.py`](main_RWRT.py) 末尾的 `parameters` 字典，然后运行：

```bash
python main_RWRT.py
```

默认路径为脚本旁的 `data/velocity_field.nc`（输入）和 `data/wr_n.nc`（输出）。也可以直接导入并调用 `RWRT_ns`：

```python
import numpy as np
from constants import day, hour
from main_RWRT import RWRT_ns

wr = RWRT_ns(
    zwn=np.array([3.0, 4.0]),
    lon_list=np.arange(0.0, 2.5 + 1e-4, 2.5),
    lat_list=np.arange(0.0, 40.0 + 1e-4, 10.0),
    freq=2.0 * np.pi / (14.0 * day),
    dt=6.0 * hour,
    tstart=6.0 * hour,
    tstart_YYYYmmddHHMM="202603300300",
    tstep=1.0 * hour,
    ttotal=12.0 * day,
    xcyclic=True,
    read_dtype="float32",
    cal_dtype="float64",
    inputuv="data/velocity_field.nc",
    wrfile="data/wr_n.nc",
)
```

返回的 `WR` 对象可用于访问内存中的数组（`rlon`、`rlat`、`rphase`、`rfreq` 等）。

## 波射线方程

采用 Zhao et al. (2026) 的 Rossby 波射线—位相追踪记号。设 $\lambda$、 $\phi$ 为
经度、纬度，$a$ 为地球半径，$q$ 为基流绝对涡度；$U=u/\cos\phi$、$V=v/\cos\phi$
为墨卡托基流分量，$u_M=U$、$v_M=V$。下标表示对时间或空间坐标的偏导。
墨卡托波数 $k,l$ 与圆频率 $\omega$ 的 Rossby 波频散关系及群速度为

$$
\omega=Uk+Vl+\frac{q_xl-q_yk}{k^2+l^2},
$$

$$
u_g=\frac{\partial \omega}{\partial k}=U+\frac{(k^2-l^2)q_y-2klq_x}{(k^2+l^2)^2},
$$
$$
v_g=\frac{\partial \omega}{\partial l}=V+\frac{(k^2-l^2)q_x+2klq_y}{(k^2+l^2)^2}.
$$

由运动学方程为


$$
\frac{\mathrm{d}_g k}{\mathrm{d} t}=-kU_x-lV_x+\frac{q_{yx}k-q_{xx}l}{k^2+l^2},
$$
$$
\frac{\mathrm{d}_g l}{\mathrm{d} t}=-kU_y-lV_y+\frac{q_{yy}k-q_{xy}l}{k^2+l^2},
$$

$$
\frac{\mathrm{d}_g \omega}{\mathrm{d} t}=kU_t+lV_t+\frac{q_{xt}l-q_{yt}k}{k^2+l^2}.
$$

其中点号表示沿射线的时间导数，$u_g,v_g$ 是墨卡托平面上的群速度。程序采用
无量纲波数 $K=ka$、$L=la$ 及经 $a$ 缩放的背景导数字段计算上述方程。

累计位相变化 $\Theta$ 与射线状态一起积分：

$$
\frac{\mathrm{d}_g \Theta}{\mathrm{d} t}=2\left(ku_M+lv_M\right)-2\omega
$$

每个有效初始根取 $\Theta(t_0)=0$；$\Theta$ 以弧度存储且不折回 $2\pi$，不反馈
到轨迹、波数、群速度或频率。这里 $\omega$ 是当前演化的圆频率 `rfreq`，不是固定
的初始频率。

## 输入数据

输入是一个 NetCDF 文件（路径由 `inputuv` 给出），包含时间维以及定义在规则经纬度网格上的纬向风和经向风：

| 角色 | 可接受的变量名 | 形状 |
| --- | --- | --- |
| 纬向风 | `u`, `uwnd`, `u-wind`, `U` | `(time, lat, lon)` |
| 经向风 | `v`, `vwnd`, `v-wind`, `V` | `(time, lat, lon)` |
| 经度（可选） | `lon`, `longitude`, `Lon`, `Longitude` | `(lon,)` |
| 纬度（可选） | `lat`, `latitude`, `Lat`, `Latitude` | `(lat,)` |

风场单位为 m/s。坐标单位为度，可以递增或递减；读入后坐标转换为弧度，并与对应数据轴一起整理为递增顺序。若缺少坐标变量，则使用默认的规则全球网格。

重要约定：

- **只能使用等间距网格。** 插值假定网格等间距；高斯网格或曲线网格必须先插值到规则网格。坐标非单调或非等间距时会报错。
- **时间由 `dt` 定义，而不是由文件中的 `time` 变量定义。** 程序按风场的时间维长度构造 `t = arange(nt) * dt`。输入文件中的任何 `time` 变量都会被忽略；`dt` 必须等于记录的实际间隔。
- **经度周期。** `xcyclic=True` 时，经度必须均匀覆盖一整圈：`nlon * delta_lon = 360°`。如果包含重复的 360° 端点，程序会给出警告并去掉最后一点。区域网格使用 `xcyclic=False`；射线离开经度范围后终止。
- **时间覆盖。** 时间差分的模板需要 `tstart >= dt`；最后一个 RK4 阶段需要 `tstart + ttotal <= (nt - 1) * dt`。不满足时程序会抛出 `ValueError`。
- **波源纬度**必须满足 `|lat_list| <= 89°`。波源经度会归一化到 `[0, 360)`。极点附近内部会做掩码处理（`|cos(lat)| <= 0.0175`）。
- `ttotal / tstep` 应为整数。输出的时间层数为 `nt_out = int(ttotal / tstep) + 1`。

## 参数

| 参数 | 单位 | 含义 |
| --- | --- | --- |
| `zwn` | 1 | 初始无量纲纬向波数 `k a`，其中 `a` 为地球半径 |
| `lon_list` | 度 | 波源经度 |
| `lat_list` | 度 | 波源纬度 |
| `freq` | rad/s | 初始圆频率，`2*pi/T` |
| `dt` | s | 背景记录的时间间隔，必须与数据一致 |
| `tstart` | s | 从第一条背景记录起算的积分起始时刻 |
| `tstart_YYYYmmddHHMM` | 文本 | 起始时刻标记，仅写入输出属性 |
| `tstep` | s | 固定 RK4 积分步长 |
| `ttotal` | s | 请求的总积分时长 |
| `xcyclic` | bool | 经度周期（`True`）或区域（`False`） |
| `read_dtype` | 文本 | 读取 `u`、`v` 时的存储类型（推荐 `float32`） |
| `cal_dtype` | 文本 | 计算精度；当前只支持 `float64` |
| `inputuv` | 路径 | 输入背景 NetCDF 文件 |
| `wrfile` | 路径 | 输出射线 NetCDF 文件 |

`RWRT_ns` 返回填充后的 `WR` 对象。底层 `WR` 类还接受 `cut_off` 参数（默认每 3600 s 0.1 rad，随 `tstep` 线性缩放），用于设置单步大圆位移保护阈值。

## 输出

输出为 NetCDF4 文件。射线诊断量的维度为

```text
(time, root, source, zwn)
```

`root` 长度为 3（每个波源和每个初始纬向波数最多三个实经向波数根）。`source` 以纬度为外层、经度为内层排列；该顺序也记录在 `source_index`、`source_lon` 和 `source_lat` 中。`zwn` 是初始纬向波数轴。

| 变量 | 形状 | 单位 | 说明 |
| --- | --- | --- | --- |
| `rlon`, `rlat` | 四维 | 度 | 射线经度和纬度 |
| `rzwn`, `rmwn` | 四维 | 1 | 局地无量纲波数 `k a`、`l a` |
| `ramp` | 四维 | 1 | WKB 振幅因子，初始值为 1 |
| `rug`, `rvg` | 四维 | m/s | 墨卡托坐标下的群速度分量（`dx/dt`、`dy/dt`） |
| `rphase` | 四维 | rad | 累计位相变化 Θ（不折回）；每个有效初始根从 0 开始 |
| `rfreq` | 四维 | rad/s | 沿射线的圆频率 |
| `rpreiod` | 四维 | 天 | 带符号的周期 `2*pi/rfreq/86400` |
| `tstart`, `tstep` | 标量 | s | 积分起始时刻与步长 |
| `zwn` | `(zwn,)` | 1 | 初始纬向波数 |
| `source_index` | `(source,)` | 1 | 波源索引 |
| `source_lon`, `source_lat` | `(source,)` | 度 | 波源位置 |
| `time_index` | `(time,)` | 1 | 存储时间层索引 |
| `time` | `(time,)` | s | `tstart + time_index * tstep` |

使用说明：

- **`rlon` 是连续坐标，未折回到 [0, 360)。** 它可以超过 360°，算例中达到约 920°。可直接用作展开坐标；若地图要求 `[0, 360)`，应先折回并在跳变处断开连线。
- **`rug` 和 `rvg` 是墨卡托平面中的群速度分量**，不是球面上通常的向东/向北地面传播速度。它们分别等于 `a*d(lambda)/dt` 和 `a*d(phi)/dt/cos(phi)`。
- **`ramp` 是 WKB 振幅因子**，不是波能或方差。
- **`rphase` 是累计位相变化 Θ**，单位为弧度，初值为 0，不折回到 `[0, 2π)`；它由射线方程与频率一起积分，详见下文“累计位相变化”。
- **`rpreiod` 保留了历史拼写错误。** 它是带符号的周期；当 `rfreq` 变号或趋近零时，它可能为负或无定义。
- **NaN 表示不可用。** 未使用的根槽位、缺失的实根或已终止的射线为 NaN（未启动的根槽位在初始时次的 `rphase` 即已设为 NaN）。终止原因包括：越过纬度/球面边界、在区域模式下离开经度范围、落到可用时间覆盖之外、`|l a| >= 100`，或超过单步大圆位移保护阈值。射线一旦终止，之后所有时间层都保持 NaN。

最简单的读取方式：

```python
import numpy as np
from netCDF4 import Dataset

with Dataset("data/wr_n.nc") as ds:
    lon = ds["rlon"][:]       # 连续经度，单位：度，可超过 360
    lat = ds["rlat"][:]
    phase = ds["rphase"][:]   # 累计位相变化，rad
    freq = ds["rfreq"][:]     # rad/s
    period = ds["rpreiod"][:] # 天
    source_lon = ds["source_lon"][:]
```

所有有限射线可直接用连续经度绘制。若地图需要使用 `[0, 360)`，请先折回坐标，并在跨越 0°/360° 的跳变处断开线段。

## 累计位相变化

累计位相变化 Θ 是射线状态的一个预报量，与位置、波数、振幅和频率一起用 RK4 积分。程序采用的约定为

```text
dTheta/dt = 2*k*u_M + 2*l*v_M - 2*omega
          = 2*(K*u_M + L*v_M)/a - 2*omega
```

其中大写 `K = k a`、`L = l a` 是无量纲波数（分别对应 `rzwn`、`rmwn`），`a` 是地球半径，`omega`（即当前时次的 `rfreq`，不是固定的初始频率）是圆频率，`u_M = u / cos(phi)`、`v_M = v / cos(phi)` 是背景场的墨卡托风速分量。所有有效初始根的 Θ 初值为 0；未启动的根槽位和终止后的射线为 NaN。`rphase` 以弧度存储且不折回，比较时可直接取差，或按 `2*pi` 取模。该量是沿射线的累计位相变化诊断，不改变位置、波数、群速度或频率的演化。

## 与 Li–Yang WRF 的衔接

本工作的定常背景场前身与代码组织参考了 [yinan-codes/Rossby-wave-ray-tracing](https://github.com/yinan-codes/Rossby-wave-ray-tracing)。本程序保留了该体系的 NetCDF 变量约定，并将它扩展到随时间的基流。

输出中的 `rlon`、`rlat`、`rzwn`、`rmwn` 仍为四维数组 `(time, root, source, zwn)`，前两者单位为度，后两者为无量纲波数；变量名、单位和布局与 [Li–Yang WRF for Rossby Wave Ray Flux](https://github.com/yinan-codes/Li-Yang-WRF-for-Rossby-Wave-Ray-Flux) 的 `Fun1_threshold.load_wave_ray_data` 及下游函数兼容。因此，本程序的 `wrfile` 可以直接作为 `WRF_universal.py` 中 `path1` 指向的射线输入文件，无需重命名变量或 reshape。额外的 `rphase`、`rfreq`、`ramp` 等变量会被对应的 WRF 函数忽略。本仓库算例的输出已实际通过 `load_wave_ray_data`、`threshold`、`region_threshold` 和 `WRF_calu` 的调用检查。

使用时请注意：

- WRF 示例脚本的 `wn_min`、`wn_max` 按 `zwn` 轴的位置下标循环。若采用其默认的 1–7 波配置，请在本程序中传入 `zwn = np.arange(1.0, 8.0)`，或按自己的 `zwn` 顺序相应修改 WRF 的下标范围。
- WRF 诊断网格的经度窗为 −360° 至 720°。`rlon` 是连续、未折回的坐标，因此使用完整的 WRF 流程时，应确保所关注射线位于该经度窗内，或相应缩短积分、调整波源和 WRF 的 `target_region`。

## 本版数值说明与修正

控制方程、符号约定和推导见中英文说明书。简言之，程序使用墨卡托坐标下的 Rossby 波频散关系、由它导出的射线方程以及 WKB 振幅方程。三维背景场采用三线性插值；一、二阶导数用中心有限差分；九分量射线状态用经典 RK4 推进。

本仓库版本对原本地实现做了以下修正，因此时变基流的结果可能与修改前不同：

- **累计位相诊断。** 射线状态新增累计位相变化 `rphase`，每个有效初始根取 0 并按 `dTheta/dt = 2*(K*u_M + L*v_M)/a - 2*omega` 与其余状态一起积分。该量不反馈到路径、波数、群速度或振幅。
- **RK4 阶段时刻。** 四个阶段现在分别取 `t`、`t + dt/2`、`t + dt/2` 和 `t + dt`；此前四个阶段都使用 `t`。新时次的群速度也在新时刻重新计算。
- **频率方程。** 显式时间导数项现与频散关系一致：`d(omega)/dt` 中含 `(q_xt * l - q_yt * k) / K^2`。此前两项涡度贡献对应的波数写反了。
- **状态完整性。** RK4 和插值辅助函数不再通过原地波数掩码或纬度掩码改写阶段输入状态。
- **周期经度。** 插值和差分现在按完整 360° 周期回绕，包括 0°/360° 接缝附近。非周期经度域外的点返回 NaN，不再静默使用边界值。
- **时间范围检查。** `check_time_broad` 改为检查最后一条有效记录 `(nt - 1) * dt`，也就是最后一个 RK4 阶段实际需要的时刻。
- **输出元数据。** 新增 `source_lon`、`source_lat` 和 `time`，并补充了变量 `long_name` 与单位。历史变量名 `rpreiod` 为兼容性保留。
- **代码规范。** 注释和 docstring 已统一为英文；导入、格式、错误信息和公开 docstring 已整理。`cal_dtype` 现在在创建 `WR` 对象时即进行校验。

在随附的刚体流算例中，修正后 12 天的 `rfreq` 与解析频散关系的最大绝对差约为 `3.5e-8 rad/s`，输出群速度与解析值的最大差约为 `0.084 m/s`。位相右端项在起始时刻与规定公式的最大差约为 `2.4e-12 rad/s`；16 条有效射线的位相初值均为 0，12 天后 K = 3 射线的累计位相约为 `0–58.7 rad`。这些检查使用完全可复现的算例脚本，独立于与旧代码的回归比较。

## 已知限制

- 模式为正压、无辐散，并围绕给定水平基流线性化。不包含非绝热加热、地形、斜压转换、波破碎或波–平均流反馈。
- WKB 要求背景场相对波长缓慢变化。在转向点、临界层或背景快速变化区附近，射线近似失去精度。
- 背景场必须提供在等间距经纬度网格上，且时间间隔均匀。程序不检查文件中的时间坐标变量。
- 振幅因子遵循本程序的 WKB 振幅方程，初始值为 1；它不是归一化波能，也不应被解释为绝对扰动振幅的预报。
- `rphase` 是按上述约定积分的不折回累计位相变化，零位相是每个有效根的约定初值。比较绝对位相时应考虑常数相位差的任意性和 2π 的周期性；它不改变轨迹诊断。
- 输出为诊断数据；仓库中除示例外不包含其他验证图。

## 仓库结构

```text
main_RWRT.py             入口与示例参数字典
wr.py                    射线状态（含累计位相）、RK4 积分、诊断量和 NetCDF 输出
bs.py                    背景读取、绝对涡度、导数字段和初始波数根
interpolation.py         三线性插值与有限差分导数
constants.py             物理、数值和时间常数
examples/                可复现的理想时变算例
docs/                    中英文说明书（PDF、DOCX）和插图
requirements.txt         核心依赖
requirements-example.txt 核心依赖加 matplotlib
```

## 参考文献

本程序的公式与实现基于水平非均匀基流中的 Rossby 波射线追踪文献：

- Hoskins, B. J., and D. J. Karoly, 1981: The steady linear response of a spherical atmosphere to thermal and orographic forcing. *J. Atmos. Sci.*, **38**, 1179–1196, https://doi.org/10.1175/1520-0469(1981)038%3C1179:TSLROA%3E2.0.CO;2.
- Hoskins, B. J., and T. Ambrizzi, 1993: Rossby wave propagation on a realistic longitudinally varying flow. *J. Atmos. Sci.*, **50**, 1661–1671, https://doi.org/10.1175/1520-0469(1993)050%3C1661:rwpoar%3E2.0.co;2.
- Karoly, D. J., 1983: Rossby wave propagation in a barotropic atmosphere. *Dyn. Atmos. Oceans*, **7**, 111–125, https://doi.org/10.1016/0377-0265(83)90013-1.
- Li, Y. J., and J. P. Li, 2012: Propagation of planetary waves in the horizontal non-uniform basic flow (in Chinese). *Chin. J. Geophys.*, **55**, 361–371, https://doi.org/10.6038/j.issn.0001-5733.2012.02.001.
- Li, Y. J., J. P. Li, F.-F. Jin, and S. Zhao, 2015: Interhemispheric propagation of stationary Rossby waves in a horizontally nonuniform background flow. *J. Atmos. Sci.*, **72**, 3233–3256, https://doi.org/10.1175/JAS-D-14-0239.1.
- Li, Y. J., J. Feng, J. P. Li, and A. Hu, 2019: Equatorial windows and barriers for stationary Rossby wave propagation. *J. Climate*, **32**, 6117–6135, https://doi.org/10.1175/JCLI-D-18-0722.1.
- Liu, Y. F., and J. P. Li, 2025: The theory and climatological characteristics of nonstationary horizontally planetary waves. *Climate Dyn.*, **63**, 402, https://doi.org/10.1007/s00382-025-07860-z.
- Yang, G. Y., and B. J. Hoskins, 1996: Propagation of Rossby waves of nonzero frequency. *J. Atmos. Sci.*, **53**, 2365–2378, https://doi.org/10.1175/1520-0469(1996)053%3C2365:PORWON%3E2.0.CO;2.
- Yang, Y. N., and J. P. Li, 2025: Novel monsoon indices based on vector projection and directed angle for measuring the East Asian summer monsoon. *Climate Dyn.*, **63**, 210, https://doi.org/10.1007/s00382-025-07696-7.
- Zhao, S., J. P. Li, and Y. J. Li, 2015: Dynamics of an interhemispheric teleconnection across the critical latitude through a southerly duct during boreal winter. *J. Climate*, **28**, 7437–7456, https://doi.org/10.1175/JCLI-D-14-00425.1.
- Zhao, S., J. P. Li, Y. J. Li, F.-F. Jin, and J. Zheng, 2019: Interhemispheric influence of Indo-Pacific convection oscillation on southern hemisphere rainfall through southward propagation of Rossby waves. *Climate Dyn.*, **52**, 3203–3221, https://doi.org/10.1007/s00382-018-4324-y.
- Zhao, S., Y. N. Yang, and J. Li, 2026: Rossby wave phase tracing and its application to the Pacific–Japan teleconnection pattern. *J. Climate*, **39**, 5785–5801, https://doi.org/10.1175/JCLI-D-26-0156.1.

## LLM 使用声明

本次修订使用 DeepSeek Harness 中的 AI 编程助手（LLM）辅助完成代码检查、注释英文化、位相诊断接入、数值验证以及 README 和中英文说明书的起草与编辑，使用的模型为 DeepSeek-V4.1-Flash 1214。LLM 输出仅作辅助：控制方程、位相约定、参数选择、署名和最终结果由作者确认并负责；LLM 未被列为作者，也没有生成观测数据。

## 致谢

本程序的公式与实现建立在 Li–Yang Rossby 波射线追踪和射线通量工作的基础之上。定常背景场前身与代码组织参考了 [yinan-codes/Rossby-wave-ray-tracing](https://github.com/yinan-codes/Rossby-wave-ray-tracing)，射线追踪结果按前述 NetCDF 约定可衔接 [Li–Yang WRF](https://github.com/yinan-codes/Li-Yang-WRF-for-Rossby-Wave-Ray-Flux)。输出元数据中署名的程序作者为刘一凡、李建平、杨艺楠。转载或改编本代码时请保留适当署名。

---

<a id="en"></a>
# English version

RWRT_ns integrates the ray equations of barotropic Rossby waves when the background
wind `(u, v)` is a function of longitude, latitude, **and time**. Starting from
prescribed source locations and initial zonal wavenumbers, it propagates the
longitude, latitude, local wavenumbers, WKB amplitude factor, group velocity,
cumulative phase change, and angular frequency of each wave ray. The theory of
nonstationary waves and the nonstationary wave-ray framework used here are
described by Liu and Li (2025).

![Ray paths and evolving frequency for the idealised time-varying example](docs/figures/ideal_time_varying_rays.png)

*Twelve-day ray integration for a periodically modulated solid-body zonal flow.
Panel (a) shows ray paths (continuous longitude, not wrapped); panel (b) shows
that frequency is no longer constant along a ray in a time-dependent basic state.
The example is fully reproducible with [`examples/ideal_time_varying.py`](examples/ideal_time_varying.py).*

---

## Documentation

| Document | PDF | Word |
| --- | --- | --- |
| Program manual (English) | [PDF](docs/RWRT_ns_Program_Manual_EN_20261226.pdf) | [DOCX](docs/RWRT_ns_Program_Manual_EN.docx) |
| Program manual (Chinese) | [PDF](docs/RWRT_ns_Program_Manual_ZH_20261226.pdf) | [DOCX](docs/RWRT_ns_Program_Manual_ZH.docx) |

Both manuals contain the theory, the phase-change diagnostic, the data format,
the parameter and output reference, the Li–Yang WRF workflow, numerical
implementation notes, the worked example, references, and the LLM use disclosure.

## Requirements

- Python 3.10 or newer (tested with Python 3.12.9)
- `numpy`, `scipy`, `netCDF4`, and `numba`
- `matplotlib` only for the supplied example figure

The version used for the checks reported here was NumPy 2.3.1, SciPy 1.15.2,
netCDF4 1.7.2, and Numba 0.64.0. The calculation arrays are compiled for
`float64`; `cal_dtype='float64'` is the only supported choice.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
# Only needed to run the plotting part of the example:
pip install -r requirements-example.txt
```

Numba compiles the kernels on first use, so the first run also spends a few
seconds to tens of seconds on compilation.

## Quick start

### Reproducible idealised example

Run from the repository root:

```bash
python examples/ideal_time_varying.py
```

This writes a synthetic background field, runs 16 rays for 12 days, and creates
a two-panel figure in `examples/output/`. The background is a solid-body zonal
flow whose angular speed varies periodically with a 15-day period. The example
is regenerated entirely by the script; no external data are needed.

### Your own background field

Edit the `parameters` dictionary at the bottom of [`main_RWRT.py`](main_RWRT.py)
and run:

```bash
python main_RWRT.py
```

The default paths point to `data/velocity_field.nc` and `data/wr_n.nc` beside
the script. Alternatively, import and call `RWRT_ns` directly:

```python
import numpy as np
from constants import day, hour
from main_RWRT import RWRT_ns

wr = RWRT_ns(
    zwn=np.array([3.0, 4.0]),
    lon_list=np.arange(0.0, 2.5 + 1e-4, 2.5),
    lat_list=np.arange(0.0, 40.0 + 1e-4, 10.0),
    freq=2.0 * np.pi / (14.0 * day),
    dt=6.0 * hour,
    tstart=6.0 * hour,
    tstart_YYYYmmddHHMM="202603300300",
    tstep=1.0 * hour,
    ttotal=12.0 * day,
    xcyclic=True,
    read_dtype="float32",
    cal_dtype="float64",
    inputuv="data/velocity_field.nc",
    wrfile="data/wr_n.nc",
)
```

The returned `WR` object also gives access to the in-memory arrays (`rlon`,
`rlat`, `rphase`, `rfreq`, ...) before or after it goes out of scope.

## Wave-ray equations

Using the Rossby-wave ray and phase-tracing notation of Zhao et al. (2026), let
$\lambda$ and $\phi$ be longitude and latitude, $a$ the Earth radius, and $q$
the basic-state absolute vorticity. The Mercator wind components are
$U=u/\cos\phi$ and $V=v/\cos\phi$, with $u_M=U$ and $v_M=V$. Subscripts denote
partial derivatives with respect to time or space. The Rossby-wave dispersion
relation and group velocity in Mercator coordinates are

$$
\omega=Uk+Vl+\frac{q_xl-q_yk}{k^2+l^2},
$$

$$
u_g=\frac{\partial \omega}{\partial k}=U+\frac{(k^2-l^2)q_y-2klq_x}{(k^2+l^2)^2},
$$
$$
v_g=\frac{\partial \omega}{\partial l}=V+\frac{(k^2-l^2)q_x+2klq_y}{(k^2+l^2)^2}.
$$


As the background flow changes along the ray, the wavenumbers determined by the kinematic wave theory can be written as

$$
\frac{\mathrm{d}_g k}{\mathrm{d} t}=-kU_x-lV_x+\frac{q_{yx}k-q_{xx}l}{k^2+l^2},
$$
$$
\frac{\mathrm{d}_g l}{\mathrm{d} t}=-kU_y-lV_y+\frac{q_{yy}k-q_{xy}l}{k^2+l^2},
$$

$$
\frac{\mathrm{d}_g \omega}{\mathrm{d} t}=kU_t+lV_t+\frac{q_{xt}l-q_{yt}k}{k^2+l^2}.
$$


An overdot denotes a time derivative along the ray, and $u_g,v_g$ are
Mercator-plane group velocities. The implementation uses the dimensionless
wavenumbers $K=ka$ and $L=la$, together with background derivatives scaled by
$a$.

The cumulative phase change $\Theta$ is integrated with the ray state:

$$
\frac{\mathrm{d}_g \Theta}{\mathrm{d} t}=2\left(ku_M+lv_M\right)-2\omega
$$

Each valid initial root starts from $\Theta(t_0)=0$. $\Theta$ is stored in radians,
is not wrapped modulo $2\pi$, and does not feed back into the trajectory,
wavenumbers, group velocity, or frequency. Here $\omega$ is the current evolved
angular frequency `rfreq`, not the fixed initial frequency.

## Input data

The input is one NetCDF file (the path is `inputuv`) with zonal and meridional
wind on a regular longitude-latitude grid and a time dimension:

| Role | Accepted variable names | Shape |
| --- | --- | --- |
| Zonal wind | `u`, `uwnd`, `u-wind`, `U` | `(time, lat, lon)` |
| Meridional wind | `v`, `vwnd`, `v-wind`, `V` | `(time, lat, lon)` |
| Longitude (optional) | `lon`, `longitude`, `Lon`, `Longitude` | `(lon,)` |
| Latitude (optional) | `lat`, `latitude`, `Lat`, `Latitude` | `(lat,)` |

Wind is read in m/s. Coordinates are in degrees and may be increasing or
decreasing. They are converted to radians and sorted to increasing order,
together with the corresponding data axes. Missing coordinate variables are
replaced by a regular global grid.

Important conventions:

- **Uniform grid only.** The interpolation uses regular spacing; Gaussian or
  curvilinear grids must be regridded first. Non-monotonic or non-uniform
  coordinates raise an error.
- **Time comes from `dt`, not from the file.** The program builds
  `t = arange(nt) * dt` from the wind's time dimension. Any `time` variable in
  the input file is ignored; `dt` must equal the actual record spacing.
- **Longitude periodicity.** With `xcyclic=True`, longitude must cover one full
  circle uniformly: `nlon * delta_lon = 360°`. A duplicated 360° endpoint is
  removed with a warning. For a regional grid use `xcyclic=False`; a ray that
  leaves the longitude range then terminates.
- **Time coverage.** The half-open stencil used for the time derivative needs
  `tstart >= dt`, and the last RK4 stage needs
  `tstart + ttotal <= (nt - 1) * dt`. The program raises `ValueError` otherwise.
- **Source latitudes** must satisfy `|lat_list| <= 89°`. Source longitudes are
  wrapped to `[0, 360)`. Poles are masked internally (`|cos(lat)| <= 0.0175`).
- `ttotal / tstep` should be an integer. The stored number of time levels is
  `nt_out = int(ttotal / tstep) + 1`.

## Parameters

| Parameter | Unit | Meaning |
| --- | --- | --- |
| `zwn` | 1 | Initial dimensionless zonal wavenumbers `k a`, where `a` is the Earth radius |
| `lon_list` | degree | Source longitudes |
| `lat_list` | degree | Source latitudes |
| `freq` | rad/s | Initial angular frequency, `2*pi/T` |
| `dt` | s | Spacing of background records; must match the data |
| `tstart` | s | Integration start time from the first background record |
| `tstart_YYYYmmddHHMM` | text | Start-time label written to output metadata only |
| `tstep` | s | Fixed RK4 integration step |
| `ttotal` | s | Total requested integration duration |
| `xcyclic` | bool | Periodic (`True`) or regional (`False`) longitude |
| `read_dtype` | text | Storage dtype used when reading `u` and `v` (`float32` recommended) |
| `cal_dtype` | text | Calculation precision; only `float64` is supported |
| `inputuv` | path | Input background NetCDF file |
| `wrfile` | path | Output ray NetCDF file |

`RWRT_ns` returns the populated `WR` object. The lower-level `WR` class also has
a `cut_off` argument (default 0.1 rad per 3600 s, scaled linearly with `tstep`)
that sets the single-step great-circle displacement guard.

## Output

The output is NetCDF4. Ray diagnostics have dimensions

```text
(time, root, source, zwn)
```

`root` has length 3 (up to three real meridional-wavenumber roots per source and
initial zonal wavenumber). `source` runs with latitude as the outer loop and
longitude as the inner loop; the ordering is also recorded by `source_index`,
`source_lon`, and `source_lat`. `zwn` is the initial zonal-wavenumber axis.

| Variable | Shape | Units | Description |
| --- | --- | --- | --- |
| `rlon`, `rlat` | 4-D | degrees | Ray longitude and latitude |
| `rzwn`, `rmwn` | 4-D | 1 | Local dimensionless wavenumbers `k a`, `l a` |
| `ramp` | 4-D | 1 | WKB amplitude factor, initially 1 |
| `rug`, `rvg` | 4-D | m/s | Mercator group-velocity components (`dx/dt`, `dy/dt`) |
| `rphase` | 4-D | rad | Cumulative phase change Θ (unwrapped); zero for each valid initial root |
| `rfreq` | 4-D | rad/s | Angular frequency along the ray |
| `rpreiod` | 4-D | days | Signed period `2*pi/rfreq/86400` |
| `tstart`, `tstep` | scalar | s | Integration start and step |
| `zwn` | `(zwn,)` | 1 | Initial zonal wavenumbers |
| `source_index` | `(source,)` | 1 | Source index |
| `source_lon`, `source_lat` | `(source,)` | degrees | Source positions |
| `time_index` | `(time,)` | 1 | Stored time-level index |
| `time` | `(time,)` | s | `tstart + time_index * tstep` |

Notes for users:

- **`rlon` is continuous and is not wrapped.** It can exceed 360° (the example
  reaches about 920°). Use it as an unwrapped coordinate or wrap it explicitly
  when plotting on a map.
- **`rug` and `rvg` are Mercator-plane group velocities**, not the ordinary
  eastward/northward ground-velocity components on the sphere. They equal
  `a*d(lambda)/dt` and `a*d(phi)/dt/cos(phi)`, respectively.
- **`ramp` is a WKB amplitude factor**, not wave energy or variance.
- **`rphase` is the cumulative phase change Θ** in radians, starting from zero
  for every valid root. It is not wrapped to `[0, 2π)` and is integrated with
  the ray state; see “Cumulative phase change” below.
- **`rpreiod` keeps the historical misspelling.** It is the signed period; it
  can be negative or singular where `rfreq` changes sign or vanishes.
- **NaN means unavailable.** An unused root slot, a missing real root, or a ray
  that has terminated is NaN (the initial `rphase` of an unused root is already
  NaN). Reasons for termination include leaving the
  latitude/sphere or a regional longitude domain, falling outside the time
  coverage, `|l a| >= 100`, or exceeding the great-circle step guard. Once a ray
  is terminated, all later time levels remain NaN.

A minimal reader:

```python
import numpy as np
from netCDF4 import Dataset

with Dataset("data/wr_n.nc") as ds:
    lon = ds["rlon"][:]       # continuous degrees; may exceed 360
    lat = ds["rlat"][:]
    phase = ds["rphase"][:]   # cumulative phase change, rad
    freq = ds["rfreq"][:]     # rad/s
    period = ds["rpreiod"][:] # days
    source_lon = ds["source_lon"][:]
```

Plotting all finite rays works directly with the continuous longitude. If a map
needs `[0, 360)`, wrap the coordinate first and split the line at the jumps.

## Cumulative phase change

The cumulative phase change Θ is a prognostic component of the ray state. It is
integrated by RK4 together with position, wavenumbers, amplitude, and frequency:

```text
dTheta/dt = 2*k*u_M + 2*l*v_M - 2*omega
          = 2*(K*u_M + L*v_M)/a - 2*omega
```

Here `K = k a` and `L = l a` are the dimensionless wavenumbers (`rzwn` and
`rmwn`), `a` is the Earth radius, `omega` is the current angular frequency
(`rfreq`, not the fixed initial frequency), and `u_M = u / cos(phi)` and
`v_M = v / cos(phi)` are the Mercator wind components of the basic state. Every
valid initial root starts from Θ = 0; unused root slots and terminated rays are
NaN. `rphase` is stored in radians and is **not** wrapped modulo `2*pi`. It can
be differenced directly, or reduced modulo `2*pi`. The phase diagnostic does
not feed back into the position, wavenumber, group-velocity, or frequency
evolution.

## Use with the Li–Yang WRF workflow

The stationary-background predecessor and code organization were consulted at
[yinan-codes/Rossby-wave-ray-tracing](https://github.com/yinan-codes/Rossby-wave-ray-tracing).
This program retains the NetCDF convention of that ray-tracing system and extends
it to a time-varying basic state.

The output variables `rlon`, `rlat`, `rzwn`, and `rmwn` keep the 4-D layout
`(time, root, source, zwn)`: the first two are in degrees and the wavenumbers are
dimensionless. Their names, units, and layout are compatible with
`Fun1_threshold.load_wave_ray_data` and the downstream functions in
[Li–Yang WRF for Rossby Wave Ray Flux](https://github.com/yinan-codes/Li-Yang-WRF-for-Rossby-Wave-Ray-Flux).
The RWRT_ns `wrfile` can therefore be used directly as the ray file pointed to by
`path1` in `WRF_universal.py`, with no variable renaming or reshaping. Additional
variables such as `rphase`, `rfreq`, and `ramp` are ignored by those WRF readers.
The example output in this repository was exercised through
`load_wave_ray_data`, `threshold`, `region_threshold`, and `WRF_calu`.

Two configuration notes:

- The example WRF script treats `wn_min` and `wn_max` as position indices on the
  `zwn` axis. For its default 1–7 wavenumber setup, pass
  `zwn = np.arange(1.0, 8.0)` to RWRT_ns, or adjust `wn_min`/`wn_max` to the
  ordering of your `zwn` array.
- The WRF diagnostic grid covers −360° to 720° in longitude. Because `rlon` is
  continuous and unwrapped, ensure that the rays of interest lie inside that
  window, or adjust the integration length, source longitudes, and the WRF
  `target_region` accordingly.

## Numerical notes and corrections in this version

The governing equations, notation, and derivation are given in the manuals. In
brief, the code uses the Mercator-frame Rossby dispersion relation, the ray
equations obtained from it, and a WKB amplitude equation. The three-dimensional
background is interpolated trilinearly; first and second derivatives are
centered finite differences. The nine-component ray state is advanced with
classical RK4.

This repository version includes the following corrections to the earlier local
implementation. Results for a time-varying basic state can therefore differ
from runs made before these changes.

- **Cumulative phase diagnostic.** The ray state includes `rphase`, starting
  from zero for each valid initial root and integrated with
  `dTheta/dt = 2*(K*u_M + L*v_M)/a - 2*omega`. It does not feed back into the
  path, wavenumbers, group velocity, or amplitude.
- **RK4 stage times.** The stages are evaluated at `t`, `t + dt/2`, `t + dt/2`,
  and `t + dt`; previously all four used `t`. The group velocity stored at the
  new level is also evaluated at the new time.
- **Frequency equation.** The explicit time-derivative term now follows the
  dispersion relation: `d(omega)/dt` contains
  `(q_xt * l - q_yt * k) / K^2`. The previous term had the two vorticity
  contributions interchanged.
- **State integrity.** RK4 and the interpolation helpers no longer overwrite the
  stage state through in-place wavenumber or latitude masking.
- **Periodic longitude.** Interpolation and finite differences now wrap over
  the full 360° period, including near the 0°/360° seam. A non-periodic point
  outside the longitude range returns NaN instead of silently using the edge.
- **Time coverage.** `check_time_broad` now checks the last available record
  `(nt - 1) * dt`, which is the time actually needed by the final RK4 stage.
- **Output metadata.** `source_lon`, `source_lat`, and `time` were added, and
  variable long names and units were clarified. The historical variable name
  `rpreiod` was retained for compatibility.
- **Code hygiene.** Comments and docstrings are in English; imports, formatting,
  error messages, and public docstrings were cleaned up. `cal_dtype` is now
  validated when a `WR` object is created.

For the supplied solid-body example, the frequency from the corrected run agrees
with the analytic dispersion relation to a maximum absolute difference of about
`3.5e-8 rad/s` over 12 days, and the stored group velocities agree with the
analytic values to within `0.084 m/s`. These checks use the fully reproducible
example script and are independent of the regression comparison with the old
code.

The phase right-hand side agrees with the prescribed formula at the initial time
to a maximum absolute difference of about `2.4e-12 rad/s`. All 16 valid rays
start from zero phase, and the K = 3 rays span approximately `0–58.7 rad` over
the 12-day example.

## Known limitations

- The model is barotropic, non-divergent, and linearised about a prescribed
  horizontal basic flow. It does not include diabatic heating, topography,
  baroclinic conversion, wave breaking, or wave-mean-flow feedback.
- WKB assumes a background that varies slowly compared with the wave. Near
  turning points, critical layers, or rapidly varying backgrounds the ray
  approximation loses accuracy.
- The background must be supplied on a regular latitude-longitude grid with
  uniform time spacing. The file's time coordinate is not inspected.
- The amplitude factor follows the model's WKB amplitude equation with an
  initial value of one. It is not normalised wave energy and should not be
  interpreted as a forecast of absolute perturbation amplitude.
- `rphase` is an unwrapped cumulative phase-change diagnostic integrated from the
  stated zero-phase convention. Comparisons of absolute phase should account for
  the arbitrary constant offset and the 2π periodicity; the diagnostic does not
  alter the trajectory.
- Output is diagnostic data; no verification plots other than the example are
  included.

## Repository layout

```text
main_RWRT.py             Entry point and example parameter dictionary
wr.py                    Ray state (including cumulative phase), RK4 integration, diagnostics, NetCDF output
bs.py                    Background reading, absolute vorticity, derivative fields, wavenumber roots
interpolation.py         Trilinear interpolation and finite-difference derivatives
constants.py             Physical, numerical, and time constants
examples/                Reproducible idealised time-varying example
docs/                    English and Chinese program manuals (PDF and DOCX) and figure
requirements.txt         Core dependencies
requirements-example.txt Core dependencies plus matplotlib
```

## References

The formulation builds on the Rossby-wave ray-tracing literature for
horizontally non-uniform basic flows:

- Hoskins, B. J., and D. J. Karoly, 1981: The steady linear response of a spherical atmosphere to thermal and orographic forcing. *J. Atmos. Sci.*, **38**, 1179–1196, https://doi.org/10.1175/1520-0469(1981)038%3C1179:TSLROA%3E2.0.CO;2.
- Hoskins, B. J., and T. Ambrizzi, 1993: Rossby wave propagation on a realistic longitudinally varying flow. *J. Atmos. Sci.*, **50**, 1661–1671, https://doi.org/10.1175/1520-0469(1993)050%3C1661:rwpoar%3E2.0.co;2.
- Karoly, D. J., 1983: Rossby wave propagation in a barotropic atmosphere. *Dyn. Atmos. Oceans*, **7**, 111–125, https://doi.org/10.1016/0377-0265(83)90013-1.
- Li, Y. J., and J. P. Li, 2012: Propagation of planetary waves in the horizontal non-uniform basic flow (in Chinese). *Chin. J. Geophys.*, **55**, 361–371, https://doi.org/10.6038/j.issn.0001-5733.2012.02.001.
- Li, Y. J., J. P. Li, F.-F. Jin, and S. Zhao, 2015: Interhemispheric propagation of stationary Rossby waves in a horizontally nonuniform background flow. *J. Atmos. Sci.*, **72**, 3233–3256, https://doi.org/10.1175/JAS-D-14-0239.1.
- Li, Y. J., J. Feng, J. P. Li, and A. Hu, 2019: Equatorial windows and barriers for stationary Rossby wave propagation. *J. Climate*, **32**, 6117–6135, https://doi.org/10.1175/JCLI-D-18-0722.1.
- Liu, Y. F., and J. P. Li, 2025: The theory and climatological characteristics of nonstationary horizontally planetary waves. *Climate Dyn.*, **63**, 402, https://doi.org/10.1007/s00382-025-07860-z.
- Yang, G. Y., and B. J. Hoskins, 1996: Propagation of Rossby waves of nonzero frequency. *J. Atmos. Sci.*, **53**, 2365–2378, https://doi.org/10.1175/1520-0469(1996)053%3C2365:PORWON%3E2.0.CO;2.
- Yang, Y. N., and J. P. Li, 2025: Novel monsoon indices based on vector projection and directed angle for measuring the East Asian summer monsoon. *Climate Dyn.*, **63**, 210, https://doi.org/10.1007/s00382-025-07696-7.
- Zhao, S., J. P. Li, and Y. J. Li, 2015: Dynamics of an interhemispheric teleconnection across the critical latitude through a southerly duct during boreal winter. *J. Climate*, **28**, 7437–7456, https://doi.org/10.1175/JCLI-D-14-00425.1.
- Zhao, S., J. P. Li, Y. J. Li, F.-F. Jin, and J. Zheng, 2019: Interhemispheric influence of Indo-Pacific convection oscillation on southern hemisphere rainfall through southward propagation of Rossby waves. *Climate Dyn.*, **52**, 3203–3221, https://doi.org/10.1007/s00382-018-4324-y.
- Zhao, S., Y. N. Yang, and J. Li, 2026: Rossby wave phase tracing and its application to the Pacific–Japan teleconnection pattern. *J. Climate*, **39**, 5785–5801, https://doi.org/10.1175/JCLI-D-26-0156.1.

## LLM use disclosure

This revision was prepared with assistance from an AI coding assistant (LLM) in
DeepSeek Harness for code review, English comment cleanup, integration of the
phase diagnostic, numerical checks, and drafting/editing of the README and the
Chinese and English manuals. The model used was DeepSeek-V4.1-Flash 1214.
LLM output was used as assistance only: the governing equations, phase
convention, parameters, attributions, and final
results remain the responsibility of the authors. No LLM is listed as an author,
and no observational data were generated by an LLM.

## Acknowledgements

The formulation and implementation build on the Li–Yang Rossby-wave ray
tracing and wave-ray-flux work. The stationary-background predecessor and code
organization were consulted at
[yinan-codes/Rossby-wave-ray-tracing](https://github.com/yinan-codes/Rossby-wave-ray-tracing),
and the ray output can be passed to
[Li–Yang WRF](https://github.com/yinan-codes/Li-Yang-WRF-for-Rossby-Wave-Ray-Flux).
The program authors credited in the output metadata are Yifan Liu, Jianping Li,
and Yinan Yang. Please retain appropriate attribution when reusing or adapting
this code.
