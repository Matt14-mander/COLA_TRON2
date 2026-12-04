# LimX OLI 版 COLA 复现方案

分支 `oli` 从本仓库 `main` 的 `186ac04` 创建。以同一提交的 G1 任务作为实验对照，同时复用已有的按名称映射关节、动作散射和可变宽度网络。SFYG 的单臂场景参数不作为 OLI 的默认值。

## 机型、自由度和控制接口

首轮以 LimX 官方 `HU_D04_01` 基础版为仿真目标，并在末端加虚拟抓握坐标系。实物型号及夹具确认后再选择对应资产。对照机型是本仓库的 29 轴 G1，带固定手部构型。

| 部位 | COLA 的 G1 | OLI HU_D04_01 | 迁移处理 |
|---|---|---|---|
| 腿 | 6 × 2 | 6 × 2 | 重建足底碰撞、接触链节和支撑高度。核对踝部并联执行器映射 |
| 腰 | yaw、roll、pitch，共 3 轴 | yaw、roll、pitch，共 3 轴 | OLI roll/pitch 由并联机构耦合。用虚拟关节表示策略动作，分别验证关节侧和电机侧限幅 |
| 臂 | 7 × 2，末端链路以 G1 的 wrist yaw 为基准 | 7 × 2，官方腕部模型列出 yaw/pitch/roll | 依实际 URDF 链路逐轴匹配，重做末端坐标系、镜像和可达域 |
| 颈 | 无策略控制轴 | yaw、pitch，共 2 轴 | 首版以独立位置控制保持中立，保留头部质量、惯量和碰撞 |
| 手 | 手指固定，不进入 29 维策略 | 基础版 31 个身体自由度，另有夹爪和灵巧手资产 | 首版用虚拟掌心固定横杆。安装具体夹具后更新惯量和抓握变换 |

G1 仓库 MJCF 腰部 yaw/roll/pitch 范围约为 ±150°、±30°、±30°。OLI 官方 HU_D04 描述列出 ±150°、±30°、−30° 至 +45°。这些是单轴模型范围。OLI 的开训区间还需由 A/B 执行器行程、速度、力矩和闭链条件共同确定。G1 的腰部增益、力矩上限和每轴动作幅度不能直接作为 OLI 配置值。参数来源见 [G1 MJCF](../deployment/mujoco/model/g1/g1.xml)、[G1 训练驱动](../legged_lab/assets/unitree/unitree.py) 和 [LimX 官方模型](https://github.com/limxdynamics/humanoid-description#specifications)。

## 腰部、踝部与观测设计

1. 建立显式的策略关节表，定义名称、符号、零位、单位、父子链及 actor 顺序。仿真启动时校验策略轴、驱动轴与观测索引。首版为 29 维动作，颈部保持中立。后续可测 31 维版本，作为单独的策略输入输出契约。
2. 核查所选 Isaac USD 的腰、踝是虚拟轴直接驱动，还是已带闭链。对含真实并联机构的 MuJoCo 和硬件接口，使用厂商映射或经验证的等价实现。离线验证位置和速度往返、力矩映射的功率一致性，以及组合姿态下的行程、饱和和奇异区。若 Isaac 使用简化关节模型，记录在闭链 MuJoCo 中实测的响应差异，再决定是否在训练侧加入等效限制或改用闭链模型。
3. 保持 pelvis、torso、IMU 三个坐标系显式区分。搬运末端目标先用 pelvis 参考系保持 COLA 语义。若 OLI 部署读取的是胸部 IMU，用关节运动学和角速度补偿恢复策略所需的基座观测，并用同一姿态序列核对 Isaac、MuJoCo 与部署代码。检查腰俯仰抬杆时的躯干倾角、质心偏移、手端漂移和足底载荷转移。
4. 用 FK/IK 在 OLI 中立站姿附近重算左右掌心和横杆锚点，按关节余量和双手共同可达域确定初始杆高、前伸距离与轨迹幅度。镜像时用各自资产的左右轴符号。横杆继续使用一侧固定、另一侧仅约束平移的闭合方式，并记录 reset 的位姿误差和约束冲击。

保留 COLA 的双手 14 维指令、历史长度和教师特权字段时，首版预期 Phase 1 actor/critic 为 `1110/1160`，Phase 2 actor/critic 为 `1310/1360`，Phase 3 student/teacher 为 `2800/1310`，所有策略输出 29 维。若激活颈部 2 轴，在每帧关节位置、速度及上一动作分别增加 2 项，对应宽度变为 `1170/1220`、`1370/1420`、`2950/1370`，输出 31 维。以实际张量断言为准，并记录字段顺序。Phase 2 加载同一 OLI 契约的 Phase 1 checkpoint，Phase 3 加载同一 OLI 契约的 Phase 2 checkpoint。维度相同的 G1 checkpoint 只用于 G1 对照。

## 复现顺序与验收

| 阶段 | 实施 | 进入下一阶段的条件 |
|---|---|---|
| 0. 资产与基线 | 在 COLA 的 Linux / Isaac Sim 5.1 环境验证当前 checkout 导入路径、IsaacLab 和 `rsl_rl` 提交。独立复跑 G1 checkpoint 及 LimX 官方 OLI 平地行走参照。导入 OLI USD 并在 Isaac 与 MuJoCo 核对零位、足底、IMU、质心、限位和 PD 响应 | 关节表逐轴通过，reset 与站立控制稳定，可导出重复的动作与观测轨迹 |
| 1. 全身行走 | 用 COLA PPO 从头训练 OLI。平地站立、前后走、侧移、转向，随后加入减小幅度的双手位姿命令和扰动。按 OLI 可达域逐渐扩大手端轨迹 | 单环境冒烟、单卡小批量和 checkpoint 恢复通过。固定测试集记录速度、yaw、末端跟踪误差、跌倒率和腰踝饱和率 |
| 2. 协作教师 | 在 OLI Phase 1 上训练残差，先验证左固定、右固定和无杆三类场景各自连续步进，再混合训练。先测低负载、低速及小幅抬降，再扩展速度、杆质量和扰动 | 同批未见测试轨迹下，对照 OLI Phase 1 冻结策略，检查协作成功率、杆高误差、杆倾角、机器人端与人端受力、跌倒率和执行器饱和。人端力或功率使用同一统计定义 |
| 3. 蒸馏与 sim2sim | 用 OLI 教师蒸馏学生。沿用 COLA 的质量提示实验时，明确部署质量来源并测试带偏差和缺省输入。对比 Isaac 与 MuJoCo 的观测、动作、步态和负载响应 | 相同轨迹上记录师生差距。先复现 MuJoCo 无杆，再以独立横杆场景复现载荷任务。真实夹具和低层协议确认后另做实机验收 |

**腰部消融**：用相同 OLI 资产、腿臂配置、训练预算和测试轨迹，分别训练（A）三轴腰可控和（B）仅腰 yaw 可控、roll/pitch 主动保持中立。两组保留相同的腰部观测，B 屏蔽对应动作并让上一动作反映实际下发。用至少 3 个训练种子，覆盖直走、转弯、横移、抬降、外力和不同质量。报告成功率、杆倾角与高度误差、人端力、躯干倾角、足滑及执行器饱和率，区分腰部带来的跟踪收益和稳定性代价。颈部 29/31 维对照作为后续独立实验。

## 待准备的材料

- OLI 官方资产已锁定为 [LimX humanoid-description `cfbacf6a`](https://github.com/limxdynamics/humanoid-description/tree/cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30)，许可证为 Apache-2.0。子模块路径为 `assets/oli/humanoid-description`，目标机型为 `HU_D04_01`。
- 固定提交的 [LimX humanoid-rl-isaaclab](https://github.com/limxdynamics/humanoid-rl-isaaclab) 及其部署控制器，用于默认姿态、驱动参数和 sim2sim 对照。官方行走项目以 Isaac Sim 4.5 为目标，单独配置环境。COLA 侧沿用仓库 pin 的 IsaacLab 与自定义 `rsl_rl`，独立验证 OLI USD。
- 对应实物序列的机型与固件、腰踝映射和电机限制、IMU 安装变换、末端夹具 CAD 或测量数据、横杆的尺寸/质量/质心和连接位置。没有这些数据时，复现范围是官方基础模型上的仿真。
- 每次实验保存仓库和资产提交、配置、种子、命令、checkpoint、固定评估轨迹及逐回合数据。COLA 算法参照 [原项目](https://yushi-du.github.io/COLA/) 和仓库的 [G1 训练流程](training.md)。

## 获取固定版本的 OLI 资产

在仓库根目录执行：

```bash
git submodule update --init -- assets/oli/humanoid-description
git -C assets/oli/humanoid-description rev-parse HEAD
```

预期提交为 `cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30`。以下路径以子模块根目录为起点：

| 用途 | 官方文件 |
|---|---|
| 关节拓扑、限位和碰撞几何 | `HU_D04_description/urdf/HU_D04_01.urdf` |
| 传动比和转子惯量 | `HU_D04_description/urdf/HU_D04_01.srdf` |
| Isaac 模型 | `HU_D04_description/usd/HU_D04_01.usd`，与 `usd/configuration/` 一起保留 |
| MuJoCo 闭链模型 | `HU_D04_description/xml/HU_D04_01.xml` |
| 网格和许可证 | `HU_D04_description/meshes/` 和根目录 `LICENSE` |

已对固定版本完成本地资产检查：

- URDF 有 31 个可动关节，引用的网格文件齐全，SRDF 可解析。
- OpenUSD 可以组合顶层 USD 和四个配置层，识别到 `/HU_D04_01/base_link` 下的 articulation root。USD 的 31 个旋转关节与 URDF 同名，腰部 yaw/roll/pitch 各有角度驱动。独立 OpenUSD 未解析 NVIDIA 的 `OmniPBR.mdl` 材质，材质和 PhysX 行为留待 Isaac Sim 内验证。
- 完整 MJCF 在 MuJoCo 中加载出 31 个执行器、65 个传感器和 6 个等式约束，零控制运行 100 个物理步的状态均为有限值。腰部执行器连接 yaw 和 A/B 轴。Isaac 到 MuJoCo 的适配需要显式处理虚拟腰 roll/pitch 与 A/B 的映射。
