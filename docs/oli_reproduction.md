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
| 0. 资产 | 在 COLA 的 Linux / Isaac Sim 5.1 环境核对 checkout 导入路径、IsaacLab 和 `rsl_rl` 提交。导入 OLI USD 并在 Isaac 与 MuJoCo 核对零位、足底、IMU、质心、限位和 PD 响应 | 关节表逐轴通过，资产可用于完整 Phase 1 冒烟测试 |
| 1. 全身行走 | 直接运行完整 COLA Phase 1。沿用原速度、双手位姿轨迹、相对高度范围、地形和扰动，不增加单独的速度跟踪训练阶段。使用 LimX 公开行走配置作为驱动参数参照 | 单环境冒烟、单卡小批量和 checkpoint 恢复通过。固定测试集记录速度、yaw、末端跟踪误差、跌倒率和腰踝饱和率 |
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

## OLI 关节契约与腰部实测

策略从索引 0 起依次为左腿 6、右腿 6、腰 3、左臂 7、右臂 7。腿内顺序是 hip pitch/roll/yaw、knee、ankle pitch/roll，腰为 yaw/roll/pitch，臂为 shoulder pitch/roll/yaw、elbow、wrist yaw/pitch/roll。两轴颈部由独立控制保持中立。Isaac、MuJoCo 和 SDK 按名称转换索引。官方部署数组含颈部，MJCF 腰电机在执行器表中按 B 再 A 排列，腰部工具始终按具名的 A 再 B 返回。参见 [LimX 官方 PR/AB 指南](https://github.com/limxdynamics/humanoid-rl-deploy-python/blob/main/doc/parallel_joint_mapping_cn.md)。

关节契约沿用模型原生右手轴，符号系数均为 +1。模型零位定义为 0 rad；启动用的名义站姿单独记录，例如髋 pitch −0.15、膝 +0.30、踝 pitch −0.16 rad。它是仿真初值，站立和抓握还需调试。固定 USD 的两侧髋 pitch 轴标记为空，按局部 X 轴解读时与同名 URDF/MJCF 方向吻合。后续生成 Isaac 机器人配置时应显式设轴并验证步进。

离线工具在官方 MJCF 上分别固定 PR 或 A/B，使用两根杆的六个闭链位置约束求解另一组角度及球铰姿态。中立点导数约为：

```text
                        roll       pitch
dA / d(roll,pitch)    +0.939      -1.000
dB / d(roll,pitch)    -0.939      -1.000
```

roll 与 pitch 各取 ±0.20 rad 内 5 个采样点，25 组闭链残差均低于 1 nm，最大往返误差约 4e−12 rad，采样点最大 Jacobian 条件数约 1.28。矩阵只描述中立点附近的速度映射。验证盒是此次离线测试范围，整机关节极限、负载、实机电机编码器校准和踝部映射仍须单独验证。

在仓库根目录运行 `python -m deployment.mujoco.verify_oli_joints` 可复测，需要 MuJoCo、NumPy、SciPy 和 OpenUSD Python（例如独立环境中的 `usd-core`）。关节常量位于 `legged_lab/assets/oli.py`。

## 运行完整 OLI Phase 1

`oli_phase_1_locomotion` 继承 COLA G1 Phase 1 的奖励项与权重、混合地形、速度重采样、10 点双手轨迹、±0.10 m 位置扰动、π/7 朝向采样参数、域随机化、50 Hz 策略及 PPO。OLI 使用虚拟关节驱动、29 个策略动作与两个保持中立的颈关节。手端跟踪使用官方 USD 的 `left_hand_manip` 和 `right_hand_manip`，采样中心来自前伸姿态的 FK。高度范围以名义根高度 0.90 m 平移为 0.55–1.00 m，保留 G1 相对初始高度的偏移。这个区间和双手采样是复现配置，极端命令与双手组合的可达性需通过评估量化。

在已配置 Isaac Sim 5.1 的 Linux 训练环境，从仓库根目录运行以下命令：

```bash
git submodule update --init -- rsl_rl assets/oli/humanoid-description
source ./setup_env.sh &&
  python -m legged_lab.scripts.smoke_test --task=oli_phase_1_locomotion --headless --steps=8
python -m legged_lab.scripts.train_locomotion --task=oli_phase_1_locomotion \
  --headless --num_envs=32 --max_iterations=50 --logger=tensorboard --run_name=oli_phase1_pilot
```

预期冒烟输出为 29 动作、1110 actor 观测和 1160 critic 观测。训练试跑覆盖完整 Phase 1 奖励和指令。

训练后，用同一评估入口运行平地定量测试：

```bash
python -m legged_lab.scripts.evaluate_locomotion \
  --task=oli_phase_1_locomotion --headless --seed=42 \
  --load_run=/absolute/path/to/run --checkpoint=model_9999.pt \
  --eval-repeats=3 --metrics-dir=logs/oli_phase1_eval
```

每轮包含连续的 9 个四秒片段：站立、前进、后退、横移、转向、降身、原地双手调整、边走边调手、停止。关闭推扰、观测噪声、域随机化和动作延迟。场景内按原环境的非允许接触判定记录跌倒代理，超时单列。倒地自动重置后继续当前序列，异常步的误差在重置前采集，换指令的过渡步也纳入统计。

`phase1_steps.csv` 按物理状态更新后的策略步记录参考值、速度和高度实测值、双手位置误差（m）、朝向误差（deg）以及跌倒/超时标记。`phase1_summary.csv` 汇总各片段和全序列的平均/P95 误差、跌倒数和超时数。速度和高度的定义与训练奖励一致。该模式直接加载 checkpoint，跳过策略导出。

## Phase 2 低负载零残差对照

```bash
python -m legged_lab.scripts.evaluate_oli_low_load --headless \
  --checkpoint=/absolute/path/to/model_9999.pt \
  --output-dir=logs/oli_phase2_low_load
```

首轮使用平地和 0.5 kg、1.2 m 横杆。左手固定连接，右手用球铰约束抓点的平移。以 OLI Phase 1 名义抓点计算杆的起始位置和左右锚点。每个场景独立重置，先静止持杆 4 秒，再做 6 秒前向跟随，第二个场景在第 1 秒后用 1 秒把速度命令升至 0.12 m/s。冻结的 Phase 1 同时收到这条速度命令，模拟人端的水平速度控制器限力 5 N。这是有指令的低负载对照，仿真端到端意图推断留待训练残差教师时验证。

日志写出 `oli_low_load_steps.csv` 和 `oli_low_load_summary.csv`。杆倾角是杆纵轴相对水平面的仰角。约束力由每个 2.5 ms 物理步的杆质心动量变化减去重力和已知人端外力得到。诊断杆关闭碰撞和阻尼，因此该量是两个抓点施加在杆上的世界系合力估计。两侧反向内力可能抵消，CSV 同时给出各侧锚点间隙，不能将合力当作任何一侧的关节读数。汇总 P95 和峰值基于物理步，包含连接重置后的瞬态。脚触地失稳等触发原环境终止后，该场景提前结束并保留终止步，下一场景独立运行。

带杆模式另写 `oli_low_load_startup.csv`。每场景的第 0 行是重置后、推进物理前的左右锚点间隙、固定侧朝向误差和杆质心速度，力列留空。第 1 至 8 行记录前 20 ms 每个物理步的状态和约束合力估计。使用同一个 checkpoint、seed 和 `--no-bar` 启动第二个进程，复跑相同初始姿态和 0.12 m/s 速度斜坡，但场景没有杆、腕部约束或人端施力。两个进程使用不同的输出目录，比较各自汇总的 `post_2s_actual_vx_mean_m_s` 和 `post_2s_vx_mae_m_s`。

## 启动 OLI Phase 2 残差教师

```bash
source ./setup_env.sh
python -m legged_lab.scripts.train_oli_phase2 --headless --device=cuda:0 \
  --checkpoint=/absolute/path/to/model_9999.pt --num_envs=128 --max_iterations=1000
```

这个单卡入口使用原 COLA 协作 PPO、左固定双手场景和 20 维教师特权尾部。首轮在平地用 0.5 kg 横杆，采样站立及 0.20–0.45 m/s 前向目标。横杆锚点使用实际软限位重置后的 OLI 手位姿。启动检查要求教师 actor/critic 观测宽度为 1310/1360、动作宽度为 29；从 Phase 1 加载基础网络并冻结，只优化零初始化的残差 actor/critic，不加载 Phase 1 优化器。TensorBoard 与 checkpoint 保存在 `logs/oli_phase_2_teacher_fixed_bar/`，每 100 次迭代及正常结束时保存 checkpoint。

训练后使用 `python -m legged_lab.scripts.evaluate_oli_phase2 --headless --checkpoint=/path/to/phase2/model_9999.pt --output-dir=/path/to/eval`。同一 checkpoint 依次用零残差和训练后残差做静止持杆及 0.35 m/s 前向测试，关闭观测噪声、延迟和随机化。每场景从固定姿态独立重置，记录首个终止步后结束该场景。汇总 CSV 包含存活步数、非允许身体接触、杆过低、倾角、人端控制器施力、残差动作峰值和 2 秒后的速度误差。未活到 2 秒时稳态速度栏为空，人端力是仿真控制器施力而非腕部约束合力。

### 从 Phase 2 checkpoint 短跑诊断

```bash
python -m legged_lab.scripts.train_oli_phase2 --headless --device=cuda:0 \
  --resume-phase2 --checkpoint=/absolute/path/to/phase2/model_500.pt \
  --num_envs=128 --max_iterations=12 --seed=42 --run_name=oli_phase2_resume500_diag
```

该命令恢复残差权重、Adam 状态和保存时的自适应学习率，从第 501 轮开始记录 12 轮。在新的训练目录中，每轮写一行 `phase2_resume_diagnostics.csv`，包含裁剪前残差峰值、延迟后的总动作裁剪分量比例（0–1）、critic 的 rollout 预测值、GAE 回报目标，以及两者的均值、范围、绝对值 P95、峰值和非有限计数。检查点没有保存仿真和随机数状态，因此这是一条从同一优化状态开始的新轨迹，异常不一定在原来的第 504 轮重现。

同时输出 `phase2_peak_samples.csv`，每轮分别定位 critic 绝对峰值和环境收到的延迟后、裁剪前总动作绝对峰值。记录环境号（从 0 开始）、rollout 步和回合步（从 1 开始）、关节名，以及源动作的基础动作、残差和探索噪声。Critic 是每个状态一个标量，它那一行的关节只是该状态下采样动作绝对值最大的关节。对总动作峰值，追踪动作来自当前或上一策略步（可跨 rollout 边界），分别比较 critic 峰值与动作施加状态、与动作生成状态是否为同一环境同一步。
