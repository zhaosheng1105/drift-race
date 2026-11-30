# lkarting 抓地—漂移协同超车实验

实验使用 LearningMPCtoDrift 的 lkarting 赛道和 Fiala 轮胎车辆模型。视频包含起步桩号与车距扫参、附着信息更新后的重新规划，以及超车后受扰的漂移维持和恢复。

[实验视频](video/drift_race_study.mp4) · [视频章节](video/video_chapters.json) · [逐场数据](final/episodes.csv) · [核查记录](final/validation.json)

## 主实验

赛道总宽 1.50 m，附着系数 0.75。自车在 32.15、32.60、33.00、33.55、34.10、34.65 m 六个桩号起步，每个桩号搭配 0.55、0.65、1.15、1.70 m 四个初始落后距离。对手沿抓地赛车线行驶，起步时速度为自车的 0.90 倍，后续按同桩号的参考速度缩放。所有方法在同一场景中收到相同的对手轨迹预测。

当自车整车位于对手前方、中心进度差至少 0.52 m，且条件连续保持 0.40 s 时确认超车。每场在首次确认时立即停止。确认前有车身接触或越界则结束并标为失败，其余未完成的场次运行到测试段末或时限。主实验的成功时刻与之前以固定终点读数的案例采用不同评价口径。

对于名义布置初始车身间距小于 0.035 m 的场次，保持起步桩号、落后距离和速度，按最小横向偏移规则重新摆车，再给所有方法使用同一物理初态。[修正和公平性核查](final/validation.json)

| 方法 | 成功 / 场次 | 成功率 | 成功时间中位数 |
|---|---:|---:|---:|
| **Drift+Race** | 17 / 24 | 70.8% | 2.84 s |
| 开放侧偏 NLP | 15 / 24 | 62.5% | 2.80 s |
| 纯抓地 NLP | 0 / 24 | 0.0% | — |
| MPPI（热启动） | 0 / 24 | 0.0% | — |
| SGTP 核心适配（热启动） | 0 / 24 | 0.0% | — |
| MPPI（冷启动） | 0 / 24 | 0.0% | — |
| SGTP 核心适配（冷启动） | 0 / 24 | 0.0% | — |
| 赛车线跟踪 | 0 / 24 | 0.0% | — |

Drift+Race 在这组测试中成功场次最多。新增的两次超车均在初始落后 1.70 m 时取得，起点分别为 32.15、32.60 m。两种 NLP 共同成功的 15 场里，完成时间差的绝对值中位数小于 1 ms。

按成功场次排序。成功时间中位数只用各方法成功的场次。各方法的成功集合和计算量有差异，因此时间中位数适合描述各自结果，速度对比以共同成功的场次为准。

- **Drift+Race** 使用有抓地、大侧偏和显式入漂初值的非线性候选库，基于预测的首次有效超车时间选择方案。
- **开放侧偏 NLP** 使用相同的非线性模型、碰撞约束和侧偏上限，从内线、外线、赛车线和抓地热启动搜索。该方法也能自行产生漂移。
- **纯抓地 NLP** 使用同一优化器和约 7° 的侧偏包络。
- **MPPI 与 SGTP 核心适配** 复用本地 SGTP-Racer 的 MPPI 求解器进行滚动采样，使用共同的动力学、赛道和对手。SGTP 核心适配另外使用内外线及跟车辅助候选和采样筛选。热启动版本的预测时域为 3.06 s，每次 640 个样本，初始种子为 731。原始冷启动结果保存在逐场数据中。这里评估的是固定抓地对手下的同车模适配版本。
- **赛车线跟踪** 使用曲率预瞄和车距反馈作为传统参考。

验证范围覆盖 lkarting 这一弯道组合。早期代表案例用作 Drift+Race 的候选初值，纯抓地 NLP 同样使用此前的抓地轨迹。主实验为确定性场景配对，采样法采用单个固定种子。各优化方法的候选构成和求解预算不同。 [汇总数据](final/summary.json) · [配置](final/manifest.json)

## 环境认知与决策更新

起步桩号 33.00 m、初始落后 0.65 m。两组共享真值附着地图和同一抓地对手，起步后前 0.40 s 的状态和控制逐样点一致。在 0.40 s 时，自车位于约 34.29 m，更新组收到前方 35.55–39.15 m 路段附着系数由 0.75 降至 0.46 的信息。两组都从当时的同一实测状态重新规划，只改变送入预测器的附着地图。

| 观察量 | 更新地图 | 沿用名义地图 |
|---|---:|---:|
| 规划预测的超车时刻，自起步计 | 3.23 s | 2.35 s |
| 低附着段内 s≈36.61 m 的实际速度 | 2.42 m/s | 2.79 m/s |
| 物理结果 | 3.21 s 确认超车 | 1.82 s 越界并结束 |

两组都选了漂移候选。更新组降低了低附着段内的速度、调整了走线和超车时机，最小车身分离裕量为 0.024 m，最低赛道余量为 0.122 m。地图消息是仿真输入，重新求解发生在消息到达时的仿真状态。该运行中候选库求解用去约 57–65 s 的墙钟时间。 [逐案记录](perception/surface_00.json)

## 超车后的受扰漂移维持与恢复

单独的控制实验在确认超车后继续运行。参考轨迹在约 2.958 s 完成超车，2.965 s 对同一状态施加横摆角速度 +0.72 rad/s、侧偏角 −3.55° 的状态扰动。反馈组使用每 25 ms 更新的时变状态反馈来跟踪高侧偏参考，再过渡到小侧偏参考。

| 方法 | 扰动后连续漂移 | 开始持续恢复的仿真时刻 | 结果 |
|---|---:|---:|---|
| 漂移参考反馈 | 0.460 s | 3.570 s | 全程未接触或越界，至 4.12 s 观察结束 |
| 立即切到抓地跟踪 | 0.305 s | 3.790 s | 全程未接触或越界，至 4.12 s 观察结束 |
| 原控制开环执行 | 0.268 s | 未恢复 | 3.233 s 越界，侧偏角达 −35.0° |

漂移判据为侧偏角幅值至少 8°、横摆角速度幅值至少 0.45 rad/s、后轴附着利用率至少 0.82。恢复判据要求侧偏角幅值不超过 7°、速度航向误差不超过 0.22 rad、相对参考的横摆角速度误差不超过 0.65 rad/s，持续至少 0.15 s。额外扰动保存在四组回放中。 [代表扰动](recovery/recovery_01.json) · [四组扰动记录](recovery/summary.json)

## 复现

在 `race_drift` 根目录运行。以下命令使用现有的 `.conda/sgtp-racer/bin/python`，确保相邻的 LearningMPCtoDrift 车辆模型仓库、SGTP-Racer 本地代码和 ffmpeg 可用。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
race_python=.conda/sgtp-racer/bin/python
race_code=experiments/drift_window
race_output=/tmp/lkarting-race-study
"$race_python" "$race_code/race_benchmark.py" "$race_output/main" --workers 8
"$race_python" "$race_code/race_strong_baselines.py" "$race_output/main" "$race_output/comparison" --workers 5
"$race_python" "$race_code/race_benchmark.py" "$race_output/spawn_repair" --workers 6 --repair-from "$race_output/main"
"$race_python" "$race_code/race_strong_baselines.py" "$race_output/spawn_repair" "$race_output/spawn_repair_comparison" --workers 5
"$race_python" "$race_code/embodied_perception.py" "$race_output/perception" --pilot
"$race_python" "$race_code/embodied_recovery.py" "$race_output/recovery"
"$race_python" "$race_code/finalize_race_study.py" "$race_output"
"$race_python" "$race_code/render_race_study.py" "$race_output" "$race_output/video"
```
