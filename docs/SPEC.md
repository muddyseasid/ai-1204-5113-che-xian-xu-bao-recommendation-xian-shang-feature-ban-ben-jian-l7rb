# 车险续保推荐线上特征契约与算法规格书

## 1. 业务目标与核心数据流

本系统面向车险续保方案推荐线上特征服务，输入为实时续保特征报文（兼容 `v1` 平铺结构与 `v2` 嵌套核保结构）及核保特征契约版本表，输出为完成跨版本分箱对齐、分布漂移监测、OOD 拒识与多级静态群体兜底补全的模型特征帧。

状态与版本传播主链路：

1. **M1 报文解析（`policy_wire_parser`）**：展平 `v1`/`v2` 报文，识别空值哨兵与超时缺失字段，在变长历史序列动态 Padding 拼批时按有效掩码隔离计算单样本统计量。
2. **M2 核保契约版本表（`actuarial_schema_map`）**：基于 SQLite WAL 维护 `[effective_from, effective_until)` 半开生效区间与 `lock_version` 乐观锁，签发包含 `edition_id` 与 `config_digest` 的只读契约快照。**跨新旧生效窗的混合批次按逐单投保时点定版**：每条报文以自身 `event_ts` 独立解析命中版本，不得共用首单时间定版；批次级 `event_ts` 参数仅作为报文缺失投保时点时的回退。
3. **M3 跨版本分箱桥接（`binning_compat_bridge`）**：消费契约快照，按字段别名与量纲缩放规则对齐 `v1`/`v2` 原始值；仅使用早于 `train_cutoff_utc` 的历史训练折拟合 Out-of-Fold 群体续保先验与 Welford 单趟均值/方差，签发 `binning_digest`。混合批次按命中版本分组，各组使用本组版本的分箱制品对齐。
4. **M4 漂移监测与熔断（`drift_circuit_watch`）**：**不同版本的分箱漂移严格分组独立评估，不得混算**；计算线上批次相对参考分箱分布的 PSI 与 JS 散度，使用温度缩放校准预测置信度，对物理越界或高标准化距离样本触发 `ood_rejected` 与 `OPEN_FALLBACK` 熔断开关。单组样本量低于 `min_sample_size` 时触发小样本护栏：PSI 指标照常上报但熔断结论抑制留痕，防止逐单拆版后单版样本变少导致评估抖动。
5. **M5 分层群体基线兜底（`cohort_fallback_bank`）**：按 `(region_tier, vehicle_class, coverage_plan)` 四级静态基线补全缺失/超时/OOD 特征，并在**该单实际命中**的生效契约下重投影分箱与标准化向量。
6. **M6 配置摘要缓存控制（`underwrite_feat_cache`）**：执行特征派生图环检测，以 `(policy_id, edition_id, config_digest, binning_digest, dag_digest, input_digest)` 作为唯一缓存键，契约升版后自动清退并重建旧帧。
7. **M7 血缘审计台账（`renewal_lineage_db`）**：持久化每一次物化的版本血缘（**逐单记录实际命中的 `edition_id` / `config_digest` / `binning_digest`**）、缓存处置、熔断态与兜底字段清单，支持原子 JSON 报告落盘。

## 2. 标准特征契约

| 标准特征名 | 数据类型 | 单位 | v1 兼容别名与换算 | v2 兼容别名与换算 | 物理合法区间 |
|---|---|---|---|---|---|
| `vehicle_age_years` | `float` | 年 | `car_age_months * (1/12)` | `vehicle.vehicle_age_years * 1.0` | `[0.0, 25.0]` |
| `prior_claims_3y` | `float` | 次 | `claim_cnt_36m * 1.0` | `risk.prior_claims_3y * 1.0` | `[0.0, 15.0]` |
| `annual_mileage_km` | `float` | 公里/年 | `mileage_km * 1.0` | `vehicle.annual_km_wan * 10000.0` | `[0.0, 150000.0]` |
| `ncd_factor` | `float` | 系数 | `ncd_coef * 1.0` | `risk.ncd_factor * 1.0` | `[0.4, 2.5]` |
| `insured_amount_cny` | `float` | 人民币元 | `sum_insured * 1.0` | `policy.insured_amount_cny * 1.0` | `[10000.0, 3000000.0]` |

## 3. 核心数学定义与数值容限

### 3.1 半开区间分箱与生效时间裁决

- 契约生效时间采用严格半开区间 `[effective_from, effective_until)`，时间统一转换至 UTC。两区间交集判定为 `start_a < end_b and start_b < end_a`，重叠即拒绝。
- 数值分箱切点 `[e_0, e_1, ..., e_m]` 要求严格递增：`x < e_0` 归入 `B_UNDERFLOW`，`e_i <= x < e_{i+1}` 归入 `B_{i:02d}`，`x >= e_m` 归入 `B_{m:02d}_TAIL`，缺失值归入独立桶 `B_MISSING`。

### 3.2 Welford 单趟方差与零方差保护

对特征序列 $x_1, \dots, x_n$ 执行单趟在线归约：

$$\delta_k = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)$$

方差取 $\sigma^2 = \max(0, M_{2,n}/n)$，标准化公式为：

$$z(x) = \begin{cases} 0.0, & \sigma^2 \le 10^{-15} \\ \dfrac{x - \mu_n}{\sqrt{\sigma^2 + \varepsilon}}, & \text{otherwise} \end{cases}$$

其中 $\varepsilon = 10^{-8}$ 严格置于平方根内部，在大常数偏移（如 $10^8 + \Delta$）或全常数切片下避免灾难性抵消与除零异常。

### 3.3 防穿越 Out-of-Fold 平滑目标编码

仅纳入满足 `event_ts < train_cutoff_utc` 的历史样本。对属于折 $f$ 的训练样本及其群体键 $c = (\text{region\_tier}, \text{vehicle\_class})$，仅聚合 `fold_id != f` 的样本计算平滑续保率：

$$\hat{p}_{\text{OOF}}(c, f) = \frac{\sum_{j \notin f, c_j=c} y_j + m \cdot \bar{y}_{-f}}{N_{-f, c} + m}$$

### 3.4 PSI 漂移、温度缩放校准与 OOD 拒识

- 分布稳定性指数：$\text{PSI} = \sum_b (q_b - p_b) \ln(q_b / p_b)$，引入概率地板 $10^{-4}$ 防止 $\ln(0)$。
- 温度缩放：在 $\ln T \in [-1.5, 3.0]$ 上通过网格+黄金分割确定性搜索最小化二元 NLL，输出校准后置信度 $\sigma(z / T^*)$ 与校准前后 ECE。
- OOD 拒识：任一特征越出物理合法区间、$|z_i| > 4.5$ 或标准化 L2 距离 $> 6.5$ 时标记 `ood_rejected = true` 并将置信度收紧至匹配群体静默先验。

### 3.5 逐单投保时点定版、分版本漂移评估与小样本护栏

- 续保特征物化入口（CLI `materialize` 与 `POST /api/features/materialize`）对每条报文以其自身 `event_ts`（投保时点）经 M2 半开区间独立解析生效契约；跨生效窗混合批次按命中版本分组对齐与评估，响应中 `mixed_edition_batch=true` 且逐单输出 `edition_assignments`。单版本批次保留旧版顶层 `edition` / `binning_digest` / `drift_report` 字段。
- 漂移评估按版本分组独立进行：每组仅使用本组保单计算实时分箱分布，各组产出独立的 `BatchDriftReport`（`drift_reports[edition_id]`），不同版本的 PSI/JSD 不得混算。
- 小样本护栏：组样本量 $n <$ `min_sample_size`（默认 30）时报告标记 `sample_guard=INSUFFICIENT_SAMPLE`，PSI/JSD 指标照常计算上报，但 PSI 越阈的熔断/告警结论不进入下游裁决，被抑制的熔断特征记录于 `suppressed_tripped_features`；逐样本 OOD 拒识与缺失降级与样本量无关，不受护栏影响。

### 3.6 拼批不变性与空正样本语义

- `batch=1` 与任意混长短 Padding 批次对同一样本的序列统计最大绝对误差要求 $\le 10^{-6}$（实现上严格为 `0.0`）。
- 排序桶全负样本时，返回 `EMPTY_POSITIVE_BUCKET` 状态码并将 `pr_auc`/`ndcg_at_k`/`hit_rate_at_k` 显式置 `None`，同时保留 `naive_accuracy` 供失真警示。

## 4. 兜底层级与原因码

| 兜底层级 | 匹配规则 | 触发场景 |
|---|---|---|
| `L0_NONE` | 无兜底 | 全字段观测完整、回路 `CLOSED`、未触发 OOD |
| `L1_EXACT_COHORT` | `(region_tier, vehicle_class, coverage_plan)` | 精确命中地区+车型+险种群体基线 |
| `L2_REGION_VEHICLE` | `(region_tier, vehicle_class, "*")` | 险种方案为新组合或冷门附加险 |
| `L3_VEHICLE_CLASS` | `("*", vehicle_class, "*")` | 地区层级与险种未单独建档，按车型回退 |
| `L4_GLOBAL_PRIOR` | `("*", "*", "*")` | 未知车型/地区时回退至全局核保静默基线 |
