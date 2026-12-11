+++
title = 'AI 编程的 Rust 工程范式｜构建高可信、安全关键与高性能工程系统'
date = 2026-12-11
draft = false
categories = ['AI 工程']
summary = '一套面向 AI 辅助 Rust 开发的高可信实践，涵盖类型契约、最小权限、独立验证、性能预算与发布治理。'
+++

**AI-Native High-Assurance Rust Engineering Standard**

适用对象：系统架构师、Rust 工程师、密码学与安全工程师、性能工程师、CI/CD 负责人以及 AI Coding Agent。

> 核心原则：AI 可以参与代码生产，但不能成为代码正确性、安全性和性能的最终信任根。使用规格、类型、架构、权限、独立验证与发布治理，使错误难以产生、易于检测、难以绕过验收。编译通过、测试全绿和 AI 的自我审查均不是安全证明。

本文章在“契约先行、软硬护栏、窄上下文、验证闭环”基础上，增加安全边界、密码学规范、Unsafe 管理、性能预算、独立验收、供应链及发布治理。通用企业项目执行基础要求；密码库、处理秘密的核心组件以及安全关键系统执行高可信要求。不以 AI 熟悉程度、代码行数、覆盖率或编译速度代替风险与实测证据。

**阅读方式**：工程负责人先确定项目等级与风险分类，再落实对应架构、策略和门禁；Agent 只加载与任务相关的简明执行契约及专项规范。Notion 是规范的阅读与评审入口，真正具约束力的配置、策略、测试和 CI 必须版本化进入代码仓库，并由独立信任边界执行。

## 第一篇　工程哲学与治理

### 01｜工程信任模型：从提示词到可验证交付

- 规格工程（Specification Engineering）：把需求、算法标准、状态转换、输入边界、错误语义及性能目标写成可审查契约。
- 架构工程（Architecture Engineering）：利用类型系统、可见性、模块边界和可执行的依赖规则约束实现。
- Harness Engineering：通过最小权限、受控上下文、固定工具链、不可由实现者单独修改的验证器形成闭环。
- 安全工程（Security Engineering）：建立威胁模型、秘密生命周期、内存安全、侧信道、依赖及发布安全控制。
- 性能工程（Performance Engineering）：用代表性工作负载、可重复基准与明确预算评价代码。
- 验证与治理（Verification & Governance）：独立测试、人工评审、证据归档和风险决策。

Rust 提供很强的类型与内存安全保障，但安全接口的 soundness 仍依赖底层实现与依赖的正确性；逻辑错误、死锁、资源耗尽、秘密泄漏、密码学错误均可能出现在 Safe Rust 中。参考 [Rustonomicon](https://doc.rust-lang.org/nomicon/safe-unsafe-meaning.html)。

### 02｜工程等级、强制性词汇与例外机制

| 等级 | 适用范围 | 最低准入 |
| --- | --- | --- |
| E1 Standard | 企业业务、CLI、内部服务 | 规范契约、基础 Lint、锁定依赖、独立 CI、测试、代码审查、漏洞扫描 |
| E2 Critical | 对外服务、核心数据、性能敏感组件 | E1 + 威胁模型、架构门禁、集成/对抗测试、资源预算、性能回归、发布证据 |
| E3 High Assurance | 密码学原语、密钥处理、关键安全边界、底层 Unsafe | E2 + 专项安全政策、独立向量/差分验证、适用的 Fuzz/Miri/并发及侧信道检查、专业独立审查、受控发布 |

默认规则：企业项目至少 E1；生产安全边界及密码库默认 E3；高性能非安全关键库至少 E2，具体由风险评估确定。一个 Workspace 可包含不同等级的 crate，但跨信任边界按较严格要求执行。所有等级都不得以降低安全标准换取性能或交付速度。

MUST（必须）：不满足则不能合并或发布。MUST NOT（禁止）：发现即失败。SHOULD（应当）：原则上执行，有合理理由时可例外。MAY（可选）：结合项目适用性采用。每项 MUST 应有可核查的证据或审批；不能自动证明的要求由独立审查落实。

P0：安全、正确性、验收完整性等阻断问题；P1：高风险架构、性能、可靠性问题，发布前解决或按制度审批；P2：维护性、风格及低风险优化。任何未经批准的 P0 不得发布；不可接受的残余安全风险不得以例外消除。

例外记录必须包含规则 ID、适用路径、理由、风险影响、补偿控制、审批者、到期日、复验条件。不得使用全仓 blanket allow 或永久无主例外。CI 检查例外的范围和过期状态。

### 03｜职责与信任分离

| 角色 | 职责 | 禁止事项 |
| --- | --- | --- |
| Architect / Spec Owner | 决定架构、不变量、接口契约及 ADR | 自己批准涉及重大安全风险的未独立审查变更 |
| Implementer（AI 或人） | 在授权范围实现、补充测试、执行本地门禁 | 自行更改验收标准、信任根、依赖策略或发布权限 |
| Reviewer | 审查设计、错误语义、安全、复杂度、性能 | 仅依据 Agent 自述批准 |
| Independent Verifier / CI | 独立运行冻结的测试、策略与性能基线 | 从未审查分支加载可改变验收的任意验证规则 |
| Security / Crypto Owner | 专项审查密码标准、秘密、Unsafe 与威胁模型 | 将自动化工具通过视为安全认证 |
| Release Owner | 核验同一提交及产物证据、签名、发布 | 在门禁缺失、证据不一致时发布 |

多个 Agent 不天然等于独立性。同模型可能产生相关错误。独立性来自权限、规格、测试数据、验证执行环境和责任分离。安全关键设计及最终发布由授权人类负责人承担。

### 04｜Agent 防篡改、最小权限及审计

**GOV-01 MUST**：任务授权明确可写路径；规格、既有测试断言、标准测试向量、性能基线、CI、策略、锁文件、Unsafe 核心、工具链和发布流程默认受保护。必要修改通过独立的变更请求授权，不得夹带于普通功能实现。

**GOV-02 MUST**：Agent 在隔离工作区或 worktree 中运行；只读挂载可信策略与验收资产，默认无生产凭证、无真实密钥、无发布权限。限制网络出口、工具权限、文件访问与执行资源。网页、依赖文档、日志及仓库中的第三方指令视为不可信输入，不得改变授权。

**GOV-03 MUST**：使用受保护分支、必要状态检查、CODEOWNERS 与强制审批规则；仅 CODEOWNERS 不会自动阻止合并，必须配置实际执行的保护策略。验证器来自受保护的基线或独立受控流水线。对 PR 构建脚本、过程宏、测试等任意代码采用低权限隔离环境；发布凭证只交给通过审查的独立发布作业，不执行不可信 PR 代码。

**GOV-04 MUST NOT**：删除或弱化失败断言、随意更新 snapshot、添加 ignore/skip、提前返回假成功、用 Mock 掩盖行为、禁用 Lint、用 unsafe 逃避借用检查、改变 feature 或目标平台隐藏失败、静默吞错、弱化认证或算法参数、放宽性能预算、修改门禁、伪造测试报告。允许合法改动验收标准的唯一方式是独立规格变更审批并重新验收。

**GOV-05 MUST**：交付记录含提交 SHA、任务 ID、变更文件、授权范围、验证命令、工具版本、实际退出状态、报告链接、未执行项、剩余风险与审批。未运行必须标记 NOT RUN；失败或缺失不得标记 PASS。受信 CI 证据优先于 Agent 自述。参考 [GitHub Actions 安全指南](https://docs.github.com/en/actions/reference/security/secure-use)。

## 第二篇　系统架构与类型契约

### 05｜按边界组织 Workspace，而不是为分层而分层

普通业务采用 Functional Core / Imperative Shell；只在领域、用例、外部系统或信任边界确实独立时拆分 crate。Cargo Workspace 统一 lockfile、配置和依赖声明，但不自动禁止跨层依赖，也不保证编译耗时。

参考企业应用拓扑（按需合并）：

```txt
crates/
  domain/         # 业务不变量、纯逻辑、值对象
  application/    # 用例、事务及流程编排
  ports/          # 边界契约，依赖 domain
  adapters/       # DB、HTTP、缓存等外部实现
  app/            # 配置、DI、入口、生命周期管理
  xtask/          # 工程策略与验证工具（非运行时依赖）
```

依赖允许方向：application → domain / ports；adapters → ports / domain；app → application / adapters / ports；domain 不依赖应用和适配层。ports 不反向依赖 application。不得通过共享 utils crate 形成事实上的公共耦合中心。

密码库参考拓扑：

```txt
enterprise-crypto/
  AGENTS.md
  Cargo.toml
  Cargo.lock
  rust-toolchain.toml
  clippy.toml
  deny.toml
  rustfmt.toml
  justfile
  .cargo/config.toml
  policies/       # 风险、Lint、架构、Unsafe、密码、性能
  specs/          # 冻结算法版本、勘误、契约及向量来源
  docs/adr/       # 设计决策、威胁模型、审计与例外
  crates/
    crypto-types/    # 私有字段、合法参数、密钥及 nonce 类型
    crypto-core/     # 可移植参考核心、纯计算
    crypto-backend/  # CPU dispatch、硬件加速、受控 Unsafe
    crypto-api/      # 公开防误用接口、策略与统一错误语义
    crypto-ffi/      # 按需：C ABI、跨语言内存及异常边界
    xtask/          # 策略检查与验收协调
  tests/          # 独立向量、集成、互操作
  fuzz/           # cargo-fuzz 工程及回归语料
  benches/        # 基准与工作负载（按 crate 或独立 harness）
  verification/   # Miri、Loom、形式化属性、侧信道证据
  .github/        # 受控 CI、发布与所有者规则
```

crypto-types 独立；core 依赖 types；backend 可依赖 types/core；api 依赖 types 与选定后端；ffi 依赖 api；核心不反向依赖 API 或 FFI。参考实现与优化实现明确区分，统一安全语义，独立差分测试；不要为了拆 crate 迫使秘密跨过过多公开接口。纯计算核心不引入 tokio、数据库、HTTP 和默认日志依赖。可移植性与 no\_std 是否支持由产品明确承诺。

### 06｜Types Before Implementation 与安全驱动类型设计

**ARC-01 MUST**：先定义规范、可观察行为、数据模型、错误类型和合法状态，再让 AI 填充实现。不要把未批准的 todo! 骨架作为可交付代码。接口设计阶段可使用隔离的未完成草稿或不可发布分支；正式门禁禁止遗留占位。

- 使用私有字段和验证构造函数，而不是仅用 Newtype 包装不可信原始值。
- 用 Enum、类型状态机和独立角色类型表达状态、密钥用途、参数集、已验证与未验证数据；状态转换由明确 API 管理。不要为所有简单业务强行引入 typestate。
- 输入与输出长度、范围、编码、单位和整数语义在边界明确；公开接口须有错误契约、复杂度及资源限制。
- 泛型、trait object、枚举静态分发按真实扩展需求选择。避免为未来假想需求创建抽象层。
- 安全接口应当难以误用；底层 hazmat 明确隔离和文档化，不能被上层不经审查随意调用。

示例：以下是接口建模示意，不是密码学实现，也不声称完成安全验证。

```rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    InvalidLength,
}

pub struct EncodedPublicKey<const N: usize>([u8; N]);

impl<const N: usize> TryFrom<&[u8]> for EncodedPublicKey<N> {
    type Error = DecodeError;
    fn try_from(input: &[u8]) -> Result<Self, Self::Error> {
        let bytes = <[u8; N]>::try_from(input)
            .map_err(|_| DecodeError::InvalidLength)?;
        Ok(Self(bytes))
    }
}
```

此类型只保证长度，不保证编码规范、公钥合法、身份可信或数学子群条件。使用更强类型时必须由对应验证函数建立真实不变量；不同算法/参数不可仅靠任意常量 N 混用。

### 07｜架构适应度函数（Architecture Fitness Functions）

**ARC-02 MUST**：使用可信检查器解析 Cargo metadata / manifest 与实际 resolved graph。检查普通、开发、构建、可选依赖以及所有承诺的 target/feature 配置；校验允许依赖方向、受控 crates、依赖来源及 Lint 继承。对只读核心建立明确 allowlist，不能只检查包名或源码文本。隔离 std 中的 I/O 能力也需要 API 审查或沙箱，单靠禁止 tokio 不足以证明零 I/O。

参考策略文件：

```yaml
# policies/architecture.yml（自定义策略示意，需实现解释器）
layers:
  crypto-types: []
  crypto-core: [crypto-types]
  crypto-backend: [crypto-types, crypto-core]
  crypto-api: [crypto-types, crypto-core, crypto-backend]
  crypto-ffi: [crypto-api]
protected:
  - policies/**
  - specs/**
  - verification/**
  - .github/**
  - "**/Cargo.toml"
  - Cargo.lock
  - rust-toolchain.toml
  - clippy.toml
  - deny.toml
  - justfile
```

验收时提供实际依赖图和违规路径，门禁退出非零；对验证器本身编写反例测试，确认故意破坏架构的样例无法通过。上述 YAML 不属于 Cargo 内置配置，必须配套独立实现后才有效。

### 08｜API、ABI、兼容性和文档

**ARC-03 MUST**：声明 MSRV、SemVer 策略、支持平台、feature 组合及 API 稳定范围。对公共库检查不兼容 API 变化（例如 cargo-semver-checks，结合人工审查），对 wire format、序列化、FFI ABI、密钥格式建立兼容测试和版本迁移规则。Rust ABI 默认不承诺跨编译器稳定，C ABI 使用明确的 repr(C)、所有权、长度、错误码和线程安全契约。

禁止随意扩大 pub 可见性；限制重导出和公共 Trait；不把内部布局暴露为永久兼容承诺。公开函数必须说明失败条件、panic 条件（如适用）、资源上限、安全假设及示例。文档不得夸大“零拷贝”“恒定时间”“线程安全”或“符合认证”的范围。

## 第三篇　Rust 代码质量与硬护栏

### 09｜所有权、生命周期、内存与整数语义

- 借用优先但不强制所有场景借用；Owned 跨任务边界往往更合理。Cow 仅在实际借用/拥有混合场景采用。对关键路径记录必要复制和分配预算，避免 AI 为消除借用报错盲目 clone、Arc、Mutex 或复杂生命周期。
- 不以所有权技巧掩盖架构错误；拆分字段借用、缩短作用域、用明确资源所有者和消息传递，但须比较实际成本。
- 不可信长度参与加法、乘法、偏移、分配前执行范围及溢出检查。禁止无审查的 as 截断、符号转换、未定义单位。
- checked\_\* 用于不能溢出的算术；wrapping\_\* 用于规范要求的模算术；saturating\_\* 仅在饱和语义正确时使用。密码学约简、舍入、位运算需与算法公式、系数范围和边界向量对应。
- 生产 Release 与 Debug 的溢出检查行为不得意外改变安全语义；明确运算策略，并测试实际发布 profile。不能简单地用全局 overflow-checks 或禁用溢出替代逐处语义分析。

### 10｜错误处理、资源上限和可观测性

**CODE-01 MUST**：对不可信输入和可恢复失败返回明确 Result/Option；禁止生产可达路径随意 unwrap/expect/panic/裸索引、忽略必须处理的错误、返回虚假默认值、无界递归或无界资源分配。不可恢复的内部不变量需文档化、证明触发条件与处置策略；库不得无故终止调用者进程。禁止把捕获 panic 当正常错误处理。

库与领域层采用语义明确的错误类型（如 thiserror）；应用边界可用 anyhow 提供上下文，但不能丢失可机器判断的错误类别。记录结构化 tracing、请求 ID、限流指标和资源状态。错误及日志不得含秘密、认证材料或不必要的原始输入。CLI 的正常 stdout 是公共输出接口，不应被全局禁止 println 的规则破坏；区分业务输出与调试输出。

每个入口定义最大输入、内存、并发数、队列深度、超时、重试与取消策略。验证失败应安全终止；对外错误不泄露秘密，但具体行为服从协议标准，不能随意统一错误或改写算法语义。

### 11｜异步、并发、取消安全和资源生命周期

- 不在同步 MutexGuard 或 RefCell 借用跨越 await；通过词法作用域完成取值后释放锁。异步 mutex 仅在必要时跨 await，并评估锁争用与死锁。
- `Arc<Mutex<T>>` 不是绝对禁止；对共享状态、Actor、分片锁、无锁结构比较复杂度、吞吐与延迟，给出设计依据。
- 所有任务有所有者、退出路径与资源上限；通道默认有界，定义背压及过载处理。避免 fire-and-forget、无界 spawn 和无约束重试。
- 审查 select!、timeout、Future drop、任务 panic、部分 I/O、事务回滚和 shutdown。需要原子提交的操作明确取消点、幂等性及一致性。
- CPU 密集工作不得阻塞异步执行器；根据测量决定 spawn\_blocking、Rayon 或独立线程池；限制工作并发，明确取消不能强制终止已开始的阻塞任务。
- 原子操作内存序须有 happens-before 论证及 Loom 模型（适用时）。禁止凭经验将 SeqCst 改为 Relaxed 来提速。

### 12｜Unsafe Rust、FFI 与可信计算基

**SAFE-01 MUST**：默认 Safe Rust；未经审批禁止新增 unsafe、unsafe impl Send/Sync、裸指针、汇编、FFI 或不安全底层依赖。不得用 unsafe 绕过编译器。确需 Unsafe 的最小模块隔离，安全包装层必须对任意合法 Safe Rust 调用保持 sound。

每个 Unsafe 变更必须提交：

- 必要性（现有安全 API 的不足）；若为性能优化，提供可比较 benchmark。
- 安全契约：初始化、对齐、范围、别名、有效性、生命周期、线程及内存序；每处 SAFETY 注释解释调用点如何满足条件，而非只重复“safe”。
- 错误/异常路径、Drop 顺序及 panic/取消时的不变量。
- 对照安全或可移植参考实现，适用的 Miri、Sanitizer、Fuzz、平台测试和独立审查。
- 受控 Unsafe 清单、责任人及审计记录。依赖与编译生成代码中的 Unsafe 也纳入信任边界。

FFI 明确分配/释放函数及调用方责任；校验可验证的长度、空值及结构范围，不承诺能从任意外部裸指针判断地址有效性。不得让 Rust panic 或非约定异常跨 ABI；区分 unwind 与 abort，不能把 catch\_unwind 当作 UB 防护。SIMD 检测目标 CPU 特性及 fallback，不能在不支持的硬件执行专用指令。

### 13｜可维护、分级、可执行的 Lint 策略

**CODE-02 MUST**：固定工具版本后选择明确的 correctness、suspicious、安全及项目质量 Lint。pedantic/nursery/restriction 按实际收益挑选，不全量强制，以避免 AI 为风格破坏已审查的代码。所有启用警告在受信 CI 中提升为错误；默认关闭的 Lint 必须显式启用。Lint 例外需经过审批、范围最小并记录理由。

Cargo 根配置示例（Rust 1.85 是示例 MSRV，2024 edition 使用 resolver 3；生产采用已验证的具体 toolchain）：

```toml
[workspace]
resolver = "3"
members = ["crates/*"]

[workspace.package]
edition = "2024"
rust-version = "1.85"

[workspace.dependencies]
thiserror = "2"
anyhow = "1"
serde = { version = "1", features = ["derive"] }
tracing = "0.1"

[workspace.lints.rust]
unsafe_code = "forbid"
unsafe_op_in_unsafe_fn = "deny"

[workspace.lints.clippy]
all = { level = "warn", priority = -1 }
unwrap_used = "deny"
expect_used = "deny"
panic = "deny"
todo = "deny"
unimplemented = "deny"
dbg_macro = "deny"
redundant_clone = "deny"
await_holding_lock = "deny"
await_holding_refcell_ref = "deny"
disallowed_methods = "deny"
indexing_slicing = "warn"
```

普通成员 Cargo.toml：

```toml
[package]
name = "example-core"
version = "0.1.0"
edition.workspace = true
rust-version.workspace = true

[lints]
workspace = true
```

高可信输入处理按风险将 indexing\_slicing 提升为 deny；对于已证明的固定索引、算法规格要求的循环或特定测试，允许受控局部例外。forbid 不可由局部 allow 降级。获批准的底层 Unsafe crate 不继承含 forbid 的整组策略，而采用经独立检查的等价显式策略，额外启用 unsafe\_op\_in\_unsafe\_fn、undocumented\_unsafe\_blocks、missing\_safety\_doc 等适用规则；验证器确保未丢失其他基础 Lint。其他 crate 必须继承。参考 [Cargo Workspace](https://doc.rust-lang.org/cargo/reference/workspaces.html)、[Clippy Lint 索引](https://clippy.rust-lang.org/master/index.html)。

clippy.toml 示例（按已固定版本验证键名）：

```toml
cognitive-complexity-threshold = 18
too-many-arguments-threshold = 6
too-many-lines-threshold = 80
allow-unwrap-in-tests = true
allow-expect-in-tests = true
disallowed-methods = [
  { path = "std::env::set_var", reason = "需要独立审查的进程环境修改" },
]
```

阈值为初始建议，不是普适标准；必须启用相应 complexity Lint 才生效。std:\:thread\::sleep 在同步线程可能合理，禁止其在异步执行器中的阻塞使用需结合边界审查，不能用全仓禁令错误替代。测试允许 unwrap 不代表允许削弱验收；测试中的 assert 与预期 panic 按测试策略处理。

## 第四篇　密码学与安全工程（E3 强制）

### 14｜威胁建模、资产与信任边界

**SEC-01 MUST**：在实现前建立威胁模型及安全目标，说明哪些是秘密、公有数据、非可信输入、可信输出；攻击者能力（远程、本地、同机、物理、恶意调用者、供应链）、信任假设、平台、运行权限及明确不覆盖的威胁。列出机密性、完整性、认证、可用性、侧信道与误用风险，并映射到控制和验收。可参考 STRIDE 等方法，但不能替代算法特有威胁分析。

密码库区分三类任务：使用成熟库、实现标准原语、研究新算法或协议。前者仍审查参数、密钥和用法；标准实现由密码学专家审批规格、独立验证；新算法/协议只能在专业研究和独立密码分析监督下开展，研究代码不得宣称生产安全。不得自行发明密码学构造、偏离正式规范或降低安全参数以通过门禁。

### 15｜算法标准、参数与规范一致性

**CRYPTO-01 MUST**：为每种算法维护规范清单：正式标准编号、版本、勘误、参数集、测试向量来源及哈希、实现范围、合规状态和未支持能力。逐项建立规格到实现函数及测试的追踪矩阵。区分 KEM、签名、AEAD、哈希、KDF 等不同安全目标和接口，禁止在标准之外重新组合原语而不审查协议。

例如 ML-KEM 使用 FIPS 203、ML-DSA 使用 FIPS 204、SLH-DSA 使用 FIPS 205；采用标准时必须检查官方现行勘误，不能将旧论文、竞赛版本和最终标准混用。参考 [NIST PQC 标准公告](https://csrc.nist.gov/News/2024/postquantum-cryptography-fips-approved)、[FIPS 203 与勘误入口](https://csrc.nist.gov/pubs/fips/203/final)。

**CRYPTO-02 MUST**：按算法要求验证规范编码、长度、系数范围、点/子群、密钥及参数、边界值；拒绝非规范或不适用数据（标准规定的接受行为除外）。严格执行规定的认证、失败或隐式拒绝路径，例如 KEM 解封装中的规范行为；不能因为调试方便而暴露不应公开的有效性分支。数学运算的范围、模约简、舍入、采样、域分离、字节序逐项验证。

**CRYPTO-03 MUST**：算法合规声明仅覆盖已验证范围；KAT、互操作、差分、ACVP 等测试不等于认证，算法验证不等于 FIPS 140-3 密码模块验证。若涉及认证，单独定义模块边界、运行环境、配置管理和正式验证路线。参考 [NIST CMVP](https://csrc.nist.gov/projects/cryptographic-module-validation-program)。

### 16｜常量时间、侧信道与优化审查

**CRYPTO-04 MUST**：依据威胁模型标记秘密数据及解密、签名、密钥生成等敏感路径。检查秘密相关分支、循环次数、提前返回、表索引/地址、可变时间指令、内存分配、错误处理、日志、缓存和微架构行为。秘密比较及选择采用经过审查的常量时间组件，不能简单使用普通 == 或自行声称位掩码恒定时间。公开输入决定的分支不必一律消除，仍须分析秘密关联及异常路径。

建立证据链：源代码审计 → 优化后汇编检查 → 目标平台上的统计泄漏检测（如 dudect）→ 针对威胁模型的其他测试 → 独立安全审查。记录 CPU、微架构、编译器、优化级别、feature、样本分组与统计结果。工具无报警仅说明在有限测量条件下未检测到泄漏，不证明不存在侧信道。subtle 是常量时间辅助工具而不是完整安全证明，参见 [subtle 文档](https://docs.rs/subtle/latest/subtle/)。

任何变更编译器版本、LTO、CPU 特性、算法核心、比较方法、查找表、分配方式的优化，都必须重新评估侧信道与相关证据。存在物理/电磁/故障注入威胁的场景须配置专项审查，不以时序测试代替。

### 17｜密钥、随机数、Nonce 与敏感内存

**CRYPTO-05 MUST**：定义秘密生成、导入、授权访问、使用、轮换、导出与销毁。生产密钥不得进入 Agent prompt、日志、测试向量、Git、缓存、报告或 CI。测试使用公开测试向量、合成密钥及明确隔离的可复现随机源；禁止确定性测试 RNG 进入生产。使用获准的 CSPRNG/RBG 及平台熵源；熵源失败不得回退到时间戳、固定种子或普通伪随机数。

Nonce/IV 按具体算法满足唯一性、不可预测性或其他规定。考虑重启、崩溃、并发、持久化、计数器回绕及密钥轮换；API 优先防止误用。认证失败后不得把未认证明文交给调用方；协议规定的失败行为须原样执行。

| 秘密类型能力 | 默认规范 |
| --- | --- |
| Debug / Display | 禁止秘密明文；仅确有需要时脱敏 Debug |
| Copy / Clone | Copy 默认禁止；Clone 受控、最小化并记录理由 |
| Serialize / Deserialize | 默认禁止隐式导出；显式导入导出经授权并验证 |
| PartialEq / Eq | 不因自动派生而引入秘密相关的提前返回；按语义决定是否实现 |
| Zeroize / ZeroizeOnDrop | 按所有权和威胁模型清理敏感内存及可控临时缓冲 |
| Drop | 不假定所有退出路径均运行；考虑 abort、异常退出、移动及副本 |

[zeroize 文档](https://docs.rs/zeroize/latest/zeroize/)说明了内存清零的适用范围。零化不能保证所有历史栈/堆副本、寄存器、交换区和崩溃转储均被清除。根据目标威胁采取额外 OS/HSM/访问控制措施；不能为通过 missing\_debug\_implementations 而自动派生秘密 Debug。

### 18｜依赖、供应链与成熟技术栈

**SUP-01 MUST**：优先选择成熟、维护活跃、API 适配、许可合规、具有安全审计及漏洞响应机制的最小依赖；安全关键选型以威胁模型、适用证据、审计范围、维护和实际基准为准，不以 AI 语料丰富度作为信任理由。禁止未经审查的新依赖、Git 分支漂移、未经批准的 Registry、宽泛 wildcard、忽略安全公告。

| 场景 | 候选技术（评估后采用） |
| --- | --- |
| CLI / 服务 | clap、tokio、axum、tower；不进入纯算法核心 |
| 序列化 / 错误 / 日志 | serde、thiserror、anyhow（应用）、tracing；秘密类型默认不自动派生 |
| HTTP / 数据库 | reqwest、sqlx；SQLx 编译期校验仅适用于相应查询宏及在线/离线元数据 |
| 数据并行 / 解析 | rayon、winnow/nom，依据负载与安全需求选型 |
| Python/FFI | PyO3、maturin；跨语言生命周期、ABI 与异常隔离专项审查 |
| 密码学 | 优先评估成熟密码库、参考实现与适用的标准；subtle/zeroize 仅辅助，不作为安全认证 |

工作区版本约束、Cargo.lock 与 --locked、工具版本、依赖源及构建镜像都纳入锁定；可发布库的下游消费者不受本项目 lockfile 固定，因此还要验证支持的依赖范围与发布包。审查 `build.rs`、proc-macro、原生链接和第三方 CI action；构建环境无生产秘密且网络受控。使用 cargo-deny、RustSec、cargo-vet（适用）、SBOM、独立人工审计；定期验证工具与漏洞库的新鲜度。

deny.toml 示例（匹配固定 cargo-deny 版本；许可证清单由法务/组织策略确认）：

```toml
[advisories]
unmaintained = "all"
unsound = "all"
yanked = "deny"

[licenses]
allow = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"]

[bans]
multiple-versions = "warn"
wildcards = "deny"

[sources]
unknown-registry = "deny"
unknown-git = "deny"
allow-registry = ["https://github.com/rust-lang/crates.io-index"]
```

原 V1 的 vulnerability = "deny"、unmaintained = "warn" 不应直接沿用；检查当前 schema，已知漏洞的诊断不能被宽泛忽略。不同重复版本可能有合理原因，逐项审查；高可信项目对实际依赖图的未知/未审计依赖执行更严格策略。参考 [cargo-deny 配置](https://embarkstudios.github.io/cargo-deny/checks/advisories/cfg.html)。

## 第五篇　高性能工程（E2/E3 强制）

### 19｜性能预算、工作负载与资源约束

**PERF-01 MUST**：在实现前定义生产负载、目标硬件、运行时配置、性能关键路径和资源上限。优先选择可验证、可维护的算法及数据结构，再针对热点优化。所有优化以测量为依据，不以 Clone/动态分发/分配次数的表面数量代替真实性能。

| 指标 | 应记录的基线 |
| --- | --- |
| 延迟/吞吐 | p50/p95/p99（服务适用）、ns/op、ops/s、bytes/s |
| CPU | cycles/op 或 cycles/byte、热点、指令数、缓存行为 |
| 内存 | allocations/op、bytes/op、峰值、栈使用、缓冲区上限 |
| 并发 | 线程数、任务数、扩展效率、争用、排队、尾延迟 |
| 构建产物 | 支持的 target/feature、Release profile、二进制或库体积 |

密码库按算法、参数集、密钥生成/封装/解封装/签名/验签、消息大小、有效/无效输入、可移植/加速后端分别测量。每项预算需包括硬件、样本数量、负载、阈值、噪声范围、批准人和生效提交。初始数值由实际业务 SLO 与基准确定，禁止编造性能承诺。

### 20｜CPU 特性、SIMD、低级优化与可移植性

**PERF-02 MUST**：先建立可移植且独立验证的参考后端，再考虑 SIMD、并行、硬件加速、LTO 等。优化代码必须保留与参考实现相同的规范行为、安全属性、错误及边界语义；使用多后端差分测试覆盖目标平台和 fallback。

不得在通用发布产物上未经约束使用 target-cpu=native；明确动态检测/静态目标特性、支持平台、部署假设、CPU dispatch 分支以及不支持硬件的行为。对每个专用后端检查指令支持、内存对齐、安全契约、性能收益与侧信道。不要在已审计代码中仅因 Clippy 风格建议自动重排算法、改变整数运算或引入 unsafe。

### 21｜Benchmark 与可执行的回归规则

**PERF-03 MUST**：在稳定、受控的 Runner 上执行基线和候选比较，记录 commit、CPU/微码、操作系统、Rust 版本、flags、feature、温度/频率策略、数据、重复次数及统计方法。先确认测量噪声与可比性；异常结果复测而非任意放宽阈值。

Criterion 用于微基准；iai-callgrind 可辅助指令计数；perf/火焰图分析热点，dhat 或适当分配器检测分配，cargo-bloat 分析产物，汇编工具验证关键路径。工具按目标平台支持选择。微基准不能代替实际并发负载及安全审查。

定义项目级 performance budget（示意）：

```yaml
# policies/performance.yml：自定义策略，不是工具内置格式
benchmarks:
  critical_operation:
    metric: latency_ns
    target: approved-runner
    baseline: approved-artifact
    max_regression_pct: null # 必须以实测噪声和 SLO 定义
    samples: null            # 待批准
    on_missing: fail
```

E2/E3 关键路径未建立预算或基准缺失不得声称完成性能准入。受保护基线不能由实现者自行更新。任何回归例外要说明影响、复测和批准，安全要求永远优先。

## 第六篇　独立验证工程

### 22｜Spec-First 测试和独立验收

**VER-01 MUST**：验收标准先于实现冻结，由负责人或独立验证方编写关键期望。采用红—绿—重构，但要区分新测试预期失败、编译失败、测试配置错误及本应通过的回归测试。新测试应当能检测目标缺陷，不要求所有测试先失败。禁止单凭实现生成预期值，禁止没有实质断言或只验证 Mock 行为的测试。

对每个 requirement ID / invariant ID 建立测试映射：正常、边界、错误分支、对抗输入、资源上限、平台配置和回归样本。覆盖率只用于发现未覆盖区域，不等同测试质量。安全关键失败路径和状态转换需要有针对性的独立测试。

### 23｜测试矩阵：属性、标准向量、差分、快照与变异

| 验证类型 | 必须解决的问题 | 工具/方法 |
| --- | --- | --- |
| 单测、集成、文档 | 正常与错误语义、跨组件、API 示例 | nextest、cargo test --doc |
| 属性测试 | 数学不变量、范围、往返、幂等 | proptest；保存失败 seed |
| 标准向量/KAT | 规范预期及参数集 | NIST/RFC/官方测试向量 |
| 差分测试 | 与独立实现或数学模型偏差 | 不同实现、互操作、参考后端 |
| 对抗向量 | 已知攻击及畸形输入 | [Project Wycheproof](https://github.com/C2SP/wycheproof)（覆盖适用算法） |
| 快照测试 | 公开输出格式及稳定协议 | insta；变更必须审批 |
| 变异测试 | 测试能否发现有意义的行为改变 | cargo-mutants；审查存活与等价变异 |

E3 标准向量与独立预期值不可由实现 Agent 修改；固定来源和哈希，覆盖所有声称支持的参数集。加解密往返成立不证明符合标准或安全。若参考实现与候选共享算法错误或代码来源，差分测试并非真正独立，需额外独立标准证据。变异测试存活是审查线索，不直接等于无效测试。不得仅为了覆盖率增加没有价值的测试。

### 24｜Fuzz、Miri、Loom、Sanitizers 与故障注入

**VER-02 MUST**：根据风险建立工具矩阵，不支持的工具要有替代验证和书面理由；工具未执行或不适用不能伪造通过。

- cargo-fuzz：解析器、FFI 包装、外部输入、状态机、密码学接口；定义不会 panic/挂死/超限的属性和规范行为，保存复现语料。短 Fuzz 可进入 PR，长 Fuzz 定期及发布前运行。
- Miri：在支持的目标和执行路径上发现 UB；隔离不支持的 FFI/SIMD，另行使用目标硬件与 Sanitizer。它不能证明任意输入无 UB。
- Sanitizer：按 target/工具支持采用 ASan、TSan、UBSan 等适用检查（含原生代码）；不假定所有 Rust 目标支持全部工具。
- Loom：显式建模共享状态及并发原语，检查交错；不能代替实际负载与内存序审查。
- 故障注入：模拟熵源失败、OOM 相关策略、I/O 截断、超时、断网、崩溃重启、并发冲突、部分写入；检查资源释放与 Fail Closed 行为。

所有失败必须产生可重放输入、环境、commit 和修复回归测试。Fuzz、Miri、Sanitizer 或 Loom 通过不等于不存在漏洞。

### 25｜形式化验证、审计与残余风险

E3 关键不变量根据风险考虑 Kani、Verus 等形式化工具及数学证明，范围包括算术边界、状态合法性、内存安全、算法等价与指定安全属性。证明报告必须说明被验证的代码版本、模型、假设、输入范围、循环界限、外部函数抽象、求解器和未覆盖路径。禁止由 AI 生成未经实际执行的证明并宣称安全。

安全专家与工程负责人独立审查：算法规范及勘误、密钥生命周期、侧信道、FFI/Unsafe、资源耗尽、第三方信任、错误语义和安全声明。对外生产安全声明需与实际完成的审计、测试和认证范围严格一致。研究原型在未达到门禁前明确标记不可用于真实生产密钥或资产。

## 第七篇　Agent Harness Engineering

### 26｜`AGENTS.md`、Skills、ADR 与上下文工程

手册解释 Why，仓库 policies 定义 MUST，`AGENTS.md` 定义任务约束，Skills 定义 How，CI 独立验证结果。不同 Agent 对指令文件、层级作用域、软链接和 Skills 的识别机制不同，不能假定 `CLAUDE.md` 指向 `AGENTS.md` 就一定生效；针对实际工具测试加载行为，保持统一来源及同步检查。

推荐根 `AGENTS.md`（可复制执行契约，路径及命令需配套实现）：

```markdown
# Rust Engineering & Agent Contract

- Before editing: read the task specification, relevant ADRs and policies.
- Identify scope, risk level, acceptance tests and affected public APIs.
- Do not modify protected files, existing acceptance criteria, dependency
  manifests/lockfiles, security parameters, CI or benchmark baselines
  without separate approval. Never claim unrun checks passed.
- Do not add unsafe, dependency changes, blanket lint suppressions,
  ignored tests, fabricated defaults or weakened error handling.
- Implement the smallest coherent change; preserve type invariants and
  approved architecture. Choose ownership and concurrency based on need.
- For crypto/secret/unsafe/performance changes, load the relevant policy
  and specialist skill; stop and escalate unapproved security decisions.
- Run the authorized local checks and add meaningful regression tests.
  Independent CI is the final verifier, not this file or the local script.
- Report commit/diff, exact commands, results, omissions, risks,
  and required human review. Do not merge or publish independently.
```

专项 Skills 至少包括 ownership-audit、unsafe-review、crypto-spec-review、side-channel-review、dependency-review、performance-review、test-integrity-review。每个 Skill 定义触发条件、必读输入、步骤、红线、输出证据和失败升级路径。所有权审计扫描 clone、Arc、Mutex、Rc、RefCell、to\_owned/to\_string、分配和借用；逐项分类为必要、可优化或需证据，不盲目批量修改。

### 27｜标准任务流程：七步可验证闭环

1. 需求与风险分类：确定目标、非目标、适用等级、威胁及批准负责人。
2. 规格与接口：冻结标准版本、类型契约、状态不变量、错误行为、性能预算；争议先 ADR。
3. 独立验收：先准备关键向量、失败场景、回归及性能基线；记录预期行为。
4. 受限实现：Agent 在授权路径内完成最小变更，不改受保护文件；局部 fast check 迭代。
5. 自动验证：按变更分类运行 PR、security、performance、deep verification 对应门禁；失败修实现或申请独立规格变更。
6. 独立 Review：验证架构、所有权、复杂度、错误路径、测试含金量、安全与性能证据。必要时由不同人员或 Agent 辅助审查。
7. 发布与复盘：独立批准、证据与 commit/产物关联，发布后监控回归和漏洞；将缺陷转化为新测试或策略。

任务模板：

```yaml
task: "<id>"
objective: "<observable behavior>"
risk: E3
spec_refs: ["<approved specification and revision>"]
invariants: ["<security/functional invariants>"]
write_allowlist: ["crates/crypto-core/src/example.rs"]
protected_paths: ["policies/**", "specs/**", "tests/vectors/**"]
acceptance: ["<independent test IDs and commands>"]
performance_budget: "<approved baseline or not applicable with reason>"
security_review: required
release_permission: none
```

任务内循环限制反复试错次数和资源成本；达到限制或需要改变契约时停止并报告具体阻塞。不可用猜测、假实现或压低门禁来“自愈”。并行任务使用 worktree 和受控分支，合并后重新验证整体配置；冲突由规格负责人处理。

## 第八篇　企业级交付与长期维护

### 28｜分阶段 CI/CD 和独立硬门禁

| Gate | 运行时机 | 必要证据与失败条件 |
| --- | --- | --- |
| G0 Policy | 开工、PR | 授权范围、受保护 diff、策略与例外检查；无授权变更失败 |
| G1 Fast | 本地内循环 | fmt、cargo check、相关测试与固定 Lint；编译/测试失败 |
| G2 Correctness | 每个 PR | 独立验收、完整受支持 feature/target 测试、doctest、标准向量与差分（适用） |
| G3 Security | 每个 PR | 架构依赖、供应链、秘密扫描、适用短 Fuzz、Unsafe 及高风险审查；缺失/过期证据失败 |
| G4 Performance | 关键变更与发布 | 受控基准、资源预算、真实 workload；显著超预算或缺基线失败 |
| G5 Deep | 定期、高风险及发布 | 适用 Miri、Loom、Sanitizer、长 Fuzz、变异、侧信道、形式化证据 |
| G6 Release | 每次发布 | 绑定同一提交和构建配置的门禁证据、独立审批、SBOM、来源证明、签名及发布验证 |

CI 必须以冻结策略执行，验证结果缺失、跳过、失败或工具错误时 Fail Closed。不得通过分支自定义脚本重写最终 verdict。E3 安全变更触发独立密码学/Unsafe/侧信道审查；明确何时旧证据失效。文档小变更可用受批准的规则分类减免非适用门禁，但不能自行声称无风险。

实际构建矩阵应覆盖支持的 Rust 工具链（MSRV 与生产版本）、x86\_64/aarch64 等声明目标、操作系统、default/no-default/代表性 feature、允许的互斥组合、debug/release、no\_std 及硬件后端。--all-features 不代表所有组合，互斥 feature 项目也不一定能运行该命令；交叉编译成功不代表在目标机器完成测试。参考 [Cargo Features](https://doc.rust-lang.org/cargo/reference/features.html)。

**本地 justfile 示例**（默认 feature 基线；额外配置由受控 CI 矩阵运行）：

```mk
set shell := ["bash", "-euo", "pipefail", "-c"]

fast:
    cargo check --locked --workspace --all-targets

fmt-check:
    cargo fmt --all -- --check

lint:
    cargo clippy --locked --workspace --all-targets -- -D warnings

test:
    cargo nextest run --locked --workspace

doc-test:
    cargo test --locked --workspace --doc

verify: fmt-check lint test doc-test

audit:
    cargo deny check

mutate crate="crypto-core":
    cargo mutants -p {{crate}}
```

上述命令假定锁文件、固定 Rust/tool versions、just、nextest、deny、mutants 均已配置。cargo nextest 不替代 doctest。cargo machete 可按需检查无用依赖，不作为未经验证的自动删除器。项目必须先在固定版本验证所有命令。

**架构与权限门禁扩展**：实施后增加 cargo xtask check-architecture、check-policy、check-test-integrity 等受控命令，配合 metadata 图、保护文件与验收变更审批；这些是建议实现的自定义命令，不是现成 Cargo 功能。需要设置 Cargo alias 或直接使用 cargo run -p xtask --。独立 CI 不能只依赖 PR 自带 justfile 或 xtask。对门禁做负向自测：故意违规依赖、跳过测试、修改保护文件、过期例外、失败性能证据必须被拒绝。

### 29｜固定工具链、构建来源证明和发布

**REL-01 MUST**：固定 Rust toolchain 具体版本，而非滚动 stable；区分 MSRV 与实际构建工具链。固定 CI action commit、容器镜像 digest、安装工具版本、Cargo.lock、依赖镜像与安全数据库策略。示例：

```toml
# rust-toolchain.toml
[toolchain]
channel = "1.88.0" # 仅示例，不代表推荐当前版本
components = ["rustfmt", "clippy"]
profile = "minimal"
```

需要时增加 rust-src、单独锁定 nightly 以运行 Miri 或其他专项工具。实际选择受支持、通过验证且包含安全修复的版本；定期升级和重验。仓库维护 tools.lock 或等效安装清单，所有工具从可信渠道安装固定版本并校验，不能让 AI 自行选择 latest。固定输入有助于可重复构建，但不自动保证位级可复现；如承诺可复现，必须在独立环境实测。

**REL-02 MUST**：可信发布任务只从已批准 commit/tag 构建并校验产物；生成 SBOM、哈希、签名、构建来源证明（如 SLSA provenance），记录 target、features、编译选项、依赖与门禁报告。发布权限与普通 Agent/PR Runner 隔离；防止缓存污染、artifact substitution、恶意 `build.rs`/宏；验证签名及来源与实际产物匹配。参考 [SLSA Provenance](https://slsa.dev/spec/v1.0/provenance)；采用该格式不等于已获得某个 SLSA 等级。

**REL-03 MUST**：发布包测试、SemVer 审查、文档、许可证、CHANGELOG、`SECURITY.md`、漏洞接收与响应机制、回滚/撤回策略及下游通知流程。密码库须注明算法和参数集、审计范围、支持平台、风险限制、是否研究原型及实际认证状态。

### 30｜项目落地清单与审计证据

阶段 A：初始化与设计批准

- [ ] 选择 E1/E2/E3，指定组件责任人、适用要求及审批路径。
- [ ] 建立威胁模型、ADR、契约、标准与勘误清单；冻结独立验收。
- [ ] 确定支持平台、MSRV、工具版本、依赖政策和性能预算。
- [ ] 建立 Workspace、可见性、架构图、依赖检查及保护路径。
- [ ] 创建 `AGENTS.md`、专项 Skills、Lint/deny/justfile 与受控 CI；用负向样例测试门禁。

阶段 B：开发与 PR

- [ ] 每个任务使用风险分类、规格 ID、写权限范围和验收列表。
- [ ] 遵循类型、错误、并发、资源、Unsafe 及秘密生命周期规范。
- [ ] 通过基础验证、架构/依赖/策略检查和独立测试。
- [ ] 按需完成标准向量、差分、对抗、Fuzz、Miri、Loom、性能与侧信道证据。
- [ ] 完成独立 reviewer 审批；受保护资产变更另行审查。

阶段 C：发布与运营

- [ ] 在实际发布配置及支持目标上完成对应门禁。
- [ ] 确认未解决的 P0 为零，所有例外合法、有效、可追踪。
- [ ] 所有报告、审批、提交及产物哈希匹配。
- [ ] 生成 SBOM、构建来源证明、签名并验证；批准者授权发布。
- [ ] 维护安全公告、漏洞响应、依赖及工具更新、性能基线和审计记录。

交付证据最小 schema（示意，真实 CI 生成而不是 AI 填写虚假数据）：

```json
{
  "task": "<id>",
  "commit": "<git sha>",
  "policy_revision": "<trusted policy hash>",
  "risk": "E3",
  "target": "<target triple>",
  "features": ["<approved configuration>"],
  "toolchain": "<exact versions>",
  "checks": [
    {
      "id": "G2-KAT",
      "command": "<actual command>",
      "status": "NOT_RUN",
      "exit_code": null,
      "evidence": null
    }
  ],
  "exceptions": [],
  "approvals": [],
  "artifact_sha256": null
}
```

最终 gate 只接受真实、来源可信、配置与提交匹配的证据。任何必须执行的检查 NOT\_RUN、FAIL、超时或证据缺失均不能放行。NOT\_APPLICABLE 由受信规则和独立审批确定，不由实现 Agent 自行填写。

## 附录 A　AI 代码反模式与整改矩阵

| 反模式 | 主要风险 | 检查/整改 |
| --- | --- | --- |
| 为通过 borrow checker 大量 clone、Arc、RefCell | 隐藏所有权问题、复制开销 | ownership audit，必要复制说明 |
| Arc + Mutex 万能论、锁跨 await | 争用、死锁、吞吐下降 | 词法作用域、架构审查、Loom/压测 |
| unwrap、裸索引、panic | 不可信输入引发崩溃 | 明确错误、范围检查、Fuzz |
| 吞错、假默认值、todo 占位 | 隐藏失败、错误语义 | 错误契约、独立测试、Lint |
| bool/String 参数爆炸 | 语义混淆、非法状态 | Newtype、Enum、验证构造 |
| 无意义泛型或动态分发 | 复杂度、编译成本或热路径损耗 | API 审查、测量 |
| 幻觉 API、无批准依赖 | 无法构建、供应链风险 | 版本化文档、cargo check、依赖门禁 |
| 无界队列、递归、缓存和重试 | DoS、内存耗尽 | 明确上限、取消、压力测试 |
| 盲目使用 unsafe/原子内存序 | UB、竞态 | 受控核心、安全契约、专项审查 |
| 秘密类型派生 Debug/Copy/Serialize | 信息泄漏、秘密复制 | 安全类型、秘密审查 |
| 非规范算术、随机源 fallback | 密码学错误或安全退化 | 标准向量、失败注入、规格映射 |
| 秘密相关分支、查表或早返回 | 侧信道 | 审计、优化产物与目标硬件验证 |
| 热路径反复分配、转码、任务碎片化 | 延迟和资源回归 | Benchmark、profiling、预算 |
| 重写 snapshot、断言、门禁 | 自证循环与虚假通过 | 权限隔离、独立验收、受控 CI |

## 附录 B　规则到验证的追踪表

| 规则 ID | 执行或核查位置 | 合格证据 | 审批责任 |
| --- | --- | --- | --- |
| GOV-01—05 | G0/G6、保护分支、沙箱 | 受控 diff、授权、CI 日志 | 架构/发布负责人 |
| ARC-01—03 | G0/G2/G3 | 契约、依赖图、API/ABI 兼容记录 | 架构负责人 |
| CODE-01—02 | G1/G2/G3 | Lint、错误路径与资源测试、例外记录 | Rust Reviewer |
| SAFE-01 | G3/G5 | Unsafe 清单、安全契约、适用动态验证 | Unsafe 审查者 |
| SEC-01 | G0/G3 | 威胁模型、风险与控制映射 | 安全负责人 |
| CRYPTO-01—05 | G2/G3/G5/G6 | 规格追踪、KAT/差分、秘密与侧信道审计 | 密码学负责人 |
| SUP-01 | G3/G6 | 依赖图、漏洞/许可证、审计、SBOM | 供应链负责人 |
| PERF-01—03 | G4/G6 | 批准预算、实测基准、比较报告 | 性能负责人 |
| VER-01—02 | G2/G5 | 独立向量、适用深度验证及失败复现 | Verifier |
| REL-01—03 | G6 | 同一 commit/产物的证明、签名及批准 | 发布负责人 |

## 附录 C　参考资料与后续实施边界

- [Cargo Workspace](https://doc.rust-lang.org/cargo/reference/workspaces.html)、[Cargo Features](https://doc.rust-lang.org/cargo/reference/features.html)、[Rustonomicon](https://doc.rust-lang.org/nomicon/safe-unsafe-meaning.html)、[Clippy Lint](https://clippy.rust-lang.org/master/index.html)。
- [cargo-deny advisories](https://embarkstudios.github.io/cargo-deny/checks/advisories/cfg.html)、[Wycheproof](https://github.com/C2SP/wycheproof)、[subtle](https://docs.rs/subtle/latest/subtle/)、[zeroize](https://docs.rs/zeroize/latest/zeroize/)。
- [NIST FIPS 203](https://csrc.nist.gov/pubs/fips/203/final)、[PQC 标准公告](https://csrc.nist.gov/News/2024/postquantum-cryptography-fips-approved)、[CMVP](https://csrc.nist.gov/projects/cryptographic-module-validation-program)。
- [GitHub Actions 安全使用](https://docs.github.com/en/actions/reference/security/secure-use)、[SLSA provenance](https://slsa.dev/spec/v1.0/provenance)。
