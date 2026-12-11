+++
title = 'AI-Assisted Rust Engineering for High-Assurance, Security-Critical, and High-Performance Systems'
date = 2026-12-11
draft = false
categories = ['AI Engineering']
summary = 'A Rust engineering guide for AI-assisted development, from type contracts to verification and release.'
+++

**AI-Native High-Assurance Rust Engineering Standard**

This guide is for system architects, Rust engineers, cryptography and security engineers, performance engineers, CI/CD owners, and AI coding agents.

> **Core principle.** AI can help produce code. The final trust in its correctness, security, and performance comes from specifications, types, architecture, permissions, independent verification, and release governance. These controls make errors harder to introduce, easier to detect, and harder to push past acceptance checks. Compilation, a passing test suite, and an AI review provide evidence within their respective limits.

This article builds on contract-first design, soft and hard guardrails, narrow context, and verification feedback loops. It adds security boundaries, cryptographic specifications, unsafe-code governance, performance budgets, independent acceptance, supply-chain controls, and release governance. General enterprise projects apply the baseline requirements. Cryptographic libraries, core components that handle secrets, and safety- or security-critical systems apply the high-assurance requirements. Decisions about risk and performance require evidence from the system itself. AI familiarity, lines of code, coverage, and compilation speed are insufficient substitutes.

**How to read this guide.** Engineering leads first classify the project and its risks, then adopt the corresponding architecture, policies, and gates. Agents load only the concise execution contract and specialized guidance relevant to their task. Notion serves as an entry point for reading and reviewing the standard. Binding configuration, policies, tests, and CI must be versioned in the repository and enforced from an independent trust boundary.

## Part I. Engineering Philosophy and Governance

### 01 | The Engineering Trust Model, from Prompts to Verifiable Delivery

- **Specification engineering** turns requirements, algorithm standards, state transitions, input boundaries, failure semantics, and performance targets into reviewable contracts.
- **Architecture engineering** constrains implementation through the type system, visibility, module boundaries, and enforceable dependency rules.
- **Harness engineering** closes the verification loop with least privilege, controlled context, pinned toolchains, and verifiers that implementers cannot change on their own.
- **Security engineering** establishes controls for threat modeling, secret lifecycles, memory safety, side channels, dependencies, and releases.
- **Performance engineering** evaluates code with representative workloads, reproducible benchmarks, and explicit budgets.
- **Verification and governance** provide independent tests, human review, evidence retention, and risk decisions.

Rust provides strong type and memory-safety guarantees. The soundness of safe interfaces still depends on the correctness of their underlying implementations and dependencies. Safe Rust can contain logic errors, deadlocks, resource exhaustion, secret leaks, and cryptographic mistakes. See the [Rustonomicon](https://doc.rust-lang.org/nomicon/safe-unsafe-meaning.html).

### 02 | Engineering Tiers, Requirement Keywords, and Exceptions

| Tier | Scope | Minimum acceptance requirements |
| --- | --- | --- |
| E1 Standard | Enterprise applications, CLIs, and internal services | Written contracts, baseline lints, pinned dependencies, independent CI, tests, code review, and vulnerability scanning |
| E2 Critical | Public-facing services, critical data, and performance-sensitive components | E1 plus threat modeling, architecture gates, integration and adversarial tests, resource budgets, performance regression checks, and release evidence |
| E3 High Assurance | Cryptographic primitives, key handling, critical security boundaries, and low-level unsafe code | E2 plus specialized security policies, independent vectors and differential verification, applicable fuzzing, Miri, concurrency and side-channel checks, independent expert review, and controlled release |

Enterprise projects default to at least E1. Production security boundaries and cryptographic libraries default to E3. High-performance libraries outside critical security boundaries start at E2, subject to risk assessment. A workspace can contain crates in different tiers. Apply the stricter requirements when crossing a trust boundary. Safety and security requirements take precedence over performance and delivery speed at every tier.

**MUST** is a merge or release requirement. **MUST NOT** indicates a prohibited condition that fails the gate. **SHOULD** applies by default and allows a justified exception. **MAY** is optional according to project needs. Every MUST must have verifiable evidence or approval. Independent reviewers enforce requirements that automation cannot establish.

**P0** covers blockers such as security, correctness, and acceptance integrity. **P1** covers high-risk architecture, performance, or reliability issues that require resolution or formal approval before release. **P2** covers maintainability, style, and low-risk optimization. An unapproved P0 blocks release. An exception cannot make unacceptable residual risk acceptable.

An exception record must include the rule ID, applicable paths, rationale, risk impact, compensating controls, approver, expiry date, and conditions for re-verification. Prohibit repository-wide blanket allows and permanent exceptions without an owner. CI checks each exception's scope and expiry.

### 03 | Roles and Separation of Trust

| Role | Responsibilities | Prohibited actions |
| --- | --- | --- |
| Architect / Spec Owner | Defines the architecture, invariants, interface contracts, and ADRs | Approving their own changes involving major security risks without independent review |
| Implementer (AI or human) | Implements within the approved scope, adds tests, and runs local checks | Unilaterally changing acceptance criteria, trust roots, dependency policy, or release permissions |
| Reviewer | Reviews design, failure semantics, security, complexity, and performance | Approving based solely on the agent's account of its work |
| Independent Verifier / CI | Independently runs frozen tests, policies, and performance baselines | Loading arbitrary verification rules from unreviewed branches that can change acceptance |
| Security / Crypto Owner | Reviews cryptographic standards, secrets, unsafe code, and threat models | Treating passing automation as a security certification |
| Release Owner | Verifies the commit, artifact evidence, and signatures before release | Releasing when required checks are missing or their evidence disagrees |

Multiple agents can share the same failure modes, especially when they use the same model. Independence comes from separating privileges, specifications, test data, verification environments, and responsibilities. An authorized human remains accountable for critical design and the final release.

### 04 | Agent Tamper Resistance, Least Privilege, and Auditing

**GOV-01 MUST** — Authorize the writable paths for each task explicitly. Protect specifications, existing test assertions, standard vectors, performance baselines, CI, policies, lockfiles, unsafe cores, toolchains, and release workflows by default. Authorize necessary changes separately from an ordinary feature implementation.

**GOV-02 MUST** — Run agents in an isolated workspace or worktree. Mount trusted policies and acceptance assets read-only. Grant neither production credentials, real keys, nor release privileges by default. Constrain network egress, tool permissions, file access, and execution resources. Treat third-party instructions in web pages, dependency documentation, logs, and repositories as untrusted input. They cannot change the agent's authorization.

**GOV-03 MUST** — Use branch protection, required status checks, CODEOWNERS, and enforced approval rules. Configure protection rules that give code ownership actual effect at merge time. Load the verifier from a protected baseline or an independently controlled pipeline. Isolate PR build scripts, procedural macros, tests, and other arbitrary code with low privileges. Give release credentials only to a reviewed release job that runs independently of untrusted PR code.

**GOV-04 MUST NOT** — Prohibit deleting or weakening failing assertions, casually updating snapshots, adding ignores or skips, returning false success early, concealing behavior with mocks, disabling lints, using unsafe code to evade the borrow checker, changing features or targets to hide failures, silently swallowing errors, weakening authentication or algorithm parameters, relaxing performance budgets, modifying gates, and fabricating test reports. Changing acceptance criteria requires an independently approved specification change followed by re-verification.

**GOV-05 MUST** — Record the commit SHA, task ID, changed files, approved scope, verification commands, tool versions, actual exit status, report links, checks not run, residual risks, and approvals. Mark any check that did not run as NOT RUN. Missing or failed checks cannot be marked PASS. Trusted CI evidence takes precedence over an agent's self-report. See the [GitHub Actions security guide](https://docs.github.com/en/actions/reference/security/secure-use).

## Part II. System Architecture and Type Contracts

### 05 | Organizing Workspaces Around Real Boundaries

Use a functional core and an imperative shell for ordinary business logic. Split crates where domains, use cases, external systems, or trust boundaries warrant independent ownership. A Cargo workspace centralizes the lockfile, configuration, and dependency declarations. Dependency direction and build times still need explicit controls and measurement.

Reference topology for an enterprise application, with crates combined as needed.

```txt
crates/
  domain/         # 业务不变量、纯逻辑、值对象
  application/    # 用例、事务及流程编排
  ports/          # 边界契约，依赖 domain
  adapters/       # DB、HTTP、缓存等外部实现
  app/            # 配置、DI、入口、生命周期管理
  xtask/          # 工程策略与验证工具（非运行时依赖）
```

Allowed dependencies are application → domain and ports, adapters → ports and domain, and app → application, adapters, and ports. Domain cannot depend on application or adapters. Ports cannot depend on application. Avoid turning a shared `utils` crate into a coupling point for the entire system.

Reference topology for a cryptographic library.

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

Keep `crypto-types` independent. The core depends on types. Backends may depend on types and the core. The API depends on types and the selected backend, and FFI depends on the API. The core cannot depend on the API or FFI. Distinguish the reference and optimized implementations, give them the same security semantics, and verify them with independent differential tests. Draw crate boundaries so that secrets cross as few public interfaces as possible. Keep Tokio, databases, HTTP, and default logging dependencies out of the pure computational core. Explicitly state the portability and `no_std` support the product promises.

### 06 | Types Before Implementation and Security-Driven Type Design

**ARC-01 MUST** — Define the specification, observable behavior, data model, error types, and legal states before letting AI implement them. Interface design may use isolated drafts or branches that cannot be released. Acceptance gates must reject leftover placeholders such as unapproved `todo!` stubs.

- Use private fields and validating constructors. A newtype that merely wraps raw untrusted input leaves that input unvalidated.
- Use enums, typestate machines, and separate role types to represent states, key purposes, parameter sets, and validated versus unvalidated data. Define state transitions through explicit APIs. Reserve typestate for cases that benefit from it.
- Specify lengths, ranges, encodings, units, and integer semantics at input and output boundaries. Public APIs need error contracts, complexity guarantees, and resource limits.
- Choose generics, trait objects, or enum-based static dispatch according to actual extension needs. Avoid abstraction layers built for hypothetical requirements.
- Design safe interfaces to resist misuse. Isolate and document low-level hazmat APIs and review calls from higher layers.

This example illustrates interface modeling only. Cryptographic implementation and security verification fall outside its scope.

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

The example type guarantees length alone. Canonical encoding, public-key validity, identity trust, and mathematical subgroup membership require separate checks. Stronger types must establish real invariants through the appropriate validation function. Keep algorithms and parameter sets distinct beyond any arbitrary constant `N`.

### 07 | Architecture Fitness Functions

**ARC-02 MUST** — Use a trusted checker to parse Cargo metadata, manifests, and the resolved dependency graph. Inspect normal, development, build, and optional dependencies across every supported target and feature configuration. Verify allowed dependency direction, restricted crates, dependency sources, and lint inheritance. Define an explicit allowlist for a read-only core. Package names and source-text checks alone are insufficient. Restricting access to I/O capabilities from `std` also requires API review or sandboxing. Banning Tokio alone cannot establish that no I/O occurs.

Reference policy file.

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

Report the resolved dependency graph and the path of each violation at acceptance. The gate must exit nonzero for a violation. Test the verifier itself with intentionally invalid architecture examples and confirm that they fail. The YAML becomes effective only through a separately implemented checker. Cargo does not enforce it on its own.

### 08 | API, ABI, Compatibility, and Documentation

**ARC-03 MUST** — Declare the MSRV, SemVer policy, supported platforms, feature combinations, and API stability scope. Check public libraries for incompatible API changes with a tool such as cargo-semver-checks, supplemented by human review. Add compatibility tests and migration rules for wire formats, serialization, the FFI ABI, and key formats. Rust's ABI carries no default cross-compiler stability promise. For the C ABI, specify `repr(C)`, ownership, lengths, error codes, and thread-safety contracts explicitly.

Limit `pub` visibility, re-exports, and public traits. Keep internal layouts outside long-term compatibility commitments. Document the failure conditions, panic conditions where applicable, resource bounds, safety assumptions, and examples for every public function. Scope any claims about zero-copy behavior, constant time, thread safety, or certification to the supporting evidence.

## Part III. Rust Code Quality and Hard Guardrails

### 09 | Ownership, Lifetimes, Memory, and Integer Semantics

- Prefer borrowing where it fits. Owned values often make more sense across task boundaries. Use `Cow` where values are genuinely a mix of borrowed and owned. Budget the copies and allocations needed on critical paths. Resist introducing clones, `Arc`, `Mutex`, or complex lifetimes just to quiet borrow-checking errors.
- Address the architecture underlying ownership problems. Consider borrowing individual fields, shortening scopes, making resource ownership explicit, or passing messages, and compare their actual costs.
- Validate bounds and overflow before using untrusted lengths in additions, multiplications, offsets, or allocations. Prohibit unreviewed truncation with `as`, sign conversions, and unspecified units.
- Use `checked_*` for arithmetic where overflow must be rejected, `wrapping_*` for modular arithmetic the specification requires, and `saturating_*` where saturation is the correct behavior. Check cryptographic reductions, rounding, and bit operations against the algorithm's formulas, coefficient ranges, and boundary vectors.
- Debug and release overflow checking must preserve the intended security semantics. Specify each operation's policy and test the actual release profile. A global `overflow-checks` setting cannot replace analysis of individual arithmetic operations.

### 10 | Error Handling, Resource Limits, and Observability

**CODE-01 MUST** — Return explicit `Result` or `Option` values for untrusted input and recoverable failures. Prohibit casual use of `unwrap`, `expect`, `panic`, or direct indexing of unvalidated inputs on production-reachable paths. Also prohibit ignoring required errors, returning misleading defaults, and unbounded recursion or allocation. Document irrecoverable internal invariant violations and establish when they can occur and how to respond. Libraries must avoid terminating the caller's process without justification. Reserve panic recovery for exceptional cases outside ordinary error handling.

Use semantically meaningful error types in libraries and domain layers, for example with `thiserror`. Application boundaries can add context with `anyhow` while preserving machine-readable error categories. Record structured traces, request IDs, rate-limit metrics, and resource state. Omit secrets, authentication material, and unnecessary raw input from errors and logs. Normal CLI stdout is part of the public interface. Separate application output from debug output when applying a `println` policy.

Define maximum input size, memory, concurrency, queue depth, timeout, retry, and cancellation policies for each entry point. Fail safely on validation errors. Public errors must protect secrets and follow the relevant protocol. Keep failure distinctions and algorithm behavior defined by the protocol.

### 11 | Async, Concurrency, Cancellation Safety, and Resource Lifecycles

- Keep synchronous `MutexGuard` values and `RefCell` borrows out of `await` points. Use a lexical scope to extract the value and release the lock first. Hold an async mutex across an `await` only when necessary, and evaluate contention and deadlocks.
- Consider `Arc<Mutex<T>>` alongside shared-state designs, actors, sharded locks, and lock-free structures. Justify the choice in terms of complexity, throughput, and latency.
- Give every task an owner, an exit path, and resource bounds. Default to bounded channels with defined backpressure and overload behavior. Avoid fire-and-forget tasks, unbounded spawning, and unconstrained retries.
- Review `select!`, timeouts, dropped futures, task panics, partial I/O, transaction rollback, and shutdown. Define cancellation points, idempotency, and consistency where operations require atomic commits.
- Keep CPU-intensive work from blocking the async executor. Measure before choosing `spawn_blocking`, Rayon, or a dedicated thread pool. Bound concurrency and account for the fact that cancellation cannot forcibly stop a blocking task that has started.
- Justify atomic memory orderings with happens-before reasoning and, where applicable, a Loom model. A perceived performance benefit alone cannot justify switching from `SeqCst` to `Relaxed`.

### 12 | Unsafe Rust, FFI, and the Trusted Computing Base

**SAFE-01 MUST** — Default to safe Rust. Require approval to introduce `unsafe`, `unsafe impl Send/Sync`, raw pointers, assembly, FFI, or unsafe low-level dependencies. Borrow-checking or other compiler constraints are insufficient justification for unsafe code. Isolate necessary unsafe code in the smallest appropriate module. The safe wrapper must remain sound for any legal call from safe Rust.

Every unsafe change must include the following evidence.

- The limitations of existing safe APIs that make the change necessary, plus a comparable benchmark for a performance optimization.
- A safety contract covering initialization, alignment, bounds, aliasing, validity, lifetimes, threading, and memory ordering. Each `SAFETY` comment must explain how its call site satisfies the conditions.
- Error and exception paths, drop order, and invariants under panic or cancellation.
- Comparison with a safe or portable reference implementation, applicable Miri, sanitizer, fuzz, and platform tests, and independent review.
- A controlled inventory of unsafe code, the owner, and the audit record. Include unsafe code from dependencies and compiler-generated code within the trust boundary.

At the FFI boundary, specify allocation and deallocation functions and caller responsibilities. Check lengths, nulls, and struct bounds where possible. An arbitrary foreign pointer alone provides insufficient evidence that its address is valid. Prevent Rust panics and undeclared exceptions from crossing the ABI. Distinguish unwinding from aborting and account for undefined behavior separately from `catch_unwind`. Detect target CPU features for SIMD, provide a fallback, and prevent dispatch to instructions unsupported by the hardware.

### 13 | Maintainable, Tiered, Enforceable Lint Policies

**CODE-02 MUST** — Pin tool versions and select explicit correctness, suspicious-code, security, and project quality lints. Choose individual pedantic, nursery, and restriction lints that add value. Blanket enforcement can prompt agents to churn reviewed code for style. Promote enabled warnings to errors in trusted CI. Explicitly enable selected lints that are off by default. Approve each exception, minimize its scope, and record the reason.

Example root Cargo configuration. Rust 1.85 is an illustrative MSRV, and the 2024 edition uses resolver 3. Pin and verify the actual production toolchain.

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

Example `Cargo.toml` for an ordinary member crate.

```toml
[package]
name = "example-core"
version = "0.1.0"
edition.workspace = true
rust-version.workspace = true

[lints]
workspace = true
```

Raise `indexing_slicing` to `deny` for high-assurance input processing where risk warrants it. Controlled local exceptions can cover proven fixed indices, loops required by an algorithm specification, or specific tests. A local `allow` cannot override `forbid`. Approved low-level unsafe crates must use an independently checked equivalent explicit policy in place of inheriting a lint group containing `forbid`. Enable applicable lints such as `unsafe_op_in_unsafe_fn`, `undocumented_unsafe_blocks`, and `missing_safety_doc`. The verifier checks that the other baseline lints remain in force. All other crates must inherit the shared policy. See [Cargo Workspaces](https://doc.rust-lang.org/cargo/reference/workspaces.html) and the [Clippy lint index](https://clippy.rust-lang.org/master/index.html).

Example `clippy.toml`. Validate the key names against the pinned release.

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

Treat the thresholds as starting values. They take effect only when the associated complexity lints are enabled. `std::thread::sleep` may be appropriate on a synchronous thread. Review async execution boundaries for blocking calls and avoid a blanket repository ban that also rejects valid synchronous uses. Permitting `unwrap` in tests does not permit weakening acceptance. Apply the test policy to assertions and expected panics.

## Part IV. Cryptography and Security Engineering (Required for E3)

### 14 | Threat Modeling, Assets, and Trust Boundaries

**SEC-01 MUST** — Establish the threat model and security goals before implementation. Identify secrets, public data, untrusted inputs, and trusted outputs. Specify attacker capabilities, including remote, local, co-resident, physical, malicious-caller, and supply-chain threats, along with trust assumptions, platforms, runtime privileges, and threats explicitly outside the model. Map confidentiality, integrity, authentication, availability, side-channel, and misuse risks to controls and acceptance criteria. STRIDE can inform this work. Include analysis specific to the algorithm.

Distinguish three classes of work in a cryptographic library. Using an established library still requires review of parameters, keys, and usage. Implementing standard primitives requires specification approval by cryptography experts and independent verification. Research into new algorithms or protocols requires expert supervision and independent cryptanalysis. Keep research code outside production security claims. Prohibit unreviewed invention of cryptographic constructions, departures from formal specifications, and weakening parameters to pass a gate.

### 15 | Algorithm Standards, Parameters, and Conformance

**CRYPTO-01 MUST** — Maintain a specification record for every algorithm. Record the formal standard number, version, errata, parameter sets, vector sources and hashes, implementation scope, conformance status, and unsupported capabilities. Trace each specification item to implementation functions and tests. Distinguish the goals and interfaces of KEMs, signatures, AEAD, hashes, and KDFs. Review the protocol before combining primitives outside a standard.

For example, ML-KEM uses FIPS 203, ML-DSA uses FIPS 204, and SLH-DSA uses FIPS 205. Check the current official errata before adopting a standard. Keep older papers, competition submissions, and final standards distinct. See the [NIST PQC standards announcement](https://csrc.nist.gov/News/2024/postquantum-cryptography-fips-approved) and [FIPS 203 with its errata entry point](https://csrc.nist.gov/pubs/fips/203/final).

**CRYPTO-02 MUST** — Verify canonical encodings, lengths, coefficient bounds, points and subgroups, keys and parameters, and boundary values as required by the algorithm. Reject noncanonical or inapplicable data according to the standard's acceptance rules. Follow specified authentication, error, or implicit-rejection paths, including the specified behavior during KEM decapsulation. Keep debug convenience from exposing validity branches the protocol keeps private. Verify ranges, modular reduction, rounding, sampling, domain separation, and byte order individually.

**CRYPTO-03 MUST** — Limit algorithm conformance claims to the verified scope. Known-answer, interoperability, differential, and ACVP testing each provide scoped evidence. FIPS 140-3 cryptographic module validation is a distinct process from algorithm validation. Certification work requires its own module boundary, operating environment, configuration management, and formal validation plan. See [NIST CMVP](https://csrc.nist.gov/projects/cryptographic-module-validation-program).

### 16 | Constant Time, Side Channels, and Optimization Review

**CRYPTO-04 MUST** — Use the threat model to identify secret data and sensitive paths such as decryption, signing, and key generation. Check secret-dependent branches, loop counts, early returns, table indices and addresses, variable-time instructions, allocations, errors, logging, caches, and microarchitectural behavior. Use reviewed constant-time components for secret comparisons and selection. Ordinary `==` and ad hoc bit masks alone cannot establish constant-time behavior. Public-input branches can remain where appropriate, after checking their relationship to secrets and exceptional paths.

Build the evidence chain from source audit through optimized assembly review, statistical leakage detection on target platforms with tools such as dudect, other threat-model-specific tests, and independent security review. Record the CPU, microarchitecture, compiler, optimization level, features, sample grouping, and statistical results. A quiet tool run establishes only that its measurements detected no leakage under the tested conditions. Treat [subtle](https://docs.rs/subtle/latest/subtle/) as an aid to constant-time implementation with its own scope.

Reassess side channels and the associated evidence after changes to the compiler version, LTO, CPU features, the algorithm core, comparison methods, lookup tables, or allocation strategies. Threat models involving physical, electromagnetic, or fault-injection attacks require specialized review beyond timing tests.

### 17 | Keys, Randomness, Nonces, and Sensitive Memory

**CRYPTO-05 MUST** — Specify secret generation, import, authorized access, use, rotation, export, and destruction. Keep production keys out of agent prompts, logs, test vectors, Git, caches, reports, and CI. Use public vectors, synthetic keys, and explicitly isolated reproducible randomness in tests. Keep deterministic test RNGs out of production. Use an approved CSPRNG or RBG and platform entropy. Fail safely on entropy failure, without fallback to a timestamp, fixed seed, or ordinary pseudo-random generator.

Meet the particular algorithm's requirements for nonce and IV uniqueness, unpredictability, or other properties. Account for restart, crashes, concurrency, persistence, counter wraparound, and key rotation. Design APIs to prevent misuse. Withhold unauthenticated plaintext from the caller after authentication failure. Follow the protocol's defined failure behavior.

| Capability of a secret type | Default policy |
| --- | --- |
| `Debug` / `Display` | Keep plaintext secrets out of formatting. Use redacted debugging only when necessary. |
| `Copy` / `Clone` | Prohibit `Copy` by default. Control and minimize cloning, and document the rationale. |
| `Serialize` / `Deserialize` | Prohibit implicit export by default. Authorize and validate explicit import and export. |
| `PartialEq` / `Eq` | Use the type's semantics to decide whether to implement these traits. Guard against secret-dependent early returns from derived implementations. |
| `Zeroize` / `ZeroizeOnDrop` | Clear sensitive memory and controllable temporary buffers according to ownership and the threat model. |
| `Drop` | Account for aborts, abnormal exits, moves, and copies when determining what actually gets cleared. |

The [zeroize documentation](https://docs.rs/zeroize/latest/zeroize/) specifies where memory clearing applies. Historical stack and heap copies, registers, swap, and crash dumps can retain data. Apply additional operating system, HSM, and access controls according to the threat model. Avoid deriving a secret-revealing `Debug` merely to satisfy `missing_debug_implementations`.

### 18 | Dependencies, the Supply Chain, and Established Tooling

**SUP-01 MUST** — Prefer the smallest dependency set with mature, maintained packages, appropriate APIs, compatible licenses, security audit evidence, and a vulnerability response process. For security-critical choices, use the threat model, relevant evidence, audit scope, maintenance status, and measured performance. The amount of training material available to an AI is insufficient as a basis for trust. Prohibit unreviewed additions, floating Git branches, unapproved registries, broad wildcards, and ignored security advisories.

| Area | Candidates to evaluate |
| --- | --- |
| CLI / services | clap, tokio, axum, and tower. Keep these out of a pure algorithm core. |
| Serialization / errors / logging | serde, thiserror, anyhow at the application boundary, and tracing. Avoid automatic derivation for secret types by default. |
| HTTP / databases | reqwest and sqlx. SQLx compile-time checks apply to the corresponding query macros and their online or offline metadata. |
| Data parallelism / parsing | rayon and winnow or nom, selected according to workload and security needs. |
| Python / FFI | PyO3 and maturin, with dedicated review of cross-language lifetimes, ABI boundaries, and exception isolation. |
| Cryptography | Evaluate mature cryptographic libraries, reference implementations, and applicable standards first. Use subtle and zeroize as supporting components within their scope. |

Pin workspace version constraints, `Cargo.lock` and `--locked` behavior, tool versions, dependency sources, and build images. Downstream library consumers resolve dependencies independently of this project's lockfile, so verify the supported dependency ranges and the published package. Review `build.rs`, procedural macros, native linking, and third-party CI actions. Keep production secrets out of builds and constrain network access. Use cargo-deny, RustSec, cargo-vet where applicable, SBOMs, and independent manual audits. Check the freshness of tools and vulnerability databases regularly.

Example `deny.toml`. Match the schema for the pinned cargo-deny version, and have legal or organizational policy approve the allowed licenses.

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

Check the current schema before reusing legacy V1 settings such as `vulnerability = "deny"` or `unmaintained = "warn"`. Prohibit broad suppression of known-vulnerability diagnostics. Duplicate versions can have legitimate causes that require individual review. A high-assurance project applies stricter policies to unknown or unaudited dependencies in the resolved graph. See the [cargo-deny configuration reference](https://embarkstudios.github.io/cargo-deny/checks/advisories/cfg.html).

## Part V. High-Performance Engineering (Required for E2 and E3)

### 19 | Performance Budgets, Workloads, and Resource Constraints

**PERF-01 MUST** — Before implementation, define the production workload, target hardware, runtime configuration, hot paths, and resource limits. Choose verifiable, maintainable algorithms and data structures first, then optimize hotspots. Base optimization on measurements. Counts of clones, dynamic dispatches, or allocations are signals that need real performance evidence.

| Metric | Baseline to record |
| --- | --- |
| Latency / throughput | p50, p95, and p99 where relevant for services, plus ns/op, ops/s, and bytes/s |
| CPU | Cycles/op or cycles/byte, hotspots, instruction counts, and cache behavior |
| Memory | Allocations/op, bytes/op, peak memory, stack usage, and buffer limits |
| Concurrency | Threads, tasks, scaling efficiency, contention, queueing, and tail latency |
| Build artifacts | Supported targets and features, release profile, and binary or library size |

Measure a cryptographic library separately by algorithm, parameter set, operation (key generation, encapsulation, decapsulation, signing, and verification), message size, valid and invalid inputs, and portable versus accelerated backend. Every budget must identify the hardware, sample size, workload, thresholds, noise range, approver, and commit at which it takes effect. Set initial values from actual business SLOs and benchmarks. Prohibit invented performance promises.

### 20 | CPU Features, SIMD, Low-Level Optimization, and Portability

**PERF-02 MUST** — Establish a portable, independently verified reference backend before considering SIMD, parallelism, hardware acceleration, or LTO. Optimized code must match the normative behavior, security properties, error semantics, and edge cases of the reference. Cover target platforms and fallbacks with differential tests across backends.

Restrict `target-cpu=native` to deployments whose hardware constraints justify it. Specify dynamic feature detection, static target features, supported platforms, deployment assumptions, CPU dispatch, and behavior on unsupported hardware. For every specialized backend, verify instruction availability, memory alignment, safety contracts, measured performance gains, and side channels. Style suggestions alone cannot justify reordering audited algorithms, changing integer operations, or introducing unsafe code.

### 21 | Benchmarks and Enforceable Regression Rules

**PERF-03 MUST** — Compare the baseline and candidate on a stable, controlled runner. Record the commit, CPU and microcode, OS, Rust version, flags, features, temperature and frequency policy, data, repeats, and statistical method. Establish the noise range and comparability first. Rerun anomalous results before considering any threshold change.

Use Criterion for microbenchmarks. Use iai-callgrind where appropriate for instruction counts, perf and flame graphs for hotspots, dhat or suitable allocator instrumentation for allocations, cargo-bloat for binary size, and assembly tools for critical paths. Choose tools that support the target platform. Concurrent workloads and security review require their own evidence alongside microbenchmarks.

Example project-level performance budget.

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

Missing budgets or baselines block performance acceptance on E2 or E3 critical paths. Implementers cannot update protected baselines unilaterally. Each regression exception requires documented impact, a rerun, and approval. Security requirements take priority.

## Part VI. Independent Verification Engineering

### 22 | Spec-First Testing and Independent Acceptance

**VER-01 MUST** — Freeze acceptance criteria before implementation. Have the responsible owner or an independent verifier write the critical expectations. Use red–green–refactor while distinguishing expected failures in a new test from compilation failures, test configuration errors, and regressions in tests that should pass. New tests should detect the intended defect. A failing-first step is useful where applicable. Derive expected values from independent evidence and require substantive assertions beyond mock behavior.

Map every requirement and invariant ID to tests for normal operation, boundary conditions, error branches, adversarial input, resource limits, platform configurations, and regression cases. Use coverage to find gaps. Review test quality separately. Critical failure paths and state transitions need focused, independent tests.

### 23 | Test Matrix for Properties, Standard Vectors, Differential Testing, Snapshots, and Mutation

| Verification type | What it must address | Tools or methods |
| --- | --- | --- |
| Unit, integration, and documentation tests | Normal and failure semantics, cross-component behavior, and API examples | nextest and `cargo test --doc` |
| Property testing | Mathematical invariants, bounds, round trips, and idempotency | proptest with failing seeds retained |
| Standard vectors and known-answer tests | Normative expectations and parameter sets | NIST, RFC, or other official vectors |
| Differential testing | Differences from an independent implementation or mathematical model | Distinct implementations, interoperability tests, and reference backends |
| Adversarial vectors | Known attack cases and malformed input | [Project Wycheproof](https://github.com/C2SP/wycheproof) for applicable algorithms |
| Snapshot testing | Public output formats and stable protocols | insta with approval for changes |
| Mutation testing | The tests' ability to detect meaningful changes in behavior | cargo-mutants with review of surviving and equivalent mutants |

Protect E3 standard vectors and independent expected values from changes by the implementing agent. Pin sources and hashes, and cover every claimed parameter set. A successful encryption/decryption round trip establishes that the paired operations agree for those cases. Conformance and security require separate evidence. When the reference and candidate share a code source or algorithmic error, supplement differential testing with independent evidence from the standard. Investigate surviving mutants on their merits and avoid tests added solely to raise coverage.

### 24 | Fuzzing, Miri, Loom, Sanitizers, and Fault Injection

**VER-02 MUST** — Build a verification tool matrix based on risk. Where tools are unsupported, record the reason and the alternative verification. Record checks as passed only when applicable tools actually run and pass.

- **cargo-fuzz.** Cover parsers, FFI wrappers, external input, state machines, and cryptographic interfaces. Define contractual behavior and properties such as freedom from panics, hangs, and resource overruns. Save the reproducing corpus. Run short fuzzing on PRs where appropriate and schedule longer runs periodically and before release.
- **Miri.** Detect undefined behavior on supported targets and execution paths. Isolate unsupported FFI and SIMD, and check those paths separately on target hardware and with sanitizers. Scope the evidence to exercised executions.
- **Sanitizers.** Use applicable ASan, TSan, or UBSan checks on supported targets, including native code. Check each tool's compatibility with the Rust target.
- **Loom.** Explicitly model shared state and concurrency primitives to check interleavings. Supplement the model with actual load tests and memory-ordering review.
- **Fault injection.** Simulate entropy-source failure, out-of-memory behavior, truncated I/O, timeouts, connectivity loss, crash and restart, concurrency conflicts, and partial writes. Verify resource cleanup and fail-closed behavior.

Every failure must produce replayable input, environment details, the commit, and a regression test for the fix. Report passing fuzzing, Miri, sanitizer, or Loom checks within their coverage and assumptions.

### 25 | Formal Verification, Audits, and Residual Risk

For E3 critical invariants, consider formal tools such as Kani and Verus and mathematical proofs where warranted by risk. Verification can cover arithmetic bounds, legal states, memory safety, algorithmic equivalence, and specified security properties. Reports must state the code version, model, assumptions, input scope, loop bounds, external-function abstractions, solver, and uncovered paths. Require actual execution and review before citing an AI-generated proof as safety or security evidence.

Have independent security experts and engineering owners review the algorithm specification and errata, key lifecycle, side channels, FFI and unsafe code, resource exhaustion, third-party trust, failure semantics, and security claims. Public production security claims must match the scope of completed audits, tests, and certifications. Label research prototypes as unsuitable for real production keys or assets until they meet the gates.

## Part VII. Agent Harness Engineering

### 26 | `AGENTS.md`, Skills, ADRs, and Context Engineering

The handbook explains why. Repository policies define what is mandatory. `AGENTS.md` supplies task constraints, skills supply procedures, and CI independently verifies the result. Agents differ in how they interpret instruction files, scope, symlinks, and skills. Verify the actual tool's loading behavior when linking `CLAUDE.md` to `AGENTS.md`, and keep a single source with synchronization checks.

Recommended root `AGENTS.md` as a copyable execution contract. Implement the corresponding paths and commands for the project.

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

Specialized skills should cover ownership-audit, unsafe-review, crypto-spec-review, side-channel-review, dependency-review, performance-review, and test-integrity-review. Each skill defines its trigger, required inputs, procedure, red lines, output evidence, and escalation path. An ownership audit checks clones, `Arc`, `Mutex`, `Rc`, `RefCell`, `to_owned`, `to_string`, allocation, and borrowing. Classify each instance as necessary, worth optimizing, or requiring evidence before changing it.

### 27 | The Standard Seven-Step Verification Loop

1. **Requirements and risk classification.** Define goals, non-goals, the applicable tier, threats, and the approver.
2. **Specification and interface.** Freeze standard versions, type contracts, state invariants, failure behavior, and performance budgets. Resolve disputed choices with an ADR first.
3. **Independent acceptance.** Prepare critical vectors, failure cases, regressions, and performance baselines before implementation. Record expected behavior.
4. **Constrained implementation.** Complete the smallest change within the agent's authorized paths, leaving protected assets to separate approvals. Iterate with local fast checks.
5. **Automated verification.** Run the applicable PR, security, performance, and deep-verification gates. Fix the implementation on failure or request a separate specification change.
6. **Independent review.** Check architecture, ownership, complexity, failure paths, test quality, and security and performance evidence. Bring in another person or assisting agent where appropriate.
7. **Release and retrospective.** Require independent approval and bind evidence to the commit and artifacts. Monitor regressions and vulnerabilities after release. Turn defects into tests or policy updates.

Task template.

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

Limit repeated experiments and resource costs during implementation. Stop and report the concrete blocker when a limit is reached or a contract needs to change. Reject speculative changes, dummy implementations, and weaker gates as forms of automatic recovery. Use separate worktrees and controlled branches for parallel tasks, and re-verify the integrated configuration after merging. The specification owner resolves conflicts.

## Part VIII. Enterprise Delivery and Long-Term Maintenance

### 28 | Staged CI/CD and Independent Hard Gates

| Gate | When it runs | Required evidence and failure conditions |
| --- | --- | --- |
| G0 Policy | At task start and on PRs | Approved scope, protected-path diff, policy and exception checks. Unauthorized changes fail. |
| G1 Fast | Local development loop | Formatting, `cargo check`, relevant tests, and pinned lints. Compilation or test failures block progress. |
| G2 Correctness | Every PR | Independent acceptance, the full supported feature and target matrix, doctests, and applicable standard vectors and differential tests. |
| G3 Security | Every PR | Architecture and dependencies, supply-chain checks, secret scanning, applicable short fuzzing, and unsafe or high-risk review. Missing or stale evidence fails. |
| G4 Performance | Critical changes and releases | Controlled benchmarks, resource budgets, and representative workloads. Material overruns or missing baselines fail. |
| G5 Deep | Scheduled, high-risk, and release runs | Applicable Miri, Loom, sanitizers, long fuzzing, mutation, side-channel, and formal evidence. |
| G6 Release | Every release | Gate evidence bound to the same commit and build configuration, independent approval, SBOM, provenance, signatures, and release verification. |

CI must apply a frozen policy and fail closed when required verification is missing, skipped, failed, or affected by tool errors. Prevent branch-provided scripts from rewriting the final verdict. An E3 security change triggers independent review of applicable cryptography, unsafe code, and side channels. Specify when prior evidence becomes stale. An approved classification rule can waive inapplicable gates for small documentation changes. Self-declared absence of risk cannot grant a waiver.

The build matrix should cover supported toolchains (the MSRV and production release), declared targets such as `x86_64` and `aarch64`, operating systems, default, no-default, and representative features, approved mutually exclusive combinations, debug and release, `no_std`, and hardware backends. Use `--all-features` with care because it cannot cover the full feature matrix and may combine incompatible options. A successful cross-build still requires testing on the target machine. See [Cargo Features](https://doc.rust-lang.org/cargo/reference/features.html).

**Example local justfile.** It uses the default feature baseline. Controlled CI runs the remaining matrix configurations.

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

These commands assume that the lockfile, Rust toolchain and other tool versions, just, nextest, cargo-deny, and cargo-mutants are already configured. Run doctests separately from cargo-nextest. Use cargo-machete to find candidate unused dependencies, then verify the results before removing anything. Validate the commands against pinned versions before relying on them.

**Architecture and authorization gates.** Add controlled commands such as `cargo xtask check-architecture`, `check-policy`, and `check-test-integrity`, backed by the metadata graph, protected paths, and approval of acceptance changes. Implement these project-specific checks and configure a Cargo alias, or invoke `cargo run -p xtask --` directly. Independent CI needs a trusted source beyond the PR's justfile or xtask. Add negative self-tests for the gates covering forbidden dependencies, skipped tests, changes to protected files, expired exceptions, and failing performance evidence. Each case must be rejected.

### 29 | Pinned Toolchains, Build Provenance, and Releases

**REL-01 MUST** — Pin a specific Rust toolchain release and distinguish the MSRV from the actual build toolchain. Pin CI actions by commit, containers by digest, installed tools by version, and the appropriate lockfile, dependency mirror, and security-database policies. Example below.

```toml
# rust-toolchain.toml
[toolchain]
channel = "1.88.0" # 仅示例，不代表推荐当前版本
components = ["rustfmt", "clippy"]
profile = "minimal"
```

Add `rust-src` when needed. Pin nightly separately for Miri or other specialized tooling. Choose supported, verified versions containing security fixes, and update and re-verify periodically. Maintain `tools.lock` or an equivalent installation manifest. Install and verify pinned tools from trusted sources. Keep version selection outside the implementing agent's discretion. Pinned inputs help reproducibility. A bit-for-bit reproducibility claim requires measurement in an independent environment.

**REL-02 MUST** — A trusted release job builds only an approved commit or tag and verifies the artifacts. Generate an SBOM, hashes, signatures, and build provenance such as SLSA provenance. Record targets, features, compiler options, dependencies, and gate reports. Isolate release permissions from ordinary agent and PR runners. Address cache poisoning, artifact substitution, and malicious `build.rs` files or macros. Verify that signatures and provenance match the actual artifacts. SLSA level claims require evidence beyond adopting the [SLSA provenance format](https://slsa.dev/spec/v1.0/provenance).

**REL-03 MUST** — Complete release package tests, SemVer review, documentation, licensing, CHANGELOG and `SECURITY.md` updates, vulnerability intake and response, rollback or withdrawal planning, and downstream notification procedures. For a cryptographic library, state the algorithms and parameter sets, audit scope, supported platforms, risk limitations, research prototype status, and any actual certifications.

### 30 | Implementation Checklist and Audit Evidence

**Phase A. Initialization and design approval**

- [ ] Select E1, E2, or E3, and assign owners, applicable requirements, and approval paths.
- [ ] Establish the threat model, ADRs, contracts, standards, and errata inventory, then freeze independent acceptance.
- [ ] Define supported platforms, MSRV, tool versions, dependency policy, and performance budgets.
- [ ] Establish the workspace, visibility rules, architecture graph, dependency checks, and protected paths.
- [ ] Create `AGENTS.md`, specialized skills, lint and deny policies, a justfile, and controlled CI. Test the gates with negative cases.

**Phase B. Development and PRs**

- [ ] Use a risk classification, specification IDs, authorized writable paths, and acceptance checklist for each task.
- [ ] Follow the contracts for types, errors, concurrency, resources, unsafe code, and secret lifecycles.
- [ ] Pass baseline verification, architecture, dependency, and policy checks, and independent tests.
- [ ] Gather applicable standard-vector, differential, adversarial, fuzzing, Miri, Loom, performance, and side-channel evidence.
- [ ] Obtain independent reviewer approval and arrange separate review for changes to protected assets.

**Phase C. Release and operations**

- [ ] Complete applicable gates on actual release configurations and supported targets.
- [ ] Confirm there are zero unresolved P0 issues and all exceptions are authorized, valid, and traceable.
- [ ] Match reports, approvals, commits, and artifact hashes.
- [ ] Generate and verify the SBOM, build provenance, and signatures, then have the approver authorize release.
- [ ] Maintain security advisories, vulnerability response, dependency and tool updates, performance baselines, and audit records.

Illustrative minimum release evidence schema. Generate real records in trusted CI and prohibit fabricated agent-supplied values.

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

The final gate accepts only authentic evidence from a trusted source that matches the configuration and commit. Block release if any mandatory check is NOT_RUN, FAIL, timed out, or lacks evidence. Assign NOT_APPLICABLE only through trusted rules and independent approval.

## Appendix A. AI-Generated Code Anti-Patterns and Remediation

| Anti-pattern | Primary risk | Check or remediation |
| --- | --- | --- |
| Adding many clones, `Arc`, or `RefCell` values to satisfy the borrow checker | Hidden ownership problems and copying overhead | Audit ownership and explain necessary copies |
| Defaulting to `Arc` plus `Mutex` or holding locks across `await` | Contention, deadlocks, and reduced throughput | Lexical scopes, architecture review, Loom, and load testing |
| `unwrap`, direct indexing of unvalidated inputs, or panics | Crashes triggered by untrusted input | Explicit errors, range checks, and fuzzing |
| Swallowed errors, false defaults, and `todo` placeholders | Hidden failures and incorrect semantics | Error contracts, independent tests, and lints |
| Proliferation of `bool` and `String` arguments | Confused semantics and invalid states | Newtypes, enums, and validating constructors |
| Unnecessary generics or dynamic dispatch | Complexity, compilation cost, or hot-path overhead | API review and measurements |
| Hallucinated APIs or unapproved dependencies | Build failures and supply-chain risk | Versioned documentation, `cargo check`, and dependency gates |
| Unbounded queues, recursion, caches, and retries | Denial of service and memory exhaustion | Explicit limits, cancellation, and stress testing |
| Casual use of unsafe code or atomic orderings | Undefined behavior and races | Controlled cores, safety contracts, and specialized review |
| Deriving `Debug`, `Copy`, or `Serialize` for secrets | Leaks and uncontrolled copies | Safe types and secret-handling review |
| Nonconforming arithmetic or RNG fallback | Cryptographic errors or weaker security | Standard vectors, failure injection, and traceability to the specification |
| Secret-dependent branches, table accesses, or early returns | Side channels | Audit, optimized artifact review, and target-hardware verification |
| Repeated allocations, transcoding, and fragmented tasks on hot paths | Latency and resource regressions | Benchmarks, profiling, and budgets |
| Rewriting snapshots, assertions, or gates | Circular verification and false passes | Isolated privileges, independent acceptance, and controlled CI |

## Appendix B. Rule-to-Verification Traceability

| Rule ID | Where it is enforced or checked | Acceptable evidence | Approver |
| --- | --- | --- | --- |
| GOV-01–05 | G0/G6, protected branches, and sandbox | Controlled diff, authorization, and CI logs | Architecture or release owner |
| ARC-01–03 | G0/G2/G3 | Contracts, dependency graph, and API/ABI compatibility records | Architecture owner |
| CODE-01–02 | G1/G2/G3 | Lints, failure-path and resource tests, and exception records | Rust reviewer |
| SAFE-01 | G3/G5 | Unsafe inventory, safety contracts, and applicable dynamic verification | Unsafe-code reviewer |
| SEC-01 | G0/G3 | Threat model and a map from risks to controls | Security owner |
| CRYPTO-01–05 | G2/G3/G5/G6 | Specification traceability, known-answer and differential tests, secret and side-channel audits | Crypto owner |
| SUP-01 | G3/G6 | Resolved dependency graph, vulnerability and license checks, audit, and SBOM | Supply-chain owner |
| PERF-01–03 | G4/G6 | Approved budgets, measured benchmarks, and comparison report | Performance owner |
| VER-01–02 | G2/G5 | Independent vectors, applicable deep verification, and reproducible failures | Verifier |
| REL-01–03 | G6 | Provenance, signatures, and approvals for the same commit and artifacts | Release owner |

## Appendix C. References and Scope of Further Implementation

- [Cargo Workspaces](https://doc.rust-lang.org/cargo/reference/workspaces.html), [Cargo Features](https://doc.rust-lang.org/cargo/reference/features.html), [Rustonomicon](https://doc.rust-lang.org/nomicon/safe-unsafe-meaning.html), and the [Clippy lint index](https://clippy.rust-lang.org/master/index.html).
- [cargo-deny advisories](https://embarkstudios.github.io/cargo-deny/checks/advisories/cfg.html), [Wycheproof](https://github.com/C2SP/wycheproof), [subtle](https://docs.rs/subtle/latest/subtle/), and [zeroize](https://docs.rs/zeroize/latest/zeroize/).
- [NIST FIPS 203](https://csrc.nist.gov/pubs/fips/203/final), the [PQC standards announcement](https://csrc.nist.gov/News/2024/postquantum-cryptography-fips-approved), and [CMVP](https://csrc.nist.gov/projects/cryptographic-module-validation-program).
- [Using GitHub Actions securely](https://docs.github.com/en/actions/reference/security/secure-use) and [SLSA provenance](https://slsa.dev/spec/v1.0/provenance).
