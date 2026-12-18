+++
title = 'Chapter 001｜现代密码学基础与量子计算的威胁'
date = 2026-12-18
draft = false
math = true
categories = ['密码学']
summary = '从哈希、签名和模运算入手，理解 Shor 与 Grover 如何影响密码系统，并完成第一个 Rust 数学实验。'
+++

*QGenesis Crypto · 入门精讲版 v1.2 · Chapter 001*

> 本章目标：建立现代密码学的基本概念，区分哈希、对称加密、数字签名和密钥封装；理解模运算及经典公钥密码的数学基础；初步理解 Shor 与 Grover 算法对密码学的影响；完成第一个 Rust 数学实验。

**课程定位：** 零基础入门\
**建议用时：** 4–6 小时（建议分三个阶段）\
**工程产出：** 模运算、GCD、模幂教学模块及边界测试\
**状态：** 教学代码；未经过密码学安全验证，不用于真实密钥或资产。

文章从基本概念与手算入手，配有 Python 对照和 Rust 实验。只需初等算术与基本编程知识。可以先读第 1–2 节理解密码原语，再读第 3–5 节了解模运算和量子算法，最后看第 6 节的 Rust 实现。

## 1｜密码学究竟在解决什么问题？

设想 Alice 要向 Bob 发送一条消息：

```txt
Transfer 100 QGX to Bob
```

通信网络并不可信。攻击者 Eve 可能窃听、修改、伪造或重放消息。因此密码学系统通常关注以下安全目标：

| 安全属性 | 英文 | 要解决的问题 |
| --- | --- | --- |
| 机密性 | Confidentiality | 未授权者能否读取消息？ |
| 完整性 | Integrity | 数据是否遭到未授权修改？ |
| 真实性 | Authenticity | 消息或实体是否来自声称的来源？ |
| 不可否认性 | Non-repudiation | 是否有可验证的授权证据，支持事后归责？ |

不可否认性不是单靠“有一个签名”就能自动成立；密钥控制、身份绑定、签名策略、审计和法律语境都很重要。

对于公开区块链，交易内容通常是公开的，重点在于交易完整性、来源认证和授权证明，而不一定是交易机密性。

### 1.1｜从一条交易理解威胁模型

我们先不讨论复杂算法。设 Alice 与 Bob 是两个合法用户，Eve 能控制他们之间的网络。这里的「控制网络」指她可以读取公开传输、丢弃消息、改动消息、发送自己构造的消息或再次发送以前的消息，但默认她没有获得 Alice 的私钥。这个关于敌手能力和限制的假设叫作**威胁模型（Threat Model）**。

```txt
合法发送者 Alice      不可信通信网络       合法接收者 Bob
   消息 M  ────────────→ Eve ───────────────→  收到的消息 M'
                             读取 / 修改 / 伪造 / 重放
```

原始消息 Transfer 100 QGX to Bob 中，若金额变为900，是完整性问题；若未经 Alice 授权，却被声称是 Alice 发送的，是真实性与授权问题；若同一合法交易被执行两次，是新鲜性（Freshness）或重放问题。后三种问题即使在完全公开的账本中也依然存在。

| 场景 | 是否属于保密问题 | 还需要什么 |
| --- | --- | --- |
| Eve 阅读公开交易金额 | 不一定，公开账本允许读取 | 是否需要隐私取决于协议 |
| Eve 修改金额 | 不是单纯保密问题 | MAC/签名/AEAD 的认证验证 |
| Eve 冒充 Alice | 认证问题 | 正确公钥与身份的绑定 |
| Eve 重发合法历史交易 | 重放问题 | nonce、序列号、状态规则 |
| Eve 丢弃全部消息 | 可用性问题 | 网络容错、重试、资源控制 |

可用性（Availability）也是信息安全的目标，但密码算法不能保证网络永远畅通。这里不能把加密理解成解决所有安全问题的万能方法。

### 1.2｜从古典密码到后量子密码

古典移位密码把字母编号 x 改为 (x+k) mod26。它只有26种移位选择，容易通过枚举或语言统计分析恢复。现代密码学不再把算法隐藏当作主要安全来源，而是要求即使敌手知道算法，也应难以在规定资源下突破对应的安全目标。

这就是 Kerckhoffs 原则的核心：算法、协议和实现可以公开审查，关键秘密保存在受保护的密钥或秘密状态中。公开算法不意味着公开私钥，也不保证开源代码天然安全。

现代密码学发展出不同层次：对称密码保护数据，公钥密码解决公开信道上的密钥建立和签名认证，严格安全定义则刻画攻击者的能力及成功概率。后量子密码学沿用这些安全目标，但尝试更换容易受已知量子算法影响的数学假设。

### 1.3｜正确性与安全性：第一条必须掌握的区分

假设有人发明一个加密函数：

$$
E_k(m)=m,\qquad D_k(c)=c.
$$

它完全满足解密恢复原消息的关系：

$$
D_k(E_k(m))=m.
$$

但是密文就是明文，任何人都能读取。这个反例说明「能够正确加解密」不等于「能够保密」。

更正式地，加密正确性要求合法密钥与输入下解密恢复原文（若允许失败，需要有严格的失败概率界）。安全性则要问：敌手能看到什么、能查询什么、想实现什么目标，以及成功概率有多大。

以不可区分性游戏为例：敌手选择两个等长消息 m0,m1；挑战者随机选 b∈\{0,1\}，给出其中一个消息的密文；敌手猜 b。若只能随机猜测，成功率为1/2。若成功率为0.8，使用半尺度约定的优势为 \|0.8−0.5\|=0.3。

这不是完整的 IND-CPA 定义（正式模型还规定密钥、查询及资源），而是先建立「用游戏和概率表达安全」的思维。后续 《PQC-002｜安全定义、攻击游戏与归约》 会进一步严格化。

## 2｜现代密码学的基础原语

密码学原语（Cryptographic Primitive）是构建安全协议的基础组件。不同原语解决的问题不同，不能互相替代。

| 原语 | 常见例子 | 主要用途 |
| --- | --- | --- |
| Cryptographic Hash | SHA-256、SHA3-256 | 固定长度摘要、完整性构件 |
| MAC | HMAC、KMAC | 使用共享密钥验证消息真实性与完整性 |
| Symmetric Encryption / AEAD | AES-GCM、ChaCha20-Poly1305 | 使用共享密钥加密并认证数据 |
| Digital Signature | Ed25519、ECDSA、ML-DSA | 私钥签名、公钥验证 |
| KEM | ML-KEM | 建立共享秘密，再交给 KDF 和 AEAD 使用 |

### 2.1 哈希函数（Hash Function）

密码学哈希函数把任意长度输入映射为固定长度摘要：

$$
H:\{0,1\}^{*}\rightarrow\{0,1\}^{n}
$$

例如 SHA3-256 的输出长度固定为 256 bit，也就是 32 byte。输入可以是文本、图片、文件或模型权重。

密码学哈希的三个重要安全属性：

- **原像抗性（Preimage Resistance）：** 给定摘要 h，难以找到满足 H(m)=h 的消息 m。
- **第二原像抗性（Second Preimage Resistance）：** 给定消息 m，难以找到不同消息 m'，使 H(m')=H(m)。
- **碰撞抗性（Collision Resistance）：** 难以找到任意两个不同消息 m、m'，使 H(m)=H(m')。

有限输出空间映射无限输入空间，碰撞在数学上必然存在。安全目标是让寻找碰撞在计算上不可行。哈希不是加密，没有对应的解密密钥或解密操作。

### 2.2 对称加密（Symmetric Encryption）

加密和解密使用同一个共享密钥：

$$
c=E_k(m),\qquad m=D_k(c)
$$

AES 是常见的对称密码算法。实际应用应优先使用 AEAD 模式（如 AES-GCM），同时提供机密性和完整性保护，并遵循 nonce 唯一性等使用要求。

关键工程问题：通信双方如何安全地建立和管理共享密钥？这引出公钥密码学与 KEM。

### 2.3 公钥密码学（Public-Key Cryptography）

典型公钥系统有一对相关密钥：

- pk：Public Key，公钥，可以公开。
- sk：Secret Key，私钥，必须保密。

不同公钥算法可能提供不同功能：加密、数字签名或密钥封装。不能因为它们都有公钥和私钥，就把它们视为相同算法。

### 2.4 数字签名（Digital Signature）

数字签名主要用于证明某条消息获得了对应私钥的授权，并让任何持有正确公钥的人验证签名。

**公式中的变量（先认识符号，再阅读算法）**

| 符号 | 英文 | 中文及具体含义 |
| --- | --- | --- |
| $m$ | Message | 原始消息，即要签名的数据字节串。例如 Alice 要授权的转账交易。 |
| $pk$ | Public Key | 公钥，供验证者使用。 |
| $sk$ | Secret Key | 私钥，由签名者秘密保存。 |
| $\sigma$ | Signature | 签名算法生成的数字签名，是独立于消息的字节串。 |
| $b$ | Boolean result | 验证结果变量：true（有效）或 false（无效）。 |

KeyGen（Key Generation）生成公私钥对；Sign（Signing）接收私钥和消息，输出签名；Verify（Verification）接收公钥、原始消息和签名，输出布尔结果。下面的等号表示抽象算法的输入与输出关系，省略了具体参数、随机性及可能的错误处理。

例如，令 m 为 UTF-8 编码后的文本 "Transfer 100 QGX to Bob"。Alice 使用自己的 sk 对 m 签名，得到 σ。Bob 用可信的 Alice 公钥 pk、收到的 m 及 σ 验证。如果有人修改金额，旧签名应当无法通过验证。数字签名并不加密 m，也不需要把 m 从签名中解密出来。

$$
(pk,sk)=\operatorname{KeyGen}()
$$

$$
\sigma=\operatorname{Sign}(sk,m)
$$

$$
b=\operatorname{Verify}(pk,m,\sigma)
$$

验证结果 b 表示有效或无效。实际系统还必须定义消息编码、签名上下文、算法标识、密钥身份绑定和防重放机制。

区块链交易通常包含交易内容和签名。节点验证签名，判断交易是否由对应私钥授权。未来 QGenesis Crypto 重点研究的 ML-DSA 就属于后量子数字签名。

### 2.5 密钥封装（Key Encapsulation Mechanism, KEM）

KEM 不是直接对任意长度消息加密，而是建立共享秘密：

**公式中的变量与函数**

| 符号 | 英文 | 中文及具体含义 |
| --- | --- | --- |
| $pk$ | Encapsulation/Public Key | 封装公钥，供封装方使用。FIPS 203 中也记为 ek。 |
| $sk$ | Decapsulation/Secret Key | 解封装私钥，由解封装方秘密保存。FIPS 203 中也记为 dk。 |
| $c$ | Ciphertext | 封装密文，是 Encaps 输出并发送给解封装方的字节串。它不是应用明文 m 加密后的密文。 |
| $K_A$ | Shared Secret | Alice 封装时得到的共享秘密。下标 A 表示 Alice。 |
| $K_B$ | Shared Secret | Bob 解封装时得到的共享秘密。下标 B 表示 Bob。 |

Encaps（Encapsulation，封装）以可信的封装公钥为输入，通常使用新鲜随机性，同时生成封装密文 c 与共享秘密 K\_A。Decaps（Decapsulation，解封装）使用解封装私钥和收到的 c，计算共享秘密 K\_B。

以 ML-KEM-768 为例，封装公钥是1184字节，封装密文 c 是1088字节，共享秘密 K\_A、K\_B 各为32字节。尺寸取决于所选算法及参数集，并不是所有 KEM 都具有相同长度。参见 [NIST FIPS 203](https://csrc.nist.gov/pubs/fips/203/final)。

注意：这些抽象公式中没有应用消息 m。KEM 的职责是建立秘密，实际消息由后续协议中的 KDF 和 AEAD 处理。

$$
(pk,sk)=\operatorname{KeyGen}()
$$

$$
(c,K_A)=\operatorname{Encaps}(pk)
$$

$$
K_B=\operatorname{Decaps}(sk,c)
$$

在正确执行时，双方得到相同的共享秘密：

$$
K_A=K_B
$$

随后使用 KDF 派生合适的会话密钥，并交给 AEAD 加密实际通信数据。ML-KEM 是我们计划学习和实现的后量子 KEM 标准。

> **区分两种密文**
>
> 普通加密中，c 通常表示应用消息 m 加密后的密文；KEM 中，c 表示为了建立共享秘密而产生的封装密文。二者使用同一个字母只是符号习惯，实际职责不同。为避免混淆，后续也可以分别记作 $c_{\mathrm{KEM}}$（封装密文）和 $C_{\mathrm{AEAD}}$（应用密文）。
>
> 流程：Bob 生成公私钥 → Alice 获得可信公钥并封装 → 发送 c → Bob 解封装 → 双方获得共享秘密 → 依据标准协议派生会话密钥并保护消息。共享秘密与私钥不会直接发送到网络。KEM 本身不提供对端身份认证，公钥必须通过可信方式绑定身份。

### 2.6｜先读懂本章的数学符号和数据单位

本章的公式不要求高等数学基础，先认清以下符号。后续 Chapter 002 会继续讲二进制与十六进制的具体运算。

| 符号 | 含义 | 举例 |
| --- | --- | --- |
| m,M | 消息、明文 | UTF-8 字节串 |
| c,C | 密文或封装密文 | 具体含义取决于接口 |
| k,K | 对称密钥、共享秘密 | 32B 字节串（示例） |
| pk,sk | 公钥、私钥 | Sign/Verify 的不同输入 |
| H(m) | 对 m 计算哈希 | SHA3-256(m) |
| σ | 签名 | Verify 的输入 |
| a mod q | a 除以正整数 q 的规范余数 | 17 mod5=2 |
| ⊕ | 按位异或 XOR | 1⊕1=0 |
| ∥ | 字节串拼接（concatenation） | ab∥cd=abcd |
| ⊥ | 失败或拒绝，不返回明文等正常值 | AEAD 认证失败 |

1 bit 只有两种可能取值0、1，1 byte=8 bit，一个十六进制字符表示4 bit。因此32 byte=256 bit=64个十六进制字符。十六进制只是展示字节的方式，不是加密。字符串 "abc" 的 UTF-8 字节为 61 62 63（hex）。密码函数处理精确的字节或 bit 序列，文本编码、空格、换行和字段顺序都可能影响结果。

$$
|\{0,1\}^n|=2^n.
$$

这个式子的意思是 n 个 bit 各有两种选择，所有可能的串共2\^n个。符号 \{0,1\}\* 中的星号表示任意有限长度的 bit 串，包括空串，而不是乘法。

### 2.7｜哈希详解：真实 SHA3-256 的输入与输出

使用公开标准 SHA3-256，实际计算下列两个消息的摘要：

```txt
输入 abc（3 bytes）：
3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532

输入 abd（3 bytes）：
f5f119fa0e57ad6839cdcd08902827a07120b6cf490e34af8f12144dc0dcec45
```

两个输出均为32B。虽然文本只改变一个字符，但摘要有149个 bit 不同（本次 Python 实测）。注意 abc 与 abd 的最后一个 ASCII 字节相差3个 bit，这不是单比特扰动实验。雪崩现象（Avalanche Effect）意味着小输入变化可能造成广泛输出变化，但单次雪崩不能证明哈希安全；PQC-026 会研究统计模型和更多实验。

三类哈希问题可以用同一个靶子帮助理解：

- 原像：已知某个摘要 h，找任意消息使 H(m)=h。
- 第二原像：已知一条指定消息 m，找另一条不同消息但摘要相同。
- 碰撞：没有规定第一条消息，自己找任意不同的 m1、m2 使摘要相同。

为何碰撞更容易？假设摘要有 n bit，输出空间 N=2\^n。对 k 个不同消息，候选消息对的数量为 k(k−1)/2。当 k 约为 √N 时，候选对数已与 N 同量级。

理想随机哈希模型下，无碰撞概率：

$$
P_{\rm no}=\prod_{j=0}^{k-1}(1-j/N).
$$

当 k 相对 N 较小时，可近似得到

$$
P_{\rm collision}\approx1-e^{-k(k-1)/(2N)}.
$$

这就是生日界（Birthday Bound）的来源。例如23个人的生日（假定365天独立均匀）至少有两人相同的概率约50.73%；8-bit 理想摘要的20次查询发生碰撞的精确概率约53.32%。实际 Python 已核对。SHA3-256 的理想经典通用碰撞搜索量级约2\^128，固定目标原像搜索约2\^256；这里是理想模型复杂度，不是对所有输入和实际硬件的安全承诺。

### 2.8｜为什么只发送消息和哈希不等于消息认证？

设 Alice 发送 (m,H(m))。Eve 把 m 改为 m'，她也能计算 H(m')，再发送 (m',H(m'))。接收方重算摘要后仍可能接受。哈希算法是公开的，并没有秘密密钥。

若接收方通过可信渠道事先获得正确摘要，例如已认证的发布清单，则哈希可以帮助校验数据是否符合该承诺。不能忽略这个可信前提。

消息认证码 MAC（Message Authentication Code）增加共享秘密：

$$
t=\operatorname{Tag}(k,m),\qquad b=\operatorname{Verify}(k,m,t).
$$

合法接收者也持有 k，验证标签是否与消息匹配。公开普通哈希是无密钥函数；MAC 是带密钥的认证原语。HMAC-SHA256 是一种标准构造，而不是简单地拼接密钥与消息再哈希。

```txt
公开哈希：message → SHA3-256 → digest
共享认证：key + message → HMAC → tag
验证 MAC：key + received_message + tag → accept / reject
```

MAC 不隐藏消息内容，且持有同一密钥的任一方都可以生成标签，所以通常不能单独向第三方证明究竟是哪一方授权。数字签名的公开验证特性在这里不同。

### 2.9｜对称加密：用 XOR 理解可逆性，再理解 AEAD

暂时用四位 bit 串说明为什么同一个秘密可以完成加密和解密：

```txt
m = 1010
k = 1100
c = 0110   （m XOR k）
m = 1010   （c XOR k）
```

代数上 (m⊕k)⊕k=m，因为 k⊕k=0。若 k 与消息等长、均匀随机、独立、保密且只用一次，这就是一次性密码本 OTP 的基本形式。密钥重复使用时：

$$
c_1\oplus c_2=m_1\oplus m_2.
$$

因此「用了 XOR」绝不等于安全。XOR 只是一个可逆的基本运算。

现代对称密码通常使用 AEAD（Authenticated Encryption with Associated Data）。定义：

$$
(C,T)=\operatorname{Seal}(K,N,A,M).
$$

$$
\operatorname{Open}(K,N,A,C,T)=M\text{ 或 }\bot.
$$

K 是密钥；N 是 nonce（其唯一性/随机性要求取决于算法）；A 是附加认证数据 AAD（通常不加密，但受认证）；T 是认证标签。例：加密模型权重时，公开的文件版本可作为 AAD，权重为明文。修改密文或 AAD 后，原标签应无法通过验证。认证失败不得把未认证的明文交给上层。

AES 本身是128-bit 分组密码，可使用128/192/256-bit 密钥；AES-GCM 是基于它的认证加密方案。对同一 GCM 密钥必须按规范避免 nonce 重复。实际通信优先使用成熟 AEAD 和已经分析的协议，不自造加密组合。详细数学与 Rust 实验见 《PQC-003｜对称加密、一次性密码本与 AEAD》。

### 2.10｜公钥加密、数字签名与密钥封装的完整流程

公钥加密：任何知道 Bob 公钥的人都可以加密，只有掌握对应私钥的 Bob 能够按算法解密。加密本身未必认证发送者。签名：Alice 使用自己的私钥签署，验证者使用 Alice 的可信公钥验证。签名不能隐藏消息，也不是「用私钥加密」；它是具有独立构造和安全定义的原语。

```txt
公钥加密：Bob 的 pk + message → ciphertext
          Bob 的 sk + ciphertext → message

数字签名：Alice 的 sk + message → signature
          Alice 的 pk + message + signature → valid / invalid
```

KEM 建立共享秘密而不直接封装任意用户消息。假设 Alice 已得到可信的 Bob 封装公钥：

```txt
Bob：KeyGen → (pk, sk)
Bob 的 pk ───────────→ Alice
Alice：Encaps(pk) → (c, KA)
             c ─────→ Bob
Bob：Decaps(sk, c) → KB

正确执行时 KA = KB（按算法规定的正确性条件）。
共享秘密 → 标准 KDF → 会话密钥 → AEAD → 实际数据
```

KDF（Key Derivation Function，密钥派生函数）用于把输入密钥材料与协议上下文派生成适当长度、用途的密钥。不同发送方向、协议与用途通常有明确的标准密钥调度，不能无分析地将同一密钥复用给不同原语。

重要的是：KEM 本身不自动证明公钥属于 Bob。如果 Eve 能替换公钥，Alice 可能与错误对端建立共享秘密。需要证书、已认证的公钥登记或标准认证握手。签名、KEM、KDF、AEAD 的组合也必须使用经过分析的协议，不能只靠随意拼接算法名称。

### 2.11｜原语选型的第一张工程决策表

| 你的目标 | 应先考虑 | 不能单独依赖 |
| --- | --- | --- |
| 校验可信清单中的模型文件 | 密码学哈希 | 不可信来源同时提供的摘要 |
| 共享密钥双方的请求认证 | 标准 MAC | 公开哈希 |
| 保密并认证网络记录 | 标准 AEAD | 仅加密或 XOR |
| 向第三方验证模型发行者或交易授权 | 数字签名 + 公钥信任 | MAC 或 KEM |
| 建立会话共享秘密 | KEM/经过认证的密钥建立协议 | 单独 SHAKE 或固定密码 |
| 防止重复支付 | 签名覆盖 nonce、网络和账本状态检查 | 单独签名或哈希 |

> 当你开始开发自己的 QGenesis Crypto 时，应先实现与验证各原语，再设计协议。AI 模型签名、Agent 安全通信和钱包交易分别对应不同目标，不应该共用一个所谓万能的 encrypt/decrypt 函数。

### 2.12｜Python 实验 A：真实哈希和 MAC

以下只使用 Python 标准库，帮助你先看清原语行为。核心 Rust 哈希会在 Chapter 003–005 自主实现。这里的固定 key 为公开测试夹具，不能作为真实 MAC 密钥。

```py
import hashlib
import hmac

m = b"Transfer 100 QGX to Bob"
changed = b"Transfer 900 QGX to Bob"
key = bytes(range(32))

digest = hashlib.sha3_256(m).digest()
changed_digest = hashlib.sha3_256(changed).digest()
tag = hmac.new(key, m, "sha256").digest()
print(digest.hex())
print(changed_digest.hex())

# 改消息而不改原摘要：不一致。
assert digest != changed_digest
# 敌手也能重算新摘要，所以只比较公开摘要无法认证。
assert hashlib.sha3_256(changed).digest() == changed_digest
# 接收方有正确共享密钥时，旧标签不能验证修改后的消息。
assert hmac.compare_digest(hmac.new(key, m, "sha256").digest(), tag)
assert not hmac.compare_digest(
    hmac.new(key, changed, "sha256").digest(), tag
)
```

实际运行结果：原消息 SHA3-256 为 1751a826066703de7c41cb2298569d45620e6d28fd94f7027d4eb796ecd98815；修改后为 4d12f2f2f5157f84757fa3bbffe9976e5b65f8acdcf86e4c2a1da6f69420f6d5。MAC 正例与修改消息负例均通过。此实验演示职责差异，不构成对任意 MAC 安全性的证明。

## 3｜模运算（Modular Arithmetic）

模运算是公钥密码学、有限域和格密码学的重要数学基础。

```txt
17 mod 5 = 2
```

一般地，若：

$$
a=kq+r,\qquad 0\le r<q
$$

则：

$$
a\bmod q=r
$$

这里 q 是模数，r 是余数。可以把它直观理解为一个循环整数空间。

模运算的常用性质：

$$
(a+b)\bmod q=((a\bmod q)+(b\bmod q))\bmod q
$$

$$
(ab)\bmod q=((a\bmod q)(b\bmod q))\bmod q
$$

这些性质允许在计算过程中及时约减数值。后续的有限域、多项式运算和 NTT 都会大量使用它们。

### 3.1｜时钟直觉、规范余数与同余

把12小时钟想成整数模12的空间。现在10点，再过5小时，时针指向3，因为 (10+5) mod12=3。模运算不是把原数变成小数，也不是普通除法，而是取完整循环后的剩余位置。

| 原整数 a | 模数 q | 除法分解 | 规范余数 |
| --- | --- | --- | --- |
| 17 | 5 | 17=3×5+2 | 2 |
| 20 | 17 | 20=1×17+3 | 3 |
| −3 | 17 | −3=(−1)×17+14 | 14 |
| −18 | 17 | −18=(−2)×17+16 | 16 |

数学上对正模数 q，余数总在0至q−1。Rust 的带符号整数 % 是截断余数，例如 -3 % 17 得 -3；数学规范余数用 (-3i64).rem\_euclid(17) 得14。Python 对正模数的 % 已采用非负余数。跨语言比较时必须明确这一点。

同余的定义是：

$$
a\equiv b\pmod q\iff q\mid(a-b).
$$

符号 q∣(a−b) 表示 q 整除 a−b。−3、14、31 在模17下属于同一个同余类，因为彼此之差为17的整数倍。格密码中的小负系数与非负编码就是通过这一关系连接的，例如 ML-KEM 中 −1≡3328 mod3329。

### 3.2｜为什么运算过程中可以提前取模？

令 a=a0+kq、b=b0+lq，其中 a0=a mod q、b0=b mod q。

加法展开：

$$
a+b=a_0+b_0+(k+l)q.
$$

最后一项是 q 的倍数，取模后消失，所以只需计算 a0+b0 的模。

乘法展开：

$$
ab=(a_0+kq)(b_0+lq)
=a_0b_0+q(a_0l+b_0k+klq).
$$

同理，带 q 的项均可丢弃。这就是我们可以在每次加乘后约减的数学原因。并不是编程语言特有的优化。

手算 q=17、a=20、b=−3：

$$
a+b=17\equiv0,\quad
a-b=23\equiv6,\quad
ab=-60\equiv8\pmod{17}.
$$

提前约减也得到3+14≡0、3−14≡6、3×14≡8，结果一致。

### 3.3｜模逆元：为什么不能直接做除法？

在实数中，除以3等同乘以1/3；但模整数空间没有普通分数运算。我们找一个整数 x，使 3x≡1 mod17。试算3×6=18≡1，所以3的模17乘法逆元是6：

$$
3^{-1}\equiv6\pmod{17}.
$$

由此 8/3 在模17中（按逆元定义）等于8×6 mod17=14，而普通整数除法8/3=2完全是不同概念。

逆元存在的充要条件是 gcd(a,q)=1，其中 gcd 是最大公约数。例如5在模15下没有逆元，因为5与15的最大公约数为5，任何5x的模15结果都只可能是0、5或10，无法得到1。证明及算法见 PQC-009。

这也说明模运算不能随意约去乘数：2×1≡2×4 mod6，但1与4不同余。模6中的2没有乘法逆元。

### 3.4｜模幂：大数为何仍然可以逐步计算？

密码算法经常计算 $a^e\bmod q$。如果先计算整数 a\^e，数值可能极大。平方乘法利用指数二进制展开，每次平方或乘法后取模。

例：求 3\^13 mod17，13=8+4+1。

| 幂 | 模17结果 |
| --- | --- |
| 3\^1 | 3 |
| 3\^2 | 9 |
| 3\^4 | 13 |
| 3\^8 | 16 |

因此

$$
3^{13}\equiv16\cdot13\cdot3
=624\equiv12\pmod{17}.
$$

普通逐次乘法需要与指数数值成正比的循环；平方乘约与指数位数成正比。Rust 实验会实现这个算法，但只用于公开教学整数；直接依赖秘密指数的分支和循环不是生产级恒定时间实现。

### 3.5｜与后量子数学的衔接：先建立直觉

ML-KEM 和 ML-DSA 都需要长度256的多项式：

$$
a(X)=a_0+a_1X+\cdots+a_{255}X^{255}.
$$

它们的系数分别在模3329和模8380417的有限整数空间中运算，且多项式次数按 $X^{256}+1$ 约减，即 $X^{256}=-1$（在相应商环内）。

不要急着理解整套格密码。现在只需知道：模加、模减、模乘、规范代表元和逆元将成为有限域、商环及数论变换的基础。后续学习入口：《Volume II｜密码学数学基础》；《Volume V｜格理论与格密码学》。

## 4｜经典公钥密码为何难以破解？

密码学安全通常依赖特定数学问题在给定参数下的计算困难性，而不是仅仅依赖“公式很复杂”。

### 4.1 整数分解与 RSA

例如：

$$
61\times53=3233
$$

正向相乘很容易。若只给出 3233，要求找到其质因数，则需要进行因数分解。RSA 的安全性与大整数分解问题密切相关（完整安全性还涉及具体构造和参数）。

### 4.2 离散对数与 Diffie–Hellman / ECC

一个简化的离散对数表达：

$$
y=g^x\bmod p
$$

已知 g、x、p，计算 y 很直接；已知 g、y、p，反向求 x 在合适群和参数下可能非常困难。椭圆曲线密码依赖相应群上的离散对数困难问题。

这些困难问题在经典计算模型下支撑了 RSA、DH、ECDSA、Ed25519 等传统公钥密码方案。

### 4.3｜完整手算 RSA：数学关系究竟怎样工作？

以下使用经典公开教科书小参数，只有教学价值；裸 RSA 是确定性的，不是安全加密方案，也不等同正式 RSA 签名。

步骤1：选择两个不同质数 p=61、q=53。

$$
N=pq=3233.
$$

Euler 函数在两个不同质数的乘积上为 φ(N)=(p−1)(q−1)=60×52=3120，表示模N下可逆整数同余类的个数。

步骤2：选择公开指数 e=17，它与3120互素。求秘密指数 d，使

$$
ed\equiv1\pmod{3120}.
$$

可得 d=2753，因为 17×2753=46801=15×3120+1。于是教学公钥为 (N,e)=(3233,17)，秘密指数为2753。

步骤3：对整数消息 m=65 加密，c=m\^e modN。利用模幂：

| 幂 | 模3233结果 |
| --- | --- |
| 65\^1 | 65 |
| 65\^2 | 992 |
| 65\^4 | 1232 |
| 65\^8 | 1547 |
| 65\^16 | 789 |

指数17=16+1，所以 c=789×65 mod3233=2790。

步骤4：解密：

$$
m'=2790^{2753}\bmod3233=65.
$$

为什么能恢复？对与N互素的 m，Euler 定理给出 m\^\{φ(N)\}≡1 modN。因为 ed=1+15φ(N)，所以 m\^\{ed\}≡m。对不互素的消息，可以分别在模p、模q的空间考虑零和非零情形，再由中国剩余定理合并；PQC-005 与 PQC-009 提供详细证明。

为什么 N 的分解相关？如果敌手得到 p、q，就能计算 φ(N) 并求 d。真实 RSA 使用远大于3233的模数，并使用标准化填充/签名编码（如 OAEP/PSS）。不可从这个例子宣称所有 RSA 安全问题都与因数分解完全等价。

### 4.4｜完整手算 Diffie–Hellman：如何公开交换共同秘密？

有限域 DH 的教学参数 p=23、g=5。Alice 选择秘密 a=6，Bob 选择秘密 b=15。双方计算各自的公开值：

$$
A=g^a\bmod p=5^6\bmod23=8,
\quad B=g^b\bmod p=5^{15}\bmod23=19.
$$

```txt
Alice                                    Bob
秘密 a=6                                 秘密 b=15
公开 A=8  ─────────────────────────────→
          ←───────────────────────────── 公开 B=19
K_A=19^6 mod23                           K_B=8^15 mod23
   =2                                       =2
```

两边为何一致？

$$
B^a=(g^b)^a=g^{ab}=(g^a)^b=A^b.
$$

攻击者看到 p,g,A,B，但不应在合适的真实群与参数下轻易恢复秘密或共享值。已知 g 与 g\^a 反求 a 是离散对数问题（DLP）。计算共享值的困难性还涉及 CDH/DDH 等不同假设，不能直接混为一谈。

ECC 将这一类结构搬到椭圆曲线群上，用点加法与标量乘法。例如公开点 Q=xG，x 为秘密标量，G 为基点；求 Q 容易，而从 G,Q 恢复 x 在适当参数下困难。ECDSA 与 Ed25519 的传统安全基础与相应椭圆曲线群困难问题有关。

这个 DH 例子没有身份认证、真实随机源或密钥调度，只说明代数关系。实际安全通信应使用经过认证的标准协议。KEM 是后量子时代替代某些传统密钥建立机制的重要构件。

### 4.5｜复杂度与安全位数

输入规模要按编码位长衡量，而不是整数的数值。例如 n-bit 空间有2\^n个元素。若某个攻击需要约2\^s个基本操作，常说其具有约 s bit 的工作因子；但「基本操作」、内存、成功率和查询模型必须明确。

| 位数 | 可能值数量 |
| --- | --- |
| 8 | 256 |
| 16 | 65536 |
| 32 | 4294967296 |
| 64 | 约1.84×10\^19 |
| 128 | 约3.40×10\^38 |

每增加1 bit，均匀穷举的候选空间翻倍。密钥长度却不一定等于安全位数：RSA 的模数位数不能直接与 AES 密钥位数比较；公钥构造有针对性数学攻击，哈希碰撞又有生日界。安全位数也不是运行时间的单位。

Python 实验 B（实际核对过关键例题）：

```py
from math import gcd

p, q = 61, 53
N = p*q
phi = (p-1)*(q-1)
e = 17
d = pow(e, -1, phi)
assert d == 2753
c = pow(65, e, N)
assert c == 2790
assert pow(c, d, N) == 65

p, g, a, b = 23, 5, 6, 15
A, B = pow(g, a, p), pow(g, b, p)
assert (A, B) == (8, 19)
assert pow(B, a, p) == pow(A, b, p) == 2
assert gcd(5, 15) == 5
```

这些公开小参数只是检验数学关系，不用于真实密钥或通信，也不证明上述构造已安全实现。

## 5｜量子计算为什么改变了安全边界？

### 5.1 经典比特与量子比特

> **本节目标（零基础精讲）：** 不需要先学完量子力学。先理解 bit 与 qubit，再认识复数、基向量和振幅，最后手算测量概率与量子门。读完应能独立解释原来的三个核心公式，而不是只记住它们。建议单独安排60–90分钟，按顺序阅读下列小节。

#### 5.1.1｜经典比特（Classical Bit）究竟是什么？

bit 是 binary digit（二进制数字）的缩写，是经典信息的基本单位。一个经典 bit 的取值只有0或1，例如数字电路可以用两个不同的电压范围表示这两个逻辑状态。

若准备了一个值为0的理想经典 bit，读取它得到0；若准备了值为1的 bit，读取它得到1。我们也可以用抛硬币决定准备0还是1，但那是经典随机过程，并不代表一个确定的 bit 同时保存两个值。

n 个经典 bit 可以组成 $2^n$ 种不同的 bit 串。例如2 bit 的所有可能状态为00、01、10、11。某一时刻，确定的2-bit 寄存器只保存其中一种。

#### 5.1.2｜量子比特（Qubit）是什么？为什么需要两个数字？

qubit 是 quantum bit（量子比特）的缩写。它是量子信息的基本单位，可由具有两个可区分量子基态的物理系统编码，例如经过适当控制的原子能级或超导量子电路。

经典 bit 的0和1是两个逻辑值；量子比特的两个标准基态记为 $|0\rangle$ 和 $|1\rangle$。注意右边的尖括号属于一种数学记号，并不是绝对值。

**Dirac 记号（狄拉克记号）：** $|v\rangle$ 称为 ket（态矢量），表示一个列向量。对于单量子比特，我们选定如下计算基（Computational Basis）：

$$
|0\rangle=\begin{bmatrix}1\\0\end{bmatrix},
\qquad |1\rangle=\begin{bmatrix}0\\1\end{bmatrix}.
$$

| 符号 | 中文含义 | 向量表示 |
| --- | --- | --- |
| $\lvert0\rangle$ | 零基态 | [1, 0] 的列向量 |
| $\lvert1\rangle$ | 一基态 | [0, 1] 的列向量 |
| $\lvert\psi\rangle$ | 一般量子纯态 | 由两个复数振幅组成的列向量 |
| $\alpha$ | alpha，零基态的概率振幅 | 一个复数 |
| $\beta$ | beta，一基态的概率振幅 | 一个复数 |

ψ（psi）只是为这个量子态取的数学变量名，不是特定常量。α 和 β 也是变量，可以取不同的复数值。

知道了这些符号，便可以写出单量子比特纯态的第一条公式：

$$
|\psi\rangle=\alpha|0\rangle+\beta|1\rangle.
$$

将两个基态代入，就得到熟悉的向量加法：

$$
|\psi\rangle=
\alpha\begin{bmatrix}1\\0\end{bmatrix}
+\beta\begin{bmatrix}0\\1\end{bmatrix}
=\begin{bmatrix}\alpha\\\beta\end{bmatrix}.
$$

**这条公式并不神秘：它是一个二维复向量的基展开。** α、β 是坐标，也是概率振幅。若 α=1、β=0，量子态就是零基态；若 α=0、β=1，就是一基态。若两者都非零，则为相对于计算基的叠加态（Superposition）。

这里的模型是单量子比特纯态；一般混合态需要密度矩阵描述，暂时不要求掌握。

#### 5.1.3｜什么是复数（Complex Number）？

普通实数可以是0、1、−2或0.5。复数在实数之外引入虚数单位 i，定义 $i^2=-1$。

$$
z=a+bi.
$$

其中 z 是复数，a 为实部（Real Part），b 为虚部的实数系数（Imaginary Part），i 是虚数单位。这里的 a、b 只是复数坐标，不是前面数字签名中的验证结果。

例如 3+4i 是一个复数。可以把它画成平面上的点(3,4)：横轴为实轴，纵轴为虚轴。

复数的共轭（Complex Conjugate）记为 $\bar z$ 或 $z^*$，把虚部符号反转：

$$
\bar z=a-bi.
$$

复数的模（Modulus）表示复平面中到原点的距离。注意它与第3节的整数取模 mod 是不同概念。

$$
|z|=\sqrt{a^2+b^2}.
$$

模平方（Squared Magnitude）是

$$
|z|^2=z\bar z=(a+bi)(a-bi)=a^2+b^2.
$$

例：z=3+4i，模长为5，模平方为25。z=i，模长为1，模平方也为1。虽然 i²=−1，但 \|i\|²=1！不能把复数的普通平方和模平方混淆。

在量子计算中必须使用模平方来计算概率，不能直接使用 α、β，也不能简单计算 α²、β²。

#### 5.1.4｜为什么振幅满足归一化公式？

计算基测量只有0和1两种结果，两者概率之和必须为1。

量子力学的 Born 规则（玻恩规则）规定：测量得到某个基态的概率，等于该基态对应振幅的模平方。它是量子理论的基本测量规则，而不是从普通概率论随意推导出的公式。

用 P(0) 表示得到0的概率，P(1) 表示得到1的概率，则：

$$
P(0)=|\alpha|^2,\qquad P(1)=|\beta|^2.
$$

由于两种结果互斥且覆盖全部测量结果，

$$
|\alpha|^2+|\beta|^2=1.
$$

这个条件叫作归一化（Normalization）。从线性代数角度，它意味着量子态向量的欧氏范数等于1。

**例题 A：概率相等的量子叠加态。** 假设 α=β=1/√2，则两个振幅的模平方都是1/2，概率之和为1。

$$
|\psi\rangle=
\begin{bmatrix}1/\sqrt2\\1/\sqrt2\end{bmatrix},
\qquad
P(0)=P(1)=\frac12.
$$

为什么振幅不是1/2？如果 α=β=1/2，则概率和为1/4+1/4=1/2，不符合归一化，不能直接作为归一化的纯态。

**例题 B：概率不相等，而且含复数。**

$$
\alpha=\frac{\sqrt3}{2},\quad
\beta=\frac{i}{2},\quad
|\psi\rangle=\begin{bmatrix}\sqrt3/2\\i/2\end{bmatrix}.
$$

逐项计算：

$$
P(0)=\left|\frac{\sqrt3}{2}\right|^2=\frac34,
\qquad
P(1)=\left|\frac{i}{2}\right|^2=\frac14.
$$

因此测到0的概率为75%，测到1的概率为25%。振幅是复数，测量概率始终是实数且非负。

**例题 C：如何把普通向量归一化？** 假设有非零复向量 v=(3,4) 的列向量，它的范数为 √(9+16)=5。每项除以5，得到归一化纯态 (3/5,4/5) 的列向量，对应概率9/25=36%、16/25=64%。零向量无法归一化。

#### 5.1.5｜测量（Measurement）到底做了什么？

“在计算基测量”是指按零基态、一基态这组基来读取量子比特，而不是直接读取 α 和 β 的数值。

对于上一例的75%/25%量子态，单次理想测量只会得到一个经典结果0或1。不能一次得到两个概率，也不能从一次测量恢复完整复数向量。

在理想投影测量模型下，观察到0后，条件态成为零基态（允许无关的整体相位）；观察到1后，条件态成为一基态。这个状态更新常被称为测量坍缩（Collapse）。若不施加其他操作，立刻在同一计算基重复测量，将得到相同结果。

要估计原始75%/25%的概率，必须多次重新制备相同初始态，再分别测量。例如独立制备1000次，理论期望是750次0、250次1，但实际有限样本可能偏离期望，不能保证恰好等于该次数。

```txt
反复制备相同的初始量子态
     ├─ 第1次测量 → 0
     ├─ 第2次测量 → 1
     ├─ 第3次测量 → 0
     └─ ……
汇总结果估计原始概率分布

不是：对同一个已坍缩的量子态连续测量1000次。
```

#### 5.1.6｜量子门（Quantum Gate）：先理解矩阵乘向量

AI 中常见线性变换 y=Wx，把输入向量 x 映射成输出向量 y。理想单量子比特门也可表示为2×2复矩阵作用于2维复向量。

先解释公式里的符号：

| 符号 | 含义 |
| --- | --- |
| $\lvert\psi\rangle$ | 施加量子门之前的状态（输入向量） |
| $U$ | Unitary operator，酉算子；这里是2×2复矩阵 |
| $\lvert\psi'\rangle$ | 施加量子门之后的新状态；撇号表示更新后 |
| $U^\dagger$ | U 的共轭转置（Conjugate Transpose），不是普通乘方 |
| $I$ | Identity Matrix，单位矩阵 |

于是原来的第二组公式可写成：

$$
|\psi'\rangle=U|\psi\rangle.
$$

如果 U 的四个元素记为 u00、u01、u10、u11，则矩阵运算是

$$
\begin{bmatrix}\alpha'\\\beta'\end{bmatrix}
=\begin{bmatrix}u_{00}&u_{01}\\u_{10}&u_{11}\end{bmatrix}
\begin{bmatrix}\alpha\\\beta\end{bmatrix}
=\begin{bmatrix}
u_{00}\alpha+u_{01}\beta\\
u_{10}\alpha+u_{11}\beta
\end{bmatrix}.
$$

这与熟悉的矩阵向量乘法一致，只不过所有元素允许是复数，而且 U 还需要满足一个特殊约束。

#### 5.1.7｜什么是酉矩阵？为什么有 U†U=I？

普通矩阵可以任意放大或缩小向量。例如 2I 会把长度为1的向量变成长度为2，模平方之和变成4，不能直接作为理想封闭系统的量子门。

量子门必须保持归一化、内积和可逆性。数学上，方阵 U 满足以下条件时称为酉矩阵（Unitary Matrix）：

$$
U^\dagger U=I.
$$

先理解右边的单位矩阵：

$$
I=\begin{bmatrix}1&0\\0&1\end{bmatrix}.
$$

它乘任意列向量，结果不变。U† 的 dagger 记号表示先把矩阵行列互换，再将每个元素取复共轭。

以相位门 S 为例：

$$
S=\begin{bmatrix}1&0\\0&i\end{bmatrix},
\quad
S^\dagger=\begin{bmatrix}1&0\\0&-i\end{bmatrix}.
$$

直接相乘：

$$
S^\dagger S
=\begin{bmatrix}1&0\\0&(-i)i\end{bmatrix}
=\begin{bmatrix}1&0\\0&1\end{bmatrix}=I.
$$

所以 S 是酉矩阵。如果只用普通转置而不取复共轭，就会错误得到第二个对角元素 −1。

**为什么酉性保持概率总和？** 先把 ket 的共轭转置记作 bra：$\langle\psi|=[\bar\alpha,\bar\beta]$。两个向量的内积记为 $\langle u|v\rangle$，即第一个向量的共轭转置乘第二个向量。

对同一个状态，内积就是范数平方：

$$
\langle\psi|\psi\rangle
=\bar\alpha\alpha+\bar\beta\beta
=|\alpha|^2+|\beta|^2=1.
$$

施加 U 以后：

$$
\begin{aligned}
\|\psi'\|^2
&=(U\psi)^\dagger(U\psi)\\
&=\psi^\dagger U^\dagger U\psi\\
&=\psi^\dagger I\psi\\
&=\|\psi\|^2=1.
\end{aligned}
$$

这里的双竖线表示向量范数。第二步使用共轭转置乘积规则 $(AB)^\dagger=B^\dagger A^\dagger$；第三步使用酉矩阵定义。所以只要输入态归一化，施加理想酉门后也保持归一化。

同时 $U^{-1}=U^\dagger$，因此理想酉门可以用逆门恢复状态。测量与一般噪声过程则不能都表示为同维度纯态上的酉门。

#### 5.1.8｜两个最重要的基础门：X 与 H

**Pauli-X 门（量子比特翻转门）**

$$
X=\begin{bmatrix}0&1\\1&0\end{bmatrix}.
$$

它交换 α、β 两个振幅。手算 X 对零基态的作用：

$$
X|0\rangle=
\begin{bmatrix}0&1\\1&0\end{bmatrix}
\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}0\\1\end{bmatrix}
=|1\rangle.
$$

因此 X 类似经典 NOT 门。对于一般叠加态，它仍按线性规则交换振幅，而不是先测量再翻转。

**Hadamard 门（H 门，哈达玛门）**

$$
H=\frac1{\sqrt2}
\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
$$

对零基态施加 H：

$$
H|0\rangle
=\frac1{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix}
=\frac{|0\rangle+|1\rangle}{\sqrt2}.
$$

对一基态施加 H：

$$
H|1\rangle
=\frac1{\sqrt2}\begin{bmatrix}1\\-1\end{bmatrix}
=\frac{|0\rangle-|1\rangle}{\sqrt2}.
$$

两个输出分别称为正叠加态与负叠加态，记为 $|+\rangle$ 和 $|-\rangle$。它们在计算基测量的概率相同：均为0和1各50%。但第二个振幅的正负号不同，代表不同的相对相位。

再次施加 H：

$$
H|+\rangle=|0\rangle,\qquad H|-\rangle=|1\rangle.
$$

手算第一种：输出的零振幅为 (1+1)/2=1，一振幅为 (1−1)/2=0。第二种则恰好相反。这就是相长干涉（Constructive Interference）与相消干涉（Destructive Interference）的简单例子。

| 初始态 | 一次 H 后 | 此时测到0的概率 | 再施加 H（中途不测量） |
| --- | --- | --- | --- |
| 零基态 | 正叠加态 | 50% | 零基态 |
| 一基态 | 负叠加态 | 50% | 一基态 |

矩阵相乘也可得到 H²=I。若两次 H 之间插入计算基测量，上述恢复过程不再保证成立，因为测量会改变状态。

> **叠加态不等于经典抛硬币。** 一个经典的50%概率0、50%概率1的随机混合没有上述相对相位信息。正、负叠加态的计算基概率虽然相同，经过 H 却能确定性地得到不同结果。这正是保留振幅与相位，而不是仅保存概率的意义。

#### 5.1.9｜和 AI 中的向量有什么相同与不同？

| 比较 | 普通神经网络线性层 | 本节量子纯态与理想门 |
| --- | --- | --- |
| 向量元素 | 常见为实数 | 复数振幅 |
| 向量长度 | 通常没有固定归一化要求 | 范数必须为1 |
| 矩阵 | 通常不要求可逆或酉性 | 理想封闭系统的门为酉矩阵 |
| 读取结果 | 可直接读取存储的每个激活 | 真实量子系统需测量，单次结果不等于完整振幅 |
| 非线性 | 可使用 ReLU 等激活 | 理想酉演化是线性的，测量另有规则 |

n 个量子比特的纯态通常由 $2^n$ 个复振幅描述，但是一次计算基测量只产生一个 n-bit 串。量子算法必须通过干涉设计输出分布，而不是“同时计算所有候选然后一次读出所有答案”。经典模拟器能访问内存中的完整振幅，是因为它保存的是经典数学描述，并不代表真实量子计算机可以直接读出这些振幅。

Shor 算法利用周期结构及相位估计，Grover 算法通过相位标记和反射放大目标振幅。理解本节的矩阵与概率后，再阅读后面的5.2–5.3节，就能看出它们与密码学安全的关系。

#### 5.1.10｜Python 实验：不依赖量子 SDK，手算结果与代码对应

下面的 Python 3 实验只使用标准库和 Python 内置复数。用 tuple 表示列向量，用两个 row 表示2×2矩阵，1j 表示虚数单位 i。

```py
from math import sqrt

def apply(U, v):
    # 每一行与输入列向量相乘、求和。
    return tuple(sum(a*b for a, b in zip(row, v)) for row in U)

def probabilities(v):
    # abs(complex)**2 是复数模平方。
    p = tuple(abs(x)**2 for x in v)
    assert abs(sum(p)-1.0) < 1e-12
    return p

def dagger(U):
    # 共轭转置：交换行列并取复共轭。
    return tuple(tuple(U[j][i].conjugate() for j in range(2))
                 for i in range(2))

def multiply(A, B):
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))
                       for j in range(2)) for i in range(2))

zero = (1, 0)
one = (0, 1)
s = 1/sqrt(2)
H = ((s, s), (s, -s))
X = ((0, 1), (1, 0))
S = ((1, 0), (0, 1j))

# 检查三个门的酉性 U†U=I。
for U in (H, X, S):
    product = multiply(dagger(U), U)
    for i in range(2):
        for j in range(2):
            assert abs(product[i][j] - int(i == j)) < 1e-12

v = (sqrt(3)/2, 1j/2)
print("复数振幅的概率:", probabilities(v))

for name, v in (("zero", zero), ("one", one)):
    after_h = apply(H, v)
    after_hh = apply(H, after_h)
    print(name, "H后:", probabilities(after_h))
    print(name, "两次H后:", probabilities(after_hh))
    assert all(abs(a-b) < 1e-12 for a, b in zip(after_hh, v))
```

运行结果的理论值：复数振幅例为(0.75,0.25)；零基态与一基态经过一次 H 后均为(0.5,0.5)，经过两次 H 后分别为(1,0)、(0,1)。浮点输出可能是0.4999999999999999等近似值，不是数学公式出错。数值比较应使用适当容差，不要求浮点位级相等。

本次已在 Python 中实际核对复数模平方、H/X/S 的酉性、X 交换振幅、正负叠加态的干涉与测量概率，相关数值断言均通过。这里是经典线性代数模拟，没有运行量子硬件，也没有把这一实验当作任何密码算法的安全证明。

### 5.2 Shor 算法

Peter Shor 于 1994 年提出的量子算法，可以在理想的足够强大量子计算模型上，以多项式时间解决整数分解和离散对数问题。

| 传统算法家族 | 相关数学问题 | Shor 算法的影响 |
| --- | --- | --- |
| RSA | 大整数分解 | 理论上可被高效破解 |
| DH | 离散对数 | 理论上可被高效破解 |
| ECC / ECDSA | 椭圆曲线离散对数 | 理论上可被高效破解 |
| Ed25519 | 椭圆曲线离散对数 | 理论上可被高效破解 |

这里的前提是拥有足够规模、足够纠错能力的容错量子计算机。并不是说现有任意量子设备都能实际破解这些系统。

### 5.3 Grover 算法

Grover 算法对无结构搜索提供平方级查询复杂度加速。经典穷举搜索约需：

$$
O(2^n)
$$

理想化量子搜索约需：

$$
O(2^{n/2})
$$

这并不意味着对所有密码原语都可以简单地把安全位数减半；实际攻击还受量子电路成本、纠错开销、算法结构和具体安全定义影响。对对称密钥搜索而言，增加密钥长度可以提供更大的安全余量。

### 5.4 为什么研究后量子密码学？

后量子密码学（Post-Quantum Cryptography, PQC）研究能在经典计算机上运行、并旨在抵御已知经典与量子攻击的密码算法。

| 领域 | 例子 | 本项目定位 |
| --- | --- | --- |
| Quantum Computing | 量子比特、量子门、Shor、Grover | 理解攻击模型 |
| Quantum Cryptography | BB84、量子密钥分发（QKD） | 扩展学习 |
| Post-Quantum Cryptography | ML-DSA、ML-KEM、SLH-DSA | 核心研发 |

PQC 不需要量子计算机。抗量子不代表绝对不可破解；安全性依赖公开标准、参数选择、正确实现和持续密码分析。

### 5.5｜量子态的线性代数：先用两个数字理解

对于 AI 工程师，可以先把单量子比特看成一个长度为2的复数向量。但与神经网络的任意激活不同，它必须归一化，理想封闭系统的门还要满足酉性。

$$
|0\rangle=\begin{bmatrix}1\\0\end{bmatrix},
\quad |1\rangle=\begin{bmatrix}0\\1\end{bmatrix}.
$$

Dirac 记号中 ket 是列向量，bra 是共轭转置。态 $(\alpha,\beta)^T$ 的范数平方必须为1。振幅本身可以为负或复数，概率是模平方。

例如：

$$
|+\rangle=\frac{|0\rangle+|1\rangle}{\sqrt2},
\qquad |-\rangle=\frac{|0\rangle-|1\rangle}{\sqrt2}.
$$

这两个态在计算基测量时，得到0或1的概率都为1/2。但它们并不是同一状态：相对相位不同。对它们施加 Hadamard 门：

$$
H=\frac{1}{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
$$

可手算 H\|+⟩=\|0⟩、H\|−⟩=\|1⟩。同一计算基概率的两个量子态，经干涉后可产生完全不同的测量结果。这个现象是理解 QFT、Grover 等算法的基础。

### 5.6｜叠加、干涉、纠缠与测量的区别

n 个量子比特的纯态通常需要2\^n个复振幅描述；但一次计算基测量仅得到一个 n-bit 结果，并不能读出2\^n个振幅。量子算法的优势来自设计相干运算，让答案相关振幅得到放大或让不需要的振幅抵消，而不是简单地「同时算完所有答案并读出来」。

例：Bell 态

$$
|\Phi^+\rangle=\frac{|00\rangle+|11\rangle}{\sqrt2}.
$$

它不能分解为两个独立的单比特纯态。测量时只有00、11，各1/2；单独观察任一个比特均为均匀分布。纠缠是复合系统的结构性质，不等于任意两个有经典相关性的 bit，也不能用于超光速通信。

通用稠密经典模拟器用16B表示一个复振幅时，30 qubit 的原始振幅约需16 GiB（不含容器等开销）。经典模拟开销为指数级，不能把模拟器运行当作实际量子加速。第三卷将用 Pure Rust 实现小规模状态向量模拟。

### 5.7｜Shor：为什么周期与整数分解有关？

用公开玩具 N=15、a=2 观察模幂序列：

| x | 2\^x mod15 |
| --- | --- |
| 0 | 1 |
| 1 | 2 |
| 2 | 4 |
| 3 | 8 |
| 4 | 1 |
| 5 | 2 |

最小正周期 r=4。若 a 与 N 互素、r 为偶数，令 x=a\^\{r/2\} modN，则

$$
x^2\equiv1\pmod N
\quad\Longrightarrow\quad (x-1)(x+1)\equiv0\pmod N.
$$

若 x 不是模N下的±1，则可以通过 GCD 获得非平凡因子。此例 x=2²=4，所以 gcd(4−1,15)=3、gcd(4+1,15)=5。

真正困难的是在大整数上求周期 r，而不是在 N=15 上列几个数。Shor 将周期寻找与量子相位估计、量子傅里叶变换（QFT）连接，再通过经典连分数及 GCD 完成后处理。这个小例子仅解释周期归约，不是完整 Shor 电路，也不是大整数攻击工具。

Shor 的整数分解与离散对数算法分别威胁 RSA 和基于离散对数的公钥密码。它们在适当理想量子模型中的计算复杂度是输入位长的多项式，而非一般经典穷举那样随位长指数增长。这是结构性的数学威胁；不意味着现有任意量子硬件已经可以实际恢复真实 RSA/ECC 私钥。

### 5.8｜Grover：用四元素手算振幅放大

假设四个候选 0、1、2、3 中只有索引2满足公开玩具条件。初始态均匀，四个振幅都是1/2，所以初始成功概率为1/4。先使用相位 oracle 将目标振幅取反，再将所有振幅关于均值反射（Diffusion）：

| 阶段 | 振幅0 | 振幅1 | 振幅2 | 振幅3 |
| --- | --- | --- | --- | --- |
| 初始 | 1/2 | 1/2 | 1/2 | 1/2 |
| 相位标记 | 1/2 | 1/2 | −1/2 | 1/2 |
| 关于均值1/4反射 | 0 | 0 | 1 | 0 |

反射公式为 $a_i'=2\overline a-a_i$，这里平均的是振幅，而不是概率。最后目标概率为1。

更一般地，若 N 个候选中有 M 个解，设 θ=arcsin√(M/N)，t 次 Grover 迭代后的理想成功概率为

$$
P_t=\sin^2((2t+1)\theta).
$$

稀疏解时达到高概率需要约 O(√(N/M)) 次查询。唯一目标、n-bit 空间的理想查询量级由2\^n降到2\^\{n/2\}。该结论针对无结构搜索的查询模型，不等于把所有算法的真实安全性直接减半。

Python 实验 C：不使用量子 SDK，模拟四个实振幅：

```py
from math import gcd

assert [pow(2, x, 15) for x in range(5)] == [1,2,4,8,1]
assert gcd(4-1,15) == 3 and gcd(4+1,15) == 5

a = [0.5]*4
prob = []
for t in range(4):
    prob.append(a[2]**2)
    a[2] = -a[2]
    mean = sum(a)/len(a)
    a = [2*mean-x for x in a]
assert prob == [0.25,1.0,0.25,0.25]
```

本次实际验证通过。第二次迭代后成功概率反而下降，叫作过旋转。该实验是经典数学模拟，直接知道公开目标，未执行真实量子查询或实际密码攻击。详细推导见 《Volume III｜量子计算与量子信息》。

### 5.9｜Shor 与 Grover 对不同原语的影响

| 原语 | 经典数学基础或安全目标 | 理想量子攻击模型下的影响 |
| --- | --- | --- |
| RSA | 整数分解相关问题 | Shor 威胁其传统安全基础 |
| DH/ECDH | 有限群或椭圆曲线群困难问题 | Shor 的离散对数算法 |
| ECDSA/Ed25519 | 传统椭圆曲线签名假设 | Shor 威胁长期公钥与授权 |
| AES | 对称密码、通用密钥搜索 | Grover 平方级查询加速，仍是巨大搜索空间 |
| SHA-256/SHA3-256 | 原像、第二原像、碰撞抗性 | 原像与碰撞是不同量子查询问题，不能一概减半 |
| ML-KEM/ML-DSA | 模格困难假设 | 目前没有已知 Shor 式通用高效破解，仍须具体分析 |
| SLH-DSA | 哈希签名相关假设 | 需考虑哈希性质、量子安全分析与参数 |

例如理想通用唯一目标密钥搜索中，AES-128 的经典查询量级约2\^128、Grover 约2\^64；AES-256 对应约2\^256与2\^128。这里不是实际破解时间，量子 oracle 必须可逆地实现加密和验证，且需要电路深度、纠错与辅助空间。不能把哈希碰撞直接套入这张密钥搜索表。

真实量子计算必须区分 physical qubit（物理量子比特）与 logical qubit（通过纠错保护的逻辑量子比特），还要计入物理错误率、逻辑门数、纠错开销、设备并行能力与运行时间。仅看到量子芯片的 qubit 数量不能推出密码被破解。不要预测某个确定年份一定出现可用的密码破解设备。

### 5.10｜为何现在研究 PQC：先收集、后解密

攻击者可能今天保存加密网络流量，未来在相应密钥建立算法受到足够强量子攻击时尝试恢复历史明文。这就是 Harvest Now, Decrypt Later。不是所有历史密文都必然可解密，风险取决于协议、采用的算法、记录内容与密钥保护方式。

设数据保密寿命为 X 年，系统迁移需要 Y 年，足够强的攻击能力可能在 Z 年后出现。如果 X+Y>Z，就存在需要尽早规划迁移的风险窗口。Z 并非可准确预测的常数，这只是风险规划框架，而不是截止日期预测。NIST 的 [PQC 迁移指导](https://pages.nist.gov/nccoe-migration-post-quantum-cryptography/) 和 [PQC 入门解释](https://www.nist.gov/cybersecurity-and-privacy/what-post-quantum-cryptography) 可以帮助理解。

### 5.11｜QGenesis 的三种后量子标准及研究路线

NIST 于2024年8月13日发布以下三个标准（本次核对其官方发布页）。它们的参数不同，不能只凭名称判断安全强度或速度。

| 标准 | 算法 | 职责 | 研究基础 |
| --- | --- | --- | --- |
| [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final) | ML-KEM | 共享秘密封装 | Module-LWE 相关问题 |
| [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final) | ML-DSA | 公钥数字签名 | 模格相关假设 |
| [FIPS 205](https://csrc.nist.gov/pubs/fips/205/final) | SLH-DSA | 无状态哈希签名 | 哈希签名相关假设 |

ML-KEM 源自 Kyber，ML-DSA 源自 Dilithium，SLH-DSA 源自 SPHINCS+，但正式标准的接口和编码必须以 FIPS 版本为准，不能将早期提交版的所有实现直接视为标准实现。FIPS 203/204 官方页面还列有待修订勘误，真实实现时须逐条核对。此课只核对发布页与算法职责，不声称已完成全部勘误核查。

与 AI 工程的三个具体结合方向：

- 模型权重、数据清单和发布版本的后量子签名：需要可信公钥与规范清单，签名本身不证明模型没有后门。
- Agent/服务间认证密钥建立：ML-KEM 结合标准协议、签名/身份认证、KDF、AEAD；不要自创协议组合器。
- 抗量子区块链交易授权：ML-DSA 或 SLH-DSA 属于候选签名原语；共识、重放、状态和密钥管理是独立安全问题。

本项目的路线不是发明一个未经分析的“量子币加密算法”，而是先理解现有标准、建立数学原语、独立实现参考版本，再做完整正确性与安全工程验证。当前不使用未经审计的代码保护真实秘密或资产。

## 6｜Rust 实战：第一个模运算模块

项目初始化：

```bash
cargo new qgenesis-crypto --lib
cd qgenesis-crypto
```

初始结构：

```txt
qgenesis-crypto/
├── Cargo.toml
└── src/
    ├── lib.rs
    └── math.rs
```

src/`lib.rs`：

```rs
#![forbid(unsafe_code)]

pub mod math;
```

src/`math.rs`：

```rs
pub fn mod_add(a: u64, b: u64, q: u64) -> u64 {
    assert!(q > 0);
    ((a as u128 + b as u128) % q as u128) as u64
}

pub fn mod_sub(a: u64, b: u64, q: u64) -> u64 {
    assert!(q > 0);

    let a = a as u128 % q as u128;
    let b = b as u128 % q as u128;
    let q = q as u128;

    ((a + q - b) % q) as u64
}

pub fn mod_mul(a: u64, b: u64, q: u64) -> u64 {
    assert!(q > 0);
    ((a as u128 * b as u128) % q as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mod_add() {
        assert_eq!(mod_add(17, 9, 5), 1);
    }

    #[test]
    fn test_mod_sub() {
        assert_eq!(mod_sub(3, 7, 5), 1);
    }

    #[test]
    fn test_mod_mul() {
        assert_eq!(mod_mul(7, 8, 5), 1);
    }
}
```

运行测试：

```bash
cargo test
```

### 为什么使用 u128？

两个最大 u64 值相乘的结果可能超过 u64，但：

$$
(2^{64}-1)^2<2^{128}
$$

因此先将操作数提升到 u128，再做乘法与模约减，可以避免这里的中间乘积发生 u64 溢出。加法同样先提升宽度。

这段代码是教学实现：它使用 assert 处理 q=0，且 %、分支和运行时行为均未作恒定时间保证。不要用它处理生产环境秘密数据。后续会研究 Barrett Reduction 和 Montgomery Reduction。

### 6.1｜从零运行 Rust 项目：每一个文件做什么？

如果本机尚未安装 Rust，先按 [Rust 官方安装说明](https://www.rust-lang.org/tools/install) 安装工具链，然后在终端检查：

```bash
rustc --version
cargo --version
```

rustc 是 Rust 编译器，Cargo 是构建、依赖管理和测试工具。前面 cargo new qgenesis-crypto --lib 会创建一个库项目而非直接运行的可执行程序。若项目已经存在，直接进入原目录，不重复创建。

| 文件 | 职责 |
| --- | --- |
| Cargo.toml | crate 名称、版本、edition 和依赖 |
| src/`lib.rs` | 库的入口，声明模块和公开 API |
| src/`math.rs` | 本章的模整数运算及单元测试 |
| target/ | Cargo 生成的编译产物，一般不提交版本控制 |

`lib.rs` 中的 `#![forbid(unsafe_code)]` 是 crate 级属性，禁止该 crate 使用 unsafe 语法。`pub mod math;` 让其他代码可以通过库的模块路径访问 `math.rs` 中的公开函数。它不会自动证明整个密码库安全，也不约束未来第三方依赖内部的 unsafe。

本章不需要添加第三方 crate。先保存上面原有 `math.rs` 的三个函数及 tests 模块，然后将下面的扩展代码**追加**到同一个文件，不要删除前面函数。Chapter 002 后续添加 pub mod bitops; 时也应保留 `pub mod math;`。

### 6.2｜逐行理解原有三个函数

先看函数签名：

```rs
pub fn mod_add(a: u64, b: u64, q: u64) -> u64
```

pub 表示公开函数；fn 定义函数；a、b、q 均是64-bit 无符号整数；箭头后的 u64 是返回类型。q 是正模数。assert!(q > 0) 在条件不满足时触发 panic；它适合表达内部教学前置条件，但对不可信输入更应使用显式错误或 Option。

加法先把 a、b 转为 u128 再相加；如果先用 u64 相加再转换，溢出已经发生，不能靠之后的转换修复。

减法先约减 a,b 到0..q−1，然后计算 a+q−b。因为 a≥0 且 b≤q−1，所以 a+q−b 至少为1，不会在无符号整数空间中下溢。再次取模得到规范代表。例：a=3、b=7、q=5，先得 a0=3、b0=2，再算(3+5−2) mod5=1；它与 −4 mod5 的规范余数相同。

乘法使用 u128 中间值。最大的 u64 是 2\^64−1，两个最大值相乘仍小于2\^128，足以放入 u128。最终取模后的值小于正 q，而 q 本身是 u64，故转换回 u64 不丢失有效位。此证明针对本函数单次乘积，不代表任意多个 u128 乘积累加都不会溢出。

### 6.3｜增加显式失败接口、GCD 与平方乘模幂

以下为本章扩展代码，保留原来的 mod\_add、mod\_sub、mod\_mul 作为内部参考数学函数。

```rs
// 适合接收不确定模数的包装：q=0 时不触发 panic。
pub fn checked_mod_add(a: u64, b: u64, q: u64) -> Option<u64> {
    if q == 0 {
        return None;
    }
    Some(mod_add(a, b, q))
}

// 正模数下的非负规范余数。
pub fn mod_norm(a: i64, q: i64) -> Option<i64> {
    if q <= 0 {
        return None;
    }
    Some(a.rem_euclid(q))
}

// Euclid 最大公约数，仅用于公开教学整数。
pub fn gcd_public(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

// 平方乘模幂：仅供公开参数与玩具例题。
pub fn pow_mod_public(
    base: u64,
    mut exp: u64,
    q: u64,
) -> Option<u64> {
    if q == 0 {
        return None;
    }
    let mut x = base % q;
    let mut result = 1 % q;

    while exp != 0 {
        if exp & 1 == 1 {
            result = mod_mul(result, x, q);
        }
        x = mod_mul(x, x, q);
        exp >>= 1;
    }
    Some(result)
}
```

代码解析：

- Option 有 Some(value) 和 None 两种可能，表示有效返回或无合法结果；没有通过输入检查就不进入模运算。
- gcd\_public 基于 gcd(a,b)=gcd(b,a mod b)，因为两对整数具有相同的公因子集合；余数每轮下降，最终 b=0，此时 a 就是 gcd。
- exp & 1 读取指数的最低 bit；若它是1，将当前 x 乘进 result。
- x 每轮平方并取模，依次对应 base\^1、base\^2、base\^4、base\^8……。
- exp >>= 1 将指数右移一位，进入下一 bit。指数为0时循环不执行；result=1%q，因此模1返回0。
- 循环中维护 $result\cdot x^{exp}\equiv base^{e}\pmod q$（e 是原始指数）。每轮根据最低位把 x 的贡献移入 result，再平方 x、指数减半，从而保持同余关系。
- 指数相关分支、循环、取模运算均可能涉及秘密相关时序；这一函数仅供公开数论教学，不用于真实 RSA、DH、签名或任何秘密指数。

### 6.4｜边界、性质与已知答案测试

把下面独立的 extended\_tests 模块追加到 `math.rs`。不要与原来的 mod tests 同名。

```rs
#[cfg(test)]
mod extended_tests {
    use super::*;

    #[test]
    fn zero_and_one_modulus() {
        assert_eq!(checked_mod_add(3, 7, 0), None);
        assert_eq!(pow_mod_public(3, 7, 0), None);
        assert_eq!(mod_norm(3, 0), None);
        assert_eq!(mod_norm(3, -17), None);
        assert_eq!(mod_add(17, 9, 1), 0);
        assert_eq!(mod_sub(3, 7, 1), 0);
        assert_eq!(mod_mul(u64::MAX, u64::MAX, 1), 0);
        assert_eq!(pow_mod_public(3, 0, 1), Some(0));
    }

    #[test]
    fn signed_and_large_integer_edges() {
        assert_eq!(mod_norm(-3, 17), Some(14));
        assert_eq!(mod_norm(-18, 17), Some(16));
        assert_eq!(mod_norm(i64::MIN, i64::MAX),
                   Some(i64::MAX - 1));

        let q = u64::MAX;
        assert_eq!(mod_add(q - 1, q - 1, q), q - 2);
        assert_eq!(mod_sub(0, 1, q), q - 1);
        assert_eq!(mod_mul(q - 1, q - 1, q), 1);
    }

    #[test]
    fn gcd_and_small_modular_exponent() {
        assert_eq!(gcd_public(252, 105), 21);
        assert_eq!(gcd_public(5, 15), 5);
        assert_eq!(gcd_public(0, 7), 7);
        assert_eq!(gcd_public(0, 0), 0);
        assert_eq!(pow_mod_public(3, 13, 17), Some(12));
        assert_eq!(pow_mod_public(9, 0, 17), Some(1));
    }

    #[test]
    fn rsa_and_dh_public_examples() {
        // 公开玩具数值，不是安全 RSA 或 DH 实现。
        assert_eq!(pow_mod_public(65, 17, 3233), Some(2790));
        assert_eq!(pow_mod_public(2790, 2753, 3233), Some(65));

        let a = pow_mod_public(5, 6, 23).unwrap();
        let b = pow_mod_public(5, 15, 23).unwrap();
        assert_eq!((a, b), (8, 19));
        assert_eq!(pow_mod_public(b, 6, 23), Some(2));
        assert_eq!(pow_mod_public(a, 15, 23), Some(2));
    }

    #[test]
    fn ring_laws_small_public_range() {
        let q = 17;
        for a in 0..q {
            for b in 0..q {
                assert_eq!(mod_add(a, b, q), mod_add(b, a, q));
                assert_eq!(mod_sub(mod_add(a, b, q), b, q), a);
                for c in 0..q {
                    let left = mod_mul(a, mod_add(b, c, q), q);
                    let right = mod_add(
                        mod_mul(a, b, q),
                        mod_mul(a, c, q),
                        q,
                    );
                    assert_eq!(left, right);
                }
            }
        }
    }
}
```

执行：

```bash
cargo fmt
cargo test
cargo test --release
```

原3个测试加本次新增5个测试函数，共8个单元测试函数（假设没有其他模块）。release 和 debug 都要测试，因为编译优化与溢出行为可能不同。测试通过代表这些断言在所用工具链和平台上成立，不代表生产密码学验证或安全审计完成。

如果 Cargo 报无法找到 mod\_mul，请确认新代码与原三个函数放在同一个 `math.rs` 内；如果找不到 math 模块，请检查 `lib.rs` 与文件路径；若 q=0 时发生 panic，检查自己调用的是原 assert 接口还是 checked 包装。

### 6.5｜独立 Python 实验 D：大整数数学 oracle

Python 整数可以在所用内存允许的范围内自动扩大，适合作为 Rust 固定宽度算术的数学对照。下面检查提前约减、无符号减法和乘法关系，包括真实 PQC 模数，但输入全部是公开合成值。

```py
from random import Random

U = (1 << 64) - 1
rng = Random(20261211)  # 公开可复现测试种子，不是密码随机源
cases = 0

for q in [1, 2, 5, 17, 3329, 8380417, U]:
    pairs = [(0,0), (U,U), (U-1,U-1), (3,7)]
    pairs += [(rng.randrange(U+1), rng.randrange(U+1))
              for _ in range(1000)]
    for a, b in pairs:
        assert ((a % q) + (b % q)) % q == (a+b) % q
        assert ((a % q) + q - (b % q)) % q == (a-b) % q
        assert ((a % q) * (b % q)) % q == (a*b) % q
        cases += 1
print(cases, "cases;", 3*cases, "assertions")
```

原稿记录的 Python 实验共运行 7,028 组输入，21,084 个数学断言全部通过，并核对了 RSA/DH、SHA3-256/HMAC、生日概率、Shor 玩具周期与 Grover 四元素振幅。发布前使用 Rust 1.89.0 运行 `cargo test` 和 `cargo test --release`，两个配置各通过 8 项单元测试。

## 参考资料

- [Boneh & Shoup：A Graduate Course in Applied Cryptography](https://crypto.stanford.edu/~dabo/cryptobook/)：优先读入门、安全目标和对称密码部分。
- [Victor Shoup：A Computational Introduction to Number Theory and Algebra](https://shoup.net/ntb/)：同余、Euclid 算法、模幂。初读只做本章小整数例子。
- [IBM Quantum Learning：Phase estimation and factoring](https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms/phase-estimation-and-factoring/introduction)：相位估计与 Shor。
- [IBM Quantum Learning：Grover's algorithm](https://quantum.cloud.ibm.com/learning/en/courses/fundamentals-of-quantum-algorithms/grover-algorithm/introduction)：平方级搜索加速及其现实局限。
- [NIST FIPS 202](https://csrc.nist.gov/pubs/fips/202/final)：SHA-3 标准；[FIPS 203](https://csrc.nist.gov/pubs/fips/203/final)、[FIPS 204](https://csrc.nist.gov/pubs/fips/204/final)、[FIPS 205](https://csrc.nist.gov/pubs/fips/205/final)：PQC 正式标准与勘误入口。
- [Rust 官方教程](https://doc.rust-lang.org/book/)：函数、模块、所有权、错误处理与测试；[i64 文档](https://doc.rust-lang.org/std/primitive.i64.html)：rem\_euclid 的定义。

需要进一步深化时，使用现有的 《Volume I｜现代密码学基础》、《Volume II｜密码学数学基础》、《Volume III｜量子计算与量子信息》。这是一章零基础入口，不需要把整个高级教材一次读完。

## 下一章预告

**Chapter 002：二进制、位运算与布尔代数**

- Bit、Byte、二进制与十六进制。
- AND、OR、XOR、NOT。
- Shift 与 Rotate。
- Bit Mask 与 Endianness。
- 使用 Rust 实现 bitops 模块，为 `Keccak-f[1600]` 做准备。

**本章核心结论：** 密码学通过精确定义的原语与数学假设构建安全系统；量子计算改变了部分传统数学问题的计算难度，因此需要研究并正确实现后量子密码算法。
