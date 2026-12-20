+++
title = 'QGenesis Crypto｜从零构建后量子密码学 ｜ Chapter 002｜二进制、位运算与布尔代数'
date = 2026-12-20
draft = false
math = true
categories = ['密码学']
summary = '从二进制表示、布尔逻辑和位运算入手，理解移位、位掩码、字节序，以及这些操作在 Keccak 中的用途。'
+++

*QGenesis Crypto · Chapter 002*

[GitHub 项目仓库 · chongliujia/qgenesis-crypto](https://github.com/chongliujia/qgenesis-crypto)

> 本章目标：理解二进制表示与布尔逻辑，掌握 XOR、移位与循环移位、位掩码和字节序，并认识这些操作在 Keccak-f[1600] 中的用途。

## 1｜计算机如何表示数据

### Bit、Byte 与整数宽度

- Bit：二进制位，只能取 0 或 1。
- Byte：8 个 bit。
- Word：算法或处理器使用的数据宽度。此项目常用 32-bit、64-bit 整数。
- Rust 无符号整数类型：`u8`、`u16`、`u32`、`u64`、`u128`。

| Rust 类型 | 位数 | 字节数 |
| --- | --- | --- |
| `u8` | 8 | 1 |
| `u16` | 16 | 2 |
| `u32` | 32 | 4 |
| `u64` | 64 | 8 |
| `u128` | 128 | 16 |

`Keccak-f[1600]` 的状态由 25 个 64-bit lane 构成：$25\times64=1600$ bit。

### 二进制、十进制与十六进制

例如：

| 进制 | 表示 |
| --- | --- |
| 二进制 | `0b10100101` |
| 十进制 | `165` |
| 十六进制 | `0xA5` |

Rust 前缀：`0b` 表示二进制，`0x` 表示十六进制，`0o` 表示八进制。

三个表示对应同一个数值。十六进制每一位正好对应 4 个 bit，因此很适合阅读密码学常量和字节序列。

## 2｜位运算（Bitwise Operations）

位运算直接作用于整数的二进制位。

| 操作 | Rust 运算符 | 规则 |
| --- | --- | --- |
| AND | `&` | 两位都为 1，结果才为 1 |
| OR | `\|` | 至少一位为 1，结果为 1 |
| XOR | `^` | 两位不同为 1，相同为 0 |
| NOT | `!` | 每一位取反 |
| 左移 | `<<` | 向高位移动，空出的低位补 0 |
| 右移 | `>>` | 对无符号整数向低位移动，空出的高位补 0 |

### AND

```txt
  1010
& 1100
------
  1000
```

### OR

```txt
  1010
| 1100
------
  1110
```

### XOR：重点

```txt
  1010
^ 1100
------
  0110
```

XOR 的重要性质：

- $A\oplus0=A$
- $A\oplus A=0$
- $A\oplus B=B\oplus A$
- $(A\oplus B)\oplus B=A$

如果 $C=A\oplus B$，那么 $A=C\oplus B$。这解释了 XOR 的可逆性质，但 XOR 本身并不是安全加密算法。一次性密码本还要求密钥真正随机、与明文等长且绝不复用。

### NOT

对固定宽度的无符号整数，NOT 会翻转该类型的所有位。例如对 8-bit 值：

```txt
x       = 10110001
!x      = 01001110
```

注意 Rust 的 `!x` 会按 x 的类型宽度翻转所有位；对 `u64` 就是翻转 64 位。

## 3｜Shift 与 Rotate

位移会丢弃移出宽度的位，循环移位会把它们移回另一端。

### Shift（位移）

对 8-bit 示例：

```txt
10110001 << 1 = 01100010
10110001 >> 1 = 01011000
```

移出整数宽度的位会被丢弃，空位补 0。以上右移规则针对无符号整数。

### Rotate（循环移位）

循环移位会将移出一端的 bit 放回另一端：

```txt
Rotate Left 1:
10110001 -> 01100011

Rotate Right 1:
10110001 -> 11011000
```

Rust 提供 `rotate_left` 和 `rotate_right`：

```rs
let x: u8 = 0b1011_0001;

let shifted = x << 1;
let rotated = x.rotate_left(1);

assert_eq!(shifted, 0b0110_0010);
assert_eq!(rotated, 0b0110_0011);
```

`Keccak-f[1600]` 的 Rho 步骤会对 64-bit lane 执行指定数量的循环左移。循环移位不是普通位移的替代写法，它是算法定义的一部分。

## 4｜Bit Mask（位掩码）

位掩码使用一个二进制模式选择或修改目标位。

假设 `mask = 1u64 << index`：

| 目的 | 表达式 |
| --- | --- |
| 设置某位为 1 | `x \| mask` |
| 清除某位 | `x & !mask` |
| 翻转某位 | `x ^ mask` |
| 检查某位 | `x & mask != 0` |

位编号通常从最低有效位开始，即 index 0 表示最右侧的 bit。处理外部输入时必须检查 index 是否在 0–63 范围内，避免无效移位。

## 5｜Endianness（字节序）

同一组字节被解释为多字节整数时，有不同的字节顺序。

给定字节数组：

```txt
[0x01, 0x02, 0x03, 0x04]
```

| 解释方式 | 整数值 |
| --- | --- |
| Little Endian | `0x04030201` |
| Big Endian | `0x01020304` |

Rust 可以显式转换：

```rs
let bytes = [1u8, 2, 3, 4];

let little = u32::from_le_bytes(bytes);
let big = u32::from_be_bytes(bytes);

assert_eq!(little, 0x0403_0201);
assert_eq!(big, 0x0102_0304);
```

密码算法标准会明确规定输入、输出和内部状态的字节/位映射。不能依赖当前 CPU 的原生字节序。Keccak 的 lane 与输入字节映射需要按 FIPS 202 的定义处理；不要把“机器是小端”当成算法规范。

## 6｜这些操作如何进入 Keccak-f[1600]

Keccak 状态可表示为 5×5 个 64-bit lane，通常记为 $A[x,y]$。

一轮 `Keccak-f[1600]` 包含五个步骤：

| 步骤 | 主要操作 | 直观作用 |
| --- | --- | --- |
| Theta（θ） | XOR | 跨列扩散 |
| Rho（ρ） | Rotate Left | lane 内部位旋转 |
| Pi（π） | 重新排列 lane | 改变 lane 位置 |
| Chi（χ） | NOT、AND、XOR | 非线性变换 |
| Iota（ι） | XOR 轮常量 | 注入轮常量，打破对称性 |

五步构成一轮，共 24 轮。理解各步骤使用的位运算，有助于读懂 Keccak 的状态变换。
