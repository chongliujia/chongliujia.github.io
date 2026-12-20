+++
title = 'QGenesis Crypto | Building Post-Quantum Cryptography from Scratch | Chapter 002 | Binary, Bitwise Operations, and Boolean Algebra'
date = 2026-12-20
draft = false
math = true
categories = ['Cryptography']
summary = 'Learn binary representation, Boolean logic, shifts, masks, and byte order, then see where these operations appear in Keccak.'
+++

*QGenesis Crypto · Chapter 002*

[GitHub project repository · chongliujia/qgenesis-crypto](https://github.com/chongliujia/qgenesis-crypto)

> **Chapter goals.** Understand binary representation and Boolean logic. Learn how XOR, shifts, rotations, bit masks, and byte order work and where these operations appear in Keccak-f[1600].

## 1. How computers represent data

### Bits, bytes, and integer widths

- A **bit** can be 0 or 1.
- A **byte** contains eight bits.
- A **word** is a unit of data of a width chosen by an algorithm or processor. This project often uses 32-bit and 64-bit integers.

| Rust unsigned integer type | Bits | Bytes |
| --- | --- | --- |
| `u8` | 8 | 1 |
| `u16` | 16 | 2 |
| `u32` | 32 | 4 |
| `u64` | 64 | 8 |
| `u128` | 128 | 16 |

The state of `Keccak-f[1600]` contains 25 lanes of 64 bits each, for a total of $25\times64=1600$ bits.

### Binary, decimal, and hexadecimal

These three representations denote the same value.

| Base | Representation |
| --- | --- |
| Binary | `0b10100101` |
| Decimal | `165` |
| Hexadecimal | `0xA5` |

In Rust, `0b` denotes binary, `0x` denotes hexadecimal, and `0o` denotes octal.

One hexadecimal digit represents four bits, so hexadecimal makes cryptographic constants and byte sequences easier to read.

## 2. Bitwise operations

Bitwise operations work directly on the binary digits of an integer.

| Operation | Rust operator | Rule |
| --- | --- | --- |
| AND | `&` | Returns 1 only when both bits are 1 |
| OR | `\|` | Returns 1 when at least one bit is 1 |
| XOR | `^` | Returns 1 when the bits differ and 0 when they match |
| NOT | `!` | Flips each bit |
| Left shift | `<<` | Moves bits toward higher positions and fills empty low positions with zeros |
| Right shift | `>>` | Moves bits toward lower positions and fills empty high positions with zeros for unsigned integers |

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

### XOR

```txt
  1010
^ 1100
------
  0110
```

XOR has four useful properties.

- $A\oplus0=A$
- $A\oplus A=0$
- $A\oplus B=B\oplus A$
- $(A\oplus B)\oplus B=A$

If $C=A\oplus B$, then $A=C\oplus B$. Applying XOR again with the same operand reverses the operation. A secure one-time pad also requires a uniformly random key as long as the plaintext and used only once.

### NOT

NOT flips every bit of a fixed-width unsigned integer. For an 8-bit value, the result is shown below.

```txt
x       = 10110001
!x      = 01001110
```

In Rust, `!x` operates across the full width of the type. For a `u64`, it flips all 64 bits.

## 3. Shifts and rotations

A shift discards the bits that fall outside the integer width. A rotation wraps them around to the other end.

### Shifts

Consider an 8-bit unsigned integer.

```txt
10110001 << 1 = 01100010
10110001 >> 1 = 01011000
```

The shift drops the outgoing bits and fills the empty positions with zeros. The right-shift rule shown here applies to unsigned integers.

### Rotations

Bits shifted out of one end reenter at the other.

```txt
Rotate Left 1:
10110001 -> 01100011

Rotate Right 1:
10110001 -> 11011000
```

Rust provides `rotate_left` and `rotate_right`.

```rs
let x: u8 = 0b1011_0001;

let shifted = x << 1;
let rotated = x.rotate_left(1);

assert_eq!(shifted, 0b0110_0010);
assert_eq!(rotated, 0b0110_0011);
```

The Rho step of `Keccak-f[1600]` uses specified left rotations of its 64-bit lanes. The rotation amount and operation are part of the algorithm's definition.

## 4. Bit masks

A bit mask is a binary pattern that selects the bits to read or modify. Let `mask = 1u64 << index`.

| Goal | Expression |
| --- | --- |
| Set a bit to 1 | `x \| mask` |
| Clear a bit | `x & !mask` |
| Toggle a bit | `x ^ mask` |
| Check whether a bit is set | `x & mask != 0` |

Bits are typically numbered from the least significant bit. Index 0 is the rightmost bit. With external input, check that the index is between 0 and 63 before shifting a `u64`.

## 5. Endianness

Byte order determines how a sequence of bytes is interpreted as a multibyte integer. Consider the following array.

```txt
[0x01, 0x02, 0x03, 0x04]
```

| Byte order | Integer value |
| --- | --- |
| Little-endian | `0x04030201` |
| Big-endian | `0x01020304` |

Rust supports explicit conversion.

```rs
let bytes = [1u8, 2, 3, 4];

let little = u32::from_le_bytes(bytes);
let big = u32::from_be_bytes(bytes);

assert_eq!(little, 0x0403_0201);
assert_eq!(big, 0x0102_0304);
```

Cryptographic standards specify how inputs, outputs, and internal state map to bytes and bits. Follow FIPS 202 for the mapping between input bytes and Keccak lanes, independently of the host CPU's byte order.

## 6. How these operations appear in Keccak-f[1600]

The Keccak state is a 5 × 5 array of 64-bit lanes, usually denoted by $A[x,y]$.

Each round of `Keccak-f[1600]` has five steps.

| Step | Main operation | Purpose |
| --- | --- | --- |
| Theta (θ) | XOR | Diffuses information across columns |
| Rho (ρ) | Rotate left | Rotates bits within each lane |
| Pi (π) | Rearrange lanes | Changes lane positions |
| Chi (χ) | NOT, AND, and XOR | Applies a nonlinear transformation |
| Iota (ι) | XOR a round constant | Injects a round constant to break symmetry |

These five steps make one round, and the permutation uses 24 rounds. Knowing the bitwise operations behind each step helps you read the Keccak state transformations.
